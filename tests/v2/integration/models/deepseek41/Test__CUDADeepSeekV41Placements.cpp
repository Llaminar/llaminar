/**
 * @file Test__CUDADeepSeekV41Placements.cpp
 * @brief The place of a routed expert changes no byte: the tiny DeepSeek-V4.1 model with its experts on cards and on CPUs.
 *
 * Every placement runs in a process (or a set of MPI ranks) of its own, because a process owns a card once. It writes its logits to a file;
 * CTest runs the placement with every expert on the cards first, and the others compare with its file.
 */
#include "DeepSeekV41EngineTrace.h"

#include "backends/BackendManager.h"
#include "config/OrchestrationConfigParser.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "tools/ModelKLDQFNOwner.h"
#include "utils/DebugEnv.h"
#include "utils/NUMATopology.h"
#include "utils/TestOrchestrationHelper.h"

#include <gtest/gtest.h>
#include <mpi.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
#include "../../../unit/models/deepseek41/fixtures/deepseek41_tiny_model_golden.inc"
constexpr int kVocab = 50, kContext = 64;

int world(int (*query)(MPI_Comm, int *))
{
    int value = 0;
    query(MPI_COMM_WORLD, &value);
    return value;
}

/** @brief Cards that compute the dense layers, experts per layer on them (-1 for all), and the CPUs that hold the others. */
struct Placement
{
    const char *name;
    int cards, cardExperts;
    const char *cpus; ///< Empty for none.
    int ranks;
    const char *owners = "ordinal"; ///< Which card gets which expert.
    bool uneven = false;            ///< kUneven instead of the same number in every layer.
};
/** @brief Experts per layer on the cards: all of them in the first, in an inner and in the last layer, none in another one. */
constexpr int kExperts = 6, kUneven[]{6, 3, 6, 6, 2, 0, 3, 6};
std::ostream &operator<<(std::ostream &out, const Placement &p) { return out << p.name; }
constexpr Placement kPlacements[]{
    {"OneCard", 1, -1, "", 1},
    {"OneCardHalfOnCPU0", 1, 3, "cpu:0", 1},
    {"OneCardFiveOnCPU0", 1, 1, "cpu:0", 1},
    {"OneCardHalfOnCPU1", 1, 3, "cpu:1", 2},
    {"OneCardHalfOnTwoCPUs", 1, 3, "cpu:0,cpu:1", 2},
    {"OneCardFiveOnTwoCPUs", 1, 1, "cpu:0,cpu:1", 2},
    {"OneCardOneOnTwoCPUs", 1, 5, "cpu:0,cpu:1", 2},
    {"OneCardUnevenCPU0", 1, -1, "cpu:0", 1, "ordinal", true},
    {"OneCardUnevenCPU1", 1, -1, "cpu:1", 2, "ordinal", true},
    {"OneCardUnevenTwoCPUs", 1, -1, "cpu:0,cpu:1", 2, "ordinal", true},
    {"TwoCards", 2, -1, "", 1},
    {"TwoCardsHalfOnCPU0", 2, 3, "cpu:0", 1},
    {"TwoCardsHalfOnCPU1", 2, 3, "cpu:1", 2},
    {"TwoCardsHalfOnTwoCPUs", 2, 3, "cpu:0,cpu:1", 2},
    {"TwoCardsFiveOnTwoCPUs", 2, 1, "cpu:0,cpu:1", 2},
    {"TwoCardsOneOnTwoCPUs", 2, 5, "cpu:0,cpu:1", 2},
    {"TwoCardsOtherOwnersTwoCPUs", 2, 3, "cpu:0,cpu:1", 2, "random"},
    {"TwoCardsUnevenTwoCPUs", 2, -1, "cpu:0,cpu:1", 2, "ordinal", true},
    {"TwoCardsOtherOwners", 2, -1, "", 1, "random"},
};

/** @return The model file of an encoding. Clamped is Q8_0 with SwiGLU limits that act, as they do in the released model, and a BF16 attn_output_b that two cards can cut. */
const char *modelFile(const std::string &encoding)
{
    return encoding == "BF16" ? DEEPSEEK41_TINY_MODEL_BF16 : encoding == "Q8_0" ? DEEPSEEK41_TINY_MODEL_Q8_0 : DEEPSEEK41_TINY_MODEL_CLAMPED;
}

/** @return The configuration that the command line of a placement gives. */
OrchestrationConfig configOf(const Placement &p, const std::string &encoding)
{
    std::vector<std::string> arguments{"llaminar2", "-m", modelFile(encoding),
                                       "-c", std::to_string(kContext), "--no-prefix-cache", "--moe-residency-maintenance", "off"};
    if (p.cards == 1 && !*p.cpus) arguments.insert(arguments.end(), {"--device", "cuda:0"});
    else
    {
        std::string cards = "cards=cuda:0";
        for (int card = 1; card < p.cards; ++card) cards += ",cuda:" + std::to_string(card);
        cards += ";priority=0";
        if (p.cardExperts >= 0) cards += ";max-experts-per-layer=" + std::to_string(p.cardExperts);
        arguments.insert(arguments.end(), {"--expert-tier", cards, "--moe-routed-expert-owner-order", p.owners});
        if (*p.cpus) arguments.insert(arguments.end(), {"--expert-tier", std::string("memory=") + p.cpus + ";priority=10"});
    }
    std::vector<char *> argv;
    for (auto &argument : arguments) argv.push_back(argument.data());
    auto config = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
    if (p.uneven)
        for (const int cards : kUneven)
        {
            config.moe_routed_expert_plan->routed_tiers[0].resolved_live_experts_per_layer.push_back(cards);
            config.moe_routed_expert_plan->routed_tiers[1].resolved_live_experts_per_layer.push_back(kExperts - cards);
        }
    return config;
}
class CUDADeepSeekV41Placement : public ::testing::TestWithParam<std::tuple<Placement, const char *>>
{
};

/** @brief Logits behind every prompt and every forced token: prompts of one and of several chunks, a short one behind a long one, and a repeat. */
std::vector<float> logits(IOrchestrationRunner &runner)
{
    std::vector<float> all;
    runner.setSkipLogitsGatherDecode(false);
    runner.setSkipLogitsGatherPrefill(false);
    const auto keep = [&] {
        const float *row = runner.lastLogits();
        if (!row) throw std::runtime_error("no logits: " + runner.lastError());
        all.insert(all.end(), row, row + kVocab);
    };
    for (const int length : {21, 8, 45, 1, 21})
    {
        runner.clearCache();
        EXPECT_TRUE(runner.prefill({kTokens, kTokens + length})) << runner.lastError();
        keep();
        for (int i = length; i < length + 9; ++i)
        {
            const auto step = runner.forceDecodeToken(kTokens[i]);
            EXPECT_EQ(step.error, "");
            keep();
        }
    }
    return all;
}
} // namespace

TEST_P(CUDADeepSeekV41Placement, KeepsEveryByte)
{
    const auto &[placement, encoding] = GetParam();
    ASSERT_EQ(world(MPI_Comm_size), placement.ranks) << "run this placement with its own number of ranks";
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = {8};
    const auto numa = NUMATopology::detectLocalNUMANode();
    if (!hasCPUBackend()) initCPUBackend(numa.detection_succeeded ? numa.local_numa_node : 0);
    DeepSeekV41LaunchTrace trace(8, DeepSeekV41LaunchTrace::Keep::Gains);
    auto runner = TestOrchestrationHelper::create(configOf(placement, encoding));
    ASSERT_NE(runner, nullptr);
    if (placement.cards > 1 && std::string(encoding) == "Q8_0")
    {
        // Each card would take 16 of the 32 inputs of a block.
        EXPECT_FALSE(runner->initialize());
        EXPECT_NE(runner->lastError().find("2 cards cannot share blk.0.attn_output_b.weight (Q8_0)"), std::string::npos) << runner->lastError();
        return;
    }
    ASSERT_TRUE(runner->initialize()) << runner->lastError();
    if (placement.ranks > 1) runner->setMPICoordinatedMode(true);
    if (placement.ranks > 1 && world(MPI_Comm_rank) != runner->coordinatedRootRank())
    {
        runner->runMPIWorkerLoop();
        return;
    }
    const auto values = logits(*runner);
    if (placement.ranks > 1) runner->shutdownMPIWorkers();
    ASSERT_EQ(values.size(), 5u * 10u * kVocab);

    // Equal logits say nothing about a placement that did not take place.
    for (int layer = 0; layer < trace.layers; ++layer)
    {
        std::vector<int> all;
        for (int card = 0; card < placement.cards; ++card)
        {
            const auto mine = trace.expertsOn(card, layer);
            std::cout << "layer " << layer << ", card " << card << " computes";
            for (const int e : mine) std::cout << " " << e;
            std::cout << std::endl;
            all.insert(all.end(), mine.begin(), mine.end());
        }
        std::ranges::sort(all);
        EXPECT_TRUE(std::ranges::adjacent_find(all) == all.end()) << "two cards compute one expert of layer " << layer;
        EXPECT_EQ(all.size(), static_cast<std::size_t>(placement.uneven ? kUneven[layer] : placement.cardExperts < 0 ? kExperts : placement.cardExperts)) << "layer " << layer;
    }

    if (*placement.cpus)
    {
        const auto own = trace.outputsOfOwnCPU(), other = trace.outputsOfOtherCPU();
        const std::string cpus = placement.cpus;
        std::cout << "outputs of the CPU of this rank " << own << ", of the other rank " << other << std::endl;
        EXPECT_GT(own + other, 0u) << "no CPU computed an expert";
        if (cpus == "cpu:0") EXPECT_EQ(other, 0u);
        if (cpus == "cpu:1") EXPECT_EQ(own, 0u);
        // A single expert lies on one of them.
        if (cpus == "cpu:0,cpu:1" && placement.cardExperts != kExperts - 1)
        {
            EXPECT_GT(own, 0u);
            EXPECT_GT(other, 0u);
        }
    }

    const std::string stem = std::string(DEEPSEEK41_PLACEMENT_LOGITS) + "-" + encoding + "-" + std::to_string(placement.cards);
    if (placement.cardExperts < 0 && !*placement.cpus && std::string(placement.owners) == "ordinal")
    {
        std::ofstream(stem, std::ios::binary).write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
        return;
    }
    std::ifstream file(stem, std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(file), {}};
    ASSERT_EQ(bytes.size(), values.size() * sizeof(float)) << "run the placement with every expert on the cards first";
    std::vector<float> reference(values.size());
    std::memcpy(reference.data(), bytes.data(), bytes.size());
    int differ = 0;
    for (std::size_t row = 0; row < values.size() / kVocab; ++row)
        if (std::memcmp(&values[row * kVocab], &reference[row * kVocab], kVocab * sizeof(float)) != 0)
        {
            float most = 0;
            for (std::size_t i = row * kVocab; i < (row + 1) * kVocab; ++i) most = std::max(most, std::abs(values[i] - reference[i]));
            ADD_FAILURE() << "request " << row / 10 << ", row " << row % 10 << " of it: largest difference " << most;
            if (++differ == 8) break;
        }
}

/** @brief A rank whose CPU holds no expert at all has prepared no weights. Whoever takes over its prepared model, such as the accuracy tool, must still get it. */
TEST(CUDADeepSeekV41RankWithoutExperts, HandsOnItsModel)
{
    ASSERT_EQ(world(MPI_Comm_size), 2);
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = {8};
    const auto numa = NUMATopology::detectLocalNUMANode();
    if (!hasCPUBackend()) initCPUBackend(numa.detection_succeeded ? numa.local_numa_node : 0);
    auto runner = TestOrchestrationHelper::create(configOf(*std::ranges::find(kPlacements, std::string_view("OneCardOneOnTwoCPUs"), &Placement::name), "BF16"));
    ASSERT_TRUE(runner && runner->initialize()) << (runner ? runner->lastError() : "");
    std::vector<float> values;
    bool followed = false;
    auto &borrowed = *runner;
    EXPECT_NO_THROW(accuracy::observeQFNCoordinatedWithFinalOwner(runner, world(MPI_Comm_rank) == runner->coordinatedRootRank(),
        [&](const auto &) { values = logits(borrowed); }, [&](const auto &) { followed = true; }));
    EXPECT_NE(values.empty(), !followed) << "every rank either asks for logits or serves the other one";
}

INSTANTIATE_TEST_SUITE_P(Tiny, CUDADeepSeekV41Placement, ::testing::Combine(::testing::ValuesIn(kPlacements), ::testing::Values("BF16", "Q8_0", "Clamped")),
                         [](const auto &info) { return std::string(std::get<0>(info.param).name) + std::get<1>(info.param); });
