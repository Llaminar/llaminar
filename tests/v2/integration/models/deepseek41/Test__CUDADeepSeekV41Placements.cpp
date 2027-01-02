/**
 * @file Test__CUDADeepSeekV41Placements.cpp
 * @brief The place of a routed expert changes no byte: the tiny DeepSeek-V4.1 model with its experts on cards and on CPUs.
 *
 * Every placement runs in a process (or a set of MPI ranks) of its own, because a process owns a card once. It writes its logits to a file;
 * CTest runs the placement with every expert on the cards first, and the others compare with its file.
 */
#include "DeepSeekV41Conversations.h"
#include "DeepSeekV41EngineTrace.h"

#include "backends/BackendManager.h"
#include "config/OrchestrationConfigParser.h"
#include "execution/moe/MoEOverlayParticipantGraphRunnerInternal.h"
#include "execution/moe/MoERoutedExpertStartupSeeding.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "tools/ModelKLDQFNOwner.h"
#include "utils/DebugEnv.h"
#include "utils/NUMATopology.h"
#include "utils/PerfStatsCollector.h"
#include "utils/TestOrchestrationHelper.h"

#include <gtest/gtest.h>
#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace llaminar2::test
{
/** @brief Break the CPU service of a follower rank in the middle of a forward. */
struct MoEOverlayParticipantNativeRetirementReplayAccess
{
    static MoEOverlayParticipantGraphRunner::CachedParticipantGraph::MappedCPUFollowerEndpoint &endpoint(IInferenceRunner &runner)
    {
        return *dynamic_cast<MoEOverlayParticipantGraphRunner &>(runner).main_graph_->mapped_cpu_endpoints.at(0);
    }
    /** @return Forwards that this rank has begun to serve. */
    static std::uint64_t forwards(IInferenceRunner &runner) { return std::atomic_ref(endpoint(runner).lane_authority->next_epoch_generation).load() - 1; }
    /** @brief From now on the service finds no expert of @p layer. It has returned the outputs of the layers before it by then. */
    static void loseLayer(IInferenceRunner &runner, std::size_t layer) { std::atomic_ref(endpoint(runner).layers.at(layer).model_layer_index).store(-1); }
};
} // namespace llaminar2::test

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

/** @return The configuration that the command line of a placement gives, with @p more at its end. */
OrchestrationConfig configOf(const Placement &p, const std::string &encoding, const std::vector<std::string> &more = {"--moe-residency-maintenance", "off"})
{
    std::vector<std::string> arguments{"llaminar2", "-m", modelFile(encoding),
                                       "-c", std::to_string(kContext)};
    if (std::ranges::find(more, "--prefix-cache-slots") == more.end()) arguments.push_back("--no-prefix-cache");
    arguments.insert(arguments.end(), more.begin(), more.end());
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
const Placement &placementOf(std::string_view name) { return *std::ranges::find(kPlacements, name, &Placement::name); }
class CUDADeepSeekV41Placement : public ::testing::TestWithParam<std::tuple<Placement, const char *>>
{
};

/** @return File with the logits of a model on @p cards cards that hold every expert. */
std::string logitsFile(const std::string &encoding, int cards) { return std::string(DEEPSEEK41_PLACEMENT_LOGITS) + "-" + encoding + "-" + std::to_string(cards); }
/** @brief Compare the rows of logits() with that file, byte by byte. */
void expectTheLogitsOfTheCards(const std::vector<float> &values, const std::string &encoding, int cards)
{
    std::ifstream file(logitsFile(encoding, cards), std::ios::binary);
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

/** @brief Logits behind every prompt and every forced token: prompts of one and of several chunks, a short one behind a long one, and a repeat. */
std::vector<float> logits(IOrchestrationRunner &runner, const std::function<void(const float *)> &onRow = {}, const std::function<void()> &beforeRequest = {})
{
    std::vector<float> all;
    runner.setSkipLogitsGatherDecode(false);
    runner.setSkipLogitsGatherPrefill(false);
    const auto keep = [&] {
        const float *row = runner.lastLogits();
        if (!row) throw std::runtime_error("no logits: " + runner.lastError());
        all.insert(all.end(), row, row + kVocab);
        if (onRow) onRow(row);
    };
    for (const int length : {21, 8, 45, 1, 21})
    {
        if (beforeRequest) beforeRequest();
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
    // A workspace that is planned for each card, while one card serves the CPUs for both, would cost 5 GiB of the release model's RAM.
    // On a single rank the graphs of the second card may take such roots, so there the plan may hold more than the cards use.
    for (const auto &line : OrchestrationRunnerResolvedAdmissionTestAccess::memory(*runner)->rankAttestation())
        if (placement.ranks > 1 && line.identity.device.is_cpu() && (line.owner == PhysicalMemoryOwner::ExecutionWorkspace || line.owner == PhysicalMemoryOwner::ActivationArena))
            EXPECT_LE(line.planned_new_bytes, line.totalCommittedNewBytes() + 4096) << "host memory that is planned and not held, owner " << static_cast<int>(line.owner);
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

    if (placement.cardExperts < 0 && !*placement.cpus && std::string(placement.owners) == "ordinal")
    {
        std::ofstream(logitsFile(encoding, placement.cards), std::ios::binary).write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
        return;
    }
    expectTheLogitsOfTheCards(values, encoding, placement.cards);
}

/**
 * @brief Conversations continue from the slots of every card with the bytes of a full read, also while CPUs of two ranks hold experts.
 * @details With a prefix cache and without reuse the requests give the logits of the placement tests, which run without one.
 */
class CUDADeepSeekV41SavedConversations : public ::testing::TestWithParam<Placement>
{
};
TEST_P(CUDADeepSeekV41SavedConversations, GiveTheBytesOfAFullRead)
{
    const auto &placement = GetParam();
    ASSERT_EQ(world(MPI_Comm_size), placement.ranks);
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = {8};
    const auto numa = NUMATopology::detectLocalNUMANode();
    if (!hasCPUBackend()) initCPUBackend(numa.detection_succeeded ? numa.local_numa_node : 0);
    auto runner = TestOrchestrationHelper::create(configOf(placement, "BF16", {"--moe-residency-maintenance", *placement.cpus ? "observe" : "off", "--prefix-cache-slots", "4"}));
    ASSERT_TRUE(runner && runner->initialize()) << (runner ? runner->lastError() : "");
    if (placement.ranks > 1) runner->setMPICoordinatedMode(true);
    if (world(MPI_Comm_rank) != runner->coordinatedRootRank()) return runner->runMPIWorkerLoop();
    runner->setSkipLogitsGatherDecode(false);
    runner->setSkipLogitsGatherPrefill(false);
    const auto row = [&] { return DeviceGraphOrchestratorModelStateTestAccess::cardLogits(*runner, kVocab); };
    const auto values = logits(*runner, [&](const float *host) { EXPECT_EQ(std::memcmp(row().data(), host, kVocab * sizeof(float)), 0) << "the cards hold another row than the host"; }, [&] { ASSERT_TRUE(runner->purgePrefixCache()); });
    expectTheLogitsOfTheCards(values, "BF16", placement.cards);

    DeepSeekV41Conversations conversations(*runner, row, {std::begin(kTokens), std::end(kTokens)}, kVocab);
    conversations.continueEvery({1, 2, 4, 7, 8, 9, 16, 21}, {1, 2, 3, 4, 7, 8, 9, 10, 11, 17, 30}, 3);
    conversations.expectOnlyWholePrompts(13, 6);
    conversations.expectConversationsToShare(4, 9, 6);
    conversations.expectAnyOrderToGiveTheSameBytes({1, 5, 8, 9, 14, 22, 31, 44}, 4, 120, 1);
    for (const int shared : {7, 8, 13}) conversations.expectConversationsToShareTheirBeginning(shared, 11);
    std::cout << conversations.compared << " requests compared" << std::endl;

    // A prompt that is saved as a whole computes nothing: its first token is drawn from the restored logits, not from those of the request between.
    runner->setStopTokens({});
    conversations.forget();
    const SamplingParams drawn{.temperature = 1.0f, .top_p = 1.0f, .seed = 11};
    std::set<std::vector<std::int32_t>> answers;
    for (const int length : {9, 20, 33})
    {
        const auto answer = [&](int tokens) {
            runner->clearCache();
            const auto result = runner->generate({kTokens, kTokens + tokens}, 6, drawn);
            EXPECT_EQ(result.error, "");
            return result.tokens;
        };
        const auto first = answer(length);
        EXPECT_EQ(first.size(), 6u);
        answers.insert(first);
        (void)answer(length - 3);
        EXPECT_EQ(answer(length), first) << "prompt of " << length;
        EXPECT_EQ(conversations.reused(), length);
    }
    EXPECT_EQ(answers.size(), 3u) << "the prompts must have different answers to tell them apart";

    // Only computed rows are routes.
    using Access = OrchestrationRunnerResolvedAdmissionTestAccess;
    conversations.forget();
    (void)conversations.ask({kTokens, kTokens + 20}, 0);
    (void)Access::takeRoutes(*runner);
    (void)conversations.ask({kTokens, kTokens + 31}, 0);
    EXPECT_EQ(conversations.reused(), 20);
    if (const auto routes = Access::takeRoutes(*runner); *placement.cpus)
    {
        ASSERT_FALSE(routes[1].empty());
        EXPECT_EQ(std::accumulate(routes[1][0].begin(), routes[1][0].end(), std::uint64_t{0}), 2u * 11u) << "two routes for each of 11 new rows";
    }
    if (placement.ranks > 1) runner->shutdownMPIWorkers();
}

/**
 * @brief The other rank stops in the middle of a request: its service fails in an inner layer, or its process is killed.
 * @details The job must end, although grids wait for that rank inside a launch, and no logits may come from the slots of an earlier row. Both
 * ends are fatal for every rank, so the first rank writes each row at once, and StoppedRankGaveNoWrongRow compares what it wrote.
 */
class CUDADeepSeekV41StoppedRank : public ::testing::TestWithParam<const char *>
{
public:
    static std::string rowsFile(const std::string &how) { return std::string(DEEPSEEK41_PLACEMENT_LOGITS) + "-stopped-" + how; }
    static constexpr std::uint64_t kForwards = 17; ///< In the decode steps behind the second prompt.
};
TEST_P(CUDADeepSeekV41StoppedRank, EndsTheJob)
{
    ASSERT_EQ(world(MPI_Comm_size), 2);
    const std::string how = GetParam();
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = {8};
    const auto numa = NUMATopology::detectLocalNUMANode();
    if (!hasCPUBackend()) initCPUBackend(numa.detection_succeeded ? numa.local_numa_node : 0);
    auto runner = TestOrchestrationHelper::create(configOf(*std::ranges::find(kPlacements, std::string_view("TwoCardsHalfOnTwoCPUs"), &Placement::name), "BF16"));
    ASSERT_TRUE(runner && runner->initialize()) << (runner ? runner->lastError() : "");
    runner->setMPICoordinatedMode(true);
    if (world(MPI_Comm_rank) != runner->coordinatedRootRank())
    {
        auto &service = OrchestrationRunnerResolvedAdmissionTestAccess::inference(*runner);
        const std::jthread saboteur([&] {
            using Access = MoEOverlayParticipantNativeRetirementReplayAccess;
            while (Access::forwards(service) < kForwards) std::this_thread::yield();
            std::cerr << "STOPPED the second rank in forward " << Access::forwards(service) << std::endl;
            if (how == "Killed") ::kill(::getpid(), SIGKILL);
            Access::loseLayer(service, 4);
        });
        runner->runMPIWorkerLoop();
        return;
    }
    std::ofstream file(rowsFile(how), std::ios::binary);
    try
    {
        (void)logits(*runner, [&](const float *row) { file.write(reinterpret_cast<const char *>(row), kVocab * sizeof(float)).flush(); });
        std::cerr << "NOT STOPPED: the first rank got every row" << std::endl;
    }
    catch (const std::exception &error) { std::cerr << "the first rank reports: " << error.what() << std::endl; }
    // The launcher ends this rank. Leaving on its own could hide that it would have hung.
    std::this_thread::sleep_for(std::chrono::seconds(60));
    std::cerr << "NOT STOPPED: the first rank is still alive" << std::endl;
}
INSTANTIATE_TEST_SUITE_P(Rank, CUDADeepSeekV41StoppedRank, ::testing::Values("Failed", "Killed"), [](const auto &info) { return std::string(info.param); });

TEST_P(CUDADeepSeekV41StoppedRank, GaveNoWrongRow)
{
    const auto read = [](const std::string &name) {
        std::ifstream file(name, std::ios::binary);
        return std::string{std::istreambuf_iterator<char>(file), {}};
    };
    const auto reference = read(std::string(DEEPSEEK41_PLACEMENT_LOGITS) + "-BF16-2"), rows = read(rowsFile(GetParam()));
    constexpr std::size_t kRow = kVocab * sizeof(float);
    ASSERT_FALSE(reference.empty()) << "run the placement with every expert on the cards first";
    EXPECT_GE(rows.size(), 3 * kRow) << "the rank stopped before there was anything to compare";
    EXPECT_LT(rows.size(), reference.size()) << "the rank did not stop";
    for (std::size_t at = 0; at + kRow <= rows.size(); at += kRow) EXPECT_EQ(rows.compare(at, kRow, reference, at, kRow), 0) << "row " << at / kRow;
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

/** @brief Two grids per layer on every card, in prefill and in decode, also beside CPUs; their packets add one launch per graph, none per layer. */
TEST(CUDADeepSeekV41PlacementGraphs, HoldTwoGridsPerLayer)
{
    ASSERT_EQ(world(MPI_Comm_size), 2);
    ::setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1);
    mutableDebugEnv().runtime_debug.gpu_graph_kernel_inventory = true;
    PerfStatsCollector::reset();
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = {8};
    const auto numa = NUMATopology::detectLocalNUMANode();
    if (!hasCPUBackend()) initCPUBackend(numa.detection_succeeded ? numa.local_numa_node : 0);
    auto runner = TestOrchestrationHelper::create(configOf(*std::ranges::find(kPlacements, std::string_view("TwoCardsUnevenTwoCPUs"), &Placement::name), "BF16"));
    ASSERT_TRUE(runner && runner->initialize()) << (runner ? runner->lastError() : "");
    runner->setMPICoordinatedMode(true);
    if (world(MPI_Comm_rank) != runner->coordinatedRootRank()) return runner->runMPIWorkerLoop();
    (void)logits(*runner);
    runner->shutdownMPIWorkers();

    struct Count { int pre = 0, post = 0, request = 0, lanes = 0, sizing = 0; std::map<std::string, int> others; };
    std::map<std::pair<std::string, std::string>, Count> graphs;
    for (const auto &record : PerfStatsCollector::snapshot({}))
    {
        if (record.domain != "gpu_graph_inventory" || record.name != "kernel_nodes") continue;
        // A parent counts the launches of all its segments.
        if (!record.tags.at("fragment").ends_with("retained_parent")) continue;
        const auto &kernel = record.tags.at("kernel");
        const auto has = [&](const char *text) { return kernel.find(text) != std::string::npos; };
        auto &count = graphs[{record.device, record.tags.at("fragment")}];
        const int nodes = static_cast<int>(record.value);
        if (has("deepSeekV41PreGrid")) count.pre += has("PreGridKindE4") || has("(llaminar2::deepseek41::PreGridKind)4") ? 0 : nodes;
        else if (has("deepSeekV41PostGrid")) count.post += nodes;
        else if (has("requestEngram")) count.request += nodes;
        else if (has("sizeChunkLaunches")) count.sizing += nodes;
        else if (has("beginAndAcquireOriginalOverlayBatch")) count.lanes += nodes;
        else
        {
            // The placement hold of a request, n-gram rows, embedding, head with its exchange between the cards, and the frontier.
            const std::initializer_list<const char *> known{"acquireEpoch", "releaseEpoch", "receiveEngram", "askEngramAhead", "embedding", "Projection", "RowSelect", "sequence_state_advance",
                                                            "verifier_geometry", "argmax", "preparePrefillChunkView", "cudaPeerPushFP32Kernel", "cudaPeerPushAllGather", "cudaVocabDirectAllGather"};
            const auto found = std::ranges::find_if(known, has);
            EXPECT_NE(found, known.end()) << "unexpected launch " << kernel;
            count.others[found == known.end() ? kernel : *found] += nodes;
        }
    }
    int prefill = 0, decode = 0;
    for (const auto &[name, c] : graphs)
    {
        std::cout << name.first << " " << name.second << ": pre " << c.pre << ", post " << c.post << ", n-gram requests " << c.request << ", begin of the lanes " << c.lanes << ", sizing " << c.sizing;
        for (const auto &[kernel, nodes] : c.others) std::cout << ", " << kernel << " " << nodes;
        std::cout << std::endl;
        ASSERT_GE(c.request, 1);
        for (const auto &[kernel, nodes] : c.others) EXPECT_LE(nodes, 2 * c.request) << kernel << " runs once per layer";
        // One name may stand for several captured variants; each asks for its n-gram rows once.
        EXPECT_EQ(c.pre, 8 * c.request);
        EXPECT_EQ(c.post, 8 * c.request);
        EXPECT_EQ(c.lanes, name.first.find('0') != std::string::npos ? c.request : 0) << "only the first card serves CPUs";
        prefill += c.sizing;
        decode += c.request - c.sizing;
    }
    EXPECT_GE(prefill, 2);
    EXPECT_GE(decode, 2);
}

/** @brief Under LLAMINAR_DEEPSEEK41_GRID_RECORDS the grids time every decode step, without another launch. */
TEST(CUDADeepSeekV41GridRecords, TimeEveryDecodeStep)
{
    ASSERT_EQ(world(MPI_Comm_size), 1);
    mutableDebugEnv().runtime_debug.deepseek41_grid_records = true;
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = {8};
    const auto numa = NUMATopology::detectLocalNUMANode();
    if (!hasCPUBackend()) initCPUBackend(numa.detection_succeeded ? numa.local_numa_node : 0);
    auto runner = TestOrchestrationHelper::create(configOf(*std::ranges::find(kPlacements, std::string_view("OneCardHalfOnCPU0"), &Placement::name), "BF16"));
    ASSERT_TRUE(runner && runner->initialize()) << (runner ? runner->lastError() : "");
    using State = DeviceGraphOrchestratorModelStateTestAccess;
    using Times = deepseek41::GridTimes;
    (void)State::takeGridRecords(*runner, 0); // Graphs may have run while they were made.
    (void)logits(*runner);
    const auto records = State::takeGridRecords(*runner, 0);
    ASSERT_EQ(records.size(), 17u);
    for (std::size_t grid = 0; grid < records.size(); ++grid)
    {
        const auto &record = records[grid];
        EXPECT_EQ(record[Times::kForwards], records[0][Times::kForwards]) << "grid " << grid;
        EXPECT_GT(std::accumulate(record.begin() + Times::kWaves, record.end(), std::uint64_t{0}), 0u) << "grid " << grid;
    }
    EXPECT_GE(records[0][Times::kForwards], 5u * 8u);
    EXPECT_GT(records[1][Times::kWaves + 4], 0u) << "the first post grid sent nothing to the CPU";
}

/**
 * @brief `--moe-residency-maintenance observe` counts each route once, wherever its expert lies and however many cards choose it, and the prior that it
 * writes places the experts that the model used most. A host copy of the route ids behind every grid is the reference.
 */
class CUDADeepSeekV41RouteObservation : public ::testing::TestWithParam<Placement>
{
public:
    static std::string priorFile(const Placement &p) { return std::string(DEEPSEEK41_PLACEMENT_LOGITS) + "-prior-" + p.name + ".json"; }
    static std::vector<std::string> observing(const Placement &p)
    {
        return {"--moe-residency-maintenance", "observe", "--moe-routing-prior-export", priorFile(p), "--moe-routing-prior-domain", "tiny", "--moe-routing-prior-domain-weight", "2.5"};
    }
};
TEST_P(CUDADeepSeekV41RouteObservation, ExportsEveryRouteOnce)
{
    const auto &placement = GetParam();
    ASSERT_EQ(world(MPI_Comm_size), placement.ranks);
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = {8};
    const auto numa = NUMATopology::detectLocalNUMANode();
    if (!hasCPUBackend()) initCPUBackend(numa.detection_succeeded ? numa.local_numa_node : 0);
    if (world(MPI_Comm_rank) == 0) std::filesystem::remove(priorFile(placement));
    DeepSeekV41LaunchTrace trace(8, DeepSeekV41LaunchTrace::Keep::Routes);
    auto runner = TestOrchestrationHelper::create(configOf(placement, "BF16", observing(placement)));
    ASSERT_TRUE(runner && runner->initialize()) << (runner ? runner->lastError() : "");
    if (placement.ranks > 1) runner->setMPICoordinatedMode(true);
    if (world(MPI_Comm_rank) != runner->coordinatedRootRank()) return runner->runMPIWorkerLoop();
    using Access = OrchestrationRunnerResolvedAdmissionTestAccess;
    // No request has come yet, but graphs may have run while they were made.
    const auto before = Access::takeRoutes(*runner);
    for (const auto &phase : before)
        for (const auto &layer : phase) EXPECT_EQ(std::accumulate(layer.begin(), layer.end(), std::uint64_t{0}), 0u) << "routes without a request";
    (void)logits(*runner); // The trace does not know the first content of its buffers.
    (void)Access::takeRoutes(*runner);
    for (int card = 0; card < placement.cards; ++card) (void)trace.takeRoutes(card, kExperts);
    const auto values = logits(*runner);
    const auto counted = Access::takeRoutes(*runner);
    for (int card = 0; card < placement.cards; ++card) EXPECT_EQ(counted, trace.takeRoutes(card, kExperts)) << "routes of card " << card;
    expectTheLogitsOfTheCards(values, "BF16", placement.cards);

    constexpr std::uint64_t kRoutes = 2, kPromptRows = 21 + 8 + 45 + 1 + 21, kLastSource = 4;
    for (std::size_t layer = 0; layer < 8; ++layer)
    {
        const auto rows = [&](bool prefill) { return std::accumulate(counted[prefill][layer].begin(), counted[prefill][layer].end(), std::uint64_t{0}) / kRoutes; };
        EXPECT_GE(rows(false), 5u * 8u) << "decode, layer " << layer;
        EXPECT_EQ(rows(false), std::accumulate(counted[0][0].begin(), counted[0][0].end(), std::uint64_t{0}) / kRoutes) << "decode, layer " << layer;
        if (layer < kLastSource) EXPECT_EQ(rows(true), kPromptRows) << "prefill, layer " << layer;
        else EXPECT_LE(rows(true), kPromptRows) << "prefill, layer " << layer;
    }

    // The same requests once more, now for the file.
    (void)logits(*runner);
    runner->shutdown();
    const auto prior = loadMoERoutedExpertRoutingPrior(priorFile(placement));
    ASSERT_EQ(prior.domains.size(), 1u);
    EXPECT_EQ(prior.domains[0].name, "tiny");
    EXPECT_EQ(prior.domains[0].weight, 2.5);
    ASSERT_EQ(prior.domains[0].layer_expert_scores.size(), 8u * kExperts);
    for (std::size_t layer = 0; layer < 8; ++layer)
        for (std::size_t e = 0; e < kExperts; ++e)
            EXPECT_EQ(prior.domains[0].layer_expert_scores[layer * kExperts + e], static_cast<double>(counted[0][layer][e] + counted[1][layer][e])) << "layer " << layer << ", expert " << e;
}
/** @brief A request that the client gives up halfway counts the rows that were computed, and every export holds each route once, however many there are. */
TEST_P(CUDADeepSeekV41RouteObservation, StoppedRequestsAndRepeatedExportsCountOnce)
{
    const auto &placement = GetParam();
    ASSERT_EQ(world(MPI_Comm_size), placement.ranks);
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = {8};
    const auto numa = NUMATopology::detectLocalNUMANode();
    if (!hasCPUBackend()) initCPUBackend(numa.detection_succeeded ? numa.local_numa_node : 0);
    const auto file = priorFile(placement) + "-twice";
    if (world(MPI_Comm_rank) == 0) std::filesystem::remove(file);
    auto arguments = observing(placement);
    arguments[3] = file;
    arguments.insert(arguments.end(), {"--moe-routing-prior-export-interval-seconds", "0.001"});
    DeepSeekV41LaunchTrace trace(8, DeepSeekV41LaunchTrace::Keep::Routes);
    auto runner = TestOrchestrationHelper::create(configOf(placement, "BF16", arguments));
    ASSERT_TRUE(runner && runner->initialize()) << (runner ? runner->lastError() : "");
    if (placement.ranks > 1) runner->setMPICoordinatedMode(true);
    if (world(MPI_Comm_rank) != runner->coordinatedRootRank()) return runner->runMPIWorkerLoop();
    (void)logits(*runner); // The trace does not know the first content of its buffers.
    (void)OrchestrationRunnerResolvedAdmissionTestAccess::takeRoutes(*runner);
    (void)trace.takeRoutes(0, kExperts);

    std::vector<std::uint64_t> expected(8u * kExperts);
    const auto request = [&](int prompt, int decoded) {
        runner->clearCache();
        ASSERT_TRUE(runner->prefill({kTokens, kTokens + prompt})) << runner->lastError();
        for (int i = prompt; i < prompt + decoded; ++i) ASSERT_EQ(runner->forceDecodeToken(kTokens[i]).error, "");
    };
    const auto exported = [&] {
        const auto chosen = trace.takeRoutes(0, kExperts);
        for (const auto &phase : chosen)
            for (std::size_t layer = 0; layer < 8; ++layer)
                for (std::size_t e = 0; e < kExperts; ++e) expected[layer * kExperts + e] += phase[layer][e];
        const auto prior = loadMoERoutedExpertRoutingPrior(file);
        ASSERT_EQ(prior.domains.size(), 1u);
        EXPECT_EQ(prior.domains[0].layer_expert_scores, std::vector<double>(expected.begin(), expected.end()));
    };
    const auto wait = [] { std::this_thread::sleep_for(std::chrono::milliseconds(2)); };
    EXPECT_FALSE(runner->maybeExportRoutingPriorOnIdle()) << "the first call starts the clock";
    request(21, 3); // the last token waits for a step that nobody asks for
    wait();
    ASSERT_TRUE(runner->maybeExportRoutingPriorOnIdle());
    exported();
    wait();
    EXPECT_FALSE(runner->maybeExportRoutingPriorOnIdle()) << "nothing new was counted";
    request(45, 1);
    request(8, 9);
    wait();
    ASSERT_TRUE(runner->maybeExportRoutingPriorOnIdle());
    exported();
    EXPECT_EQ(std::accumulate(expected.begin(), expected.begin() + kExperts, std::uint64_t{0}), 2u * (21 + 2 + 45 + 0 + 8 + 8)) << "two routes per computed row in layer 0";
    runner->shutdown();
    exported();
}
TEST_P(CUDADeepSeekV41RouteObservation, ItsPriorPlacesTheMostUsedExperts)
{
    const auto &placement = GetParam();
    ASSERT_EQ(world(MPI_Comm_size), placement.ranks);
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = {8};
    const auto numa = NUMATopology::detectLocalNUMANode();
    if (!hasCPUBackend()) initCPUBackend(numa.detection_succeeded ? numa.local_numa_node : 0);
    DeepSeekV41LaunchTrace trace(8, DeepSeekV41LaunchTrace::Keep::Gains);
    auto runner = TestOrchestrationHelper::create(configOf(placement, "BF16",
        {"--moe-residency-maintenance", "off", "--moe-routing-prior", priorFile(placement), "--moe-startup-seeding", "pooled-weighted-mixture"}));
    ASSERT_TRUE(runner && runner->initialize()) << (runner ? runner->lastError() : "");
    if (placement.ranks > 1) runner->setMPICoordinatedMode(true);
    if (world(MPI_Comm_rank) != runner->coordinatedRootRank()) return runner->runMPIWorkerLoop();
    const auto values = logits(*runner);
    const auto prior = loadMoERoutedExpertRoutingPrior(priorFile(placement));
    for (int layer = 0; layer < 8; ++layer)
    {
        const auto *const scores = prior.domains.at(0).layer_expert_scores.data() + layer * kExperts;
        std::vector<int> wanted(kExperts), cards;
        std::iota(wanted.begin(), wanted.end(), 0);
        std::ranges::stable_sort(wanted, [&](int a, int b) { return scores[a] > scores[b]; });
        wanted.resize(static_cast<std::size_t>(placement.cardExperts));
        for (int card = 0; card < placement.cards; ++card)
            for (const int e : trace.expertsOn(card, layer)) cards.push_back(e);
        std::ranges::sort(wanted);
        std::ranges::sort(cards);
        EXPECT_EQ(cards, wanted) << "layer " << layer;
    }
    expectTheLogitsOfTheCards(values, "BF16", placement.cards);
    runner->shutdown();
}
INSTANTIATE_TEST_SUITE_P(Tiny, CUDADeepSeekV41RouteObservation,
                         ::testing::Values(placementOf("OneCardHalfOnCPU0"), placementOf("OneCardHalfOnCPU1"), placementOf("TwoCards"), placementOf("TwoCardsHalfOnTwoCPUs")),
                         [](const auto &info) { return std::string(info.param.name); });

INSTANTIATE_TEST_SUITE_P(Tiny, CUDADeepSeekV41SavedConversations,
                         ::testing::Values(placementOf("OneCardHalfOnCPU0"), placementOf("OneCardHalfOnTwoCPUs"), placementOf("TwoCards"), placementOf("TwoCardsUnevenTwoCPUs")),
                         [](const auto &info) { return std::string(info.param.name); });

INSTANTIATE_TEST_SUITE_P(Tiny, CUDADeepSeekV41Placement, ::testing::Combine(::testing::ValuesIn(kPlacements), ::testing::Values("BF16", "Q8_0", "Clamped")),
                         [](const auto &info) { return std::string(std::get<0>(info.param).name) + std::get<1>(info.param); });
