/**
 * @file Test__DeepSeekV4RealDrafterCPU.cpp
 * @brief Real-checkpoint public speculation: embedded discovery, request and prefix parity.
 *
 * LLAMINAR_DSV4_SPECULATION_TOPOLOGY selects the placement (default `cpu`), so every
 * placement passes the same checks against its own target-only run.
 *
 * One directory describes one method (`real-sources.json`): the packed target,
 * its expected drafter method, a prompt and, for Vision, a projector and two images.
 * The speculative runner gets no MTP option at all, so it also proves automatic
 * discovery. Source files are authenticated by the campaign before this test opens them. Compare target-only and paired execution on the same
 * prefill partition, not cold against a different archived partition.
 *
 * A process with GPU contexts keeps one memory authority until it ends, so it cannot hold
 * the target-only and the speculative runner in turn. LLAMINAR_DSV4_DRAFTER_CONTROL
 * splits the check over two processes: `record:FILE` runs the target alone and writes what
 * it observed, `compare:FILE` consumes that file and runs with speculation. Without the
 * variable one process does both, as on the CPU.
 */
#include "app/PromptImageEncoderFactory.h"
#include "backends/BackendManager.h"
#include "backends/GPUDeviceProcessLifetime.h"
#include "models/deepseek4/DeepSeekV4SpeculativePlan.h"
#include "models/deepseek4/DeepSeekV4SpeculativePrice.h"
#include "config/OrchestrationConfigParser.h"
#include "config/OrchestrationStartupPolicy.h"
#include "execution/mpi_orchestration/ExecutionPlanBuilder.h"
#include "execution/runner/OrchestrationRunner.h"
#include "multimodal/PromptImageEncoder.h"
#include "utils/MPIContext.h"
#include "utils/MPISessionOwner.h"
#include "utils/PerfStatsCollector.h"
#include "utils/Tokenizer.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <mpi.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>

namespace llaminar2::test
{
namespace
{
constexpr int kOutputs = 24, kBlock = 64;
using Prompt = multimodal::ExpandedPrompt;

/** @brief One public placement of target and drafter. */
struct Topology
{
    std::string name;
    std::vector<std::string> args;
    int ranks = 1;
    bool gpu = false, prefixes = true;
};

/**
 * @return The placement under test.
 * @param gpuExperts Experts per layer that the GPUs keep where CPU ranks serve the others.
 * @throws std::invalid_argument For an unknown name.
 */
Topology selectedTopology(int gpuExperts)
{
    const char *value = std::getenv("LLAMINAR_DSV4_SPECULATION_TOPOLOGY");
    const std::string name = value && *value ? value : "cpu";
    if (name == "cpu") return {name, {"--mpi-procs", "1", "--device", "cpu:0"}};
    if (name == "cuda") return {.name = name, .args = {"--mpi-procs", "1", "--device", "cuda:0"}, .gpu = true};
    const std::string gpus = "main=cuda:0,cuda:1;priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded";
    const std::vector<std::string> dense{"--moe-continuation-dense-policy", "tensor-parallel", "--tp-allreduce-precision", "fp32"};
    Topology out{.name = name, .gpu = true};
    if (name == "cuda_tp2") out.args = {"--mpi-procs", "1", "--expert-tier", gpus};
    else if (name == "cuda_tp2_cpu2")
    {
        // Prefix reuse is not a qualified option of this placement, with or without a drafter.
        out.args = {"--mpi-procs", "2", "--expert-tier", gpus + ";max-experts-per-layer=" + std::to_string(gpuExperts), "--expert-tier",
            "capacity=cpu:0,cpu:1;priority=10;scope=node_local;expert_compute=tensor-sharded",
            "--moe-routed-expert-residency", "rebalanced"};
        out.ranks = 2;
        out.prefixes = false;
    }
    else throw std::invalid_argument("Unknown LLAMINAR_DSV4_SPECULATION_TOPOLOGY " + name);
    out.args.insert(out.args.end(), dense.begin(), dense.end());
    return out;
}

/** @brief Keep the cold/warm control evidence independent of the paired implementation. */
struct Observation
{
    std::vector<std::int32_t> tokens;
    std::uint64_t logits = 0;
    PrefixCacheRequestSummary prefix;
    MTPRequestSummary mtp;
};

/** @brief Use the public prefill and decode API and hash only the untimed prefill boundary. */
Observation observe(OrchestrationRunner &runner, const Prompt &request, const SamplingParams &sampling)
{
    runner.clearCache();
    runner.setSamplingParams(sampling);
    if (request.rows && !runner.setNextPromptEmbeddingRows(request.rows))
        throw std::runtime_error("Original CPU rank rejected its Vision input: " + runner.lastError());
    if (!runner.prefill(request.tokens)) throw std::runtime_error(runner.lastError());
    const auto probe = runner.prefixStateProbe(PrefixProbeCapturePolicy{.hash_terminal_state = true});
    if (!probe.terminal_logits_hash_available)
        throw std::runtime_error("Original prefill did not expose a diagnostic terminal-logit identity");
    Observation out{.logits = probe.terminal_logits_hash};
    while (out.tokens.size() < kOutputs)
    {
        runner.setDecodeStepBudget(DecodeStepBudget::hardLimit(kOutputs - static_cast<int>(out.tokens.size())));
        const auto step = runner.decodeStep();
        runner.setDecodeStepTokenBudget(0);
        if (!step.success()) throw std::runtime_error(step.error);
        out.tokens.insert(out.tokens.end(), step.tokens.begin(), step.tokens.end());
        if (step.is_complete || step.tokens.empty()) break;
    }
    const auto summary = runner.requestRuntimeSummary();
    out.prefix = summary.prefix_request;
    out.mtp = summary.mtp_request;
    return out;
}

/** @brief Everything the speculative run is compared with. */
struct Control
{
    Observation cold, prefix, partial;
    std::vector<std::int32_t> promptIds, prefixIds;
};

/** @brief Which half of the check this process runs, and the file between the halves. */
struct ControlExchange
{
    bool record = true, compare = true;
    std::filesystem::path file;

    /** @return The halves LLAMINAR_DSV4_DRAFTER_CONTROL asks for. @throws std::invalid_argument For another form. */
    static ControlExchange fromEnvironment()
    {
        const char *value = std::getenv("LLAMINAR_DSV4_DRAFTER_CONTROL");
        if (!value || !*value) return {};
        const std::string text = value;
        for (const std::string half : {"record:", "compare:"})
            if (text.starts_with(half) && text.size() > half.size())
                return {.record = half == "record:", .compare = half == "compare:", .file = text.substr(half.size())};
        throw std::invalid_argument("LLAMINAR_DSV4_DRAFTER_CONTROL is record:FILE or compare:FILE");
    }

    /** @brief Write the control under the identity of its request, so another case cannot use it. */
    void write(const std::string &identity, const Control &control) const
    {
        const auto item = [](const Observation &o) { return nlohmann::json{{"tokens", o.tokens}, {"logits", o.logits}}; };
        std::ofstream out(file);
        out << nlohmann::json{{"identity", identity}, {"cold", item(control.cold)}, {"prefix", item(control.prefix)},
            {"partial", item(control.partial)}, {"prompt_ids", control.promptIds}, {"prefix_ids", control.prefixIds}};
        if (!out.flush()) throw std::runtime_error("Cannot write the control to " + file.string());
    }

    /** @brief Read the control once and remove it: a later run needs a fresh one. */
    Control take(const std::string &identity) const
    {
        std::ifstream in(file);
        if (!in) throw std::runtime_error("No control from the target alone at " + file.string());
        const auto json = nlohmann::json::parse(in);
        in.close();
        std::filesystem::remove(file);
        if (json.at("identity") != identity) throw std::runtime_error("The control belongs to " + json.at("identity").dump());
        const auto item = [&](const char *name) {
            Observation o;
            json.at(name).at("tokens").get_to(o.tokens);
            json.at(name).at("logits").get_to(o.logits);
            return o;
        };
        return {item("cold"), item("prefix"), item("partial"), json.at("prompt_ids").get<std::vector<std::int32_t>>(),
            json.at("prefix_ids").get<std::vector<std::int32_t>>()};
    }
};

/** @brief Run the target alone and with its drafter on matched, independently observed request phases. */
void verifyPublicSpeculation(bool vision)
{
    const char *path = std::getenv("LLAMINAR_DSV4_REAL_DRAFTER_DIRECTORY");
    ASSERT_TRUE(path && *path);
    const std::filesystem::path dir(path);
    std::ifstream source(dir / "real-sources.json");
    ASSERT_TRUE(source);
    const auto inputs = nlohmann::json::parse(source);
    ASSERT_EQ(inputs.at("schema"), "llaminar.deepseek4.real_drafter.v1");
    // 192 of the published 256 experts; a tiny model names its own share.
    const auto topology = selectedTopology(inputs.value("gpu_experts_per_layer", 192));
    // A path is absolute, or relative to the directory of the source file.
    const auto target = (dir / inputs.at("target").get<std::string>()).string();
    const auto method = inputs.at("method").get<std::string>();
    ASSERT_TRUE(method == "dspark" || method == "nextn");
    const auto context = inputs.at("context").get<int>();
    ASSERT_GT(context, 0);
    const auto mmproj = vision ? (dir / inputs.at("mmproj").get<std::string>()).string() : std::string{};
    initCPUBackend(-1);
    PerfStatsCollector::reloadConfigurationFromEnvironment();
    ASSERT_TRUE(PerfStatsCollector::isDomainEnabled("dspark"));
    const auto configFor = [&](bool active) {
        std::vector<std::string> args{"dsv4-real-drafter-cpu", "-m", target,
            "--context-length", std::to_string(context), "--moe-residency-maintenance", "off", "--top-k", "4"};
        args.insert(args.end(), topology.args.begin(), topology.args.end());
        if (topology.prefixes)
            args.insert(args.end(), {"--prefix-cache-storage", "ram", "--prefix-cache-ram-budget-mb", "128",
                "--prefix-cache-block-size", std::to_string(kBlock), "--prefix-cache-terminal-state", "always",
                "--prefix-cache-moe-policy", "placement-fingerprint"});
        else args.push_back("--no-prefix-cache");
        if (vision) args.insert(args.end(), {"--mmproj", mmproj});
        if (!active) args.push_back("--no-mtp");
        else if (topology.gpu && !deepseek4::hasSpeculativeTransactionPrice(
                     method == "dspark" ? DrafterMethod::DSparkBlock : DrafterMethod::LearnedNextN, DeviceType::CUDA))
            args.insert(args.end(), {"--mtp-depth-policy", "fixed", "--mtp-draft-tokens", "3"});
        std::vector<char *> argv;
        for (auto &arg : args) argv.push_back(arg.data());
        auto config = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
        publishOrchestrationStartupPolicy(config);
        return config;
    };
    const auto encoderFor = [&](OrchestrationRunner &runner) -> std::shared_ptr<const multimodal::IPromptImageEncoder> {
        if (!vision) return {};
        return createPromptImageEncoder(mmproj, target, *MPIContextFactory::self(), runner.primaryDeviceId(), runner.physicalMemoryAuthority());
    };
    const auto promptFor = [&](OrchestrationRunner &runner, const auto &encoder, const char *imageName) -> Prompt {
        const auto tokenizer = runner.tokenizer();
        if (!tokenizer) throw std::logic_error("Original target tokenizer is absent");
        auto tokens = tokenizer->encode(inputs.at("prompt").get<std::string>());
        if (!vision) return {std::move(tokens), {}};
        if (!encoder || tokens.size() < 2) throw std::invalid_argument("Vision request has no encoder or text boundary");
        std::ifstream image(dir / imageName, std::ios::binary);
        if (!image) throw std::invalid_argument("Missing authenticated Vision request image");
        std::vector<std::uint8_t> bytes(std::istreambuf_iterator<char>(image), {});
        tokens.insert(tokens.begin() + 1, encoder->placeholderToken());
        return encoder->expand(tokens, {std::move(bytes)});
    };
    const auto prefixFor = [&](const Prompt &request) -> Prompt {
        int prefix = kBlock;
        std::shared_ptr<const PromptEmbeddingRows> rows;
        if (request.rows)
        {
            if (request.rows->atomic_spans.size() != 1)
                throw std::logic_error("Original Vision control requires one complete atomic image span");
            prefix = ((request.rows->atomic_spans.front().second + kBlock - 1) / kBlock) * kBlock;
            auto truncated = std::make_shared<PromptEmbeddingRows>(*request.rows);
            truncated->position_rows.resize(prefix);
            rows = std::move(truncated);
        }
        if (prefix <= 0 || static_cast<std::size_t>(prefix) >= request.tokens.size() || request.tokens.size() + kOutputs > static_cast<std::size_t>(context))
            throw std::invalid_argument("Real prompt does not leave an exact admitted suffix and response horizon");
        return {{request.tokens.begin(), request.tokens.begin() + prefix}, std::move(rows)};
    };
    // Rank 0 issues every request; another rank only serves experts until the root retires it.
    const auto serve = [&](bool active, const std::function<void(OrchestrationRunner &)> &requests) {
        OrchestrationRunner runner(configFor(active), createExecutionPlanBuilder());
        ASSERT_TRUE(runner.initialize()) << runner.lastError();
        if (topology.ranks > 1) runner.setMPICoordinatedMode(true);
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank != runner.coordinatedRootRank())
        {
            EXPECT_FALSE(runner.executionPlan().speculation) << "an expert-only rank owns no drafter";
            EXPECT_EQ(runner.executionPlan().speculative_target_rows > 1, active);
            runner.runMPIWorkerLoop();
            return;
        }
        if (topology.gpu) ASSERT_TRUE(runner.prepareForInference()) << runner.lastError();
        requests(runner);
        if (topology.ranks > 1) runner.shutdownMPIWorkers();
    };
    const SamplingParams greedy{.temperature = 0.f, .seed = 42};
    const auto exchange = ControlExchange::fromEnvironment();
    const auto identity = nlohmann::json{topology.name, target, vision, inputs.at("prompt"), context, kOutputs}.dump();
    Control control;
    auto &[coldControl, prefixControl, partialControl, promptIds, prefixIds] = control;
    if (exchange.record) serve(false, [&](OrchestrationRunner &ordinary) {
        ASSERT_FALSE(ordinary.executionPlan().speculation);
        ordinary.setStopTokens({});
        const auto encoder = encoderFor(ordinary);
        const auto longer = promptFor(ordinary, encoder, "image.png");
        const auto prefix = prefixFor(longer);
        promptIds = longer.tokens;
        prefixIds = prefix.tokens;
        coldControl = observe(ordinary, longer, greedy);
        ASSERT_EQ(coldControl.tokens.size(), kOutputs);
        if (!topology.prefixes)
        {
            if (!exchange.compare) exchange.write(identity, control);
            return;
        }
        ASSERT_EQ(coldControl.prefix.matched_tokens, 0);
        ASSERT_TRUE(ordinary.purgePrefixCache()) << ordinary.lastError();
        prefixControl = observe(ordinary, prefix, greedy);
        partialControl = observe(ordinary, longer, greedy);
        ASSERT_EQ(partialControl.prefix.matched_tokens, prefixIds.size());
        ASSERT_TRUE(partialControl.prefix.partial_hit && !partialControl.prefix.terminal_logits_restored);
        ASSERT_EQ(prefixControl.tokens.size(), kOutputs);
        ASSERT_EQ(partialControl.tokens.size(), kOutputs);
        if (!exchange.compare) exchange.write(identity, control);
    });
    if (::testing::Test::HasFailure() || !exchange.compare) return;

    serve(true, [&](OrchestrationRunner &paired) {
    if (!exchange.record) control = exchange.take(identity);  // Only the rank that issues requests reads it.
    const auto &speculation = paired.executionPlan().speculation;
    ASSERT_TRUE(speculation) << "the embedded drafter must be found and enabled without an option";
    EXPECT_EQ(drafterMethodName(speculation->method()), method);
    EXPECT_EQ(speculation->origin(), DrafterOrigin::Embedded);
    paired.setStopTokens({});
    const auto encoder = encoderFor(paired);
    const auto longer = promptFor(paired, encoder, "image.png");
    const auto prefix = prefixFor(longer);
    ASSERT_EQ(longer.tokens, promptIds);
    ASSERT_EQ(prefix.tokens, prefixIds);
    const int frontier = static_cast<int>(prefixIds.size());
    const auto cold = observe(paired, longer, greedy);
    EXPECT_EQ(cold.prefix.matched_tokens, 0);
    EXPECT_EQ(cold.logits, coldControl.logits);
    EXPECT_EQ(cold.tokens, coldControl.tokens);
    EXPECT_GT(cold.mtp.draft_steps, 0);
    // A drafter that is authored to follow the target must also get proposals committed.
    if (!vision) EXPECT_GE(cold.mtp.accepted_tokens, inputs.value("minimum_accepted", 0));
    const SamplingParams compact{.temperature = 0.8f, .top_k = 4, .top_p = 0.94f, .seed = 42};
    if (!topology.prefixes)
    {
        const auto again = observe(paired, longer, greedy);
        EXPECT_EQ(again.tokens, cold.tokens);
        EXPECT_EQ(again.logits, cold.logits);
        const auto sampled = observe(paired, longer, compact), replayed = observe(paired, longer, compact);
        EXPECT_EQ(replayed.tokens, sampled.tokens);
        EXPECT_EQ(replayed.mtp.accepted_tokens, sampled.mtp.accepted_tokens);
        std::cout << "RealDrafterPublic " << nlohmann::json{{"topology", topology.name}, {"method", method}, {"vision", vision},
            {"prompt_tokens", promptIds.size()}, {"cold_logits", cold.logits}, {"cold_response", cold.tokens},
            {"greedy_attempts", cold.mtp.draft_steps}, {"greedy_accepts", cold.mtp.accepted_tokens},
            {"attempts", replayed.mtp.draft_steps}, {"accepts", replayed.mtp.accepted_tokens}}.dump() << '\n';
        return;
    }
    ASSERT_TRUE(paired.purgePrefixCache()) << paired.lastError();
    const auto seed = observe(paired, prefix, greedy);
    EXPECT_EQ(seed.tokens, prefixControl.tokens);
    EXPECT_EQ(seed.logits, prefixControl.logits);
    EXPECT_EQ(seed.prefix.matched_tokens, 0);
    if (vision)
    {
        const auto different = promptFor(paired, encoder, "different-image.png");
        ASSERT_EQ(different.tokens, longer.tokens) << "Media negative must hold sentinel IDs fixed";
        EXPECT_LT(observe(paired, different, greedy).prefix.matched_tokens, frontier);
    }
    const auto full = observe(paired, prefix, greedy);
    EXPECT_EQ(full.tokens, seed.tokens);
    EXPECT_EQ(full.logits, seed.logits);
    EXPECT_TRUE(full.prefix.hit && full.prefix.terminal_logits_restored);
    EXPECT_EQ(full.prefix.matched_tokens, frontier);
    EXPECT_EQ(full.prefix.storage_tier, "ram");
    const auto partial = observe(paired, longer, greedy);
    EXPECT_EQ(partial.tokens, partialControl.tokens);
    EXPECT_EQ(partial.logits, partialControl.logits);
    EXPECT_TRUE(partial.prefix.partial_hit && !partial.prefix.terminal_logits_restored);
    EXPECT_EQ(partial.prefix.matched_tokens, frontier);
    EXPECT_EQ(partial.prefix.storage_tier, "ram");

    // This is a cache replay of the same sampled law, not an ordinary-sampler
    // seed comparison or the independent stochastic arithmetic oracle.
    ASSERT_TRUE(paired.purgePrefixCache()) << paired.lastError();
    const auto compactCold = observe(paired, prefix, compact);
    const auto compactWarm = observe(paired, prefix, compact);
    EXPECT_EQ(compactCold.prefix.matched_tokens, 0);
    EXPECT_TRUE(compactWarm.prefix.hit && compactWarm.prefix.terminal_logits_restored);
    EXPECT_EQ(compactWarm.tokens, compactCold.tokens);
    EXPECT_EQ(compactWarm.logits, compactCold.logits);
    EXPECT_EQ(compactWarm.mtp.draft_steps, compactCold.mtp.draft_steps);
    EXPECT_EQ(compactWarm.mtp.accepted_tokens, compactCold.mtp.accepted_tokens);
    EXPECT_TRUE(compactWarm.mtp.enabled && compactWarm.mtp.stochastic_verify);
    std::cout << "RealDrafterPublic " << nlohmann::json{{"topology", topology.name}, {"method", method}, {"vision", vision}, {"context", context},
        {"prefix", frontier}, {"prompt_tokens", promptIds.size()}, {"cold_logits", cold.logits},
        {"partial_logits", partial.logits}, {"cold_response", cold.tokens}, {"partial_response", partial.tokens},
        {"greedy_attempts", cold.mtp.draft_steps}, {"greedy_accepts", cold.mtp.accepted_tokens},
        {"compact_response", compactWarm.tokens}, {"attempts", compactWarm.mtp.draft_steps},
        {"accepts", compactWarm.mtp.accepted_tokens}}.dump() << '\n';
    });
}
} // namespace

TEST(DeepSeekV4RealDrafterCPUText, SpeculationMatchesTargetOnlyColdAndRestored)
{ verifyPublicSpeculation(false); }

TEST(DeepSeekV4RealDrafterCPUVision, SpeculationMatchesTargetOnlyColdAndRestored)
{ verifyPublicSpeculation(true); }
} // namespace llaminar2::test

/** @brief Keep both original native model lifetimes within the canonical test process owner. */
int main(int argc, char **argv)
{
    if (const auto terminal = llaminar2::MPISessionOwner::enterProcess(argc, argv)) return *terminal;
    llaminar2::GPUDeviceProcessLifetime gpuLifetime;  // The CUDA placements admit native contexts; it probes nothing.
    int provided = 0;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided) != MPI_SUCCESS) return EXIT_FAILURE;
    int result = EXIT_FAILURE;
    if (provided >= MPI_THREAD_MULTIPLE)
    {
        ::testing::InitGoogleTest(&argc, argv);
        result = RUN_ALL_TESTS();
    }
    return MPI_Finalize() == MPI_SUCCESS ? result : EXIT_FAILURE;
}
