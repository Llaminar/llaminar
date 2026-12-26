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
#include "models/deepseek4/DeepSeekV4SpeculativePlan.h"
#include "models/deepseek4/DeepSeekV4SpeculativePrice.h"
#include "config/OrchestrationConfigParser.h"
#include "config/OrchestrationStartupPolicy.h"
#include "execution/mpi_orchestration/ExecutionPlanBuilder.h"
#include "execution/runner/OrchestrationRunner.h"
#include "multimodal/PromptImageEncoder.h"
#include "utils/MPIContext.h"
#include "utils/PerfStatsCollector.h"
#include "utils/Tokenizer.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>

namespace llaminar2::test
{
namespace
{
constexpr int kOutputs = 24, kBlock = 64, kFixedDepth = 3;
/// Response of the state comparison: long enough to wrap the raw ring of 128 rows and to complete entries of every pool.
constexpr int kStateOutputs = 200, kRingRows = 128;
/// Seeds and response length of the comparison of sampled token frequencies. The first token comes from the prompt; every later one may be a proposal.
constexpr int kLawSeeds = 1200, kLawOutputs = 4;
/// Positions behind the prompt whose logits are also kept as values, so that a difference is measured and not only found.
constexpr int kValuePositions = 10;
using Prompt = multimodal::ExpandedPrompt;

/** @brief One public placement of target and drafter. */
struct Topology
{
    std::string name;
    std::vector<std::string> args;
    int ranks = 1;
    bool gpu = false, prefixes = true;
    std::size_t cards = 1; ///< Cards that hold the state, where gpu is set.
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
    out.cards = 2;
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

/**
 * @return Proposals per transaction on CUDA: LLAMINAR_DSV4_SPECULATION_DEPTH, kFixedDepth without it, or nothing for "auto".
 * @throws std::invalid_argument For another value.
 */
std::optional<int> selectedDepth()
{
    const char *value = std::getenv("LLAMINAR_DSV4_SPECULATION_DEPTH");
    const std::string text = value && *value ? value : std::to_string(kFixedDepth);
    if (text == "auto") return std::nullopt;
    if (text.size() == 1 && text[0] >= '1' && text[0] <= '5') return text[0] - '0';
    throw std::invalid_argument("LLAMINAR_DSV4_SPECULATION_DEPTH is 1 to 5 or auto");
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

/** @brief What one publication window did, from the counters of the request. */
struct TracedWindow
{
    int tokens = 0, transactions = 0, accepted = 0, rejected = 0; ///< @c rejected counts transactions that ended with a rejection.
};

/** @brief One greedy request, stopped after every publication window to hash the committed state. */
struct StateTrace
{
    std::vector<std::int32_t> tokens;
    std::map<int, nlohmann::json> states; ///< By committed position: one entry per card, with the hashes of its banks.
    std::map<int, nlohmann::json> logits; ///< By committed position: the hash of the logits behind it, per card. With a drafter, from the verifier.
    std::map<int, std::vector<float>> values; ///< Logits of the first card behind the first kValuePositions positions.
    std::vector<TracedWindow> windows;    ///< Every window behind the first one.
};

/**
 * @brief Decode @p outputs tokens and hash the model-owned banks at every pause.
 * @param window Room of a publication window. A window never cuts a transaction. Room for the anchor and every proposal holds one. A second one follows
 * only if the first began with a published correction and had its first proposal rejected: it then publishes a single token, a correction again.
 * @details The hashes cover what a later row can still read (see DeepSeekV4AuxiliaryState), not slots that a later row replaces first.
 */
StateTrace traceState(OrchestrationRunner &runner, const Prompt &request, const SamplingParams &sampling, int window, std::size_t cards, int outputs)
{
    runner.clearCache();
    runner.setSamplingParams(sampling);
    if (!runner.prefill(request.tokens)) throw std::runtime_error(runner.lastError());
    StateTrace out;
    TracedWindow before;
    int previous = static_cast<int>(request.tokens.size()); // Frontier in front of the window.
    while (static_cast<int>(out.tokens.size()) < outputs)
    {
        const int left = outputs - static_cast<int>(out.tokens.size());
        if (left < window) break; // The limit of a request may shorten a transaction; that is not what this compares.
        runner.setDecodeStepBudget(DecodeStepBudget::window(window));
        const auto step = runner.decodeStep();
        runner.setDecodeStepTokenBudget(0);
        if (!step.success()) throw std::runtime_error(step.error);
        if (step.tokens.empty()) throw std::runtime_error("A window with room for a transaction published nothing");
        const auto summary = runner.requestRuntimeSummary();
        const TracedWindow now{.transactions = static_cast<int>(summary.mtp_verifier_runs), .accepted = static_cast<int>(summary.mtp_request.accepted_tokens),
            .rejected = static_cast<int>(summary.mtp_request.rejected_tokens)};
        const bool first = out.tokens.empty();
        if (!first) out.windows.push_back({static_cast<int>(step.tokens.size()), now.transactions - before.transactions,
            now.accepted - before.accepted, now.rejected - before.rejected});
        before = now;
        out.tokens.insert(out.tokens.end(), step.tokens.begin(), step.tokens.end());
        const auto probe = runner.prefixStateProbe(PrefixProbeCapturePolicy{.hash_model_auxiliary_state = true,
            .capture_model_logits_values = previous < static_cast<int>(request.tokens.size()) + kValuePositions});
        if (probe.model_auxiliary.size() != cards) throw std::runtime_error("The probe did not hash the banks of every card");
        // Every published token is committed, except possibly the last one, which the next forward takes as its input.
        const int frontier = probe.model_auxiliary.front().frontier;
        const int uncommitted = static_cast<int>(request.tokens.size() + out.tokens.size()) - frontier;
        if (uncommitted < 0 || uncommitted > 1) throw std::runtime_error("The committed frontier does not follow the response: " + std::to_string(uncommitted) + " tokens apart");
        auto state = nlohmann::json::array();
        for (const auto &card : probe.model_auxiliary)
        {
            if (!card.endpoint_bytes || card.frontier != frontier) throw std::runtime_error("The probe hashed no live banks");
            auto pools = nlohmann::json::array();
            for (const auto &pool : card.blocks) pools.push_back({pool.layer, pool.bytes, pool.hash});
            state.push_back({{"carried_bytes", card.endpoint_bytes}, {"carried", card.endpoint_hash}, {"pools", std::move(pools)}});
        }
        out.states[frontier] = std::move(state);
        const auto &cardsProbe = probe.model_auxiliary;
        if (cardsProbe.front().verifier_logits.empty())
        {
            for (const auto &card : cardsProbe) out.logits[frontier].push_back(card.logits_hash);
            if (!cardsProbe.front().logits_values.empty()) out.values[frontier] = cardsProbe.front().logits_values;
        }
        else if (!first)
        {
            // Only the rows of the last transaction are still there. The first of two had its first proposal rejected, so it committed one row.
            const int begin = previous + out.windows.back().transactions - 1;
            for (int row = 0; row < frontier - begin; ++row)
            {
                for (const auto &card : cardsProbe) out.logits[begin + row + 1].push_back(card.verifier_logits.at(row));
                const auto &values = cardsProbe.front().logits_values;
                const auto width = values.size() / cardsProbe.front().verifier_logits.size();
                if (width) out.values[begin + row + 1] = {values.begin() + row * width, values.begin() + (row + 1) * width};
            }
        }
        previous = frontier;
        if (step.is_complete) break;
    }
    return out;
}

/** @brief Decode up to @p limit tokens, or to one of @p stops. @return The published response. */
std::vector<std::int32_t> respond(OrchestrationRunner &runner, const Prompt &request, const SamplingParams &sampling, int limit,
    std::vector<std::int32_t> stops = {})
{
    runner.clearCache(); // Stop tokens are fixed while a request lives.
    runner.setStopTokens(stops);
    runner.setSamplingParams(sampling);
    if (!runner.prefill(request.tokens)) throw std::runtime_error(runner.lastError());
    std::vector<std::int32_t> out;
    while (static_cast<int>(out.size()) < limit)
    {
        runner.setDecodeStepBudget(DecodeStepBudget::hardLimit(limit - static_cast<int>(out.size())));
        const auto step = runner.decodeStep();
        runner.setDecodeStepTokenBudget(0);
        if (!step.success()) throw std::runtime_error(step.error);
        out.insert(out.end(), step.tokens.begin(), step.tokens.end());
        if (step.is_complete || step.tokens.empty()) break;
    }
    return out;
}

/** @brief How often every token was sampled at each place of the response, over kLawSeeds seeds. */
using TokenCounts = std::array<std::map<std::int32_t, int>, kLawOutputs>;
/** @brief Proposals of all these requests together. */
struct LawEvidence { std::uint64_t proposed = 0, accepted = 0; };

/** @brief Sample one short response per seed. The prompt comes from the prefix cache after the first one. */
TokenCounts countSampledTokens(OrchestrationRunner &runner, const Prompt &request, SamplingParams sampling, int firstSeed, LawEvidence *evidence = nullptr)
{
    TokenCounts out;
    for (int n = 0; n < kLawSeeds; ++n)
    {
        sampling.seed = firstSeed + n;
        const auto tokens = respond(runner, request, sampling, kLawOutputs);
        if (tokens.size() != kLawOutputs) throw std::runtime_error("A sampled response is incomplete");
        for (int place = 0; place < kLawOutputs; ++place) ++out[place][tokens[place]];
        if (!evidence) continue;
        const auto summary = runner.requestRuntimeSummary().mtp_request;
        evidence->proposed += summary.draft_steps;
        evidence->accepted += summary.accepted_tokens;
    }
    return out;
}

/**
 * @return How far two histograms of kLawSeeds samples each are apart, in standard deviations of a chi-square statistic under one common law.
 * @details Tokens seen fewer than ten times in both together share one class. Wilson-Hilferty turns the statistic into a normal deviate.
 */
double lawDeviation(const std::map<std::int32_t, int> &a, const std::map<std::int32_t, int> &b)
{
    std::map<std::int32_t, std::array<double, 2>> classes;
    for (const auto &[token, count] : a) classes[token][0] += count;
    for (const auto &[token, count] : b) classes[token][1] += count;
    std::array<double, 2> rare{};
    double statistic = 0.;
    int used = 0;
    const auto add = [&](const std::array<double, 2> &c) {
        if (c[0] + c[1] <= 0.) return;
        statistic += (c[0] - c[1]) * (c[0] - c[1]) / (c[0] + c[1]); // Both histograms have the same size.
        ++used;
    };
    for (const auto &[token, c] : classes)
        if (c[0] + c[1] < 10.) { rare[0] += c[0]; rare[1] += c[1]; }
        else add(c);
    add(rare);
    if (used < 2) return 0.;
    const double freedom = used - 1, scale = 2. / (9. * freedom);
    return (std::cbrt(statistic / freedom) - (1. - scale)) / std::sqrt(scale);
}

/** @brief Everything the speculative run is compared with. */
struct Control
{
    Observation cold, prefix, partial;
    std::vector<std::int32_t> promptIds, prefixIds;
    StateTrace state{}; ///< Only where the cards own all state and the prompt is text.
    bool publishesStop = false; ///< Whether ordinary decode ends a response with the stop token itself.
    TokenCounts law{};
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
        auto states = nlohmann::json::array();
        for (const auto &[position, state] : control.state.states) states.push_back({position, state, control.state.logits.at(position)});
        auto values = nlohmann::json::array();
        for (const auto &[position, row] : control.state.values) values.push_back({position, row});
        auto law = nlohmann::json::array();
        for (const auto &place : control.law) law.push_back(std::vector<std::pair<std::int32_t, int>>(place.begin(), place.end()));
        std::ofstream out(file);
        out << nlohmann::json{{"identity", identity}, {"cold", item(control.cold)}, {"prefix", item(control.prefix)},
            {"partial", item(control.partial)}, {"prompt_ids", control.promptIds}, {"prefix_ids", control.prefixIds},
            {"state_tokens", control.state.tokens}, {"states", std::move(states)}, {"values", std::move(values)},
            {"publishes_stop", control.publishesStop}, {"law", std::move(law)}};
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
        StateTrace state;
        json.at("state_tokens").get_to(state.tokens);
        for (const auto &entry : json.at("states")) state.states[entry.at(0).get<int>()] = entry.at(1), state.logits[entry.at(0).get<int>()] = entry.at(2);
        for (const auto &entry : json.at("values")) state.values[entry.at(0).get<int>()] = entry.at(1).get<std::vector<float>>();
        TokenCounts law;
        for (int place = 0; place < kLawOutputs; ++place)
            for (const auto &entry : json.at("law").at(place)) law[place][entry.at(0).get<std::int32_t>()] = entry.at(1).get<int>();
        return {item("cold"), item("prefix"), item("partial"), json.at("prompt_ids").get<std::vector<std::int32_t>>(),
            json.at("prefix_ids").get<std::vector<std::int32_t>>(), std::move(state), json.at("publishes_stop").get<bool>(), law};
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
    const auto depth = selectedDepth();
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
        else if (topology.gpu && depth) // The same depth on every CUDA placement, whether or not automatic depth has a cost curve there.
            args.insert(args.end(), {"--mtp-depth-policy", "fixed", "--mtp-draft-tokens", std::to_string(*depth)});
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
        if (active && vision && !inputs.value("vision_fits", true))
        {
            // The pair is too large beside the vision tower. It must be refused before anything is loaded, not fail later.
            EXPECT_FALSE(runner.initialize());
            EXPECT_NE(runner.lastError().find("ExpertOverlay"), std::string::npos) << runner.lastError();
            EXPECT_NE(runner.lastError().find("--no-mtp"), std::string::npos) << runner.lastError();
            std::cout << "RealDrafterRefused " << runner.lastError() << '\n';
            return;
        }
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
    const SamplingParams sampled{.temperature = 1.f, .top_k = 4, .top_p = 1.f, .seed = 42};
    const auto exchange = ControlExchange::fromEnvironment();
    const auto identity = nlohmann::json{topology.name, target, vision, inputs.at("prompt"), context, kOutputs}.dump();
    Control control;
    auto &[coldControl, prefixControl, partialControl, promptIds, prefixIds, stateControl, publishesStop, lawControl] = control;
    const bool compareState = topology.gpu && topology.ranks == 1 && !vision;
    // The context of a tiny model is shorter than the published length of this check.
    const auto stateOutputs = [&](const Prompt &request) { return std::min(kStateOutputs, context - static_cast<int>(request.tokens.size()) - 1); };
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
        if (compareState)
        {
            ASSERT_TRUE(ordinary.purgePrefixCache()) << ordinary.lastError();
            // One token more: a transaction without a rejection has committed its last token already, ordinary decode commits it with the next one.
            // On one card greedy decode stores its choice, the value and the token, in the first two logits of the row. Top-k 1 chooses the same and leaves the row,
            // as long as top-p is below one: otherwise SamplingParams::is_greedy() takes it for greedy decode.
            const SamplingParams reference = topology.cards > 1 ? greedy : SamplingParams{.temperature = 1.f, .top_k = 1, .top_p = .5f, .seed = 42};
            stateControl = traceState(ordinary, longer, reference, 1, topology.cards, stateOutputs(longer) + 1);
            ASSERT_EQ(stateControl.tokens.size(), stateOutputs(longer) + 1);
            const auto &full = stateControl.tokens;
            const auto stopped = respond(ordinary, longer, greedy, stateOutputs(longer), {full[1]});
            const auto first = std::size_t(std::find(full.begin(), full.end(), full[1]) - full.begin());
            publishesStop = stopped.size() == first + 1;
            ASSERT_TRUE(publishesStop || stopped.size() == first);
            ASSERT_TRUE(std::equal(stopped.begin(), stopped.end(), full.begin()));
            lawControl = countSampledTokens(ordinary, longer, sampled, 7000000);
        }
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
    // A drafter that is authored to follow the target's CPU text must also get proposals committed.
    if (!vision && !topology.gpu) EXPECT_GE(cold.mtp.accepted_tokens, inputs.value("minimum_accepted", 0));
    if (!vision && topology.gpu && depth && inputs.contains("authored_response"))
    {
        // Other arithmetic leaves that text earlier. Until then every proposal is right, and at a fixed
        // depth each full transaction commits one token of its own beside the accepted ones.
        const auto authored = inputs.at("authored_response").get<std::vector<std::int32_t>>();
        const auto followed = std::ranges::mismatch(authored, cold.tokens).in1 - authored.begin() - 1;
        EXPECT_GT(followed, 0) << "the fixture proves nothing about proposals on this placement";
        EXPECT_GE(cold.mtp.accepted_tokens, followed - followed / (*depth + 1));
    }
    const SamplingParams compact{.temperature = 0.8f, .top_k = 4, .top_p = 0.94f, .seed = 42};
    if (!topology.prefixes)
    {
        const auto again = observe(paired, longer, greedy);
        EXPECT_EQ(again.tokens, cold.tokens);
        EXPECT_EQ(again.logits, cold.logits);
        const auto once = observe(paired, longer, compact), replayed = observe(paired, longer, compact);
        EXPECT_EQ(replayed.tokens, once.tokens);
        EXPECT_EQ(replayed.mtp.accepted_tokens, once.mtp.accepted_tokens);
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

    if (!compareState) return;
    ASSERT_TRUE(paired.purgePrefixCache()) << paired.lastError();
    const int most = paired.executionPlan().speculative_target_rows; // Tokens of the widest transaction.
    if (depth) ASSERT_EQ(most, *depth + 1);
    const auto trace = traceState(paired, longer, greedy, most, topology.cards, stateOutputs(longer));
    ASSERT_LE(trace.tokens.size(), stateControl.tokens.size());
    EXPECT_TRUE(std::equal(trace.tokens.begin(), trace.tokens.end(), stateControl.tokens.begin()));
    std::size_t compared = 0;
    for (const auto &[position, state] : trace.states)
    {
        const auto ordinary = stateControl.states.find(position);
        // Ordinary decode pauses at every position, so a missing one means that the two disagree about the frontier.
        if (ordinary == stateControl.states.end()) { ADD_FAILURE() << "ordinary decode never committed position " << position; continue; }
        EXPECT_EQ(state, ordinary->second) << "committed state differs from ordinary decode at position " << position;
        ++compared;
    }
    for (const auto &[position, row] : trace.values)
    {
        const auto ordinary = stateControl.values.find(position);
        if (ordinary == stateControl.values.end() || ordinary->second.size() != row.size()) continue;
        const auto &want = ordinary->second;
        const double top = *std::ranges::max_element(want), topHere = *std::ranges::max_element(row);
        double largest = 0., sum = 0., sumHere = 0., divergence = 0.;
        std::size_t different = 0;
        auto examples = nlohmann::json::array(); // Token, ordinary logit, verifier logit.
        for (std::size_t n = 0; n < row.size(); ++n)
        {
            largest = std::max(largest, std::abs(double(row[n]) - want[n]));
            if (row[n] != want[n] && ++different <= 4) examples.push_back({n, want[n], row[n]});
            sum += std::exp(want[n] - top), sumHere += std::exp(row[n] - topHere);
        }
        for (std::size_t n = 0; n < row.size(); ++n)
            divergence += std::exp(want[n] - top) / sum * ((want[n] - top - std::log(sum)) - (row[n] - topHere - std::log(sumHere)));
        std::cout << "RealDrafterLogits " << nlohmann::json{{"method", method}, {"position", position}, {"different", different}, {"of", row.size()}, {"examples", std::move(examples)},
            {"next_token", std::size_t(position) - promptIds.size() < stateControl.tokens.size() ? stateControl.tokens[position - promptIds.size()] : -1}, {"largest", largest},
            {"top", top}, {"kl", divergence}, {"same_winner", std::ranges::max_element(row) - row.begin() == std::ranges::max_element(want) - want.begin()}}.dump() << '\n';
    }
    // Every committed row of the verifier, over the whole vocabulary. Rejected rows follow another history.
    for (const auto &[position, logits] : trace.logits)
    {
        const auto ordinary = stateControl.logits.find(position);
        ASSERT_NE(ordinary, stateControl.logits.end()) << "ordinary decode has no logits behind position " << position;
        EXPECT_EQ(logits, ordinary->second) << "verifier logits differ from ordinary decode behind position " << position;
        for (const auto &hash : logits) EXPECT_NE(hash.get<std::uint64_t>(), 0u);
    }
    EXPECT_GT(trace.logits.size(), 0u);
    std::set<int> rejections; // Accepted proposals in front of a rejected one.
    int complete = 0;         // Transactions as wide as possible whose proposals were all accepted.
    auto windows = nlohmann::json::array();
    for (const auto &w : trace.windows)
    {
        windows.push_back({w.tokens, w.transactions, w.accepted, w.rejected});
        ASSERT_TRUE(w.transactions == 1 || (w.transactions == 2 && w.rejected >= 1)) << "a window held " << w.transactions << " transactions";
        if (w.transactions == 2) rejections.insert(0);
        if (w.rejected == w.transactions) rejections.insert(w.accepted);
        else complete += w.accepted == most - 1;
    }
    std::cout << "RealDrafterState " << nlohmann::json{{"topology", topology.name}, {"method", method}, {"depth", depth ? std::to_string(*depth) : "auto"}, {"tokens", trace.tokens.size()},
        {"positions", compared}, {"logit_rows", trace.logits.size()}, {"last_position", trace.states.empty() ? -1 : trace.states.rbegin()->first}, {"windows", std::move(windows)}}.dump() << '\n';
    if (!inputs.contains("authored_response")) // A tiny model with an authored drafter does not reject on its own.
    {
        EXPECT_TRUE(rejections.contains(0)) << "no transaction had its first proposal rejected";
        EXPECT_GT(complete, 0) << "no transaction had every proposal accepted";
        // At the default depth every place of a rejection must occur. The others add widths, and automatic depth rows that were drafted but not verified.
        if (depth == kFixedDepth)
            for (int place = 1; place < *depth; ++place) EXPECT_TRUE(rejections.contains(place)) << "no transaction was rejected after " << place << " accepted proposals";
        EXPECT_GT(trace.states.rbegin()->first, kRingRows + static_cast<int>(promptIds.size())) << "the raw ring did not wrap behind the prompt";
    }

    // A stop token at every place of a transaction, wherever the reference has it for the first time. The response must end like ordinary decode, and the
    // next request must not notice the abandoned rows.
    std::map<std::pair<int, int>, std::size_t> stops; // By tokens of the transaction and place in it.
    std::size_t next = trace.tokens.size();
    for (const auto &w : trace.windows) next -= w.tokens;
    for (const auto &[size, transactions, accepted, rejected] : trace.windows)
        for (int place = 0; place < size; ++place, ++next)
            if (transactions == 1 && std::find(trace.tokens.begin(), trace.tokens.begin() + next, trace.tokens[next]) == trace.tokens.begin() + next) stops.try_emplace({size, place}, next);
    int inside = 0;
    for (const auto &[where, index] : stops)
    {
        SCOPED_TRACE(::testing::Message() << "stop at token " << index << ", place " << where.second << " of a transaction with " << where.first);
        const auto stopped = respond(paired, longer, greedy, stateOutputs(longer), {trace.tokens[index]});
        EXPECT_EQ(stopped, std::vector<std::int32_t>(trace.tokens.begin(), trace.tokens.begin() + index + publishesStop));
        inside += where.second + 1 < where.first;
    }
    if (!inputs.contains("authored_response")) EXPECT_GT(inside, 0) << "no stop token lay inside an accepted run";
    EXPECT_EQ(respond(paired, longer, greedy, kOutputs), cold.tokens) << "a stopped request left state behind";

    // Other seeds than the reference: equal frequencies must not come from equal draws. Five standard deviations are one false alarm in millions.
    LawEvidence evidence;
    const auto law = countSampledTokens(paired, longer, sampled, 9000000, &evidence);
    EXPECT_GT(evidence.proposed, evidence.accepted) << "no sampled proposal was rejected";
    // The drafter of a tiny model follows one greedy text, so sampled requests may leave it at once. Then only the corrections are tested.
    if (!inputs.contains("authored_response")) EXPECT_GT(evidence.accepted, std::uint64_t{kLawSeeds} / 10) << "too few accepted proposals to test their law";
    auto deviations = nlohmann::json::array(), choices = nlohmann::json::array();
    for (int place = 0; place < kLawOutputs; ++place)
    {
        deviations.push_back(lawDeviation(lawControl[place], law[place]));
        choices.push_back(law[place].size());
        EXPECT_LT(deviations.back().get<double>(), 5.) << "sampled tokens at place " << place << " follow another law than ordinary decode";
        EXPECT_GT(deviations.back().get<double>(), -5.) << "place " << place << " repeats the draws of ordinary decode, so the seeds were not independent";
        std::cout << "RealDrafterCounts " << nlohmann::json{{"method", method}, {"place", place}, {"ordinary", lawControl[place]}, {"speculative", law[place]}}.dump() << '\n';
        EXPECT_GT(law[place].size(), 1u) << "place " << place << " has no choice, so it proves nothing about sampling";
    }
    std::cout << "RealDrafterLaw " << nlohmann::json{{"method", method}, {"depth", depth ? std::to_string(*depth) : "auto"}, {"seeds", kLawSeeds}, {"stops", stops.size()},
        {"stops_inside", inside}, {"proposed", evidence.proposed}, {"accepted", evidence.accepted}, {"deviations", std::move(deviations)}, {"distinct_tokens", std::move(choices)}}.dump() << '\n';
    });
}
} // namespace

TEST(DeepSeekV4RealDrafterCPUText, SpeculationMatchesTargetOnlyColdAndRestored)
{ verifyPublicSpeculation(false); }

TEST(DeepSeekV4RealDrafterCPUVision, SpeculationMatchesTargetOnlyColdAndRestored)
{ verifyPublicSpeculation(true); }
} // namespace llaminar2::test
