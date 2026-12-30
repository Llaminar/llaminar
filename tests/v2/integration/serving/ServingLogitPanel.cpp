/**
 * @file ServingLogitPanel.cpp
 * @brief Write the logits of a serving session for fixed token sequences, to compare backends and KV codecs.
 *
 * Every case is a prompt and a forced continuation, so all runs see the same history. The rows are those behind the
 * prompt and behind each forced token. scripts/ci/serving_logit_panel.py compares two runs.
 *
 * Usage: v2_serving_logit_panel <model.gguf> <cases.json> <output directory> <device> <KV codec> [complete|compact]
 *        v2_serving_logit_panel <cases.json> <output directory> -- <options of llaminar2 serve>
 *
 * The second form serves any placement. llaminar_model_kld_canary takes the same cases and options and drives the runner
 * without a session, so the two show whether a session changes a logit.
 *
 * `complete` writes `<case>.f32`: rows x vocabulary FP32 values. `compact` writes `<case>.top`: for each row the
 * 1,024 largest logits with their tokens, and the logarithm of the sum of the exponentials of all others.
 */
#include "app/MPIBootstrapPhase.h"
#include "app/RuntimeInitPhase.h"
#include "backends/BackendManager.h"
#include "backends/GPUDeviceProcessLifetime.h"
#include "config/OrchestrationConfigParser.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "utils/MPISessionOwner.h"
#include "utils/TestOrchestrationHelper.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mpi.h>
#include <numeric>
#include <span>

using namespace llaminar2;

namespace
{
constexpr std::size_t kLargest = 1024;

std::uint64_t digestOf(std::span<const float> row)
{
    std::uint64_t digest = 1469598103934665603ull;
    for (const auto byte : std::as_bytes(row)) digest = (digest ^ std::to_integer<std::uint64_t>(byte)) * 1099511628211ull;
    return digest;
}

/** @brief Tokens (uint32), their logits (FP32), largest first, then the log-sum of the rest (FP64). */
void writeLargest(std::ofstream &out, std::span<const float> row)
{
    std::vector<std::uint32_t> order(row.size());
    std::iota(order.begin(), order.end(), 0u);
    std::ranges::sort(order, [&](auto a, auto b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
    const std::size_t count = std::min(kLargest, row.size());
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i) values[i] = row[order[i]];
    const double largest = row[order[0]];
    double rest = 0.0;
    for (std::size_t i = row.size(); i > count; --i) rest += std::exp(static_cast<double>(row[order[i - 1]]) - largest); // Smallest first.
    const double log_rest = rest > 0.0 ? largest + std::log(rest) : -INFINITY;
    out.write(reinterpret_cast<const char *>(order.data()), static_cast<std::streamsize>(count * sizeof(std::uint32_t)));
    out.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(count * sizeof(float)));
    out.write(reinterpret_cast<const char *>(&log_rest), sizeof(log_rest));
}

int observe(IOrchestrationRunner &runner, const std::string &cases, const std::string &output, bool compact);

int run(const std::string &model, const std::string &cases, const std::string &output, const std::string &device, const std::string &codec, bool compact)
{
    const bool cpu = device == "cpu";
    if (cpu && !hasCPUBackend()) initCPUBackend(0);
    auto config = test::TestOrchestrationHelper::buildSimpleConfig(model, cpu ? DeviceId::cpu() : DeviceId::cuda(0), 4096);
    config.serve_mode = true;
    config.batch_size = 1;
    config.deterministic = false;
    config.prefix_cache.enabled = false;
    config.kv_cache_precision = codec;
    auto runner = test::TestOrchestrationHelper::create(config);
    runner->recordServingLogits();
    if (!runner->initialize()) { std::cerr << runner->lastError() << '\n'; return 2; }
    const int failed = observe(*runner, cases, output, compact);
    runner->shutdown();
    return failed;
}

int runWithOptions(const std::string &cases, const std::string &output, std::vector<char *> options, int argc, char **argv)
{
    int count = static_cast<int>(options.size());
    options.push_back(nullptr);
    char **at = options.data();
    auto config = OrchestrationConfigParser{}.parseArgs(count, at);
    config.serve_mode = true;
    config.deterministic = false;
    const auto bootstrap = MPIBootstrapPhase{}.execute(config, argc, argv, MPIBootstrapArgumentPolicy::PreserveOriginalArguments);
    if (bootstrap.action == BootstrapResult::Action::EXIT) return bootstrap.exit_code;
    auto startup = RuntimeInitPhase().execute(config, count, at, [](IOrchestrationRunner &runner) { runner.recordServingLogits(); });
    auto *const context = std::get_if<AppContext>(&startup);
    if (!context || !context->runner) { std::cerr << "the model did not start\n"; return 2; }
    const int failed = observe(*context->runner, cases, output, false);
    context->runner->shutdown();
    return failed;
}

int observe(IOrchestrationRunner &runner, const std::string &cases, const std::string &output, bool compact)
{
    if (const auto reason = runner.servingBatchUnsupportedReason(); !reason.empty()) { std::cerr << "not on the page pool: " << reason << '\n'; return 3; }
    std::filesystem::create_directories(output);
    std::ofstream digests(output + "/digests.txt");
    std::uint64_t id = 0;
    int failed = 0;
    const auto panel = nlohmann::json::parse(std::ifstream(cases));
    if (panel.at("cases").empty()) { std::cerr << cases << " has no cases\n"; return 7; }
    for (const auto &c : panel.at("cases"))
    {
        const auto name = c.at("id").get<std::string>();
        const auto forced = c.at("continuation_ids").get<std::vector<std::int32_t>>();
        ServingBatchRequest request;
        request.id = ++id;
        request.prompt = c.at("prompt_ids").get<std::vector<std::int32_t>>();
        request.max_new_tokens = static_cast<int>(forced.size());
        request.sampling.temperature = 0.0f;
        request.sampling.top_k = 1;
        request.paced = request.record_logits = true;
        if (!runner.beginServingBatch(1) || !runner.submitServingRequest(request)) { std::cerr << runner.lastError() << '\n'; return 4; }
        for (const auto token : forced) runner.forceServingToken(request.id, token);
        std::vector<float> logits;
        while (!runner.servingBatchIdle() && runner.servingBatchFailure().empty())
            for (const auto &event : runner.stepServingBatch())
            {
                logits.insert(logits.end(), event.logits.begin(), event.logits.end());
                if (!event.error.empty()) { std::cerr << name << ": " << event.error << '\n'; failed = 5; }
            }
        runner.endServingBatch();
        const auto vocabulary = static_cast<std::size_t>(runner.vocabSize());
        if (logits.size() != forced.size() * vocabulary) { std::cerr << name << ": " << logits.size() / vocabulary << " rows instead of " << forced.size() << '\n'; failed = 6; }
        std::ofstream out(output + "/" + name + (compact ? ".top" : ".f32"), std::ios::binary);
        for (std::size_t row = 0; (row + 1) * vocabulary <= logits.size(); ++row)
        {
            const std::span values(logits.data() + row * vocabulary, vocabulary);
            char line[128];
            std::snprintf(line, sizeof(line), "%s %zu %016llx\n", name.c_str(), row, static_cast<unsigned long long>(digestOf(values)));
            digests << line;
            if (compact) writeLargest(out, values);
            else out.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size_bytes()));
        }
    }
    return failed;
}
} // namespace

int main(int argc, char **argv)
{
    if (auto terminal = MPISessionOwner::enterProcess(argc, argv)) return *terminal;
    if (argc > 4 && std::string(argv[3]) == "--")
    {
        GPUDeviceProcessLifetime process;
        std::vector<char *> options{argv[0]};
        options.insert(options.end(), argv + 4, argv + argc);
        return runWithOptions(argv[1], argv[2], std::move(options), argc, argv);
    }
    if (argc < 6 || argc > 7)
    {
        std::cerr << "usage: " << argv[0] << " <model.gguf> <cases.json> <output directory> <cpu|cuda:0> <KV codec> [complete|compact]\n       " << argv[0] << " <cases.json> <output directory> -- <options of llaminar2 serve>\n";
        return 1;
    }
    GPUDeviceProcessLifetime process;
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    const int result = run(argv[1], argv[2], argv[3], argv[4], argv[5], argc == 7 && std::string(argv[6]) == "compact");
    MPI_Finalize();
    return result;
}
