/**
 * @file ServingBatchReplay.cpp
 * @brief Replay requests of a serving session alone and together: every request must keep its tokens and the bytes of its logits.
 *
 * The session may span several ranks. The rank that answers requests runs the checks, and the others follow it as in a server.
 *
 * Usage: v2_serving_batch_replay <prompt lengths> <new tokens> [--serial] -- <options of llaminar2 serve>
 *   Prompt lengths are a comma-separated list, one request for each. --parallel gives the most requests that run together.
 *   With --serial the runner has no session and generates the same requests one after the other, as benchmark does. Both forms
 *   print the tokens of every request in the same lines.
 *
 * Checks, each against the requests alone:
 *   1. the first 1, 2, ... requests together;
 *   2. all together while one is cancelled in its decode and its seat goes to the next;
 *   3. all together in a new session of the same runner.
 */
#include "app/MPIBootstrapPhase.h"
#include "app/RuntimeInitPhase.h"
#include "backends/GPUDeviceProcessLifetime.h"
#include "config/OrchestrationConfigParser.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "utils/MPISessionOwner.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace llaminar2;

namespace
{
/** @brief What a request gave: its tokens, and a digest of the logits behind each of them. */
struct Output
{
    std::vector<std::int32_t> tokens;
    std::vector<std::uint64_t> digests;
    bool operator==(const Output &) const = default;
};
using Outputs = std::map<std::uint64_t, Output>;

class Replay
{
public:
    Replay(IOrchestrationRunner &runner, const std::vector<int> &lengths, int new_tokens) : runner_(runner), new_tokens_(new_tokens)
    {
        // Any fixed tokens do. The requests differ from their first token on, so none can use the pages of another.
        std::uint64_t state = 172;
        for (const int length : lengths)
        {
            auto &prompt = prompts_.emplace_back();
            for (int i = 0; i < length; ++i)
            {
                state = state * 6364136223846793005ull + 1442695040888963407ull;
                prompt.push_back(static_cast<std::int32_t>(1000 + (state >> 33) % 90000));
            }
        }
    }

    /** @brief Run requests together in the open session. @param cancelled Id of a request that leaves after three tokens; zero for none. */
    Outputs run(const std::vector<std::uint64_t> &ids, std::uint64_t cancelled = 0)
    {
        Outputs outputs;
        for (const auto id : ids)
        {
            ServingBatchRequest request;
            request.id = id;
            request.prompt = prompts_.at(id - 1);
            request.max_new_tokens = new_tokens_;
            request.sampling.temperature = 0.0f;
            request.sampling.top_k = 1;
            request.record_logit_digests = true;
            if (!runner_.submitServingRequest(request)) throw std::runtime_error(runner_.lastError());
        }
        while (!runner_.servingBatchIdle())
        {
            for (const auto &event : runner_.stepServingBatch())
            {
                if (!event.error.empty()) throw std::runtime_error(event.error);
                auto &output = outputs[event.id];
                output.tokens.insert(output.tokens.end(), event.tokens.begin(), event.tokens.end());
                output.digests.insert(output.digests.end(), event.logit_digests.begin(), event.logit_digests.end());
            }
            if (!runner_.servingBatchFailure().empty()) throw std::runtime_error(runner_.servingBatchFailure());
            if (cancelled && outputs[cancelled].tokens.size() >= 3) runner_.cancelServingRequest(std::exchange(cancelled, 0));
        }
        return outputs;
    }

    int check(int seats)
    {
        const auto open = [&] { if (!runner_.beginServingBatch(seats)) throw std::runtime_error(runner_.lastError()); };
        const auto upTo = [](std::uint64_t count) { std::vector<std::uint64_t> ids; for (std::uint64_t id = 1; id <= count; ++id) ids.push_back(id); return ids; };
        const auto first_epoch = runner_.moeRuntimeMovementEpoch();
        open();
        for (const auto id : upTo(prompts_.size())) alone_[id] = run({id})[id];
        for (std::uint64_t together = 1; together <= prompts_.size(); ++together) compare(std::to_string(together) + " together", run(upTo(together)));
        const std::uint64_t leaves = std::min<std::uint64_t>(2, prompts_.size());
        auto rest = run(upTo(prompts_.size()), leaves);
        rest.erase(leaves);
        compare("one cancelled", rest);
        runner_.endServingBatch();
        open();
        compare("new session", run(upTo(prompts_.size())));
        runner_.endServingBatch();
        std::cout << "REPLAY placement epochs " << first_epoch << " to " << runner_.moeRuntimeMovementEpoch() << '\n';
        for (const auto &[id, output] : alone_) print(id, output.tokens);
        std::cout << "REPLAY " << (different_ ? "FAILED" : "PASSED") << ": " << different_ << " of " << compared_ << " requests differ\n" << std::flush;
        return different_ ? 1 : 0;
    }

    /** @brief The path of one request without a session. */
    int serial()
    {
        SamplingParams greedy;
        greedy.temperature = 0.0f;
        greedy.top_k = 1;
        for (std::uint64_t id = 1; id <= prompts_.size(); ++id)
        {
            runner_.clearCache();
            const auto result = runner_.generate(prompts_[id - 1], new_tokens_, greedy);
            if (!result.success()) throw std::runtime_error(result.error);
            print(id, result.tokens);
        }
        return 0;
    }

private:
    static void print(std::uint64_t id, const std::vector<std::int32_t> &tokens)
    {
        std::cout << "REPLAY tokens of request " << id << ':';
        for (const auto token : tokens) std::cout << ' ' << token;
        std::cout << '\n' << std::flush;
    }

    void compare(const std::string &what, const Outputs &outputs)
    {
        for (const auto &[id, output] : outputs)
        {
            const auto &expected = alone_.at(id);
            ++compared_;
            if (output == expected && output.digests.size() == static_cast<std::size_t>(new_tokens_)) continue;
            ++different_;
            std::size_t row = 0;
            while (row < output.digests.size() && row < expected.digests.size() && output.digests[row] == expected.digests[row]) ++row;
            std::cout << "REPLAY " << what << ": request " << id << " differs from output " << row << " on (" << output.digests.size() << " outputs)\n";
        }
        std::cout << "REPLAY " << what << ": " << outputs.size() << " requests compared\n" << std::flush;
    }

    IOrchestrationRunner &runner_;
    const int new_tokens_;
    std::vector<std::vector<std::int32_t>> prompts_;
    Outputs alone_;
    int compared_ = 0, different_ = 0;
};

int replay(const std::vector<int> &lengths, int new_tokens, bool serial, std::vector<char *> options, int argc, char **argv)
{
    int count = static_cast<int>(options.size());
    options.push_back(nullptr);
    char **at = options.data();
    auto config = OrchestrationConfigParser{}.parseArgs(count, at);
    config.serve_mode = !serial;
    const auto bootstrap = MPIBootstrapPhase{}.execute(config, argc, argv, MPIBootstrapArgumentPolicy::PreserveOriginalArguments);
    if (bootstrap.action == BootstrapResult::Action::EXIT) return bootstrap.exit_code;
    auto startup = RuntimeInitPhase().execute(config, count, at, [](IOrchestrationRunner &runner) { runner.recordServingLogits(); });
    auto *const context = std::get_if<AppContext>(&startup);
    if (!context || !context->runner) { std::cerr << "the model did not start\n"; return 2; }
    auto &runner = *context->runner;
    const bool several = context->mpi_ctx->world_size() > 1;
    if (several) runner.setMPICoordinatedMode(true);
    if (context->coordinatedRequestRole() == CoordinatedRequestRole::Follower)
    {
        runner.runMPIWorkerLoop();
        context->shutdownInference();
        (void)PerfStatsCollector::flushFromEnv();
        return 0;
    }
    int result = 3;
    try
    {
        if (!runner.prepareForInference()) throw std::runtime_error(runner.lastError());
        Replay requests(runner, lengths, new_tokens);
        if (serial) result = requests.serial();
        else if (const auto reason = runner.servingBatchUnsupportedReason(); !reason.empty()) throw std::runtime_error("no serving session: " + reason);
        else result = requests.check(runner.servingBatchCapacity());
    }
    catch (const std::exception &e) { std::cerr << "REPLAY FAILED: " << e.what() << '\n'; }
    if (several) runner.shutdownMPIWorkers();
    context->shutdownInference();
    (void)PerfStatsCollector::flushFromEnv();
    return result;
}
} // namespace

int main(int argc, char **argv)
{
    if (auto terminal = MPISessionOwner::enterProcess(argc, argv)) return *terminal;
    std::vector<int> lengths;
    const bool serial = argc > 3 && std::string(argv[3]) == "--serial";
    const int options_at = serial ? 5 : 4;
    if (argc > options_at && std::string(argv[options_at - 1]) == "--")
    {
        std::stringstream list(argv[1]);
        for (std::string length; std::getline(list, length, ',');) lengths.push_back(std::stoi(length));
    }
    if (lengths.empty() || std::ranges::any_of(lengths, [](int length) { return length < 1; }))
    {
        std::cerr << "usage: " << argv[0] << " <prompt lengths> <new tokens> [--serial] -- <options of llaminar2 serve>\n";
        return 1;
    }
    GPUDeviceProcessLifetime process;
    std::vector<char *> options{argv[0]};
    options.insert(options.end(), argv + options_at, argv + argc);
    return replay(lengths, std::stoi(argv[2]), serial, std::move(options), argc, argv);
}
