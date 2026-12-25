/**
 * @file RankOrchestratorSpeculation.cpp
 * @brief Drive one DeepSeek-V4 speculative request on all members of a local CUDA tensor-parallel domain.
 *
 * Each member captures one device-controlled parent. The parents meet in the
 * target's sums, so all of them must be submitted before any is awaited: every
 * member runs on its own persistent worker, and the results are compared after
 * the last one retired.
 */
#include "RankOrchestratorInternal.h"
#include "ISpeculativeCUDAContinuation.h"
#include "SpeculativeDomainFinish.h"
#include "collective/CollectiveTimeoutPolicy.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchange.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAGeneration.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <vector>

namespace llaminar2
{
namespace
{
/** @return The member's continuation, or nullptr for a runner of another kind. */
ISpeculativeCUDAContinuation *continuation(const std::unique_ptr<IInferenceRunner> &member) noexcept
{
    return dynamic_cast<ISpeculativeCUDAContinuation *>(member.get());
}

/** @return Whether two members retired the same transactions with the same output. */
bool sameWindow(const deepseek4::DSparkCUDAWindowResult &a, const deepseek4::DSparkCUDAWindowResult &b)
{
    return std::ranges::equal(a.tokens, b.tokens) && a.committed == b.committed && a.transactions == b.transactions &&
        a.attempted == b.attempted && a.accepted == b.accepted && a.rejectedTransactions == b.rejectedTransactions &&
        a.verifierRows == b.verifierRows && a.lastDepth == b.lastDepth && a.lastEmitted == b.lastEmitted &&
        a.paused == b.paused && a.stopped == b.stopped && a.contextExhausted == b.contextExhausted;
}
} // namespace

bool RankOrchestrator::hasPreparedDSparkCUDAProgram() const noexcept
{
    return pp_stage_runners_.empty() && !device_runners_.empty() && std::ranges::all_of(device_runners_,
        [](const auto &member) { const auto *c = continuation(member); return c && c->hasPreparedDSparkCUDAProgram(); });
}

bool RankOrchestrator::hasAdmittedDSparkCUDARequest() const noexcept
{
    return pp_stage_runners_.empty() && !device_runners_.empty() && std::ranges::all_of(device_runners_,
        [](const auto &member) { const auto *c = continuation(member); return c && c->hasAdmittedDSparkCUDARequest(); });
}

void RankOrchestrator::runSpeculativeMembers(const char *operation,
    const std::function<void(std::size_t, ISpeculativeCUDAContinuation &)> &work)
{
    if (!hasPreparedDSparkCUDAProgram())
        throw std::logic_error("DeepSeek-V4 speculation requires a prepared program on every tensor-parallel member");
    if (device_runners_.size() == 1)
    {
        work(0, *continuation(device_runners_.front()));
        return;
    }
    if (!tp_worker_pool_)
    {
        tp_worker_pool_ = makeParticipantWorkerPool(device_runners_);
    }
    // A failed member must release its siblings from everything they can wait for: the domain's sums, and with CPU
    // experts also the lanes that exchange routed results between the GPUs. Another operation may own the pool.
    tp_worker_pool_->setFailureCallback([this] {
        if (tp_ctx_) tp_ctx_->requestAbort();
        if (config_.moe_node_local_route_exchange) config_.moe_node_local_route_exchange->abortForShutdown();
    });
    if (tp_worker_pool_->numWorkers() != device_runners_.size())
        throw std::logic_error("DeepSeek-V4 speculation changed its tensor-parallel worker roster");
    SpeculativeDomainFinish finish(device_runners_.size(),
        std::chrono::milliseconds(collective_timeout_policy::kDefaultCollectiveTimeoutMs));
    tp_worker_pool_->dispatch([this, &work, &finish](std::size_t member) -> bool {
        finish.run([&] { work(member, *continuation(device_runners_[member])); });
        return true;
    });
    const int timeout = effectiveTPWorkerJoinTimeoutMs();
    const auto results = tp_worker_pool_->collectAll(timeout);
    if (timeout > 0 && std::ranges::any_of(results, [](const auto &r) { return !r.completed; }))
        abortAfterTPWorkerTimeout(operation, timeout, tp_worker_pool_->completedCount(), tp_worker_pool_->numWorkers());
    // One failure cancels the others, so log all of them; the first one listed is not always the cause.
    for (std::size_t member = 0; member < results.size(); ++member)
        if (results[member].exception)
            try { std::rethrow_exception(results[member].exception); }
            catch (const std::exception &error)
            { LOG_ERROR("[RankOrchestrator] " << operation << " failed on member " << member << ": " << error.what()); }
            catch (...) { LOG_ERROR("[RankOrchestrator] " << operation << " failed on member " << member); }
    for (const auto &r : results)
        if (r.exception) std::rethrow_exception(r.exception);
    if (results.size() != device_runners_.size() ||
        !std::ranges::all_of(results, [](const auto &r) { return r.completed && r.success; }))
        throw std::runtime_error(std::string("DeepSeek-V4 speculation failed on a tensor-parallel member during ") + operation);
}

void RankOrchestrator::admitDSparkCUDARequest(deepseek4::DSparkCUDAGenerationRequest request)
{
    runSpeculativeMembers("speculative admission",
        [&request](std::size_t, ISpeculativeCUDAContinuation &member) { member.admitDSparkCUDARequest(request); });
}

deepseek4::DSparkCUDAWindowResult RankOrchestrator::decodeDSparkCUDAWindow(DecodeStepBudget budget)
{
    std::vector<deepseek4::DSparkCUDAWindowResult> windows(device_runners_.size());
    runSpeculativeMembers("speculative decode", [&](std::size_t index, ISpeculativeCUDAContinuation &member) {
        windows[index] = member.decodeDSparkCUDAWindow(budget);
    });
    for (std::size_t member = 1; member < windows.size(); ++member)
        if (!sameWindow(windows.front(), windows[member]) ||
            device_runners_[member]->get_position() != device_runners_.front()->get_position())
        {
            // The members already committed different state, so no retry can be correct.
            LOG_ERROR("[RankOrchestrator] DeepSeek-V4 speculation diverged: member 0 emitted " << windows.front().tokens.size()
                << " tokens in " << windows.front().transactions << " transactions at position "
                << device_runners_.front()->get_position() << ", member " << member << " emitted "
                << windows[member].tokens.size() << " in " << windows[member].transactions << " at position "
                << device_runners_[member]->get_position());
            throw std::runtime_error("DeepSeek-V4 speculation diverged between tensor-parallel members");
        }
    current_position_ = device_runners_.front()->get_position();
    PerfStatsCollector::addCounter("dspark", "native_cuda_domain_windows", 1.0, "decode", "rank",
        {{"participants", std::to_string(device_runners_.size())}});
    return windows.front();
}
} // namespace llaminar2
