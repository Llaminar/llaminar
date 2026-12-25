/**
 * @file DeviceGraphOrchestratorDSparkTargetHost.cpp
 * @brief Record, arm and launch the DeepSeek-V4 speculative target forwards of one tensor-parallel member.
 *
 * A homogeneous target only needs the capture rendezvous: its forwards then run
 * inside one device-controlled loop. A target with CPU experts keeps one
 * serviced parent executable per width. The transaction coordinator admits each
 * width exactly once, and the ticket authority arms the CPU followers at the
 * launch edge. The followers see an ordinary row or a grouped verifier. They
 * never see the drafter, which is complete on every GPU.
 */
#include "DeviceGraphOrchestrator.h"
#include "collective/ILocalTPContext.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "execution/moe/MoEOverlayInferenceTransactionService.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAGeneration.h"
#include "utils/PerfStatsCollector.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace llaminar2
{
class DeviceGraphOrchestrator::DSparkCUDATargetHost final : public deepseek4::ISpeculativeTargetHost
{
public:
    explicit DSparkCUDATargetHost(DeviceGraphOrchestrator &owner) : owner_(owner) {}

    bool rendezvous(const std::string &name, void *stream) override
    {
        ForwardInput input;
        input.device = owner_.state_.device_id;
        return owner_.waitAtDecodeGraphCaptureBoundary(input, input.device, name, stream);
    }

    const volatile std::uint32_t *abortWord() const override
    {
        const auto &config = owner_.graph_builder_->config();
        auto *domain = dynamic_cast<ILocalTPContext *>(config.tp_ctx);
        const auto authority = domain ? domain->nativeCompletionAuthority(config.tp_device_idx) : NativeCompletionAuthority{};
        require(authority.valid(), "tensor-parallel domain exposes no native abort word");
        return authority.binding().abortFlag;
    }

    void materialize(int width, ComputeGraph &graph, void *stream) override
    {
        const auto device = owner_.state_.device_id;
        require(width == static_cast<int>(targets_.size()) + 1 && stream, "target widths must be retained in ascending order");
        auto target = std::make_unique<Target>();
        target->graph = &graph;
        for (const auto &name : graph.getExecutionOrder())
        {
            auto *node = graph.getNode(name);
            if (!node || !node->stage) continue;
            require(!node->stage->hasDynamicParams() || node->stage->supportsDeviceResidentDynamicPositionReplay(),
                "a target forward cannot depend on host scalars");
            if (node->stage->hasMoEOverlayCollectiveRuntimeParams()) target->sparse.push_back(node->stage.get());
            if (node->stage->isCollectiveStage()) target->collectives.insert(name);
        }
        auto *context = owner_.getDeviceContext(device);
        target->worker = owner_.getWorkerGPUContext(device);
        require(context && target->worker, "target forward has no device worker");
        auto &cache = target->cache;
        require(cache.ensureCaptureStream(target->worker, device) && cache.ensureCaptureInputEvent(target->worker) &&
            cache.ensureCaptureOutputEvent(target->worker) && cache.capture_stream, "target forward has no capture stream");
        ForwardInput input;
        input.device = device;
        input.graph_submission_intent = ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch;
        require(owner_.prepareGraphBuildStateForMaterialization(input, cache.capture_stream, device),
            "target forward lost its graph-build state");
        auto policy = owner_.buildDecodeCapturePolicyForGraph(graph, !target->collectives.empty(), context,
            "DeepSeek-V4 speculative target");
        require(policy && policy->allow_cached_graph_replay && policy->retained_parent_composer,
            "target forward has no serviced parent executable");
        policy->defer_final_sync = true;
        policy->force_recapture = false;
        policy->capture_boundary = [this](const std::string &name, void *edge) { return rendezvous(name, edge); };
        cache.perf_context = "speculative_target_w" + std::to_string(width);
        graph.reset();
        bool replay = false;
        require(owner_.executor_.executeDecodeWithCapturePolicy(graph, context, &cache, stream, target->worker,
                    &target->collectives, *policy, &replay,
                    DeviceGraphExecutor::GraphInitialSubmissionPolicy::MaterializeWithoutLaunch) &&
                cache.initialized && !cache.needs_capture,
            "target forward could not be retained");
        policy->capture_boundary = {};
        target->policy = std::move(*policy);
        targets_.push_back(std::move(target));
        stream_ = stream;
    }

    void launch(int width, const deepseek4::SpeculativeTicketCursor &tickets,
        const std::function<bool(void *)> &commit) override
    {
        using Role = MoEOverlayInferenceGraphRole;
        using Semantics = IComputeStage::MoEOverlayCollectiveRuntimeParams::ExecutionSemantics;
        require(width >= 1 && width <= static_cast<int>(targets_.size()) && commit, "ticket selected no retained width");
        auto &target = *targets_[static_cast<std::size_t>(width) - 1];
        const auto &coordinator = owner_.moe_overlay_inference_transaction_coordinator_;
        const int depth = width - 1;
        std::string error;
        if (coordinator)
            check(tickets.windowTransactions() == 0
                    ? coordinator->beginHostedWindowGraphSequence(sequence(width), &error)
                    : advance(*coordinator, tickets, sequence(width), &error), error);
        // One row is an ordinary decode for the CPU followers; its arithmetic is the same.
        MoEOverlayInferenceParticipantGraphScope scope(coordinator,
            {.graph_role = depth ? Role::MTPGroupedVerifier : Role::MainDecode, .logical_step_id = 0,
                .placement_epoch = coordinator ? coordinator->currentPlacementEpoch() : 0, .request_count = 1,
                .logical_rows_per_request = width, .physical_rows_per_request = width,
                .draft_depth = depth ? depth : -1, .sidecar_depth = -1},
            owner_.moe_overlay_inference_transaction_participant_index_);
        check(scope.ready() && (!coordinator || scope.active()), scope.error());
        const auto request = owner_.currentMoESparseRequestIdentity();
        require(request.has_value() && (!scope.active() || request->generation() == scope.binding().request_generation),
            "target forward has a foreign request generation");
        const IComputeStage::MoEOverlayCollectiveRuntimeParams params{
            .generation_id = request->generation(),
            .step_id = scope.active() ? scope.binding().descriptor.logical_step_id : 0,
            .execution_semantics = depth ? Semantics::GroupedVerifier : Semantics::Decode,
            .mtp_depth = depth ? depth : -1,
            .placement_epoch = scope.active() ? scope.binding().descriptor.placement_epoch : 0};
        require(params.valid() && params.hasExecutionSemantics(), "target forward has no sparse wire identity");
        for (auto *stage : target.sparse) stage->updateMoEOverlayCollectiveRuntimeParams(params);

        auto &cache = target.cache;
        require(cache.orderCaptureStreamAfter(target.worker, stream_), "target forward could not follow its proposal");
        bool committed = false;
        const auto arm = [&scope, &error](DeviceGraphExecutor::GraphExecutableLaunchPhase, void *stream) {
            return !scope.ownsTicketAuthority() || scope.armForExecutableLaunch(stream, &error);
        };
        // Enqueue the commit before the host waits for the CPU service, so that all GPUs stay in step.
        const auto follow = [&](void *) {
            committed = cache.orderStreamAfterCapture(target.worker, stream_) && commit(stream_);
            return committed;
        };
        const auto &policy = target.policy;
        const auto &retained = cache.retained_composed_parent_replay;
        if (!retained.valid() || retained.graph != target.graph || cache.needs_capture) target.graph->reset();
        const bool launched = owner_.executor_.executeWithCachedGraphReplay(*target.graph, owner_.getDeviceContext(owner_.state_.device_id),
            cache, cache.capture_stream, target.worker, &target.collectives, policy.collectives_graph_capturable,
            /*force_recapture=*/false, /*defer_final_sync=*/true, {}, policy.graph_replay_plan_policy, arm, {},
            policy.retained_parent_composer, DeviceGraphExecutor::GraphInitialSubmissionPolicy::CaptureInstantiateAndLaunch,
            {}, {}, follow);
        const bool ok = launched && (committed || follow(nullptr));
        std::string finish;
        check(scope.finish(ok, &finish), finish);
        check(ok, error.empty() ? "target forward or its commit could not be launched" : error);
        PerfStatsCollector::addCounter("dspark", "native_cuda_serviced_forwards", 1.0, "decode",
            owner_.state_.device_id.toString(), {{"rows", std::to_string(width)}});
    }

    void finishWindow(const deepseek4::SpeculativeTicketCursor &tickets) override
    {
        const auto &coordinator = owner_.moe_overlay_inference_transaction_coordinator_;
        require(tickets.ended() && tickets.windowTransactions() > 0, "window has not ended");
        std::string error;
        if (coordinator)
            check(advance(*coordinator, tickets, Sequence::terminal(), &error), error);
    }

private:
    using Sequence = MoEOverlayInferenceTransactionCoordinator::HostedGraphSequenceTransition;
    /** @brief One retained width. The graph belongs to the generation program and outlives this host. */
    struct Target
    {
        ComputeGraph *graph = nullptr;
        IWorkerGPUContext *worker = nullptr;
        std::unordered_set<std::string> collectives;
        std::vector<IComputeStage *> sparse; ///< Stages that carry the CPU service's wire identity.
        DeviceGraphExecutor::DecodeCapturePolicy policy;
        DeviceGraphExecutor::GraphSegmentCache cache;
    };

    static Sequence sequence(int width)
    { return width == 1 ? Sequence::ordinaryDecode() : Sequence::speculativeMTP(width - 1, /*skip_neural_draft=*/true); }
    /** @brief Retire the previous forward once every member finished it, then open the next sequence. */
    static bool advance(MoEOverlayInferenceTransactionCoordinator &coordinator, const deepseek4::SpeculativeTicketCursor &tickets,
        Sequence next, std::string *error)
    {
        const auto transaction = static_cast<std::uint64_t>(tickets.windowTransactions());
        return coordinator.awaitHostedGraphCompletion(transaction, error) &&
            coordinator.advanceHostedGraphSequence(transaction, next, static_cast<std::uint64_t>(tickets.windowRows()), error);
    }
    static void require(bool valid, const char *why)
    {
        if (!valid) throw std::runtime_error(std::string("DeepSeek-V4 speculative target: ") + why);
    }
    static void check(bool valid, const std::string &why)
    {
        if (!valid) throw std::runtime_error("DeepSeek-V4 speculative target: " + (why.empty() ? "lifecycle error" : why));
    }

    DeviceGraphOrchestrator &owner_;
    void *stream_ = nullptr; ///< Generation stream that orders proposals, forwards and commits.
    std::vector<std::unique_ptr<Target>> targets_; ///< Indexed by width minus one.
};

std::shared_ptr<deepseek4::ISpeculativeTargetHost> DeviceGraphOrchestrator::makeDSparkCUDATargetHost()
{
    return std::make_shared<DSparkCUDATargetHost>(*this);
}
} // namespace llaminar2
