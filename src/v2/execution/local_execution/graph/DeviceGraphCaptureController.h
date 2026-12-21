/**
 * @file DeviceGraphCaptureController.h
 * @brief Typed planning and execution of native GPU graph lifecycles.
 *
 * The controller turns one declarative compute graph into either one native
 * executable, a retained composed parent, or an explicitly ticket-segmented
 * heterogeneous transaction. It owns validation of every transition so a
 * caller cannot silently weaken a production graph into eager execution.
 */

#pragma once

#include "DeviceGraphExecutor.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>

namespace llaminar2
{

    /**
     * @brief Stateless helper that owns GPU graph capture/replay phase orchestration logic.
     *
     * This controller extracts the capture/replay state machine from `DeviceGraphExecutor`
     * so executor code stays focused on mandatory execution policy and
     * node-level primitives.
     *
     * Design notes for junior developers:
     * - All methods are static to keep this utility side-effect free outside passed-in state.
     * - Mutable execution state lives in `DeviceGraphExecutor::GraphSegmentCache`.
     *   A cache with one capturable unit and no manual units is a full-graph
     *   replay plan. Segmented replay is valid only for a proven mixed-device
     *   graph that contains heterogeneous collectives.
     * - Executor-provided hooks let this controller call back into execution/coherence behavior
     *   without creating circular ownership.
     */
    class DeviceGraphCaptureController
    {
    public:
        /**
         * @brief Result for running one capturable segment during replay.
         */
        struct ReplayCapturableResult
        {
            /// True when segment replay path succeeded.
            bool success = false;
            /// True when verify mode intentionally skipped non-idempotent replay comparison.
            bool skipped_non_idempotent = false;
        };

        /**
         * @brief Result for running one segment during replay (capturable or manual).
         */
        struct ReplaySegmentResult
        {
            /// True when the selected segment path succeeded.
            bool success = false;
            /// Propagated verify-mode skip marker.
            bool skipped_non_idempotent = false;
        };

        /** @brief Result for recording and launching the first captured transaction. */
        struct CapturePhaseResult
        {
            /// True when all segments in capture phase completed successfully.
            bool success = false;
            /// True when caller should reset `GraphSegmentCache` resources.
            bool reset_cache = false;
        };

        /**
         * @brief Result for the full replay phase.
         */
        struct ReplayPhaseResult
        {
            /// True when replay phase completed successfully.
            bool success = false;
        };

        /**
         * @brief Executor-provided hooks used by capture/replay orchestration.
         *
         * Keeping these together reduces repeated lambda plumbing and makes call-sites clearer.
         */
        struct ReplayHooks
        {
            /**
             * @brief Allocates stable arena addresses before launch preparation.
             *
             * This hook is mandatory for first capture. It is allocation-only:
             * no payload may move and no authority or producer event may be
             * published. External-input coherence remains ordered at each
             * segment's execution position through @ref cohere_inputs.
             */
            std::function<bool(const DeviceGraphExecutor::GraphSegment &)> prebind_storage;
            /**
             * @brief Joins every external producer event to the exact graph stream.
             *
             * This hook is mandatory for native capture and diagnostic
             * recapture. It runs after stage-owned launch metadata has been
             * prepared and before snapshot descriptor preparation so every
             * arena output already has its final device address. It also joins
             * metadata producer events to the capture stream. A capture
             * transaction must never discover or import an external event from
             * inside its recorded body.
             */
            std::function<bool(const DeviceGraphExecutor::GraphSegment &)> cohere_inputs;
            /// Executes one stage through executor's canonical node path.
            std::function<bool(ComputeNode &)> execute_node;
            /**
             * @brief Freezes the complete snapshot manifest and binds its arena.
             *
             * The controller invokes this graph-wide setup hook exactly once,
             * after every capturable stage has prepared immutable launch metadata
             * and before the first native capture begins. It must not enqueue
             * payload work or publish a producer event. Device-to-device copies
             * are recorded by @ref record_snapshot_copies after each producer.
             */
            std::function<bool()> prepare_snapshot_manifest;
            /// Records point-in-time snapshot copies after direct stage execution.
            std::function<bool(ComputeNode &, void *)> record_snapshot_copies;
            /// Runs post-launch lifecycle hooks (dirty marking, callbacks, step bookkeeping).
            std::function<void(DeviceGraphExecutor::GraphSegment &, void *)> post_launch;
            /**
             * Optional domain-level fence at both capture entry and capture exit.
             *
             * One callback owns both transitions so callers cannot configure a
             * begin-only LocalTP lifecycle accidentally.
             */
            DeviceGraphExecutor::GraphCaptureBoundaryHook capture_boundary;
            /**
             * @brief Join cross-lifetime producers immediately before launch.
             *
             * This is intentionally distinct from @ref cohere_inputs. Input
             * coherence runs before beginCapture() and proves stable tensor
             * ownership; this hook represents live producers whose event must
             * remain outside the reusable graph body.
             */
            DeviceGraphExecutor::GraphLaunchDependencyHook launch_dependency;
            /**
             * @brief Lower graph-only child captures into one retained parent.
             *
             * This hook is mandatory exactly when the cache plan policy is
             * RequireRetainedParentComposition. The controller owns creation,
             * validation, instantiation, transaction-zero launch, and cache
             * publication of the destination graph; the hook only adds native
             * child/timeline nodes.
             */
            DeviceGraphExecutor::RetainedParentCompositionHook
                retained_parent_composer;
            /**
             * @brief Submit an authority parent with its pre-armed CPU service.
             *
             * Required exactly for a retained parent whose typed plan contains
             * concurrent ticket-service units. The executor owns the persistent
             * worker and invokes the controller's service body on it; this hook
             * keeps worker ownership out of the stateless capture controller.
             */
            std::function<bool(
                IGPUGraphCapture &,
                std::span<const size_t>,
                uint64_t)>
                submit_parent_with_concurrent_ticket_service;
            /**
             * Optional cache-owned branch recorded in parallel with one full
             * native graph. The pointer remains valid for the complete cache
             * lifetime and is never used for segmented or retained-parent plans.
             */
            IGraphCaptureAuxiliaryBranch *auxiliary_branch = nullptr;
            /** @brief Same cold parent attachment, optionally contributing an original finite storage sibling. */
            std::function<bool(IGPUGraphCapture&)> attach_original_parent;
            /**
             * @brief Build the immutable internal-edge ledger for one capture unit.
             *
             * Production executors resolve arena BufferIds to canonical tensor
             * owners here.  Controller-only tests may omit the hook and receive a
             * strict ledger in which every tensor remains graph-external.
             */
            std::function<std::unique_ptr<GraphCaptureDependencyLedger>(
                const DeviceGraphExecutor::GraphSegment &)>
                plan_capture_dependencies;
            /**
             * @brief Require strict input readiness immediately before replay.
             *
             * Steady replay skips the graph-wide arena walk. Transaction zero
             * of a setup-materialized executable is different: setup bound
             * addresses without owning request bytes, so each captured segment
             * must validate its external frontier at its actual execution point.
             * This remains false after the first launch.
             */
            bool require_replay_input_preflight = false;
        };

        /**
         * @brief Result for verify-mode replay of one capturable segment.
         */
        struct VerifyReplayResult
        {
            /// True when verify flow completed (including skip path).
            bool success = false;
            /// True when skipped due to non-idempotent stage semantics.
            bool skipped_non_idempotent = false;
        };

        /**
         * @brief Cached graph-replay phase selector.
         */
        enum class Phase
        {
            /// First use: prepare launch state, capture, instantiate, and launch once.
            Capture,
            /// Steady state: replay captured graph units.
            Replay
        };

        /**
         * @brief Return value from phase transition logic.
         */
        struct Transition
        {
            /// Selected phase for this decode step.
            Phase phase = Phase::Replay;
            /// Monotonic segmented decode step index.
            uint64_t decode_step = 0;
        };

        /**
         * @brief Return the canonical PerfStats label for a replay phase.
         * @param phase Typed capture or replay phase.
         * @return Stable label consumed by graph-lifecycle validators.
         *
         * Every graph launch path, including optimized direct launches, must
         * publish one of these labels. Keeping the vocabulary here prevents a
         * launch optimization from creating a private phase name that silently
         * disappears from lifecycle validation.
         */
        static const char *phaseName(Phase phase);

        /**
         * @brief Publish an opt-in inventory of one retained native graph.
         *
         * The inventory is collected only when
         * `LLAMINAR_GPU_GRAPH_KERNEL_INVENTORY` is enabled. It inspects native
         * graph metadata without launching, synchronizing, or transferring
         * model state, and is shared by ordinary segmented capture and MTP
         * parent composition so diagnostics cannot disagree about what a
         * retained executable contains.
         *
         * @param capture Captured native graph to inspect.
         * @param fragment Stable semantic identity of the retained unit.
         * @param transaction_depth MTP transaction depth, or no value for an
         *        ordinary prefill/decode executable.
         * @param device Participant that owns the graph.
         * @param error Receives a fatal inspection diagnostic.
         * @return true when instrumentation is disabled or the complete
         *         inventory was validated and published.
         */
        static bool publishKernelInventory(
            const IGPUGraphCapture &capture,
            std::string_view fragment,
            std::optional<int> transaction_depth,
            DeviceId device,
            std::string &error);

        /**
         * @brief Advance decode replay step and select capture or replay.
         * @param initialized Whether a complete executable has been launched.
         * @param needs_capture Legacy partial-state sentinel; true is fatal.
         * @param decode_step In/out monotonic step counter.
         * @return Phase transition decision with updated step.
         */
        static Transition beginStep(bool initialized, bool &needs_capture, uint64_t &decode_step);

        /**
         * @brief Apply backend-specific device preparation for cached graph capture.
         *
         * Currently ensures ROCm device binding is correct on the active thread.
         */
        static void prepareDeviceForGraphCapture(IDeviceContext *ctx);

        /**
         * @brief Compute a graph-wide launch-topology variant signature.
         *
         * The signature is zero when every stage reports the default variant.
         * Nonzero stage signatures are folded with stage identity so the
         * replay cache can recapture before replaying a graph whose baked
         * launch topology no longer matches current dynamic parameters.
         */
        static uint64_t computeCaptureVariantSignature(ComputeGraph &graph);

        /**
         * @brief Return a stable mode label for the built replay plan.
         *
         * A cache with exactly one capturable unit and no manual units is a
         * full-graph replay plan. Plans with manual boundaries or multiple
         * captured units are segmented replay plans.
         */
        static const char *replayModeName(const DeviceGraphExecutor::GraphSegmentCache &segment_cache);

        /**
         * @brief Constrain a runtime replay policy to the graph-owned envelope.
         *
         * Ordinary graphs retain the topology-derived policy supplied by the
         * caller. Device-owned timelines require one full native executable.
         * Heterogeneous ticket transactions require the topology to have
         * explicitly admitted segmented replay. Both non-ordinary envelopes
         * disable retained-parent composition because their lifecycle is
         * already fully declared by the graph.
         *
         * @param envelope Exact declarative capture lifecycle.
         * @param policy In/out topology-derived replay policy.
         * @param error Optional diagnostic populated on rejection.
         * @return True when the policy represents @p envelope exactly.
         */
        static bool constrainReplayPolicyToNativeEnvelope(
            GraphNativeCaptureEnvelope envelope,
            DeviceGraphExecutor::DecodeCapturePolicy &policy,
            std::string *error = nullptr);

        /**
         * @brief Allocate the bounded replay-timing event ring before graph capture.
         *
         * When GPU stage timing is disabled this is a no-op. When it is enabled,
         * the complete bounded sampling ring is created before first capture;
         * allocation failure is fatal to the selected profiling execution mode.
         * A burst larger than the ring is counted as unsampled while all slots
         * are busy; it never changes inference ordering. No replay invocation
         * may lazily create an event.
         */
        static bool prepareReplayGpuTiming(
            DeviceGraphExecutor::GraphSegmentCache &segment_cache,
            IWorkerGPUContext *gpu_ctx,
            const std::string &device_name);

        /**
         * @brief Emit every completed replay interval without waiting on the GPU.
         *
         * The method uses queryEventChecked() and leaves incomplete slots owned
         * by the cache. It never synchronizes an event, stream, or device. A
         * backend query or elapsed-time failure is a hard profiling failure.
         */
        static bool reclaimReplayGpuTimingNonblocking(
            DeviceGraphExecutor::GraphSegmentCache &segment_cache,
            IWorkerGPUContext *gpu_ctx);

        /**
         * @brief Build and validate the execution plan for capture/replay.
         *
         * Homogeneous domains must produce one full graph. A caller-proven
         * heterogeneous collective domain may produce alternating captured and
         * manual units where cross-device execution prevents monolithic capture.
         */
        static void buildCapturePlan(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegmentCache &segment_cache,
            const std::unordered_set<std::string> *collective_nodes,
            bool has_collective_nodes,
            bool collectives_graph_capturable = false,
            DeviceGraphExecutor::GraphReplayPlanPolicy plan_policy =
                DeviceGraphExecutor::GraphReplayPlanPolicy::RequireFullGraph);

        /**
         * @brief Execute replay in stream-only diagnostic mode (no graph launch).
         */
        static bool executeStreamOnlyReplay(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegmentCache &segment_cache,
            IDeviceContext *ctx,
            IWorkerGPUContext *gpu_ctx,
            void *capture_stream,
            bool use_default_stream);

        /**
         * @brief Detect stages that are non-idempotent for verify-mode comparison.
         */
        static bool segmentHasNonIdempotentStage(
            ComputeGraph &graph,
            const DeviceGraphExecutor::GraphSegment &segment);

        /**
         * @brief Execute one manual (non-capturable) segment during replay.
         */
        static bool executeManualReplaySegment(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegment &segment,
            IDeviceContext *ctx,
            IWorkerGPUContext *gpu_ctx,
            void *capture_stream,
            bool has_collective_nodes,
            bool needs_segment_sync,
            uint64_t current_step,
            const std::function<bool(ComputeNode &)> &execute_node_cb,
            const std::function<bool(ComputeNode &, void *)> &record_snapshot_copies_cb);

        /**
         * @brief Launch one capturable segment in normal replay mode.
         */
        static bool executeCapturedReplaySegmentNormal(
            DeviceGraphExecutor::GraphSegment &segment,
            IWorkerGPUContext *gpu_ctx,
            void *capture_stream,
            bool needs_segment_sync,
            bool full_graph_replay,
            const std::string &perf_context,
            const std::string &device_name,
            const DeviceGraphExecutor::GraphLaunchDependencyHook &launch_dependency_cb,
            const std::function<void(DeviceGraphExecutor::GraphSegment &, void *)> &post_launch_cb);

        /**
         * @brief Re-capture and replay one capturable segment in diagnostics mode.
         */
        static bool executeCapturedReplaySegmentRecapture(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegment &segment,
            IDeviceContext *ctx,
            IWorkerGPUContext *gpu_ctx,
            void *capture_stream,
            int segment_index,
            uint64_t current_step,
            const std::string &perf_context,
            const std::function<bool(const DeviceGraphExecutor::GraphSegment &)> &cohere_inputs_cb,
            const std::function<std::unique_ptr<GraphCaptureDependencyLedger>(
                const DeviceGraphExecutor::GraphSegment &)> &plan_capture_dependencies_cb,
            const std::function<bool(ComputeNode &)> &execute_node_cb,
            const DeviceGraphExecutor::GraphCaptureBoundaryHook &capture_boundary_cb,
            IGraphCaptureAuxiliaryBranch *auxiliary_branch,
            const std::function<bool(ComputeNode &, void *)> &record_snapshot_copies_cb,
            const DeviceGraphExecutor::GraphLaunchDependencyHook &launch_dependency_cb,
            const std::function<void(DeviceGraphExecutor::GraphSegment &, void *)> &post_launch_cb);

        /**
         * @brief Verify captured replay against direct execution for one segment.
         */
        static VerifyReplayResult executeCapturedReplaySegmentVerify(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegment &segment,
            IDeviceContext *ctx,
            IWorkerGPUContext *gpu_ctx,
            void *capture_stream,
            bool needs_segment_sync,
            int segment_index,
            const DeviceGraphExecutor::GraphLaunchDependencyHook &launch_dependency_cb,
            const std::function<void(DeviceGraphExecutor::GraphSegment &, void *)> &post_launch_cb);

        /** @brief First-use authority for a newly recorded native child graph. */
        enum class CapturedUnitFinalization : uint8_t
        {
            InstantiateAndLaunch = 0, ///< Ordinary executable owns transaction zero.
            InstantiateWithoutLaunch, ///< Setup seals the executable; the first admitted transaction launches it later.
            RetainGraphOnly, ///< Child may only be cloned into a composed parent.
        };

        /**
         * @brief Finalize one captured segment during Phase-2 capture.
         *
         * Handles instantiate/launch path for non-collective graphs and Phase-2
         * execute-node semantics for collective graphs. A segment advertised as
         * capturable must produce at least one native graph node; zero-node
         * capture is a violated stage/stream ownership contract and fails.
         *
         * @param full_graph_capture True when this segment is the complete
         *        homogeneous graph rather than one unit of an explicitly
         *        admitted heterogeneous collective plan.
         * @param cache Owner of the frozen workload geometry and replay context
         *        used to distinguish native definitions from different buckets.
         * @param launch_dependency_cb Optional cross-lifetime event join queued
         *        after instantiation and immediately before transaction zero.
         * @param finalization Whether this unit launches, remains instantiated
         *        but unlaunched, or remains a graph-only child for the
         *        cache-owned retained parent.
         */
        static bool finalizeCapturePhaseCapturableSegment(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegment &segment,
            IDeviceContext *ctx,
            IWorkerGPUContext *gpu_ctx,
            void *capture_stream,
            bool full_graph_capture,
            const DeviceGraphExecutor::GraphSegmentCache &cache,
            uint64_t current_step,
            const DeviceGraphExecutor::GraphLaunchDependencyHook &launch_dependency_cb,
            const std::function<void(DeviceGraphExecutor::GraphSegment &, void *)> &post_launch_cb,
            CapturedUnitFinalization finalization =
                CapturedUnitFinalization::InstantiateAndLaunch);

        /**
         * @brief Compose and instantiate the sole retained parent.
         *
         * Called only after every graph-only child and passive capture-wave
         * rendezvous has completed. The method validates complete graph coverage,
         * accepts the parent created before fragment recording, invokes the topology
         * composer, and instantiates the resulting executable. Under the ordinary
         * submission policy it then applies the one external launch dependency,
         * launches transaction zero, and publishes every child segment's arena
         * writes. Setup materialization stops before those three operations.
         * @param parent Sole native owner used to create every graph-only fragment.
         */
        static bool finalizeRetainedParentTransaction(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegmentCache &segment_cache,
            IDeviceContext *ctx,
            IWorkerGPUContext *gpu_ctx,
            uint64_t current_step,
            const ReplayHooks &hooks,
            DeviceGraphExecutor::GraphInitialSubmissionPolicy
                initial_submission,
            std::unique_ptr<IGPUGraphCapture> parent);

        /**
         * @brief Execute one manual segment during Phase-2 capture.
         */
        static bool executeCapturePhaseManualSegment(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegment &segment,
            IDeviceContext *ctx,
            IWorkerGPUContext *gpu_ctx,
            void *capture_stream,
            bool has_collective_nodes,
            uint64_t current_step,
            const std::function<bool(ComputeNode &)> &execute_node_cb,
            const std::function<bool(ComputeNode &, void *)> &record_snapshot_copies_cb);

        /**
         * @brief Service typed CPU ticket units pre-armed beside one GPU parent.
         *
         * The caller dispatches this method to a persistent host worker before
         * entering the backend's native parent-submission call. Each manual
         * stage acquire-waits on its mapped producer ticket and publishes the
         * matching mapped return. If any stage fails, every declared device-
         * ingress publisher emits an authenticated abort. The caller then owns
         * the exceptional stream drain after graph submission has returned;
         * keeping the drain outside this worker avoids racing a still-active
         * backend submission call from another host thread.
         *
         * @param segment_indices Exact manual units frozen into the retained plan.
         * @param execute_node_cb Canonical executor hook used for host-owned work.
         * @return True when all ticket units completed; false after a safely
         *         drained service failure.
         */
        static bool executeConcurrentTicketService(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegmentCache &segment_cache,
            IDeviceContext *ctx,
            IWorkerGPUContext *gpu_ctx,
            uint64_t current_step,
            std::span<const size_t> segment_indices,
            const std::function<bool(ComputeNode &)> &execute_node_cb);

        /**
         * @brief Run stage-owned preparation required at one graph lifecycle boundary.
         */
        static bool prepareGraphLaunchMetadata(
            ComputeGraph &graph,
            const DeviceGraphExecutor::GraphSegment &segment,
            IDeviceContext *ctx,
            void *stream,
            GraphLaunchPreparationPhase phase);

        /**
         * @brief Execute one capturable replay segment under selected diagnostics mode.
         */
        static ReplayCapturableResult executeReplayCapturableSegment(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegment &segment,
            IDeviceContext *ctx,
            IWorkerGPUContext *gpu_ctx,
            void *capture_stream,
            bool needs_segment_sync,
            bool verify_mode,
            bool recapture_mode,
            bool require_input_preflight,
            bool full_graph_replay,
            int segment_index,
            uint64_t current_step,
            const std::string &perf_context,
            const std::function<bool(const DeviceGraphExecutor::GraphSegment &)> &cohere_inputs_cb,
            const std::function<bool(ComputeNode &)> &execute_node_cb,
            const std::function<std::unique_ptr<GraphCaptureDependencyLedger>(
                const DeviceGraphExecutor::GraphSegment &)> &plan_capture_dependencies_cb,
            const DeviceGraphExecutor::GraphCaptureBoundaryHook &capture_boundary_cb,
            IGraphCaptureAuxiliaryBranch *auxiliary_branch,
            const std::function<bool(ComputeNode &, void *)> &record_snapshot_copies_cb,
            const DeviceGraphExecutor::GraphLaunchDependencyHook &launch_dependency_cb,
            const std::function<void(DeviceGraphExecutor::GraphSegment &, void *)> &post_launch_cb);

        /**
         * @brief Execute one replay segment (capturable or manual).
         */
        static ReplaySegmentResult executeReplaySegment(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegment &segment,
            IDeviceContext *ctx,
            IWorkerGPUContext *gpu_ctx,
            void *capture_stream,
            bool has_collective_nodes,
            bool needs_segment_sync,
            bool verify_mode,
            bool recapture_mode,
            bool require_input_preflight,
            bool full_graph_replay,
            uint64_t current_step,
            int segment_index,
            const std::string &perf_context,
            const std::function<bool(const DeviceGraphExecutor::GraphSegment &)> &cohere_inputs_cb,
            const std::function<bool(ComputeNode &)> &execute_node_cb,
            const std::function<std::unique_ptr<GraphCaptureDependencyLedger>(
                const DeviceGraphExecutor::GraphSegment &)> &plan_capture_dependencies_cb,
            const DeviceGraphExecutor::GraphCaptureBoundaryHook &capture_boundary_cb,
            IGraphCaptureAuxiliaryBranch *auxiliary_branch,
            const std::function<bool(ComputeNode &, void *)> &record_snapshot_copies_cb,
            const DeviceGraphExecutor::GraphLaunchDependencyHook &launch_dependency_cb,
            const std::function<void(DeviceGraphExecutor::GraphSegment &, void *)> &post_launch_cb);

        /**
         * @brief Execute full Phase-2 capture over all segments.
         *
         * Capture and executable construction form one atomic first-use
         * operation. Ordinary inference also publishes the launch dependency and
         * submits transaction zero. A retained-parent setup caller may explicitly
         * stop after instantiation; the cache then exposes one typed
         * MaterializedUnlaunched state whose next ordinary invocation owns the
         * initial launch. No graph-only or partially instantiated state escapes.
         *
         * Control-thread callers dispatch the entire cold transaction to the
         * supplied original GPU worker. Calls already on that worker run inline.
         * Preparation, native recording and capture-boundary hooks share one
         * worker scope; no per-leaf host wait or GPU synchronization is added.
         *
         * @param graph Participant-local graph with its admitted topology.
         * @param segment_cache Original cache owning the exact capture stream.
         * @param ctx Device context for this graph participant.
         * @param gpu_ctx Original worker retained by this graph's executor.
         * @param has_collective_nodes Whether declared collective nodes exist.
         * @param current_step Caller-owned lifecycle sequence for diagnostics.
         * @param hooks Original preparation, recording and boundary operations.
         * @param initial_submission Whether to stop after materialization or
         *        submit the initial captured transaction.
         * @return Capture result with the existing reset-on-failure obligation.
         * @throws std::logic_error If worker dispatch fails to enter its owner.
         * @throws std::exception Original preparation or recording failures,
         *         propagated to the caller without changing execution policy.
         */
        static CapturePhaseResult executeCapturePhase(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegmentCache &segment_cache,
            IDeviceContext *ctx,
            IWorkerGPUContext *gpu_ctx,
            bool has_collective_nodes,
            uint64_t current_step,
            const ReplayHooks &hooks,
            DeviceGraphExecutor::GraphInitialSubmissionPolicy
                initial_submission =
                    DeviceGraphExecutor::GraphInitialSubmissionPolicy::
                        CaptureInstantiateAndLaunch);

        /**
         * @brief Execute full replay phase over all segments.
         */
        static ReplayPhaseResult executeReplayPhase(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegmentCache &segment_cache,
            IDeviceContext *ctx,
            IWorkerGPUContext *gpu_ctx,
            bool has_collective_nodes,
            bool collectives_graph_capturable,
            uint64_t current_step,
            const ReplayHooks &hooks,
            bool force_recapture = false,
            bool defer_final_sync = false);

        /**
         * @brief Coherence helper for all stages in one replay segment.
         */
        static bool cohereReplaySegmentInputs(
            ComputeGraph &graph,
            const DeviceGraphExecutor::GraphSegment &segment,
            const std::function<bool(
                ComputeNode &,
                const std::vector<BufferBinding> &)> &cohere_stage_cb);

        /**
         * @brief Post-launch lifecycle for one captured segment.
         *
         * Applies output-dirty marking and step bookkeeping. Device state
         * publication is part of the captured graph; host replay callbacks are
         * deliberately not an execution primitive.
         */
        static void postCapturedSegmentLaunch(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegment &segment,
            uint64_t current_step,
            void *stream,
            const std::function<void(BufferId, DeviceId)> &mark_arena_write_dirty_cb);

        /**
         * @brief Freeze one segment's arena-write publication manifest.
         *
         * Setup-only executable materialization must build the same publication
         * plan as transaction zero without claiming that any device write has
         * occurred. This helper performs only the deterministic graph-contract
         * scan; @ref postCapturedSegmentLaunch performs the later authority
         * publication after a real launch.
         */
        static void cacheCapturedSegmentArenaWrites(
            ComputeGraph &graph,
            DeviceGraphExecutor::GraphSegment &segment);
    };

} // namespace llaminar2
