/**
 * @file HIPGraphCapture.h
 * @brief HIP ownership, replay, and metadata inspection for native GPU graphs.
 *
 * The capture borrows one exact HIP stream and owns its graph/executable
 * handles. Read-only recursive kernel inspection mirrors the CUDA contract so
 * graph-level performance diagnostics remain backend-symmetric.
 * Projection exclusion covers the complete native recording interval, including
 * error/abort termination; a per-launch token cannot outlive forked stream membership.
 */

#pragma once

#ifdef HAVE_ROCM

#include "../IGPUGraphCapture.h"
#include "../IEarlyPacketPublication.h"
#include "../NativeParallelGraphBranch.h"
#include "../GPUProjectionSubmission.h"
#include <hip/hip_runtime.h>
#include <functional>
#include <optional>
#include <vector>

namespace llaminar2
{
    class AMDDeviceContext;

    /**
     * @brief Own one early packet's HIP native producer and consumer edges.
     *
     * Mirrors @ref CUDAEarlyPacketPublication using HIP stream-capture
     * dependency queries and updates so mapped remote-lane and host-ticket
     * packets begin immediately after the retained route prefix retires while
     * the local FFN suffix executes concurrently on remaining CUs.
     */
    class HIPEarlyPacketPublication final : public IEarlyPacketPublication
    {
    public:
        /** @copydoc IEarlyPacketPublication::prepare */
        void prepare(void *stream) override;
        /** @copydoc IEarlyPacketPublication::recordCompletedProducer */
        void recordCompletedProducer(void *stream) override;
        /** @copydoc IEarlyPacketPublication::recordConsumer */
        bool recordConsumer(void *stream, const std::function<bool()> &record) override;

    private:
        hipGraph_t graph_ = nullptr;
        hipStream_t stream_ = nullptr;
        unsigned long long capture_id_ = 0;
        std::vector<hipGraphNode_t> producer_frontier_;
        std::vector<hipGraphNode_t> packet_frontier_;
    };

    /// HIP Graph capture/replay implementation for AMD ROCm GPUs.
    ///
    /// Wraps hipGraph_t / hipGraphExec_t lifecycle. The stream is NOT owned;
    /// it must outlive this object.
    class HIPGraphCapture : public IGPUGraphCapture
    {
    public:
        /// @param stream The HIP stream to capture on. Must remain valid for the
        ///               lifetime of this object.
        /// @param device_ordinal Immutable ROCm device owning the stream/graph.
        /// @note Standalone recording does not borrow a pooled projection owner;
        ///       concurrent projection capture requires the exact-owner overload.
        HIPGraphCapture(hipStream_t stream, int device_ordinal);
        /** @brief Bind native capture to the exact worker generation, retained through graph teardown. */
        HIPGraphCapture(hipStream_t stream, int device_ordinal, AMDDeviceContext &owner);
        ~HIPGraphCapture() override;

        // Move-only (graph handles are not copyable)
        HIPGraphCapture(HIPGraphCapture &&other) noexcept;
        HIPGraphCapture &operator=(HIPGraphCapture &&other) noexcept;

        bool beginCapture() override;
        bool endCapture() override;
        bool instantiate() override;
        /** @copydoc IGPUGraphCapture::prepareRuntimeContextStorage */
        bool prepareRuntimeContextStorage(
            const std::shared_ptr<PhysicalMemoryAuthority> &memory) override;
        bool launch() override;
        [[nodiscard]] bool launchOnStream(void *stream) const override;
        /** @brief HIP has no conditional handles; its graph-only units are clonable. */
        std::unique_ptr<IGPUGraphCapture> createOrderedTimelineFragment() override
        {
            if (graph_ || exec_)
                return nullptr;
            auto fragment = projection_owner_
                ? std::make_unique<HIPGraphCapture>(stream_, device_ordinal_, *projection_owner_)
                : std::make_unique<HIPGraphCapture>(stream_, device_ordinal_);
            return fragment;
        }
        bool buildOrderedTimelineTransaction(
            std::span<const GPUOrderedTimelineStep> ordered_steps,
            GPUOrderedTimelineInstrumentation instrumentation =
                GPUOrderedTimelineInstrumentation::Disabled) override;
        [[nodiscard]] GPUOrderedTimelineTimingSnapshot
        consumeOrderedTimelineTiming() override;
        /** @copydoc IGPUGraphCapture::appendFiniteBodySiblings */
        bool appendFiniteBodySiblings(std::span<const IGPUGraphCapture* const> siblings)override;
        /** @copydoc IGPUGraphCapture::appendFiniteBodyAfterCapturedFragment */
        [[nodiscard]] bool appendFiniteBodyAfterCapturedFragment(
            const IGPUGraphCapture& producer, const IGPUGraphCapture& body) override;
        /** @brief Join exact original main and already appended finite-body frontiers; see base contract. */
        [[nodiscard]] bool appendFiniteBodyAfterCapturedFragment(
            std::span<const IGPUGraphCapture* const> producers, const IGPUGraphCapture& body) override;
        /** @copydoc IGPUGraphCapture::appendParallelBranch */
        [[nodiscard]] bool appendParallelBranch(
            const GPUCapturedParallelBranch &branch) override;
        [[nodiscard]] void *executionStream() const noexcept override
        {
            return static_cast<void *>(stream_);
        }
        GraphUpdateResult tryUpdate() override;
        [[nodiscard]] bool supportsExecutableUpdate() const noexcept override { return false; }
        bool hasExecutable() const override;
        [[nodiscard]] std::size_t residentMemoryBytes() const noexcept override
        {
            return resident_memory_bytes_;
        }
        size_t nodeCount() const override;
        [[nodiscard]] std::size_t computeNodeCount() const override { return compute_node_count_; }
        /** @copydoc IGPUGraphCapture::inspectFlatGraphStructure */
        bool inspectFlatGraphStructure(const GPUFlatGraphLimits& limits,std::span<std::byte> scratch,
            GPUFlatGraphStructure& observed,std::string* error=nullptr)const override;
        bool inspectKernelNodes(
            std::vector<GPUGraphKernelNodeInfo> &kernel_nodes,
            std::string *error = nullptr) const override;
        /** @copydoc IGPUGraphCapture::validateFlatHelperNodeKinds */
        bool validateFlatHelperNodeKinds(std::string *error) const override;
        void reset() override;
        const char *backendName() const override { return "HIP"; }

        /// @return The underlying HIP graph (may be nullptr)
        hipGraph_t graph() const { return graph_; }
        /// @return The underlying HIP graph executable (may be nullptr)
        hipGraphExec_t executable() const { return exec_; }
        /// @return Immutable ROCm ordinal owning this graph.
        int deviceOrdinal() const noexcept { return device_ordinal_; }

    private:
        /** @copydoc IGPUGraphCapture::appendActiveCaptureChild */
        [[nodiscard]] bool appendActiveCaptureChild(const IGPUGraphCapture &child) override;

        /** Unique cold recording lifetime, invalidated by reset/re-recording. */
        mutable std::shared_ptr<const void> definition_scope_;
        /** @return This exact cold native definition lifetime, created before its first import. */
        const std::shared_ptr<const void>& definitionScope() const
        {
            if(!definition_scope_)definition_scope_=std::make_shared<const std::byte>();
            return definition_scope_;
        }
        /** Exact original fragment exits in THIS composed parent, not live inference state. */
        detail::NativeCapturedFragmentFrontiers<hipGraph_t,hipGraphNode_t> fragment_frontiers_;
        /** @brief Select the immutable HIP owner before a runtime operation. */
        bool activateOwner(const char *operation) const noexcept;
        /**
         * @brief End native recording before releasing side-stream exclusion.
         * @param captured_graph Receives the native recording or null for an invalidated capture.
         * @return Native end status after proving that no capture membership remains.
         * @note Unproved termination is fatal because another parent must never reuse live side handles.
         */
        hipError_t endNativeCapture(hipGraph_t *captured_graph);

        /** @brief One persistent event pair embedded around a timeline step. */
        struct OrderedTimelineTimingEvents
        {
            std::string name; ///< Stable step identity owned by this graph.
            GPUOrderedTimelineStepKind kind =
                GPUOrderedTimelineStepKind::CapturedFragment;
            hipEvent_t start = nullptr; ///< Recorded before the timed step.
            hipEvent_t stop = nullptr; ///< Recorded after the complete step frontier.
        };

        /** @brief Destroy every setup-owned timing event without touching graph work. */
        void destroyOrderedTimelineTimingEvents() noexcept;

        /** @brief Enforce Layer-1 compute-node budget on `graph_`, resetting before rethrow. */
        std::size_t enforceComputeNodeBudgetOrReset(const char *operation);

        hipStream_t stream_ = nullptr;        ///< Non-owned stream
        int device_ordinal_ = -1;             ///< Immutable HIP resource owner.
        hipGraph_t graph_ = nullptr;          ///< Captured graph (owned)
        hipGraphExec_t exec_ = nullptr;       ///< Instantiated executable (owned)
        AMDDeviceContext *projection_owner_ = nullptr; ///< Exact retained generation or explicit standalone borrower.
        std::shared_ptr<IWorkerGPUContext> projection_context_lifetime_; ///< Retained through native graph teardown, including replay.
        std::optional<GPUProjectionSubmission> projection_submission_; ///< Whole native capture interval.
        bool native_capture_active_ = false; ///< Only native end may retire this interval.
        size_t node_count_ = 0;               ///< Cached node count from last capture
        std::size_t compute_node_count_ = 0u; ///< Cached compute (kernel) node count from last capture/composition
        std::size_t resident_memory_bytes_ = 0u; ///< Setup-observed opaque driver VRAM.
        std::vector<OrderedTimelineTimingEvents>
            ordered_timeline_timing_events_; ///< Empty on the uninstrumented path.
        mutable bool ordered_timeline_timing_pending_ = false; ///< Latest replay awaits non-blocking collection.
    };

} // namespace llaminar2

#endif // HAVE_ROCM
