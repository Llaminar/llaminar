/**
 * @file RCCLCoordinator.h
 * @brief Dedicated coordinator thread for RCCL collective operations
 * @author David Sanftenberg
 * @date February 2026
 *
 * Owns all rcclComm_t communicators, HIP streams for collectives, and
 * completion events. All RCCL operations (including rcclGroupStart/End)
 * execute on this single thread, ensuring proper threading semantics.
 *
 * This solves the threading mismatch where comms were created on worker
 * threads but used from the caller thread - RCCL requires all operations
 * on a communicator to happen from the same thread.
 *
 * Usage:
 * @code
 *   RCCLCoordinator coord;
 *   coord.initialize({0, 1});  // ROCm GPUs 0 and 1
 *
 *   // From any thread:
 *   coord.allreduceMulti(buffers, count, dtype, op);
 *
 *   // Device worker synchronization:
 *   hipStreamWaitEvent(compute_stream, (hipEvent_t)coord.getCompletionEvent(gpu_idx), 0);
 * @endcode
 *
 * @see ICollectiveCoordinator for the base interface
 * @see docs/v2/projects/2026-02/CollectiveCoordinators.md for design documentation
 */

#pragma once

#include "collective/NativeCollectiveBytes.h"
#include "planning/PhysicalMemoryAuthority.h"

#include "ICollectiveCoordinator.h"
#include "../ICollectiveBackend.h" // For CollectiveDataType, CollectiveOp

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

namespace llaminar2
{
    enum class RankOrderedPeerPushRequest;
    class ROCmPeerPushResources;

    /**
     * @brief Dedicated coordinator thread for RCCL collective operations
     *
     * Owns all rcclComm_t communicators, HIP streams for collectives, and
     * completion events. All RCCL operations (including rcclGroupStart/End)
     * execute on this single thread, ensuring proper threading semantics.
     *
     * Thread safety: All public methods are thread-safe (work is queued to
     * the coordinator thread for execution).
     */
    class RCCLCoordinator : public ICollectiveCoordinator
    {
    public:
        RCCLCoordinator();
        /** @brief Bind the original model's admitted native transport selection before communicator creation. */
        explicit RCCLCoordinator(RankOrderedPeerPushRequest request);
        /** @return Immutable startup policy used to authenticate reuse of a pooled communicator. */
        RankOrderedPeerPushRequest rankOrderedPushRequest() const noexcept { return rank_ordered_request_; }
        ~RCCLCoordinator() override;

        // Non-copyable, non-movable (owns thread state)
        RCCLCoordinator(const RCCLCoordinator &) = delete;
        RCCLCoordinator &operator=(const RCCLCoordinator &) = delete;
        RCCLCoordinator(RCCLCoordinator &&) = delete;
        RCCLCoordinator &operator=(RCCLCoordinator &&) = delete;

        // =========================================================================
        // ICollectiveCoordinator interface
        // =========================================================================

        /**
         * @brief Initialize the coordinator with ROCm device ordinals
         *
         * Spawns the coordinator thread, creates per-device HIP streams and events,
         * and initializes RCCL communicators using rcclGroupStart/rcclCommInitRank/rcclGroupEnd.
         *
         * @param device_ordinals ROCm device ordinals (e.g., {0, 1} for GPUs 0 and 1)
         * @return true if initialization succeeded
         */
        bool initialize(const std::vector<int> &device_ordinals) override;

        /**
         * @brief Shutdown the coordinator
         *
         * Signals the coordinator thread to exit, waits for pending work,
         * and releases all RCCL communicators, streams, and events.
         */
        void shutdown() override;

        /**
         * @brief Forcefully abort all RCCL communicators.
         *
         * Calls ncclCommAbort() on every communicator to immediately unblock
         * any pending RCCL collective operations (e.g., allreduce waiting for
         * a matching call from another device that will never come).
         *
         * After calling this, the coordinator is NOT usable for further
         * collective operations. This is intended for error recovery when
         * one device thread has failed and the other is stuck in RCCL.
         *
         * Thread-safe: may be called from any thread.
         * Outer host callers create abort helpers within their admitted OpenMP
         * partition; active OpenMP callers preserve their assigned mask.
         * Construction restores the caller before joins and handle cleanup.
         */
        void abortCommunicators();

        /**
         * @brief Check if coordinator is initialized and ready
         */
        bool isInitialized() const override { return initialized_.load(); }

        /**
         * @brief Get completion event for a device after last collective
         *
         * Device workers call hipStreamWaitEvent(stream, getCompletionEvent(device), 0)
         * before launching kernels that depend on collective results.
         *
         * @param device_idx Local device index (0 to num_devices-1)
         * @return hipEvent_t cast to void*
         */
        void *getCompletionEvent(int device_idx) const override;

        /**
         * @brief Wait for device worker's stream before collective
         *
         * Coordinator calls this to ensure all prior device work is done
         * before starting a collective that reads from device buffers.
         *
         * @param device_idx Local device index
         * @param worker_event hipEvent_t cast to void*, recorded after device work
         */
        void waitForDeviceEvent(int device_idx, void *worker_event) override;

        /**
         * @brief Register compute streams for stream-level pre-collective sync
         *
         * Eliminates hipDeviceSynchronize() in doAllreduceMulti and other collective
         * implementations by using hipStreamWaitEvent(rccl_stream, compute_event).
         */
        void setComputeStreams(const std::vector<void *> &compute_streams) override;

        // =========================================================================
        // RCCL Collective Operations (thread-safe, queued to coordinator)
        // =========================================================================

        /**
         * @brief In-place allreduce across all local GPUs
         *
         * @param buffers One buffer per device (size = num_devices)
         * @param count Elements per buffer
         * @param dtype Data type
         * @param op Reduction operation
         * @return true on success
         */
        bool allreduceMulti(const std::vector<void *> &buffers, size_t count,
                            CollectiveDataType dtype, CollectiveOp op);

        /**
         * @brief In-place allreduce across all local GPUs and wait for completion
         *
         * Executes launch + completion wait as one coordinator-queue operation
         * to prevent interleaving between submit calls.
         */
        bool allreduceMultiAndSynchronize(const std::vector<void *> &buffers, size_t count,
                                          CollectiveDataType dtype, CollectiveOp op);

        /**
         * @brief In-place allreduce with GPU stream dependency insertion (non-blocking)
         *
         * Queues RCCL collective and inserts hipStreamWaitEvent(compute_stream,
         * completion_event) per device so the compute stream waits for RCCL results
         * on the GPU side. Host is NOT blocked waiting for GPU completion.
         *
         * This is the preferred path for pipeline-overlapped execution where the
         * host thread should continue dispatching compute stages immediately.
         *
         * Requires compute streams to be registered via setComputeStreams().
         * Falls back to allreduceMultiAndSynchronize() if compute streams not set.
         */
        bool allreduceMultiWithComputeDeps(const std::vector<void *> &buffers, size_t count,
                                           CollectiveDataType dtype, CollectiveOp op);

        /**
         * @brief In-place allreduce across local GPUs on explicit producer streams.
         *
         * Enqueues one grouped RCCL collective over the supplied streams and
         * returns after launch. The caller owns any subsequent stream waits or
         * tensor coherence events.
         */
        bool allreduceMultiOnStreams(const std::vector<void *> &buffers, size_t count,
                                     CollectiveDataType dtype, CollectiveOp op,
                                     const std::vector<void *> &streams);

        bool allreduceWithSidebandsMultiOnStreams(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op,
            const std::vector<CollectiveSidebandMultiOnStreamsOp> &sidebands,
            const std::vector<void *> &streams,
            const std::vector<NativeCollectiveRows> &live_rows = {});

        /**
         * @brief Enqueue an anchor-free sideband bundle as one RCCL group.
         */
        bool collectiveSidebandsMultiOnStreams(
            const std::vector<CollectiveSidebandMultiOnStreamsOp> &sidebands,
            const std::vector<void *> &streams);

        /**
         * @brief Per-device non-blocking allreduce (barrier-free)
         *
         * Each device thread calls this independently with its own buffer and
         * device index. RCCL internally matches calls across devices. The host
         * returns immediately — all synchronization is GPU-side via stream deps.
         *
         * This eliminates the host barrier, condition_variable, and grouped
         * RCCL launch overhead. Each call:
         * 1. Records compute_event on compute_stream (pre-sync)
         * 2. RCCL stream waits for compute_event
         * 3. Launches rcclAllReduce on RCCL stream (non-grouped)
         * 4. Records completion_event on RCCL stream
         * 5. Compute stream waits for completion_event (post-sync)
         *
         * Thread-safe: each call accesses only device_idx's resources.
         * Requires compute streams registered via setComputeStreams().
         *
         * @param buffer In-place buffer on device_idx's GPU
         * @param count Elements to reduce
         * @param dtype Data type
         * @param op Reduction operation
         * @param device_idx Device index (0 to num_devices-1)
         * @return true on success
         */
        bool allreduceSingleDeviceAsync(void *buffer, size_t count,
                                        CollectiveDataType dtype, CollectiveOp op,
                                        int device_idx);

        /**
         * @brief Per-device allreduce on a caller-provided stream (graph-capturable)
         *
         * Like allreduceSingleDeviceAsync() but issues rcclAllReduce directly on
         * the caller's stream instead of the coordinator's internal RCCL stream.
         * This makes the operation compatible with HIP/CUDA graph capture —
         * the RCCL kernel is recorded into the graph being captured on `stream`.
         *
         * No cross-stream event synchronization is performed; the caller's stream
         * provides ordering (all prior work on the stream completes before the
         * allreduce, and subsequent work waits for the allreduce to finish).
         *
         * Prerequisites:
         * - Communicators must be initialized (warmup pass completed)
         * - RCCL must have pre-allocated internal buffers for this count/dtype
         *   (ensured by running at least one warmup allreduce with the same args)
         *
         * Thread-safe: each call accesses only device_idx's communicator.
         *
         * @param buffer In-place buffer on device_idx's GPU
         * @param count Elements to reduce
         * @param dtype Data type
         * @param op Reduction operation
         * @param device_idx Device index (0 to num_devices-1)
         * @param stream HIP stream (hipStream_t cast to void*) to issue the allreduce on
         * @return true on success
         */
        bool allreduceSingleDeviceOnStream(void *buffer, size_t count,
                                           CollectiveDataType dtype, CollectiveOp op,
                                           int device_idx, void *stream);

        /**
         * @brief Reduce participant-local device input to one root on an
         *        explicit HIP stream.
         *
         * This is the rooted counterpart to allreduceSingleDeviceOnStream().
         * It enqueues RCCL directly on the caller's stream and performs no
         * allocation, host transfer, or synchronization, so it is suitable for
         * participant-local HIP graph capture.
         *
         * @param send_buf Participant-local device input.
         * @param recv_buf Root-owned device result buffer.
         * @param count Number of elements contributed by every participant.
         * @param dtype Collective element type.
         * @param op Reduction operation.
         * @param root Fixed communicator-local root participant.
         * @param device_idx Calling participant index.
         * @param stream Exact non-null HIP stream.
         * @return true when RCCL accepted the asynchronous operation.
         */
        bool reduceSingleDeviceOnStream(
            const void *send_buf,
            void *recv_buf,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op,
            int root,
            int device_idx,
            void *stream);

        /**
         * @brief Record native sum/reduce-scatter without a coordinator-thread handoff.
         * @param send_buf Read-only rank-major input, nranks*receive_count elements.
         * @param recv_buf Disjoint local output of receive_count elements.
         * @param receive_count Result elements per participant, not input capacity.
         * @param dtype Exact native arithmetic type.
         * @param device_idx Communicator coordinate of the calling participant.
         * @param stream Exact non-null device stream, including during capture.
         * @return Whether enqueue and its immediate runtime error checks succeeded.
         *
         * Every participant supplies the same collective sequence. This method
         * switches to the actual physical device, attributes producer/enqueue
         * errors locally, and performs no allocation or blocking synchronization.
         */
        bool reduceScatterSingleDeviceOnStream(
            const void *send_buf, void *recv_buf, size_t receive_count,
            CollectiveDataType dtype, int device_idx, void *stream);

        /** @copydoc ICollectiveBackend::signalNativeCompletionAbort */
        bool signalNativeCompletionAbort();

        /** @copydoc ICollectiveBackend::nativeCompletionAuthority */
        NativeCompletionAuthority nativeCompletionAuthority(int participant);

        /** @copydoc ICollectiveBackend::nativeTransferBytesOnStream */
        NativeCollectiveEnqueueResult nativeTransferBytesOnStream(void* payload,const NativeCollectiveBytes& bytes,
            NativeByteEdge edge,int participant,void* stream);

        /**
         * @brief Record original fixed/prefix/slice bytes on a native rooted stream.
         * @param send Original root source bank (unused contribution on receivers).
         * @param receive Original participant-local destination bank.
         * @param bytes Borrowed original communication metadata and admitted bounds.
         * @param root Original communicator coordinate, never a device ordinal.
         * @param participant Calling original communicator coordinate.
         * @param stream Exact original producer/consumer stream.
         * @return Successful native enqueue, with no host count read or fallback.
         */
        NativeCollectiveEnqueueResult nativeBroadcastBytesOnStream(const void* send, void* receive,
            const NativeCollectiveBytes& bytes, int root, int participant, void* stream);

        /** @copydoc ICollectiveBackend::rankOrderedResources */
        std::vector<RankOrderedNativeResources> rankOrderedResources() const;
        /** @return Whether this original communicator quoted the prepared small-row transport. */
        bool hasRankOrderedPeerPush() const noexcept { return !rank_ordered_resources_.empty(); }
        /** @return Whether fused FP32-via-FP16 direct peer push is prepared and ready. */
        bool supportsFusedFP32ViaFP16AllreduceMultiOnStreams() const noexcept;
        /** @copydoc ICollectiveBackend::allreduceFP32ViaFP16MultiOnStreams */
        bool allreduceFP32ViaFP16MultiOnStreams(
            const std::vector<void *> &buffers,
            size_t count,
            const std::vector<void *> &streams,
            const std::vector<NativeCollectiveRows> &live_rows = {});
        /** @copydoc ICollectiveBackend::prepareRankOrderedResources */
        bool prepareRankOrderedResources(const std::shared_ptr<PhysicalMemoryAuthority> &memory);
        /** @brief Retire the original model's peer attachment after its graph owner releases all readers. */
        void retireRankOrderedAttachmentAfterGraphRelease() noexcept;
        /** @return Whether this coordinator may be parked without carrying a model-owned attachment. */
        bool rankOrderedAttachmentAllowsPooling() const noexcept;

        /** @copydoc ICollectiveBackend::rankOrderedFP32OnStream */
        bool rankOrderedFP32OnStream(const void *send, void *banks, void *output,
            const NativeCollectiveRows &rows, int participant, void *stream);

        /** @copydoc ICollectiveBackend::nativeRowsOnStream */
        bool nativeRowsOnStream(
            NativeRowCollective operation, const void *send, void *receive,
            const NativeCollectiveRows &rows, CollectiveDataType dtype,
            CollectiveOp reduction, int participant, void *stream,
            unsigned long long *payload_bytes = nullptr);

        bool allgatherSingleDeviceOnStream(const void *send_buf,
                                           void *recv_buf,
                                           size_t send_count,
                                           CollectiveDataType dtype,
                                           int device_idx,
                                           void *stream);

        bool broadcastSingleDeviceOnStream(const void *send_buf,
                                           void *recv_buf,
                                           size_t count,
                                           CollectiveDataType dtype,
                                           int root,
                                           int device_idx,
                                           void *stream);

        bool supportsFusedFP32ViaFP16BroadcastSingleDeviceOnStream() const noexcept;
        bool broadcastFP32ViaFP16SingleDeviceOnStream(const void *send_buf,
                                                      void *recv_buf,
                                                      size_t count,
                                                      int root,
                                                      int device_idx,
                                                      void *stream);
        bool supportsPeerPushRowShardedSingleDeviceOnStream() const noexcept;
        bool exportPeerPushBinding(int device_idx, struct PeerPushBinding &out_binding) const noexcept;
        bool peerPushReduceScatterRowsSingleDeviceOnStream(
            const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
            std::size_t rows, std::size_t columns, bool via_fp16,
            int device_idx, void *stream,
            unsigned long long *payload_bytes = nullptr,
            unsigned long long *metadata_bytes = nullptr);
        bool peerPushAllGatherRowsFP32SingleDeviceOnStream(
            const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
            std::size_t rows, std::size_t columns,
            int device_idx, void *stream,
            unsigned long long *payload_bytes = nullptr,
            unsigned long long *metadata_bytes = nullptr);
        bool peerPushBroadcastLastRowFP32SingleDeviceOnStream(
            const float *trunk_shard, float *trunk_row0, std::size_t trunk_cols,
            const float *gates_shard, float *gates_row0, std::size_t gate_cols,
            const std::int32_t *live_rows, std::size_t rows,
            int device_idx, void *stream,
            unsigned long long *payload_bytes = nullptr,
            unsigned long long *metadata_bytes = nullptr);

        bool groupedP2PSingleDeviceOnStream(
            const std::vector<CollectiveP2POp> &ops,
            int device_idx,
            void *stream);

        bool broadcastMultiOnStreams(const std::vector<const void *> &send_buffers,
                                     const std::vector<void *> &recv_buffers,
                                     size_t count,
                                     CollectiveDataType dtype,
                                     int root,
                                     const std::vector<void *> &streams);

        bool supportsPackedBroadcastSingleDeviceOnStream() const noexcept;
        bool broadcastPackedSingleDeviceOnStream(const PeerPushPackedBroadcastPacket &packet,
                                                 int root,
                                                 int device_idx,
                                                 void *stream);

        /**
         * @brief Allgather across all local GPUs
         *
         * Each device contributes send_count elements, receives
         * send_count * num_devices elements in recv buffer.
         *
         * @param send_buffers One send buffer per device
         * @param recv_buffers One recv buffer per device (must hold num_devices * send_count)
         * @param send_count Elements to send from each device
         * @param dtype Data type
         * @return true on success
         */
        bool allgatherMulti(const std::vector<const void *> &send_buffers,
                            const std::vector<void *> &recv_buffers,
                            size_t send_count, CollectiveDataType dtype);

        /**
         * @brief Allgather with GPU stream dependency insertion.
         *
         * Enqueues the grouped RCCL allgather and inserts
         * hipStreamWaitEvent(compute_stream, completion_event) for each device
         * so later compute-stream work observes the gathered receive buffers
         * without blocking the host.
         */
        bool allgatherMultiWithComputeDeps(
            const std::vector<const void *> &send_buffers,
            const std::vector<void *> &recv_buffers,
            size_t send_count,
            CollectiveDataType dtype);

        /**
         * @brief Broadcast from root to all local GPUs
         *
         * @param buffers One buffer per device (root's buffer is source)
         * @param count Elements to broadcast
         * @param dtype Data type
         * @param root Root device index (0 to num_devices-1)
         * @return true on success
         */
        bool broadcastMulti(const std::vector<void *> &buffers, size_t count,
                            CollectiveDataType dtype, int root);

        /**
         * @brief Reduce-scatter across all local GPUs
         *
         * Reduces and scatters, each device receives recv_count elements.
         *
         * @param send_buffers One send buffer per device (must hold recv_count * num_devices)
         * @param recv_buffers One recv buffer per device
         * @param recv_count Elements each device receives
         * @param dtype Data type
         * @param op Reduction operation
         * @return true on success
         */
        bool reduceScatterMulti(const std::vector<const void *> &send_buffers,
                                const std::vector<void *> &recv_buffers,
                                size_t recv_count, CollectiveDataType dtype,
                                CollectiveOp op);

        /**
         * @brief Single-device allreduce (uses comm_[device_idx])
         *
         * For single-GPU cases or when a specific device needs its own allreduce.
         *
         * @param buffer In-place buffer
         * @param count Elements
         * @param dtype Data type
         * @param op Reduction operation
         * @param device_idx Device index
         * @return true on success
         */
        bool allreduce(void *buffer, size_t count, CollectiveDataType dtype,
                       CollectiveOp op, int device_idx);

        /**
         * @brief Synchronize all RCCL streams (blocking)
         *
         * Waits for all pending RCCL operations to complete on all devices.
         *
         * @return true on success
         */
        bool synchronize();

        /**
         * @brief Copy data between two devices using RCCL send/recv (synchronous)
         *
         * Uses rcclSend/rcclRecv for efficient device-to-device transfers.
         * RCCL internally routes through the best available transport
         * (P2P, NVLink, or host staging if neither is available).
         * Waits for the transfer to complete before returning.
         *
         * @param dst_ptr Destination buffer pointer (device memory)
         * @param dst_device_idx Destination device index (0 to num_devices-1)
         * @param src_ptr Source buffer pointer (device memory)
         * @param src_device_idx Source device index (0 to num_devices-1)
         * @param bytes Number of bytes to copy
         * @return true on success
         */
        bool copy(void *dst_ptr, int dst_device_idx,
                  const void *src_ptr, int src_device_idx,
                  size_t bytes);

        /**
         * @brief Submit paired GPU send/receive on caller-owned exact streams.
         *
         * The coordinator serializes host submission only. Tensor dependency
         * acquisition and lifetime publication belong to TransferEngine.
         *
         * @param dst_ptr Receiving allocation.
         * @param dst_device_idx Receiving communicator slot.
         * @param src_ptr Sending allocation.
         * @param src_device_idx Sending communicator slot.
         * @param bytes Positive payload extent.
         * @param source_stream Exact non-null sending GPU stream.
         * @param destination_stream Exact non-null receiving GPU stream.
         * @return True when both native submissions have been accepted.
         */
        bool copyOnStreams(void *dst_ptr, int dst_device_idx,
                           const void *src_ptr, int src_device_idx,
                           size_t bytes, void *source_stream,
                           void *destination_stream);

        /**
         * @brief Get last error message
         */
        const std::string &lastError() const { return last_error_; }

        /**
         * @brief Get number of devices managed by this coordinator
         */
        int numDevices() const { return num_devices_; }

        /**
         * @brief Get device ordinal for a local device index
         * @param device_idx Local device index (0 to num_devices-1)
         * @return ROCm device ordinal
         */
        int deviceOrdinal(int device_idx) const
        {
            return device_ordinals_[device_idx];
        }

    protected:
        /**
         * @brief Enqueue work to the coordinator thread
         *
         * Thread-safe: May be called from any thread.
         *
         * @param work Function to execute on coordinator thread
         */
        void enqueueWork(std::function<void()> work) override;

    private:
        // Worker thread main loop
        void coordinatorLoop();

        // Initialization/cleanup on coordinator thread
        void initializeOnThread();
        void cleanupOnThread();

        // Internal collective implementations (called ON coordinator thread)
        bool doAllreduceMulti(const std::vector<void *> &buffers, size_t count,
                              int dtype_int, int op_int);
        bool doInsertCollectiveInputDeps(const char *operation);
        bool doSynchronizeAll();
        bool doInsertComputeStreamDeps();
        bool doAllgatherMulti(const std::vector<const void *> &send_buffers,
                              const std::vector<void *> &recv_buffers,
                              size_t send_count, int dtype_int);
        bool doBroadcastMulti(const std::vector<void *> &buffers, size_t count,
                              int dtype_int, int root);
        bool doReduceScatterMulti(const std::vector<const void *> &send_buffers,
                                  const std::vector<void *> &recv_buffers,
                                  size_t recv_count, int dtype_int, int op_int);
        /**
         * @brief Submit paired native point-to-point work on exact endpoints.
         * @param dst_ptr Receiving allocation.
         * @param dst_device_idx Receiving communicator slot.
         * @param src_ptr Sending allocation.
         * @param src_device_idx Sending communicator slot.
         * @param bytes Payload extent.
         * @param wait_for_completion Legacy synchronous copy boundary only.
         * @param source_stream Exact sending stream.
         * @param destination_stream Exact receiving stream.
         * @return Whether submission and any explicitly requested wait succeeded.
         */
        bool doCopy(void *dst_ptr, int dst_device_idx,
                    const void *src_ptr, int src_device_idx,
                    size_t bytes, bool wait_for_completion,
                    void *source_stream, void *destination_stream);

        // State
        std::vector<int> device_ordinals_;
        int num_devices_ = 0;
        std::atomic<bool> initialized_{false};
        std::string last_error_;

        // RCCL state (owned by coordinator thread)
        // Stored as void* to avoid including rccl.h in public header
        const RankOrderedPeerPushRequest rank_ordered_request_; ///< Part of the pooled native communicator identity.
        bool rank_ordered_push_selected_ = false; ///< Fixed for the original communicator before its worker starts.
        std::vector<RankOrderedNativeResources> rank_ordered_resources_; ///< Original cold quote; never resampled after preparation.
        struct RankOrderedAttachment;
        std::unique_ptr<RankOrderedAttachment> rank_ordered_attachment_; ///< One model's unpooled PMA and native inboxes.
        /** @brief Cold native creation is one-shot; failure can only retire the communicator. */
        enum class RankOrderedPreparationState { Unselected, Quoted, Preparing, Ready, Failed, Retired };
        RankOrderedPreparationState rank_ordered_state_ = RankOrderedPreparationState::Unselected;
        std::vector<void *> comms_;             // rcclComm_t[]
        std::vector<void *> streams_;           // hipStream_t[] - one per device
        std::vector<void *> completion_events_; // hipEvent_t[] - signaled after each collective
        std::vector<void *> compute_streams_;   // hipStream_t[] - device compute streams (optional, for stream-level pre-sync)
        std::vector<void *> compute_events_;    // hipEvent_t[] - pre-created events for compute stream sync

        // Worker thread
        std::thread coordinator_thread_;
        std::atomic<bool> running_{false};
        std::atomic<bool> init_success_{false};
        std::atomic<bool> init_complete_{false};

        // Tracks whether any collective operation was performed.
        // Used to skip ncclCommAbort on unused communicators, which can crash
        // in the ROCm CLR runtime ("Memobj map does not have ptr: 0x0").
        std::atomic<bool> collective_performed_{false};

        // Work queue
        std::queue<std::function<void()>> work_queue_;
        mutable std::mutex queue_mutex_;
        std::condition_variable queue_cv_;

        // Direct execution mutex: serializes direct-on-caller-thread execution
        // against coordinator thread work. Used by allreduceMultiWithComputeDeps
        // to bypass the coordinator thread hop for lower latency.
        std::mutex direct_exec_mutex_;

        /**
         * @brief Serialize the fatal all-rank RCCL abort transaction.
         *
         * A participant failure can be observed by several orchestration
         * threads, but communicator ownership may be detached and aborted only
         * once. The guarded transaction launches every active local rank before
         * joining any rank, matching RCCL's collective abort contract.
         */
        std::mutex abort_mutex_;
    };

} // namespace llaminar2
