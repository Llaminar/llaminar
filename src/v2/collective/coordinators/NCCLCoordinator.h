/**
 * @file NCCLCoordinator.h
 * @brief Dedicated coordinator thread for NCCL collective operations
 * @author David Sanftenberg
 * @date February 2026
 *
 * Owns all ncclComm_t communicators, CUDA streams for collectives, and
 * completion events. Construction and host work queues use a coordinator
 * thread. Captured participant-local operations record directly on their exact
 * caller streams with consistent communicator order; they introduce no host
 * queue or synchronization into retained generation graphs. An immutable
 * topology profile owns communicator construction and channel admission.
 *
 * Usage:
 * @code
 *   NCCLCoordinator coord;
 *   coord.initialize({0, 1});  // GPUs 0 and 1
 *
 *   // From any thread:
 *   coord.allreduceMulti(buffers, count, dtype, op);
 *
 *   // Device worker synchronization:
 *   cudaStreamWaitEvent(compute_stream, (cudaEvent_t)coord.getCompletionEvent(gpu_idx));
 * @endcode
 *
 * @see ICollectiveCoordinator for the base interface
 * @see docs/v2/projects/2026-02/CollectiveCoordinators.md for design documentation
 */

#pragma once

#include "collective/NativeCollectiveBytes.h"
#include "collective/RankOrderedPeerPushOptIn.h"
#include "planning/PhysicalMemoryAuthority.h"

#include "ICollectiveCoordinator.h"
#include "../ICollectiveBackend.h" // For CollectiveDataType, CollectiveOp
#include "../backends/NCCLNetworkPolicy.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <optional>
#include <vector>

namespace llaminar2
{
    class CUDAPeerPushResources;

    /**
     * @brief Dedicated coordinator thread for NCCL collective operations
     *
     * Owns all ncclComm_t communicators, CUDA streams for collectives, and
     * completion events. All NCCL operations (including ncclGroupStart/End)
     * execute on this single thread, ensuring proper threading semantics.
     *
     * Thread safety: All public methods are thread-safe (work is queued to
     * the coordinator thread for execution).
     */
    class NCCLCoordinator : public ICollectiveCoordinator
    {
    public:
        NCCLCoordinator();
        /** @brief Bind the original model's admitted CUDA P2P peer-push selection before communicator creation. */
        explicit NCCLCoordinator(RankOrderedPeerPushRequest request);
        ~NCCLCoordinator() override;

        // Non-copyable, non-movable (owns thread state)
        NCCLCoordinator(const NCCLCoordinator &) = delete;
        NCCLCoordinator &operator=(const NCCLCoordinator &) = delete;
        NCCLCoordinator(NCCLCoordinator &&) = delete;
        NCCLCoordinator &operator=(NCCLCoordinator &&) = delete;

        // =========================================================================
        // ICollectiveCoordinator interface
        // =========================================================================

        /**
         * @brief Initialize the coordinator with CUDA device ordinals
         *
         * Spawns the coordinator thread, creates per-device streams and events,
         * and initializes one configured NCCL rank per device. Because every
         * participant is inside this process, communicator construction selects
         * NCCL's Socket network module while preserving CUDA P2P and shared
         * memory as higher-priority local transports.
         *
         * @param device_ordinals CUDA device ordinals (e.g., {0, 1} for GPUs 0 and 1)
         * @return true if initialization succeeded
         */
        bool initialize(const std::vector<int> &device_ordinals) override;

        /**
         * @brief Shutdown the coordinator
         *
         * Signals the coordinator thread to exit, waits for pending work,
         * and releases all NCCL communicators, streams, and events.
         */
        void shutdown() override;

        /**
         * @brief Abort all NCCL communicators to unblock stuck collective operations
         *
         * Calls ncclCommAbort() on every communicator to immediately unblock
         * any threads waiting in NCCL collective calls (allreduce, etc.).
         * After abort, the communicators are invalidated and no further
         * collectives should be attempted.
         *
         * Thread-safe: can be called from any thread.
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
         * Device workers call cudaStreamWaitEvent(stream, getCompletionEvent(device))
         * before launching kernels that depend on collective results.
         *
         * @param device_idx Local device index (0 to num_devices-1)
         * @return cudaEvent_t cast to void*
         */
        void *getCompletionEvent(int device_idx) const override;

        /**
         * @brief Wait for device worker's stream before collective
         *
         * Coordinator calls this to ensure all prior device work is done
         * before starting a collective that reads from device buffers.
         *
         * @param device_idx Local device index
         * @param worker_event cudaEvent_t cast to void*, recorded after device work
         */
        void waitForDeviceEvent(int device_idx, void *worker_event) override;

        /**
         * @brief Register compute streams for stream-level pre-sync
         *
         * When compute streams are registered, the coordinator uses
         * hipEventRecord + hipStreamWaitEvent instead of hipDeviceSynchronize
         * for pre-collective synchronization. This eliminates host-thread stalls.
         *
         * @param compute_streams One cudaStream_t (as void*) per device, in device-slot order
         */
        void setComputeStreams(const std::vector<void *> &compute_streams) override;

        // =========================================================================
        // NCCL Collective Operations (thread-safe, queued to coordinator)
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
         * Queues NCCL collective and inserts cudaStreamWaitEvent(compute_stream,
         * completion_event) per device so the compute stream waits for NCCL results
         * on the GPU side. Host is NOT blocked waiting for GPU completion.
         *
         * Requires compute streams to be registered via setComputeStreams().
         * Falls back to allreduceMultiAndSynchronize() if compute streams not set.
         */
        bool allreduceMultiWithComputeDeps(const std::vector<void *> &buffers, size_t count,
                                           CollectiveDataType dtype, CollectiveOp op);

        /**
         * @brief In-place allreduce across local GPUs on explicit producer streams.
         *
         * Enqueues one grouped NCCL collective over the supplied streams and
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
         * @brief Enqueue an anchor-free sideband bundle as one NCCL group.
         */
        bool collectiveSidebandsMultiOnStreams(
            const std::vector<CollectiveSidebandMultiOnStreamsOp> &sidebands,
            const std::vector<void *> &streams);

        /**
         * @brief Per-device non-blocking allreduce (barrier-free)
         *
         * Each device thread calls this independently. NCCL internally matches
         * calls across devices. Host returns immediately — synchronization is
         * GPU-side via stream dependencies.
         *
         * Thread-safe: each call accesses only device_idx's resources.
         * Requires compute streams registered via setComputeStreams().
         */
        bool allreduceSingleDeviceAsync(void *buffer, size_t count,
                                        CollectiveDataType dtype, CollectiveOp op,
                                        int device_idx);

        /**
         * @brief Per-device allreduce directly on the caller's GPU stream (barrier-free)
         *
         * Issues ncclAllReduce directly onto the given stream with no cross-stream
         * event synchronization. Stream ordering provides dependency management
         * (prior compute → allreduce → subsequent compute).
         *
         * Thread-safe: each call accesses only device_idx's resources.
         *
         * @param buffer In-place buffer on device_idx's GPU
         * @param count Elements to reduce
         * @param dtype Data type
         * @param op Reduction operation
         * @param device_idx Device index (0 to num_devices-1)
         * @param stream CUDA stream (cudaStream_t cast to void*) to issue the allreduce on
         * @return true on success
         */
        bool allreduceSingleDeviceOnStream(void *buffer, size_t count,
                                           CollectiveDataType dtype, CollectiveOp op,
                                           int device_idx, void *stream);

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
        /** @copydoc ICollectiveBackend::nativeBroadcastBytesOnStream */
        NativeCollectiveEnqueueResult nativeBroadcastBytesOnStream(const void* send, void* receive,
            const NativeCollectiveBytes& bytes, int root, int participant, void* stream);

        /** @copydoc ICollectiveBackend::rankOrderedResources */
        std::vector<RankOrderedNativeResources> rankOrderedResources() const;
        /** @return Whether this original communicator quoted the prepared CUDA direct peer-push transport. */
        bool hasRankOrderedPeerPush() const noexcept { return !rank_ordered_resources_.empty(); }
        /** @return Live inline PeerPush channel count admitted by this communicator's quoted bank (0 when inactive). */
        std::size_t inlinePeerPushChannels() const noexcept;
        /** @return Whether fused FP32-via-FP16 direct peer push is prepared and ready. */
        bool supportsFusedFP32ViaFP16AllreduceMultiOnStreams() const noexcept;
        /** @copydoc ICollectiveBackend::allreduceFP32ViaFP16MultiOnStreams */
        bool allreduceFP32ViaFP16MultiOnStreams(
            const std::vector<void *> &buffers,
            size_t count,
            const std::vector<void *> &streams,
            const std::vector<NativeCollectiveRows> &live_rows = {});
        /** @copydoc ICollectiveBackend::allreduceFP32ViaFP16SingleDeviceOnStream */
        bool allreduceFP32ViaFP16SingleDeviceOnStream(
            void *buffer,
            size_t count,
            const NativeCollectiveRows *live_rows,
            int device_idx,
            void *stream);
        /** @copydoc ICollectiveBackend::prepareRankOrderedResources */
        bool prepareRankOrderedResources(const std::shared_ptr<PhysicalMemoryAuthority> &memory);
        /** @brief Retire the original model's CUDA peer attachment after its graph owner releases all readers. */
        void retireRankOrderedAttachmentAfterGraphRelease() noexcept;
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
        /** @copydoc ILocalTPContext::announcePeerBank */
        bool announcePeerBank(int device_idx, std::uint16_t *bank);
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

        /**
         * @brief Reduce one participant's device buffer to a fixed root on the
         *        caller's explicit CUDA stream.
         *
         * Every participant in the communicator must submit the same count,
         * datatype, operation, and root in collective order. The root receives
         * the reduced values in @p recv_buf; NCCL ignores that pointer on
         * non-root participants. The method only enqueues stream-ordered device
         * work. It performs no allocation, host transfer, or synchronization,
         * and is therefore suitable for participant-local CUDA graph capture.
         *
         * @param send_buf Participant-local device input.
         * @param recv_buf Root-owned device output; ignored by non-root NCCL
         *        participants but still required to be non-null so callers
         *        cannot accidentally publish an incomplete buffer contract.
         * @param count Number of elements contributed by every participant.
         * @param dtype Collective element type.
         * @param op Reduction operation, such as `ALLREDUCE_SUM`.
         * @param root Fixed communicator-local root participant.
         * @param device_idx Calling participant index.
         * @param stream Exact non-null CUDA producer stream.
         * @return true when NCCL accepted the operation for asynchronous
         *         execution on @p stream.
         */
        bool reduceSingleDeviceOnStream(const void *send_buf,
                                        void *recv_buf,
                                        size_t count,
                                        CollectiveDataType dtype,
                                        CollectiveOp op,
                                        int root,
                                        int device_idx,
                                        void *stream);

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
         * Enqueues the grouped NCCL allgather and inserts
         * cudaStreamWaitEvent(compute_stream, completion_event) for each device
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
         * @brief Synchronize all NCCL streams (blocking)
         *
         * Waits for all pending NCCL operations to complete on all devices.
         *
         * @return true on success
         */
        bool synchronize();

        /**
         * @brief Point-to-point copy from one GPU to another using NCCL send/recv (synchronous)
         *
         * Uses NCCL's ncclSend/ncclRecv within ncclGroupStart/ncclGroupEnd to perform
         * a direct GPU-to-GPU transfer. Waits for the transfer to complete before returning.
         * This method is thread-safe and executes on the coordinator thread.
         *
         * @param dst_ptr Destination buffer pointer (on dst_device)
         * @param dst_device_idx Local device index of destination (0 to num_devices-1)
         * @param src_ptr Source buffer pointer (on src_device)
         * @param src_device_idx Local device index of source (0 to num_devices-1)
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

        /** @return Frozen construction profile; observations never alter an existing communicator. */
        NCCLCommunicatorPolicy communicatorPolicy() const noexcept { return communicator_policy_; }

        /**
         * @brief Get device ordinal for a local device index
         * @param device_idx Local device index (0 to num_devices-1)
         * @return CUDA device ordinal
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
        /**
         * @brief Run a sum and a gather through every communicator outside any graph.
         *
         * NCCL connects its peers and takes their device buffers with the first collective, not with the communicator.
         * Without this call that memory would be taken while the first graph is recorded and would be charged to that graph.
         * @return False with last_error_ set. After a missed deadline the communicators are aborted, never waited for.
         */
        bool connectCommunicatorsOnThread();
        /** @return Free bytes of every card, or nothing with last_error_ set. */
        std::optional<std::vector<long long>> freeBytesOnThread();
        /** @brief Record what this creation took on every card. @return False when a card then holds nothing. */
        bool chargeSetupMemoryOnThread();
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
        std::vector<long long> setup_free_bytes_;       ///< Free bytes before the communicators; empty when already charged or never read.
        std::vector<std::size_t> charged_setup_bytes_;  ///< What NativeCollectiveProcessMemory holds for this coordinator.
        int num_devices_ = 0;
        NCCLCommunicatorPolicy communicator_policy_; ///< Owns immutable communicator tuning identity.
        std::atomic<bool> initialized_{false};
        std::string last_error_;

        // NCCL state (owned by coordinator thread)
        // Stored as void* to avoid including nccl.h in public header
        RankOrderedPeerPushRequest rank_ordered_request_ = RankOrderedPeerPushRequest::Disabled;
        bool rank_ordered_push_selected_ = false;
        std::size_t rank_ordered_bank_elements_ = 0;
        std::vector<RankOrderedNativeResources> rank_ordered_resources_;
        struct RankOrderedAttachment;
        std::unique_ptr<RankOrderedAttachment> rank_ordered_attachment_;
        enum class RankOrderedPreparationState { Unselected, Quoted, Preparing, Ready, Failed, Retired };
        RankOrderedPreparationState rank_ordered_state_ = RankOrderedPreparationState::Unselected;
        std::vector<void *> comms_;             // ncclComm_t[]
        std::vector<void *> streams_;           // cudaStream_t[] - one per device
        std::vector<void *> completion_events_; // cudaEvent_t[] - signaled after each collective

        // Compute stream state for stream-level pre-sync (set via setComputeStreams)
        std::vector<void *> compute_streams_; // cudaStream_t[] - one per device (compute streams)
        std::vector<void *> compute_events_;  // cudaEvent_t[] - pre-created for event-based sync

        // Worker thread
        std::thread coordinator_thread_;
        std::atomic<bool> running_{false};
        std::atomic<bool> init_success_{false};
        std::atomic<bool> init_complete_{false};

        // Work queue
        std::queue<std::function<void()>> work_queue_;
        mutable std::mutex queue_mutex_;
        std::condition_variable queue_cv_;

        // Direct execution mutex — serializes direct-path allreduce calls
        // that bypass the coordinator thread (see allreduceMultiWithComputeDeps)
        std::mutex direct_exec_mutex_;

        /**
         * @brief Serialize the one fatal communicator-abort transaction.
         *
         * LocalTP can receive the same participant failure through more than
         * one observer. Only one caller may detach and abort the communicator
         * clique; later callers observe the already-invalidated handles and
         * merely request coordinator shutdown.
         */
        std::mutex abort_mutex_;
    };

} // namespace llaminar2
