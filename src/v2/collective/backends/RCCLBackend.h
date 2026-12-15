/**
 * @file RCCLBackend.h
 * @brief RCCL-based collective backend for AMD ROCm GPUs
 *
 * The RCCLBackend provides high-performance collective operations for
 * homogeneous AMD GPU configurations. RCCL automatically detects
 * and uses the optimal interconnect (Infinity Fabric, PCIe, etc.).
 *
 * Requirements:
 * - AMD GPUs with ROCm support
 * - RCCL library installed (librccl.so available)
 * - All participating GPUs must be ROCm devices
 *
 * IMPORTANT: Uses dynamic loader (dlopen/dlsym) for RCCL to avoid symbol
 * conflicts with NCCL, which exports identical symbol names. This allows
 * both libraries to coexist in the same process.
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#pragma once

#include "collective/NativeCollectiveBytes.h"

#include "../ICollectiveBackend.h"
#include "../DeviceGroup.h"
#include "../CollectiveRuntimeLifecycle.h"
#include "../../utils/MPIContext.h"

// Note: No longer include rccl.h directly - use dynamic loading via wrappers

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace llaminar2
{

    // Forward declaration
    class RCCLCoordinator;

    /**
     * @brief RCCL-based collective backend for AMD ROCm GPUs
     *
     * Provides optimal GPU-GPU collective operations using AMD's
     * ROCm Collective Communications Library. Supports Infinity Fabric
     * when available.
     *
     * Thread Safety: RCCL communicators are not thread-safe.
     *                Use one RCCLBackend instance per device/stream.
     */
    class RCCLBackend : public ICollectiveBackend
    {
    public:
        /**
         * @brief Construct RCCLBackend
         * @param peer_quote Original model ownership of measured native connector storage.
         * @param mpi_ctx Optional MPI context for multi-process initialization.
         *                If provided and world_size > 1, uses MPI to coordinate
         *                RCCL communicator creation across processes.
         */
        explicit RCCLBackend(std::shared_ptr<IMPIContext> mpi_ctx = nullptr,
            RankOrderedQuotePolicy peer_quote = RankOrderedQuotePolicy::ExplicitOnly);
        ~RCCLBackend() override;

        // =====================================================================
        // Identity
        // =====================================================================

        CollectiveBackendType type() const override { return CollectiveBackendType::RCCL; }
        std::string name() const override { return "RCCL"; }

        // =====================================================================
        // Capability Queries
        // =====================================================================

        bool supportsDevice(DeviceType type) const override
        {
            return type == DeviceType::ROCm;
        }

        bool supportsDirectTransfer(DeviceId src, DeviceId dst) const override
        {
            // RCCL handles all ROCm-ROCm transfers directly
            return src.type == DeviceType::ROCm && dst.type == DeviceType::ROCm;
        }

        bool isAvailable() const override;

        // =====================================================================
        // Lifecycle
        // =====================================================================

        bool initialize(const DeviceGroup &group) override;
        bool isInitialized() const override { return initialized_; }
        void shutdown() override;
        void abort() override;
        void setComputeStreams(const std::vector<void *> &compute_streams) override;
        [[nodiscard]] CollectiveSubmissionReceipt singleBufferSubmissionReceipt(
            DeviceId device) const override
        {
#ifdef HAVE_RCCL
            return device.is_rocm()
                       ? CollectiveSubmissionReceipt::onDeviceStream(stream_)
                       : CollectiveSubmissionReceipt{};
#else
            (void)device;
            return {};
#endif
        }

        // =====================================================================
        // Collective Operations
        // =====================================================================

        bool allreduce(
            void *buffer,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op) override;

        bool allgather(
            const void *send_buf,
            void *recv_buf,
            size_t send_count,
            CollectiveDataType dtype) override;

        bool allgatherv(
            const void *send_buf,
            size_t send_count,
            void *recv_buf,
            const std::vector<int> &recv_counts,
            const std::vector<int> &displacements,
            CollectiveDataType dtype) override;

        bool reduceScatter(
            const void *send_buf,
            void *recv_buf,
            size_t recv_count,
            CollectiveDataType dtype,
            CollectiveOp op) override;

        bool broadcast(
            void *buffer,
            size_t count,
            CollectiveDataType dtype,
            int root) override;

        // =====================================================================
        // Point-to-Point Operations
        // =====================================================================

        bool send(void *buffer, size_t count, CollectiveDataType dtype,
                  int peer, int tag = 0) override;

        bool recv(void *buffer, size_t count, CollectiveDataType dtype,
                  int peer, int tag = 0) override;

        bool sendrecv(void *sendbuf, void *recvbuf, size_t count,
                      CollectiveDataType dtype, int peer) override;

        // =====================================================================
        // Async Point-to-Point Operations
        // =====================================================================

        /**
         * @brief Async send using caller-provided stream
         *
         * Issues rcclSend on the provided stream. Completion is tracked by
         * the stream, allowing the caller to overlap with other operations.
         *
         * @param buffer Source buffer
         * @param count Number of elements
         * @param dtype Data type
         * @param peer Target rank
         * @param stream HIP stream (hipStream_t cast to void*)
         * @param tag Ignored for RCCL (uses rank for matching)
         * @return true if operation was issued
         */
        bool sendAsync(void *buffer, size_t count, CollectiveDataType dtype,
                       int peer, void *stream, int tag = 0) override;

        /**
         * @brief Async receive using caller-provided stream
         *
         * Issues rcclRecv on the provided stream.
         */
        bool recvAsync(void *buffer, size_t count, CollectiveDataType dtype,
                       int peer, void *stream, int tag = 0) override;

        /**
         * @brief Async bidirectional send-receive using caller-provided stream
         *
         * Issues rcclSend and rcclRecv in a group call on the provided stream.
         */
        bool sendrecvAsync(void *sendbuf, void *recvbuf, size_t count,
                           CollectiveDataType dtype, int peer, void *stream) override;

        // =====================================================================
        // Data Copy Operations
        // =====================================================================

        /**
         * @brief Synchronous copy between ROCm devices
         *
         * Supports:
         * - Same device: hipMemcpy DeviceToDevice
         * - Different devices: hipMemcpyPeer (requires P2P access)
         *
         * FAIL-FAST: Returns false if P2P is not available between different devices.
         * Does NOT fall back to host staging.
         *
         * @return false for non-ROCm devices or if P2P unavailable
         */
        bool copy(void *dst_ptr, DeviceId dst_device,
                  const void *src_ptr, DeviceId src_device,
                  size_t bytes) override;

        /**
         * @brief Submit an event-acquired copy on both exact endpoint streams.
         * @copydetails ICollectiveBackend::copyOnStreams
         */
        bool copyOnStreams(void *dst_ptr, DeviceId dst_device,
                           const void *src_ptr, DeviceId src_device,
                           size_t bytes, void *source_stream,
                           void *destination_stream) override;

        /**
         * @brief Check if copy is supported between device pair
         *
         * Returns true only for ROCm↔ROCm pairs where P2P is available
         * (or same device).
         */
        bool supportsCopy(DeviceId src_device, DeviceId dst_device) const override;

        // =====================================================================
        // Multi-GPU Single-Process Collective Operations
        // =====================================================================

        bool isMultiGpuSingleProcess() const override;

        bool allreduceMulti(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op) override;

        bool allreduceMultiAndSynchronize(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op) override;

        bool allreduceMultiWithComputeDeps(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op) override;

        bool allreduceMultiOnStreams(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op,
            const std::vector<void *> &streams) override;
        bool supportsAllreduceMultiOnStreams() const override;

        bool supportsFusedFP32ViaFP16AllreduceMultiOnStreams() const noexcept override;
        bool allreduceFP32ViaFP16MultiOnStreams(
            const std::vector<void *> &buffers,
            size_t count,
            const std::vector<void *> &streams,
            const std::vector<NativeCollectiveRows> &live_rows = {}) override;

        bool allreduceWithSidebandsMultiOnStreams(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op,
            const std::vector<CollectiveSidebandMultiOnStreamsOp> &sidebands,
            const std::vector<void *> &streams,
            const std::vector<NativeCollectiveRows> &live_rows = {}) override;
        bool supportsAllreduceWithSidebandsMultiOnStreams() const override;

        bool collectiveSidebandsMultiOnStreams(
            const std::vector<CollectiveSidebandMultiOnStreamsOp> &sidebands,
            const std::vector<void *> &streams) override;
        bool supportsCollectiveSidebandsMultiOnStreams() const override;

        bool allreduceSingleDeviceAsync(
            void *buffer, size_t count,
            CollectiveDataType dtype, CollectiveOp op,
            int device_idx) override;

        bool allreduceSingleDeviceOnStream(
            void *buffer, size_t count,
            CollectiveDataType dtype, CollectiveOp op,
            int device_idx, void *stream) override;
        bool supportsAllreduceSingleDeviceOnStream() const override;

        bool reduceSingleDeviceOnStream(
            const void *send_buf,
            void *recv_buf,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op,
            int root,
            int device_idx,
            void *stream) override;
        bool supportsReduceSingleDeviceOnStream() const override;

        /** @copydoc ICollectiveBackend::signalNativeCompletionAbort */
        bool signalNativeCompletionAbort() override;

        /** @copydoc ICollectiveBackend::nativeCompletionAuthority */
        NativeCompletionAuthority nativeCompletionAuthority(int participant) override;

        /** @copydoc ICollectiveBackend::nativeTransferBytesOnStream */
        NativeCollectiveEnqueueResult nativeTransferBytesOnStream(void* payload,const NativeCollectiveBytes& bytes,
            NativeByteEdge edge,int participant,void* stream) override;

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
            const NativeCollectiveBytes& bytes, int root, int participant, void* stream) override;

        /** @copydoc ICollectiveBackend::rankOrderedResources */
        std::vector<RankOrderedNativeResources> rankOrderedResources() const override;
        /** @copydoc ICollectiveBackend::hasRankOrderedPeerPush */
        bool hasRankOrderedPeerPush() const noexcept override;
        /** @copydoc ICollectiveBackend::prepareRankOrderedResources */
        bool prepareRankOrderedResources(const std::shared_ptr<PhysicalMemoryAuthority> &memory) override;
        /** @copydoc ICollectiveBackend::rankOrderedFP32OnStream */
        bool rankOrderedFP32OnStream(const void *send, void *banks, void *output,
            const NativeCollectiveRows &rows, int participant, void *stream) override;

        /** @copydoc ICollectiveBackend::nativeRowsOnStream */
        bool nativeRowsOnStream(
            NativeRowCollective operation, const void *send, void *receive,
            const NativeCollectiveRows &rows, CollectiveDataType dtype,
            CollectiveOp reduction, int participant, void *stream,
            unsigned long long *payload_bytes = nullptr) override;

        /** @copydoc ICollectiveBackend::reduceScatterSingleDeviceOnStream */
        bool reduceScatterSingleDeviceOnStream(
            const void *send_buf, void *recv_buf, size_t receive_count,
            CollectiveDataType dtype, int device_idx, void *stream) override;

        bool allgatherSingleDeviceOnStream(
            const void *send_buf,
            void *recv_buf,
            size_t send_count,
            CollectiveDataType dtype,
            int device_idx,
            void *stream) override;
        bool supportsAllgatherSingleDeviceOnStream() const override;

        bool broadcastSingleDeviceOnStream(
            const void *send_buf,
            void *recv_buf,
            size_t count,
            CollectiveDataType dtype,
            int root,
            int device_idx,
            void *stream) override;
        bool supportsBroadcastSingleDeviceOnStream() const override;
        bool broadcastFP32ViaFP16SingleDeviceOnStream(
            const void *send_buf,
            void *recv_buf,
            size_t count,
            int root,
            int device_idx,
            void *stream) override;
        bool supportsFusedFP32ViaFP16BroadcastSingleDeviceOnStream() const noexcept override;
        bool supportsPeerPushRowShardedSingleDeviceOnStream() const noexcept override;
        bool exportPeerPushBinding(int device_idx, PeerPushBinding &out_binding) const noexcept override;
        bool peerPushReduceScatterRowsSingleDeviceOnStream(
            const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
            std::size_t rows, std::size_t columns, bool via_fp16,
            int device_idx, void *stream,
            unsigned long long *payload_bytes = nullptr,
            unsigned long long *metadata_bytes = nullptr) override;
        bool peerPushAllGatherRowsFP32SingleDeviceOnStream(
            const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
            std::size_t rows, std::size_t columns,
            int device_idx, void *stream,
            unsigned long long *payload_bytes = nullptr,
            unsigned long long *metadata_bytes = nullptr) override;
        bool peerPushBroadcastLastRowFP32SingleDeviceOnStream(
            const float *trunk_shard, float *trunk_row0, std::size_t trunk_cols,
            const float *gates_shard, float *gates_row0, std::size_t gate_cols,
            const std::int32_t *live_rows, std::size_t rows,
            int device_idx, void *stream,
            unsigned long long *payload_bytes = nullptr,
            unsigned long long *metadata_bytes = nullptr) override;
        bool broadcastPackedSingleDeviceOnStream(
            const PeerPushPackedBroadcastPacket &packet,
            int root,
            int device_idx,
            void *stream) override;
        bool supportsPackedBroadcastSingleDeviceOnStream() const override;

        bool groupedP2PSingleDeviceOnStream(
            const std::vector<CollectiveP2POp> &ops,
            int device_idx,
            void *stream) override;
        bool supportsGroupedP2PSingleDeviceOnStream() const override;

        bool broadcastMultiOnStreams(
            const std::vector<const void *> &send_bufs,
            const std::vector<void *> &recv_bufs,
            size_t count,
            CollectiveDataType dtype,
            int root,
            const std::vector<void *> &streams) override;
        bool supportsBroadcastMultiOnStreams() const override;

        bool allgatherMulti(
            const std::vector<const void *> &send_bufs,
            const std::vector<void *> &recv_bufs,
            size_t send_count,
            CollectiveDataType dtype) override;

        bool allgatherMultiWithComputeDeps(
            const std::vector<const void *> &send_bufs,
            const std::vector<void *> &recv_bufs,
            size_t send_count,
            CollectiveDataType dtype) override;

        bool broadcastMulti(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            int root) override;

        /// Multi-GPU Reduce (all buffers reduced to root)
        bool reduceMulti(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op,
            int root) override;

        /// Multi-GPU Reduce-Scatter (each GPU gets 1/N of reduced result)
        bool reduceScatterMulti(
            const std::vector<const void *> &send_buffers,
            const std::vector<void *> &recv_buffers,
            size_t recv_count,
            CollectiveDataType dtype,
            CollectiveOp op) override;

        /// Multi-GPU P2P Send/Recv (coordinates both endpoints in single group)
        bool sendrecvMulti(
            void *src_buffer,
            void *dst_buffer,
            size_t count,
            CollectiveDataType dtype,
            int src_gpu,
            int dst_gpu) override;

        // =====================================================================
        // Synchronization
        // =====================================================================

        bool synchronize() override;

        // =====================================================================
        // Error Handling
        // =====================================================================

        std::string lastError() const override { return last_error_; }

        // =====================================================================
        // RCCL-specific
        // =====================================================================

        /// Get the number of GPUs in the communicator
        int numRanks() const { return num_ranks_; }

        /// Get the local rank within the communicator
        int localRank() const { return local_rank_; }

    private:
        friend class LocalTPContext;
        /** @brief End the original model's peer lease after its last graph reader. */
        void retireRankOrderedAttachmentAfterGraphRelease() noexcept;

        bool initialized_ = false;
        std::string last_error_;
        int num_ranks_ = 0;
        int local_rank_ = 0;
        std::shared_ptr<IMPIContext> mpi_ctx_;     // Optional MPI context for multi-process
        RankOrderedQuotePolicy peer_quote_; ///< Original caller owns this choice across communicator pooling.
        bool is_multi_gpu_single_process_ = false; // True if multi-GPU without MPI
        bool p2p_available_ = false;               // True if P2P available between all devices

#ifdef HAVE_RCCL
        // Use void* for opaque RCCL types - dynamic loading hides the actual types
        void *comm_ = nullptr;   // rcclComm_t (opaque pointer)
        void *stream_ = nullptr; // hipStream_t (opaque pointer)

        // Multi-GPU single-process: per-GPU communicators and streams
        std::vector<void *> all_comms_;    // One communicator per GPU - ONLY for non-coordinator mode
        std::vector<void *> all_streams_;  // One stream per GPU - ONLY for non-coordinator mode
        std::vector<int> device_ordinals_; // Device ordinals for each GPU

        // Coordinator for multi-GPU single-process mode (owns all RCCL comms/streams)
        // Uses shared_ptr to enable coordinator pooling across RCCLBackend lifetimes.
        // This avoids repeated ncclCommInit/ncclCommDestroy cycles which trigger
        // ROCm CLR state accumulation (a known ROCm bug that causes GPU memory
        // access faults after multiple init/destroy cycles).
        std::shared_ptr<RCCLCoordinator> coordinator_;

        /** True while this backend is registered as a live coordinator owner. */
        bool coordinator_owner_registered_ = false;

        // Helper to convert our types to integer values for wrapper functions
        static int toRcclDataTypeInt(CollectiveDataType dtype);
        static int toRcclRedOpInt(CollectiveOp op);

        // Static coordinator pool: avoids repeated ncclCommDestroy/ncclCommInit
        // cycles that trigger ROCm CLR state accumulation bugs.
        // Key: rank-ordered device ordinals string (e.g., "0,1"). Device
        // order is part of communicator identity and must never be sorted away.
        struct PooledCoordinatorEntry
        {
            std::vector<int> device_ordinals; ///< Immutable clique identity.
            std::shared_ptr<RCCLCoordinator> coordinator; ///< Inactive owner.
        };

        /** Live backends sharing one immutable device-clique identity. */
        struct ActiveCoordinatorEntry
        {
            std::vector<int> device_ordinals; ///< Immutable clique identity.
            std::size_t owners = 0u; ///< Live RCCLBackend instances.
        };

        static std::mutex coordinator_pool_mutex_;
        static std::vector<PooledCoordinatorEntry> coordinator_pool_;
        static std::unordered_map<std::string, ActiveCoordinatorEntry>
            active_coordinator_owners_;
        static std::string makePoolKey(const std::vector<int> &device_ordinals);

        /** @brief Publish this backend as a live owner under the pool mutex. */
        void registerActiveCoordinatorOwnerLocked();

        /** @brief Remove this backend's live-owner publication under the mutex. */
        void unregisterActiveCoordinatorOwnerLocked() noexcept;
#endif

    public:
        /**
         * @brief Retire pooled RCCL owners that intersect one HIP runtime.
         *
         * Active owners are never interrupted: they produce an explicit
         * `ActiveOwner` receipt, causing the native-reset transaction to fail.
         * Inactive coordinators are detached under the pool mutex and joined
         * outside it while all participating HIP generations are still live.
         */
        [[nodiscard]] static CollectiveRuntimeRetirementReceipt
        retireRuntimeGenerationResources(DeviceId device);

        /**
         * @brief Drain every inactive coordinator at process shutdown.
         *
         * Call only after every backend instance has retired. A surviving live
         * owner is a fatal lifecycle defect rather than a resource to tear out
         * from underneath its caller.
         */
        static void drainCoordinatorPool();
    };

} // namespace llaminar2
