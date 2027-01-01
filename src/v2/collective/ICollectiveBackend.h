/**
 * @file ICollectiveBackend.h
 * @brief Abstract interface for collective communication backends
 *
 * INTERNAL IMPLEMENTATION - Not exposed to model graphs!
 *
 * This is an internal interface used by CollectiveContext to execute
 * collective operations. Model graphs (like QwenStandardGraph) do NOT interact
 * with this interface directly - they use abstract AllreduceStage/AllGatherStage
 * and the DeviceGraphExecutor handles backend selection via CollectiveContext.
 *
 * Provides a unified interface for collective operations (AllReduce, AllGather, etc.)
 * across different backends:
 * - MPI: Inter-node communication (CPU-mediated)
 * - NCCL: Intra-node NVIDIA GPU communication
 * - RCCL: Intra-node AMD GPU communication
 * - Host: Heterogeneous fallback via host memory staging
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#pragma once

#include "collective/PeerPushReduction.h"
#include "collective/RankOrderedNativeResources.h"

#include "collective/NativeCollectiveBytes.h"

#include "../backends/DeviceId.h"
#include "../backends/DeviceType.h"
#include "../config/OrchestrationConfig.h" // For CollectiveBackendType (canonical definition)
#include "DeviceGroup.h"
#include "IBufferRegistration.h"
#include "NativeCollectiveRows.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace llaminar2
{
    class PhysicalMemoryAuthority;

    class ICollectiveBackend;

    // CollectiveBackendType is now defined in OrchestrationConfig.h
    // to avoid duplicate definitions. See config/OrchestrationConfig.h.

    /**
     * @brief Collective operation types
     */
    enum class CollectiveOp
    {
        ALLREDUCE_SUM,  ///< Sum reduction across all devices
        ALLREDUCE_MAX,  ///< Max reduction across all devices
        ALLREDUCE_MIN,  ///< Min reduction across all devices
        ALLGATHER,      ///< Gather slices from all devices into full buffer
        REDUCE_SCATTER, ///< Reduce then scatter result slices
        BROADCAST       ///< Broadcast from one device to all


    };

    /**
     * @brief Data types for collective operations
     */
    enum class CollectiveDataType
    {
        FLOAT32,
        FLOAT16,
        BFLOAT16,
        INT32,
        INT8
    };

    enum class CollectiveP2POpKind
    {
        Send,
        Recv
    };

    struct CollectiveP2POp
    {
        CollectiveP2POpKind kind = CollectiveP2POpKind::Send;
        const void *send_buffer = nullptr;
        void *recv_buffer = nullptr;
        size_t count = 0;
        CollectiveDataType dtype = CollectiveDataType::INT8;
        int peer = -1;
    };

    /**
     * @brief Sideband collective operation inside a grouped backend bundle.
     *
     * These descriptors are backend-facing. Higher layers keep semantic names
     * such as LocalTPCollectiveSidebandKind, then lower them to this compact
     * representation when the sideband can be grouped with its anchor
     * collective.
     */
    enum class CollectiveSidebandOp
    {
        AllreduceSum,
        Allgather,
        Broadcast
    };

    struct CollectiveSidebandMultiOnStreamsOp
    {
        CollectiveSidebandOp kind = CollectiveSidebandOp::AllreduceSum;
        std::vector<const void *> send_buffers;
        std::vector<void *> recv_buffers;
        size_t count = 0;
        CollectiveDataType dtype = CollectiveDataType::INT32;
        int root = 0;
    };

    /**
     * @brief Completion contract for one successful single-buffer collective.
     *
     * A tensor owner must know whether it can publish a completed device write
     * immediately or must record an event on an asynchronous producer stream.
     * Encoding that distinction as a tagged receipt prevents a null stream from
     * ambiguously meaning either "synchronous" or "backend forgot to report
     * ordering."
     */
    struct CollectiveSubmissionReceipt
    {
        enum class Kind
        {
            Unknown,
            AlreadyComplete,
            DeviceStream
        };

        Kind kind = Kind::Unknown;
        void *producer_stream = nullptr;

        /**
         * @brief Describe a backend call that returned after all writes completed.
         */
        [[nodiscard]] static constexpr CollectiveSubmissionReceipt alreadyComplete() noexcept
        {
            return {Kind::AlreadyComplete, nullptr};
        }

        /**
         * @brief Describe an asynchronous write ordered on an exact GPU stream.
         *
         * Null remains representable in the receipt so this factory can remain
         * noexcept across CUDA/HIP compilation units. The consuming
         * CollectiveContext validates it and treats null as a fatal backend
         * contract violation.
         */
        [[nodiscard]] static constexpr CollectiveSubmissionReceipt onDeviceStream(
            void *stream) noexcept
        {
            return {Kind::DeviceStream, stream};
        }
    };

    /**
     * @brief Opaque authority for one host-observed background collective.
     *
     * A heterogeneous CUDA/ROCm collective cannot safely put a future memory
     * wait on each compute stream: HIP streams from independent pools may share
     * an HSA hardware queue, allowing the wait to block the transfer stream that
     * must satisfy it.  This ticket instead names one preallocated background
     * transaction.  The explicit segmented-graph boundary authenticates the
     * ticket and waits for terminal H2D events before launching its consumer.
     *
     * Tickets are bound to one backend instance and lifecycle epoch.  A ticket
     * from a shut-down or reinitialized backend therefore cannot accidentally
     * authorize a reused descriptor with the same ring index.
     */
    class CollectiveCompletionTicket final
    {
    public:
        /** @brief Completion authority encoded by this ticket. */
        enum class Authority : uint8_t
        {
            HostObservedBackgroundTransfer, ///< Host proves all terminal DMA events.
        };

        /**
         * @brief Construct a ticket for a host-observed background transfer.
         * @param owner Backend instance that owns the descriptor ring.
         * @param lifecycle_epoch Backend resource lifecycle that issued it.
         * @param generation Monotonic transaction generation in that lifecycle.
         * @param descriptor_index Preallocated descriptor-ring index.
         * @return Authenticated opaque ticket for the matching backend.
         */
        [[nodiscard]] static CollectiveCompletionTicket hostObservedBackgroundTransfer(
            const ICollectiveBackend *owner,
            uint64_t lifecycle_epoch,
            uint64_t generation,
            size_t descriptor_index) noexcept
        {
            return CollectiveCompletionTicket(
                owner,
                lifecycle_epoch,
                generation,
                descriptor_index);
        }

        /** @brief Return the completion authority represented by this ticket. */
        [[nodiscard]] constexpr Authority authority() const noexcept
        {
            return Authority::HostObservedBackgroundTransfer;
        }

        /** @brief Return the backend instance that issued the ticket. */
        [[nodiscard]] constexpr const ICollectiveBackend *owner() const noexcept
        {
            return owner_;
        }

        /** @brief Return the issuing resource-lifecycle epoch. */
        [[nodiscard]] constexpr uint64_t lifecycleEpoch() const noexcept
        {
            return lifecycle_epoch_;
        }

        /** @brief Return the monotonic transaction generation. */
        [[nodiscard]] constexpr uint64_t generation() const noexcept
        {
            return generation_;
        }

        /** @brief Return the preallocated transaction-descriptor index. */
        [[nodiscard]] constexpr size_t descriptorIndex() const noexcept
        {
            return descriptor_index_;
        }

    private:
        /** @brief Build one fully specified, non-default-constructible ticket. */
        constexpr CollectiveCompletionTicket(
            const ICollectiveBackend *owner,
            uint64_t lifecycle_epoch,
            uint64_t generation,
            size_t descriptor_index) noexcept
            : owner_(owner),
              lifecycle_epoch_(lifecycle_epoch),
              generation_(generation),
              descriptor_index_(descriptor_index)
        {
        }

        const ICollectiveBackend *owner_; ///< Issuing backend identity.
        uint64_t lifecycle_epoch_;        ///< Issuing resource lifecycle.
        uint64_t generation_;             ///< Transaction generation.
        size_t descriptor_index_;         ///< Descriptor ring location.
    };

    /**
     * @brief Convert string to CollectiveBackendType
     *
     * Note: This is a convenience wrapper. Prefer parseCollectiveBackendType()
     * from OrchestrationConfig.h for new code.
     */
    inline CollectiveBackendType parseBackendType(const std::string &s)
    {
        // Delegate to the canonical parser
        auto result = parseCollectiveBackendType(s);
        if (result)
            return *result;

        return CollectiveBackendType::AUTO;
    }

    /**
     * @brief Convert CollectiveBackendType to string
     *
     * Note: This is a convenience wrapper. Prefer collectiveBackendTypeToString()
     * from OrchestrationConfig.h for new code.
     */
    inline std::string toString(CollectiveBackendType type)
    {
        return collectiveBackendTypeToString(type);
    }

    /**
     * @brief Convert CollectiveOp to string
     */
    inline std::string toString(CollectiveOp op)
    {
        switch (op)
        {
        case CollectiveOp::ALLREDUCE_SUM:
            return "AllReduceSum";
        case CollectiveOp::ALLREDUCE_MAX:
            return "AllReduceMax";
        case CollectiveOp::ALLREDUCE_MIN:
            return "AllReduceMin";
        case CollectiveOp::ALLGATHER:
            return "AllGather";
        case CollectiveOp::REDUCE_SCATTER:
            return "ReduceScatter";
        case CollectiveOp::BROADCAST:
            return "Broadcast";
        }
        return "Unknown";
    }

    /**
     * @brief Abstract interface for collective communication backends
     *
     * Each backend implements device-specific collective operations.
     * Backends are stateful (hold communicator handles, streams, etc.)
     *
     * Lifecycle:
     * 1. Create backend instance
     * 2. Call initialize() with device group
     * 3. Call collective operations as needed
     * 4. Call shutdown() when done (or destructor handles it)
     *
     * Thread Safety:
     * - Single backend instance should be used from one thread
     * - Multiple backends (one per stream) can run concurrently
     *
     * Buffer Registration:
     * - Backends that need to track buffer locations inherit from IBufferRegistration
     * - Default implementations are provided that return success/empty for backends
     *   that don't require registration (like MPI, NCCL, RCCL)
     */
    class ICollectiveBackend : public IBufferRegistration
    {
    public:
        virtual ~ICollectiveBackend() = default;

        // =====================================================================
        // Identity
        // =====================================================================

        /// Get backend type identifier
        virtual CollectiveBackendType type() const = 0;

        /// Get human-readable backend name
        virtual std::string name() const = 0;

        // =====================================================================
        // Capability Queries
        // =====================================================================

        /**
         * @brief Check if backend supports a device type
         * @param type Device type (CPU, CUDA, ROCm, etc.)
         * @return true if backend can operate on this device type
         */
        virtual bool supportsDevice(DeviceType type) const = 0;

        /**
         * @brief Check if backend supports direct transfer between devices
         *
         * Direct transfer means no host staging required.
         * Example: NCCL supports direct CUDA↔CUDA but not CUDA↔ROCm.
         *
         * @param src Source device
         * @param dst Destination device
         * @return true if direct transfer is possible
         */
        virtual bool supportsDirectTransfer(DeviceId src, DeviceId dst) const = 0;

        /**
         * @brief Check if backend is available (library compiled in)
         * @return true if backend can be used
         */
        virtual bool isAvailable() const = 0;

        // =====================================================================
        // Lifecycle
        // =====================================================================

        /**
         * @brief Initialize backend for a device group
         *
         * Must be called before any collective operations.
         * Creates communicators, allocates resources, etc.
         *
         * @param group Device group that will participate in collectives
         * @return true on success
         */
        virtual bool initialize(const DeviceGroup &group) = 0;

        /**
         * @brief Check if backend is initialized
         */
        virtual bool isInitialized() const = 0;

        /**
         * @brief Shutdown backend, release resources
         */
        virtual void shutdown() = 0;

        /**
         * @brief Forcefully abort all pending collective operations.
         *
         * Used for error recovery when one device thread has failed and
         * others may be stuck in collective calls waiting for matching ops.
         * Default implementation does nothing. RCCL backend calls ncclCommAbort.
         *
         * After calling this, the backend is NOT usable for further collectives.
         */
        virtual void abort() {}

        /**
         * @brief Reserve temporary buffer capacity for collective operations
         *
         * Pre-allocates internal temp buffers to avoid allocation in the hot path.
         * The buffer will grow if needed but never shrink during operation.
         * Buffer is only freed during shutdown().
         *
         * Call this during initialization after model dimensions are known:
         * @code
         * size_t max_elements = max_seq_len * hidden_size;
         * size_t buffer_bytes = activationPrecisionBufferBytes(max_elements, precision);
         * backend->reserveTempBufferBytes(buffer_bytes * 1.1);  // 10% margin
         * @endcode
         *
         * @param bytes Minimum buffer capacity in bytes
         * @return true if reservation succeeded (or no-op for backends that don't need it)
         */
        virtual bool reserveTempBufferBytes(size_t bytes)
        {
            (void)bytes;
            return true;
        }

        /**
         * @brief Register compute streams for stream-level pre-sync in coordinators
         *
         * When set, RCCL/NCCL coordinators use hipEventRecord + hipStreamWaitEvent
         * instead of hipDeviceSynchronize for pre-collective synchronization,
         * eliminating host-thread stalls on the collective hot path.
         *
         * @param compute_streams One stream handle (void*) per device, in device-slot order
         */
        virtual void setComputeStreams(const std::vector<void *> &compute_streams)
        {
            (void)compute_streams;
        }

        /**
         * @brief Describe completion of the most recent single-buffer operation.
         *
         * Asynchronous GPU backends return DeviceStream with the exact stream
         * used for submission. Explicitly synchronous host-staged backends
         * return AlreadyComplete. The default Unknown receipt fails closed when
         * a GPU tensor owner attempts publication, forcing every viable backend
         * to declare its ordering semantics.
         *
         * Multi-device APIs whose completion is represented by per-device event
         * vectors publish those events through their own typed result contracts
         * and do not use this accessor.
         *
         * @param device Device whose tensor buffer was submitted.
         * @return Tagged completion receipt for the successful operation.
         */
        [[nodiscard]] virtual CollectiveSubmissionReceipt singleBufferSubmissionReceipt(
            DeviceId device) const
        {
            (void)device;
            return {};
        }

        // =====================================================================
        // Collective Operations
        // =====================================================================

        /**
         * @brief In-place AllReduce operation
         *
         * All devices contribute their buffer values, result is the reduction
         * (sum/max/min) placed back in each device's buffer.
         *
         * @param buffer Device buffer (in-place, input and output)
         * @param count Number of elements
         * @param dtype Data type of elements
         * @param op Reduction operation (SUM, MAX, MIN)
         * @return true on success
         */
        virtual bool allreduce(
            void *buffer,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op) = 0;

        /**
         * @brief AllGather operation
         *
         * Each device contributes send_count elements, receives all slices
         * concatenated into recv_buf (total size = send_count * group_size).
         *
         * @param send_buf Local slice to send
         * @param recv_buf Buffer for full gathered result
         * @param send_count Elements per device
         * @param dtype Data type
         * @return true on success
         */
        virtual bool allgather(
            const void *send_buf,
            void *recv_buf,
            size_t send_count,
            CollectiveDataType dtype) = 0;

        /**
         * @brief Variable-count AllGather operation
         *
         * Each rank may send a different amount of data. This is needed for
         * heterogeneous tensor parallelism where devices have different head counts.
         *
         * @param send_buf Local data to send
         * @param send_count Number of elements this rank sends
         * @param recv_buf Buffer to receive all data
         * @param recv_counts Array of counts per rank (size = world_size)
         * @param displacements Array of offsets in recv_buf per rank
         * @param dtype Data type
         * @return true on success
         */
        virtual bool allgatherv(
            const void *send_buf,
            size_t send_count,
            void *recv_buf,
            const std::vector<int> &recv_counts,
            const std::vector<int> &displacements,
            CollectiveDataType dtype) = 0;

        /**
         * @brief ReduceScatter operation
         *
         * Reduce across all devices, then scatter result slices.
         * Each device gets recv_count elements of the reduced result.
         *
         * @param send_buf Full buffer to reduce (size = recv_count * group_size)
         * @param recv_buf Local slice of reduced result
         * @param recv_count Elements per device in result
         * @param dtype Data type
         * @param op Reduction operation
         * @return true on success
         */
        virtual bool reduceScatter(
            const void *send_buf,
            void *recv_buf,
            size_t recv_count,
            CollectiveDataType dtype,
            CollectiveOp op) = 0;

        /**
         * @brief Broadcast from root device to all
         *
         * @param buffer Buffer (root sends, others receive)
         * @param count Number of elements
         * @param dtype Data type
         * @param root_rank Rank of broadcasting device (index in group)
         * @return true on success
         */
        virtual bool broadcast(
            void *buffer,
            size_t count,
            CollectiveDataType dtype,
            int root_rank) = 0;

        // =====================================================================
        // Point-to-Point Operations
        // =====================================================================

        /**
         * @brief Point-to-point send to a peer device
         *
         * Sends data from this device to a peer device identified by rank
         * or DeviceId. The peer must have a matching recv() call.
         *
         * @param buffer Source buffer on this device
         * @param count Number of elements to send
         * @param dtype Data type of elements
         * @param peer Target device rank to send to
         * @param tag Message tag for matching (default 0)
         * @return true on success
         */
        virtual bool send(void *buffer, size_t count, CollectiveDataType dtype,
                          int peer, int tag = 0)
        {
            (void)buffer;
            (void)count;
            (void)dtype;
            (void)peer;
            (void)tag;
            return false; // Not supported by default
        }

        /**
         * @brief Point-to-point receive from a peer device
         *
         * Receives data from a peer device. The peer must have a matching
         * send() call with the same tag.
         *
         * @param buffer Destination buffer on this device
         * @param count Number of elements to receive
         * @param dtype Data type of elements
         * @param peer Source device rank to receive from
         * @param tag Message tag for matching (default 0)
         * @return true on success
         */
        virtual bool recv(void *buffer, size_t count, CollectiveDataType dtype,
                          int peer, int tag = 0)
        {
            (void)buffer;
            (void)count;
            (void)dtype;
            (void)peer;
            (void)tag;
            return false; // Not supported by default
        }

        /**
         * @brief Bidirectional send-receive with a peer device
         *
         * Simultaneously sends data to and receives data from a peer device.
         * This is more efficient than separate send()+recv() calls as it can
         * overlap the transfers.
         *
         * @param sendbuf Buffer to send from (on this device)
         * @param recvbuf Buffer to receive into (on this device)
         * @param count Number of elements (same for both directions)
         * @param dtype Data type of elements
         * @param peer Peer device rank for exchange
         * @return true on success
         */
        virtual bool sendrecv(void *sendbuf, void *recvbuf, size_t count,
                              CollectiveDataType dtype, int peer)
        {
            (void)sendbuf;
            (void)recvbuf;
            (void)count;
            (void)dtype;
            (void)peer;
            return false; // Not supported by default
        }

        // =====================================================================
        // Async Point-to-Point Operations (Stream-Based)
        // =====================================================================
        // These methods enable pipelined transfers by issuing operations on
        // caller-provided streams. Completion is tracked by the stream rather
        // than blocking on return.

        /**
         * @brief Async send to a peer device on a specified stream
         *
         * Issues a send operation that completes asynchronously. The caller
         * must synchronize the stream or use events to determine completion.
         *
         * For NCCL/RCCL: Uses ncclSend/rcclSend on the provided stream.
         *
         * @param buffer Source buffer on this device
         * @param count Number of elements to send
         * @param dtype Data type of elements
         * @param peer Target device rank
         * @param stream GPU stream (cudaStream_t or hipStream_t cast to void*)
         * @param tag Message tag for matching (default 0)
         * @return true if operation was issued successfully
         */
        virtual bool sendAsync(void *buffer, size_t count, CollectiveDataType dtype,
                               int peer, void *stream, int tag = 0)
        {
            (void)buffer;
            (void)count;
            (void)dtype;
            (void)peer;
            (void)stream;
            (void)tag;
            return false; // Not supported by default
        }

        /**
         * @brief Async receive from a peer device on a specified stream
         *
         * Issues a receive operation that completes asynchronously. The caller
         * must synchronize the stream or use events to determine completion.
         *
         * @param buffer Destination buffer on this device
         * @param count Number of elements to receive
         * @param dtype Data type of elements
         * @param peer Source device rank
         * @param stream GPU stream (cudaStream_t or hipStream_t cast to void*)
         * @param tag Message tag for matching (default 0)
         * @return true if operation was issued successfully
         */
        virtual bool recvAsync(void *buffer, size_t count, CollectiveDataType dtype,
                               int peer, void *stream, int tag = 0)
        {
            (void)buffer;
            (void)count;
            (void)dtype;
            (void)peer;
            (void)stream;
            (void)tag;
            return false; // Not supported by default
        }

        /**
         * @brief Async bidirectional send-receive on a specified stream
         *
         * Issues both send and receive operations that complete asynchronously.
         * More efficient than separate sendAsync()+recvAsync() as they can
         * be batched in the same group call.
         *
         * @param sendbuf Buffer to send from
         * @param recvbuf Buffer to receive into
         * @param count Number of elements (same both directions)
         * @param dtype Data type of elements
         * @param peer Peer device rank
         * @param stream GPU stream for the operations
         * @return true if operations were issued successfully
         */
        virtual bool sendrecvAsync(void *sendbuf, void *recvbuf, size_t count,
                                   CollectiveDataType dtype, int peer, void *stream)
        {
            (void)sendbuf;
            (void)recvbuf;
            (void)count;
            (void)dtype;
            (void)peer;
            (void)stream;
            return false; // Not supported by default
        }

        // =====================================================================
        // Direct Device-to-Device Copy Operations
        // =====================================================================
        // These methods provide single-sided copy operations between devices,
        // unlike send()/recv() which require matched rank pairs. Useful for
        // weight streaming and buffer staging within a single process.

        /**
         * @brief Copy data between devices (same or different)
         *
         * Unlike send()/recv() which require matched rank pairs, copy() is a
         * single-sided operation that works within a single process. Uses the
         * optimal transfer mechanism for the device pair:
         * - Same CUDA device: cudaMemcpy (no-op if same pointer)
         * - Different CUDA devices: cudaMemcpyPeerAsync with P2P if available
         * - Different ROCm devices: hipMemcpyPeerAsync with P2P if available
         * - Cross-vendor (CUDA↔ROCm): HOST backend (host-staged copy)
         *
         * FAIL-FAST: Returns false if the transfer cannot be performed optimally.
         * No silent fallback to host staging - that's a performance bug.
         *
         * @param dst_ptr Destination pointer (must be valid on dst_device)
         * @param dst_device Destination device
         * @param src_ptr Source pointer (must be valid on src_device)
         * @param src_device Source device
         * @param bytes Number of bytes to copy
         * @return true on success, false if unsupported or error
         *
         * @note Synchronous - blocks until copy completes
         * @note Thread-safe with respect to other copy() calls
         */
        virtual bool copy(
            void *dst_ptr, DeviceId dst_device,
            const void *src_ptr, DeviceId src_device,
            size_t bytes)
        {
            (void)dst_ptr;
            (void)dst_device;
            (void)src_ptr;
            (void)src_device;
            (void)bytes;
            return false;
        }

        /**
         * @brief Enqueue a GPU copy on the exact source and destination streams.
         *
         * TransferEngine joins tensor producer events before submission and
         * publishes completion on these same streams afterwards. Backends must
         * not replace them with private streams or wait for GPU completion.
         * Pointers and streams must remain alive through their completion.
         *
         * @param dst_ptr Destination storage on dst_device.
         * @param dst_device Exact receiving GPU.
         * @param src_ptr Source storage on src_device.
         * @param src_device Exact sending GPU.
         * @param bytes Positive extent within both allocations.
         * @param source_stream Non-null source event-acquired stream.
         * @param destination_stream Non-null receiving stream.
         * @return True only after both endpoint submissions succeed.
         */
        virtual bool copyOnStreams(
            void *dst_ptr, DeviceId dst_device,
            const void *src_ptr, DeviceId src_device,
            size_t bytes, void *source_stream, void *destination_stream)
        {
            (void)dst_ptr;
            (void)dst_device;
            (void)src_ptr;
            (void)src_device;
            (void)bytes;
            (void)source_stream;
            (void)destination_stream;
            return false;
        }

        /**
         * @brief Check if this backend supports copy between given device pair
         *
         * Call this before copy() to check capability without attempting the operation.
         *
         * @param src_device Source device
         * @param dst_device Destination device
         * @return true if copy() will work for this device pair
         */
        virtual bool supportsCopy(DeviceId src_device, DeviceId dst_device) const
        {
            (void)src_device;
            (void)dst_device;
            return false;
        }

        // =====================================================================
        // Multi-GPU Single-Process Collective Operations
        // =====================================================================
        // These methods are for single-process scenarios managing multiple GPUs.
        // They take arrays of buffers (one per GPU) and issue the collective
        // across all GPUs using ncclGroupStart/ncclGroupEnd.
        //
        // Backends that don't support multi-GPU single-process return false.
        // NCCL and RCCL backends support these when initialized with multiple GPUs.

        /**
         * @brief Check if multi-GPU single-process mode is active
         * @return true if initialized with multiple GPUs in single process
         */
        virtual bool isMultiGpuSingleProcess() const { return false; }

        /**
         * @brief Multi-GPU AllReduce (single process)
         *
         * Each buffer[i] is on GPU i. All buffers are reduced together,
         * result placed back in each buffer (in-place).
         *
         * @param buffers Array of device buffers (one per GPU)
         * @param count Elements per buffer
         * @param dtype Data type
         * @param op Reduction operation
         * @return true on success, false if not supported
         */
        virtual bool allreduceMulti(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op)
        {
            (void)buffers;
            (void)count;
            (void)dtype;
            (void)op;
            return false; // Not supported by default
        }

        /**
         * @brief Multi-GPU AllReduce + Synchronize (single process, atomic submission)
         *
         * Executes allreduceMulti followed by synchronize as one logical backend
         * operation. Backends with coordinator threads should override this to
         * submit both steps in a single queued task, preventing interleaving
         * between the collective launch and the completion wait.
         *
         * Default implementation falls back to sequential calls.
         */
        virtual bool allreduceMultiAndSynchronize(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op)
        {
            if (!allreduceMulti(buffers, count, dtype, op))
            {
                return false;
            }
            return synchronize();
        }

        /**
         * @brief Multi-GPU AllReduce with compute stream dependency insertion (non-blocking)
         *
         * Queues the collective and inserts GPU-side stream dependencies so that
         * each device's compute stream waits for the collective result WITHOUT
         * blocking the host thread. Preferred path for pipelined execution.
         *
         * Requires compute streams registered via setComputeStreams().
         * Default implementation falls back to allreduceMultiAndSynchronize().
         */
        virtual bool allreduceMultiWithComputeDeps(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op)
        {
            return allreduceMultiAndSynchronize(buffers, count, dtype, op);
        }

        /**
         * @brief Multi-GPU AllReduce on caller-provided producer streams.
         *
         * Each buffers[i] is reduced in-place on streams[i], where streams[i]
         * is the explicit producer stream for device i. Implementations should
         * enqueue one grouped backend collective covering all participants and
         * return after launch, without synchronizing the host.
         *
         * This is the eager LocalTP path for homogeneous single-process GPU
         * domains. GPU graph capture still uses per-device on-stream collectives
         * because capture records participant-local work on each thread.
         *
         * @return true if the grouped collective was enqueued
         */
        virtual bool allreduceMultiOnStreams(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op,
            const std::vector<void *> &streams)
        {
            (void)buffers;
            (void)count;
            (void)dtype;
            (void)op;
            (void)streams;
            return false;
        }

        /**
         * @brief Whether allreduceMultiOnStreams is available.
         */
        virtual bool supportsAllreduceMultiOnStreams() const { return false; }

        /**
         * @brief Whether fused FP32->FP16->rank-ordered-sum->FP32 peer push is ready.
         */
        virtual bool supportsFusedFP32ViaFP16AllreduceMultiOnStreams() const noexcept { return false; }

        /**
         * @brief Execute fused FP32->FP16->rank-ordered-sum->FP32 across explicit streams.
         */
        virtual bool allreduceFP32ViaFP16MultiOnStreams(
            const std::vector<void *> &buffers,
            size_t count,
            const std::vector<void *> &streams,
            const std::vector<NativeCollectiveRows> &live_rows = {})
        {
            (void)buffers;
            (void)count;
            (void)streams;
            (void)live_rows;
            return false;
        }

        /**
         * @brief Execute participant-local fused FP32->FP16->rank-ordered-sum->FP32 peer push on one stream.
         */
        virtual bool allreduceFP32ViaFP16SingleDeviceOnStream(
            void *buffer,
            size_t count,
            const NativeCollectiveRows *live_rows,
            int device_idx,
            void *stream)
        {
            (void)buffer;
            (void)count;
            (void)live_rows;
            (void)device_idx;
            (void)stream;
            return false;
        }

        /**
         * @brief Submit a grouped allreduce completed by a host-observed ticket.
         *
         * This contract is reserved for explicit heterogeneous graph boundaries
         * whose background transfer cannot safely publish a future wait onto a
         * GPU compute stream. Implementations record the exact producer streams,
         * enqueue allocation-free background progress, and return immediately
         * with a ticket. The caller must pass that ticket to
         * awaitHostCompletionTicket() before any consumer is submitted.
         *
         * The default is deliberately unsupported. A backend must never map this
         * operation to a synchronous collective or an ordinary stream-ordered
         * receipt because those completion authorities are not equivalent.
         *
         * @param buffers One in-place device buffer per participant.
         * @param count Logical element count in each buffer.
         * @param dtype Shared element representation.
         * @param op Reduction operation.
         * @param streams Exact non-null producer stream per participant.
         * @return A backend-bound ticket on successful asynchronous submission;
         *         std::nullopt when unsupported or rejected.
         */
        virtual std::optional<CollectiveCompletionTicket>
        allreduceMultiOnStreamsWithHostCompletionTicket(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op,
            const std::vector<void *> &streams)
        {
            (void)buffers;
            (void)count;
            (void)dtype;
            (void)op;
            (void)streams;
            return std::nullopt;
        }

        /**
         * @brief Whether host-ticket grouped allreduce submission is available.
         */
        virtual bool supportsAllreduceMultiOnStreamsWithHostCompletionTicket() const
        {
            return false;
        }

        /**
         * @brief Observe terminal completion for a background collective ticket.
         *
         * Success means every output byte has reached its destination device and
         * the caller may publish a completed device write without recording an
         * event on an unrelated compute stream.
         *
         * @param ticket Ticket returned by this backend instance.
         * @param timeout_ms Positive bounded observation timeout in milliseconds.
         * @return true only when the authenticated transaction completed.
         */
        virtual bool awaitHostCompletionTicket(
            const CollectiveCompletionTicket &ticket,
            int timeout_ms)
        {
            (void)ticket;
            (void)timeout_ms;
            return false;
        }

        /**
         * @brief Group one anchor allreduce and compact sideband collectives.
         *
         * Implementations must enqueue the anchor allreduce and every sideband
         * descriptor inside one backend group region over the supplied streams.
         * This is the required path for MoE rebalance control traffic that is
         * intended to ride an existing LocalTP allreduce, rather than launch
         * separate rebalance-specific collectives.
         * @param live_rows Empty for a fixed anchor, otherwise one device-owned
         * prefix per participant. All entries have identical capacity and row
         * width, while their pointers belong to their respective devices. Only
         * the anchor is clipped; control sidebands retain their exact extents.
         */
        virtual bool allreduceWithSidebandsMultiOnStreams(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op,
            const std::vector<CollectiveSidebandMultiOnStreamsOp> &sidebands,
            const std::vector<void *> &streams,
            const std::vector<NativeCollectiveRows> &live_rows = {})
        {
            (void)buffers;
            (void)count;
            (void)dtype;
            (void)op;
            (void)sidebands;
            (void)streams;
            (void)live_rows;
            return false;
        }

        /**
         * @brief Whether grouped anchor+sideband bundles are available.
         */
        virtual bool supportsAllreduceWithSidebandsMultiOnStreams() const { return false; }

        /**
         * @brief Group compact sideband collectives across explicit device streams.
         *
         * Unlike allreduceWithSidebandsMultiOnStreams(), this operation has no
         * synthetic activation allreduce anchor. It is intended for compact
         * device-resident publication edges, such as publishing one mirrored MTP
         * verifier outcome to every LocalTP participant. Implementations must
         * enqueue every sideband and every participant inside one NCCL/RCCL group
         * and return immediately after launch. They must not synchronize a stream,
         * wait for device completion on the host, or allocate temporary storage.
         *
         * @param sidebands Backend-ready operations containing one buffer address
         *        per participant.
         * @param streams Exact producer/consumer stream for each participant.
         * @return true only when the complete grouped bundle was enqueued.
         */
        virtual bool collectiveSidebandsMultiOnStreams(
            const std::vector<CollectiveSidebandMultiOnStreamsOp> &sidebands,
            const std::vector<void *> &streams)
        {
            (void)sidebands;
            (void)streams;
            return false;
        }

        /**
         * @brief Whether anchor-free grouped sideband publication is available.
         */
        virtual bool supportsCollectiveSidebandsMultiOnStreams() const { return false; }

        /**
         * @brief Per-device non-blocking allreduce (barrier-free)
         *
         * Called independently by each device thread. RCCL/NCCL internally
         * matches calls across devices. Host returns immediately.
         *
         * Sets up compute→collective and collective→compute stream deps.
         * Requires compute streams registered via setComputeStreams().
         *
         * @param buffer In-place buffer on device_idx's GPU
         * @param count Elements
         * @param dtype Data type
         * @param op Reduction operation
         * @param device_idx Device index (0 to num_gpus-1)
         * @return true on success, false if not supported
         */
        virtual bool allreduceSingleDeviceAsync(
            void *buffer, size_t count,
            CollectiveDataType dtype, CollectiveOp op,
            int device_idx)
        {
            (void)buffer;
            (void)count;
            (void)dtype;
            (void)op;
            (void)device_idx;
            return false; // Not supported by default
        }

        /**
         * @brief Per-device allreduce on a caller-provided stream (graph-capturable)
         *
         * Like allreduceSingleDeviceAsync() but issues the collective directly on
         * the caller's stream instead of the backend's internal collective stream.
         * This makes the operation compatible with GPU graph capture — the collective
         * kernel is recorded into the graph being captured on `stream`.
         *
         * No cross-stream event synchronization is performed. Stream ordering
         * provides dependency management (prior work → allreduce → subsequent work).
         *
         * @param buffer In-place buffer on device_idx's GPU
         * @param count Elements
         * @param dtype Data type
         * @param op Reduction operation
         * @param device_idx Device index (0 to num_gpus-1)
         * @param stream GPU stream (hipStream_t/cudaStream_t cast to void*)
         * @return true on success, false if not supported
         */
        virtual bool allreduceSingleDeviceOnStream(
            void *buffer, size_t count,
            CollectiveDataType dtype, CollectiveOp op,
            int device_idx, void *stream)
        {
            (void)buffer;
            (void)count;
            (void)dtype;
            (void)op;
            (void)device_idx;
            (void)stream;
            return false; // Not supported by default
        }

        /**
         * @brief Whether participant-local on-stream allreduce is available.
         */
        virtual bool supportsAllreduceSingleDeviceOnStream() const { return false; }

        /**
         * @brief Whether this backend can publish bounded host-observed stream tickets.
         *
         * The capability exists for heterogeneous graph lifecycle boundaries,
         * where CUDA and ROCm cannot participate in one native device
         * collective.  It is deliberately not a collective-data fallback and
         * must never be used during ordinary captured replay.
         *
         * @return true only when one persistent ticket exists per participant.
         */
        virtual bool supportsGraphCaptureLifecycleTickets() const { return false; }

        /**
         * @brief Record one persistent graph-lifecycle ticket on an exact stream.
         *
         * The successful call publishes an event after all work previously
         * queued on @p stream.  No host wait, allocation, transfer, or default
         * stream substitution is permitted.  LocalTP coordinates every
         * participant into the same named generation before calling this
         * method.
         *
         * @param device_idx Participant slot in the backend's DeviceGroup.
         * @param stream Exact non-null CUDA/HIP stream approaching capture.
         * @return true when event publication was accepted by the device runtime.
         */
        virtual bool recordGraphCaptureLifecycleTicket(
            int device_idx,
            void *stream)
        {
            (void)device_idx;
            (void)stream;
            return false;
        }

        /**
         * @brief Observe one graph-lifecycle ticket with a bounded nonblocking poll.
         *
         * Implementations repeatedly query only the participant's persistent
         * event.  They must not synchronize a stream/device or stage device
         * state through host memory.  This host ownership transition is legal
         * only while materializing a heterogeneous captured segment; steady
         * state graph replay never invokes it.
         *
         * @param device_idx Participant slot whose event was recorded.
         * @param timeout_ms Maximum observation interval; zero means unbounded.
         * @return true only after the exact recorded stream point completed.
         */
        virtual bool awaitGraphCaptureLifecycleTicket(
            int device_idx,
            int timeout_ms)
        {
            (void)device_idx;
            (void)timeout_ms;
            return false;
        }

        /**
         * @brief Per-device rooted reduction on a caller-provided stream.
         *
         * Every participant contributes @p count elements. Only @p root owns
         * the reduced result in @p recv_buf. Implementations must enqueue the
         * collective directly on @p stream so the operation remains compatible
         * with participant-local GPU graph capture. No allocation, transfer,
         * host rendezvous, or completion synchronization is permitted.
         *
         * @param send_buf Participant-local device input.
         * @param recv_buf Root result buffer; ignored by non-root transports.
         * @param count Number of elements contributed by every participant.
         * @param dtype Collective element type.
         * @param op Reduction operation.
         * @param root Communicator-local root participant index.
         * @param device_idx Calling participant index.
         * @param stream Exact non-null CUDA/HIP stream.
         * @return true when the backend accepted the asynchronous operation.
         */
        virtual bool reduceSingleDeviceOnStream(
            const void *send_buf,
            void *recv_buf,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op,
            int root,
            int device_idx,
            void *stream)
        {
            (void)send_buf;
            (void)recv_buf;
            (void)count;
            (void)dtype;
            (void)op;
            (void)root;
            (void)device_idx;
            (void)stream;
            return false;
        }

        /** @brief Whether graph-capturable participant-local reduce is implemented. */
        virtual bool supportsReduceSingleDeviceOnStream() const { return false; }

        /**
         * @brief Per-device all-gather on a caller-provided stream (graph-capturable)
         *
         * Like allreduceSingleDeviceOnStream(), this records the collective
         * directly onto the caller's explicit GPU stream. Each participant calls
         * independently with its own send/recv buffers; the NCCL/RCCL backend
         * matches the collective across devices. No host-side stream sync or
         * completion wait is performed.
         *
         * @param send_buf Local contribution on device_idx.
         * @param recv_buf Full receive buffer on device_idx.
         * @param send_count Elements contributed by each participant.
         * @param dtype Element type.
         * @param device_idx Device index (0 to num_gpus-1).
         * @param stream GPU stream (cudaStream_t/hipStream_t cast to void*).
         * @return true on success, false if not supported.
         */
        virtual bool allgatherSingleDeviceOnStream(
            const void *send_buf,
            void *recv_buf,
            size_t send_count,
            CollectiveDataType dtype,
            int device_idx,
            void *stream)
        {
            (void)send_buf;
            (void)recv_buf;
            (void)send_count;
            (void)dtype;
            (void)device_idx;
            (void)stream;
            return false; // Not supported by default
        }

        /**
         * @brief Whether allgatherSingleDeviceOnStream is implemented for the
         * current backend instance.
         */
        virtual bool supportsAllgatherSingleDeviceOnStream() const { return false; }

        /**
         * @brief Enqueue native sum/reduce-scatter on one participant's exact stream.
         *
         * Calls from all participants must name the same receive count, type
         * and collective position. The output is a communicator-indexed block
         * of the reduced rank-major input. There is no host rendezvous, copy,
         * allocation, precision conversion or completion wait in this API.
         * @param send_buf Read-only input with nranks*receive_count elements.
         * @param recv_buf Disjoint device output with receive_count elements.
         * @param receive_count Number of result elements per participant.
         * @param dtype Explicit native reduction type.
         * @param device_idx Index in the native communicator, not GPU ordinal.
         * @param stream Exact non-null CUDA/HIP producer and consumer stream.
         * @return False when unsupported or enqueue fails; never emulates the operation.
         */
        virtual bool reduceScatterSingleDeviceOnStream(
            const void *send_buf, void *recv_buf, size_t receive_count,
            CollectiveDataType dtype, int device_idx, void *stream)
        {
            (void)send_buf; (void)recv_buf; (void)receive_count;
            (void)dtype; (void)device_idx; (void)stream;
            return false;
        }

        /** @brief Signal the original completed-family communicator abort words without reclaiming it.
         * @return Whether every original participant received the absorbing signal.
         * Native graph/event owners still require terminal proof before definition and communicator retirement.
         */
        virtual bool signalNativeCompletionAbort() { return false; }

        /** @brief Borrow immutable original native completion provenance during cold preparation.
         * @param participant Original local communicator coordinate.
         * @return Unbound only for unsupported/uninitialized backend; callers must reject it.
         * No device state is read and no native operation/allocation is issued.
         */
        virtual NativeCompletionAuthority nativeCompletionAuthority(int participant)
        { (void)participant; return {}; }

        /**
         * @brief Record original fixed/prefix/slice bytes on a native rooted stream.
         * @param send Original root source bank (unused contribution on receivers).
         * @param receive Original participant-local destination bank.
         * @param bytes Borrowed original communication metadata and admitted bounds.
         * @param root Original communicator coordinate, never a device ordinal.
         * @param participant Calling original communicator coordinate.
         * @param stream Exact original producer/consumer stream.
         * @return Caller-owned native enqueue outcome, with no shared diagnostic, host count read or fallback.
         */
        virtual NativeCollectiveEnqueueResult nativeBroadcastBytesOnStream(const void* send, void* receive,
            const NativeCollectiveBytes& bytes, int root, int participant, void* stream)
        {
            (void)send; (void)receive; (void)bytes; (void)root; (void)participant; (void)stream;
            return NativeCollectiveEnqueueResult::failure("Original backend does not support native byte Broadcast");
        }

        /** @return Cold original-communicator resource quotes; empty for unselected policy. */
        virtual std::vector<RankOrderedNativeResources> rankOrderedResources() const { return {}; }
        /** @return Whether the bound communicator owns a native direct-push quote, without copying its BOM. */
        virtual bool hasRankOrderedPeerPush() const noexcept { return false; }
        /** @return Live inline PeerPush channel capacity admitted by the bound communicator (0 when inactive). */
        virtual std::size_t inlinePeerPushChannels() const noexcept { return 0u; }

        /** @brief Admit and prepare original native peer edges before graph capture.
         * @param memory Original rank PMA; every native owner remains reserved through retirement.
         * @return Success only for a complete supported native preparation.
         */
        virtual bool prepareRankOrderedResources(const std::shared_ptr<PhysicalMemoryAuthority> &memory)
        { (void)memory; return false; }

        /** @brief Publish the canonical ascending-rank FP32 sum in one native operation.
         * @param send Original local contribution, possibly identical to output.
         * @param banks Persistent arena bank per original rank.
         * @param output Participant-local FP32 result bank.
         * @param rows Original device live prefix or fixed complete rows.
         * @param participant Original communicator coordinate.
         * @param stream Exact producer/consumer stream; never a default stream.
         * @return Enqueue success; missing preparation or unsupported transport fails.
         */
        virtual bool rankOrderedFP32OnStream(const void *send, void *banks, void *output,
            const NativeCollectiveRows &rows, int participant, void *stream)
        { (void)send; (void)banks; (void)output; (void)rows; (void)participant; (void)stream; return false; }

        /**
         * @brief Submit equal-prefix rows without communicating inactive capacity.
         * @param operation Native gather, allreduce or reduce-scatter semantics.
         * @param send Read-only source; only allreduce may alias the receive bank.
         * @param receive Result bank, using the original capacity-sized rank strides.
         * @param rows Immutable row geometry and borrowed device count authority.
         * @param dtype Exact scalar/wire type; no implicit precision conversion.
         * @param reduction SUM/MIN/MAX for reductions; ALLGATHER for a byte gather.
         * @param participant Communicator coordinate, not physical device ordinal.
         * @param stream Exact non-null producer/consumer stream.
         * @param payload_bytes Optional persistent device-only diagnostic counter.
         * @return Enqueue success; unsupported backends fail, never send capacity instead.
         *
         * All participants publish the same live row prefix before this native
         * batch. Counts are device operands, not host scheduling decisions.
         * The optional counter observes native useful sends, not PCIe framing.
         */
        virtual bool nativeRowsOnStream(
            NativeRowCollective operation, const void *send, void *receive,
            const NativeCollectiveRows &rows, CollectiveDataType dtype,
            CollectiveOp reduction, int participant, void *stream,
            unsigned long long *payload_bytes = nullptr)
        {
            (void)operation; (void)send; (void)receive; (void)rows; (void)dtype;
            (void)reduction; (void)participant; (void)stream; (void)payload_bytes;
            return false;
        }

        /**
         * @brief Per-device broadcast on a caller-provided stream (graph-capturable).
         *
         * Each participant calls independently with its own send/recv buffers.
         * The root participant provides the source bytes in send_buf; non-root
         * participants may pass recv_buf for send_buf because NCCL/RCCL ignore
         * non-root send buffers. The result is written to recv_buf on every
         * participant. No host-side synchronization is performed.
         *
         * @param send_buf Source buffer on root, ignored on non-root.
         * @param recv_buf Receive buffer on every participant.
         * @param count Elements to broadcast.
         * @param dtype Element type.
         * @param root Root participant index.
         * @param device_idx Device index (0 to num_gpus-1).
         * @param stream GPU stream (cudaStream_t/hipStream_t cast to void*).
         * @return true on success, false if unsupported.
         */
        virtual bool broadcastSingleDeviceOnStream(
            const void *send_buf,
            void *recv_buf,
            size_t count,
            CollectiveDataType dtype,
            int root,
            int device_idx,
            void *stream)
        {
            (void)send_buf;
            (void)recv_buf;
            (void)count;
            (void)dtype;
            (void)root;
            (void)device_idx;
            (void)stream;
            return false;
        }

        /**
         * @brief Whether broadcastSingleDeviceOnStream is implemented.
         */
        virtual bool supportsBroadcastSingleDeviceOnStream() const { return false; }

        /**
         * @brief Execute participant-local fused FP32->FP16->FP32 peer-push broadcast on one stream.
         *
         * Both root (even in-place) and non-root participants receive the identical
         * widened `FP32(FP16(x))` bit pattern without separate scratch staging.
         */
        virtual bool broadcastFP32ViaFP16SingleDeviceOnStream(
            const void *send_buf,
            void *recv_buf,
            size_t count,
            int root,
            int device_idx,
            void *stream)
        {
            (void)send_buf;
            (void)recv_buf;
            (void)count;
            (void)root;
            (void)device_idx;
            (void)stream;
            return false;
        }

        /**
         * @brief Whether fused FP32->FP16->FP32 direct-P2P broadcast is ready on this communicator.
         */
        virtual bool supportsFusedFP32ViaFP16BroadcastSingleDeviceOnStream() const noexcept { return false; }

        /** @brief Whether row-sharded PeerPush collectives (RS/AG/LastRow) are ready on this communicator. */
        virtual bool supportsPeerPushRowShardedSingleDeviceOnStream() const noexcept { return false; }

        /** @brief Export the immutable PeerPush binding for fused in-megakernel SP-HC collectives. */
        virtual bool exportPeerPushBinding(int /*device_idx*/, struct PeerPushBinding & /*out_binding*/) const noexcept
        {
            return false;
        }

        /** @copydoc ILocalTPContext::announcePeerBank */
        virtual bool announcePeerBank(int /*device_idx*/, std::uint16_t * /*bank*/) { return false; }

        /** @brief Enqueue rank-ordered FP32 or FP32-via-FP16 row-sharded ReduceScatter on one stream. */
        virtual bool peerPushReduceScatterRowsSingleDeviceOnStream(
            const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
            std::size_t rows, std::size_t columns, bool via_fp16,
            int device_idx, void *stream,
            unsigned long long *payload_bytes = nullptr,
            unsigned long long *metadata_bytes = nullptr)
        {
            (void)send_buf; (void)recv_buf; (void)live_rows; (void)rows; (void)columns;
            (void)via_fp16; (void)device_idx; (void)stream; (void)payload_bytes; (void)metadata_bytes;
            return false;
        }

        /** @brief Enqueue bit-exact uint32 contiguous row-sharded AllGather on one stream. */
        virtual bool peerPushAllGatherRowsFP32SingleDeviceOnStream(
            const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
            std::size_t rows, std::size_t columns,
            int device_idx, void *stream,
            unsigned long long *payload_bytes = nullptr,
            unsigned long long *metadata_bytes = nullptr)
        {
            (void)send_buf; (void)recv_buf; (void)live_rows; (void)rows; (void)columns;
            (void)device_idx; (void)stream; (void)payload_bytes; (void)metadata_bytes;
            return false;
        }

        /** @brief Enqueue bit-exact dynamic-owner broadcast of global row `(live - 1)` on one stream. */
        virtual bool peerPushBroadcastLastRowFP32SingleDeviceOnStream(
            const float *trunk_shard, float *trunk_row0, std::size_t trunk_cols,
            const float *gates_shard, float *gates_row0, std::size_t gate_cols,
            const std::int32_t *live_rows, std::size_t rows,
            int device_idx, void *stream,
            unsigned long long *payload_bytes = nullptr,
            unsigned long long *metadata_bytes = nullptr)
        {
            (void)trunk_shard; (void)trunk_row0; (void)trunk_cols; (void)gates_shard;
            (void)gates_row0; (void)gate_cols; (void)live_rows; (void)rows;
            (void)device_idx; (void)stream; (void)payload_bytes; (void)metadata_bytes;
            return false;
        }

        /**
         * @brief Broadcast up to 8 small 32-bit fields in one direct-P2P kernel launch.
         *
         * Only called when supportsPackedBroadcastSingleDeviceOnStream() is true.
         * Failure is fatal (no fallback to NCCL/RCCL).
         */
        virtual bool broadcastPackedSingleDeviceOnStream(
            const PeerPushPackedBroadcastPacket &packet,
            int root,
            int device_idx,
            void *stream)
        {
            (void)packet;
            (void)root;
            (void)device_idx;
            (void)stream;
            return false;
        }

        /**
         * @brief Whether direct-P2P packed multi-field broadcast is ready on this communicator.
         */
        virtual bool supportsPackedBroadcastSingleDeviceOnStream() const { return false; }

        /**
         * @brief Per-device grouped P2P send/recv on a caller-provided stream.
         *
         * Each participant records the send and recv operations that involve
         * its device. Matching peer participants record the complementary
         * operations in their own per-device graph. NCCL/RCCL choose the
         * transport path; callers must not special-case peer copies here.
         */
        virtual bool groupedP2PSingleDeviceOnStream(
            const std::vector<CollectiveP2POp> &ops,
            int device_idx,
            void *stream)
        {
            (void)ops;
            (void)device_idx;
            (void)stream;
            return false;
        }

        /**
         * @brief Whether groupedP2PSingleDeviceOnStream is implemented.
         */
        virtual bool supportsGroupedP2PSingleDeviceOnStream() const { return false; }

        /**
         * @brief Multi-GPU Broadcast on caller-provided producer streams.
         *
         * Enqueues one grouped backend broadcast over streams[i]. This is the
         * eager counterpart to broadcastSingleDeviceOnStream().
         */
        virtual bool broadcastMultiOnStreams(
            const std::vector<const void *> &send_bufs,
            const std::vector<void *> &recv_bufs,
            size_t count,
            CollectiveDataType dtype,
            int root,
            const std::vector<void *> &streams)
        {
            (void)send_bufs;
            (void)recv_bufs;
            (void)count;
            (void)dtype;
            (void)root;
            (void)streams;
            return false;
        }

        /**
         * @brief Whether broadcastMultiOnStreams is available.
         */
        virtual bool supportsBroadcastMultiOnStreams() const { return false; }

        /**
         * @brief Multi-GPU AllGather (single process)
         *
         * Each send_bufs[i] on GPU i contributes send_count elements.
         * Each recv_bufs[i] receives all data (size = send_count * num_gpus).
         *
         * @param send_bufs Array of send buffers (one per GPU)
         * @param recv_bufs Array of receive buffers (one per GPU)
         * @param send_count Elements per GPU to send
         * @param dtype Data type
         * @return true on success, false if not supported
         */
        virtual bool allgatherMulti(
            const std::vector<const void *> &send_bufs,
            const std::vector<void *> &recv_bufs,
            size_t send_count,
            CollectiveDataType dtype)
        {
            (void)send_bufs;
            (void)recv_bufs;
            (void)send_count;
            (void)dtype;
            return false; // Not supported by default
        }

        /**
         * @brief Multi-GPU AllGather with compute stream dependency insertion.
         *
         * Queues the allgather and makes each registered compute stream wait for
         * the collective completion event before subsequent kernels consume the
         * receive buffers. NCCL/RCCL override this with GPU-side event waits.
         * Backends without event handoff fall back to a conservative synchronize.
         */
        virtual bool allgatherMultiWithComputeDeps(
            const std::vector<const void *> &send_bufs,
            const std::vector<void *> &recv_bufs,
            size_t send_count,
            CollectiveDataType dtype)
        {
            if (!allgatherMulti(send_bufs, recv_bufs, send_count, dtype))
                return false;
            return synchronize();
        }

        /**
         * @brief Multi-GPU Broadcast (single process)
         *
         * Root GPU's buffer is broadcast to all other GPUs' buffers.
         *
         * @param buffers Array of buffers (one per GPU)
         * @param count Elements to broadcast
         * @param dtype Data type
         * @param root GPU index (0 to num_gpus-1) that broadcasts
         * @return true on success, false if not supported
         */
        virtual bool broadcastMulti(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            int root)
        {
            (void)buffers;
            (void)count;
            (void)dtype;
            (void)root;
            return false; // Not supported by default
        }

        /**
         * @brief Multi-GPU Reduce (single process)
         *
         * Reduces data from all GPU buffers to the root GPU's buffer.
         * Unlike AllReduce, only the root receives the final result.
         *
         * This is used for intra-domain reduction in heterogeneous collectives
         * where we want to reduce all CUDA buffers to cuda:0 or all ROCm
         * buffers to rocm:0 before cross-domain bridge transfer.
         *
         * @param buffers Array of device buffers (one per GPU)
         * @param count Elements per buffer
         * @param dtype Data type
         * @param op Reduction operation
         * @param root GPU index (0 to num_gpus-1) that receives the result
         * @return true on success, false if not supported
         */
        virtual bool reduceMulti(
            const std::vector<void *> &buffers,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op,
            int root)
        {
            (void)buffers;
            (void)count;
            (void)dtype;
            (void)op;
            (void)root;
            return false; // Not supported by default
        }

        /**
         * @brief Multi-GPU Reduce-Scatter (single process)
         *
         * Reduces data from all GPU send_buffers and scatters the result.
         * Each recv_buffers[i] receives recv_count elements (1/N of the full tensor).
         *
         * After this operation:
         * - recv_buffers[0] has sum of elements [0..recv_count-1] from all GPUs
         * - recv_buffers[1] has sum of elements [recv_count..2*recv_count-1] from all GPUs
         * - etc.
         *
         * This is used for bandwidth-efficient allreduce patterns where
         * reduce-scatter + allgather can reduce cross-domain traffic.
         *
         * @param send_buffers Array of send buffers (one per GPU, full tensor)
         * @param recv_buffers Array of receive buffers (one per GPU, 1/N of tensor)
         * @param recv_count Elements each GPU receives (total_count / num_gpus)
         * @param dtype Data type
         * @param op Reduction operation
         * @return true on success, false if not supported
         */
        virtual bool reduceScatterMulti(
            const std::vector<const void *> &send_buffers,
            const std::vector<void *> &recv_buffers,
            size_t recv_count,
            CollectiveDataType dtype,
            CollectiveOp op)
        {
            (void)send_buffers;
            (void)recv_buffers;
            (void)recv_count;
            (void)dtype;
            (void)op;
            return false; // Not supported by default
        }

        /**
         * @brief Multi-GPU Point-to-Point Send/Recv (single process)
         *
         * Coordinates a P2P transfer between two GPUs in single-process multi-GPU mode.
         * This is necessary because NCCL/RCCL require BOTH endpoints to participate
         * simultaneously within a single ncclGroupStart/ncclGroupEnd block.
         *
         * In single-process multi-GPU mode, we control all GPUs and must issue
         * both the send (from src_gpu) and recv (to dst_gpu) within one group.
         *
         * @param src_buffer Buffer on source GPU to send from
         * @param dst_buffer Buffer on destination GPU to receive into
         * @param count Number of elements to transfer
         * @param dtype Data type of elements
         * @param src_gpu Source GPU index (0 to num_gpus-1)
         * @param dst_gpu Destination GPU index (0 to num_gpus-1)
         * @return true on success, false if not supported
         *
         * @note For NCCL/RCCL this issues ncclSend on src_gpu's comm and ncclRecv
         *       on dst_gpu's comm within a single group operation.
         */
        virtual bool sendrecvMulti(
            void *src_buffer,
            void *dst_buffer,
            size_t count,
            CollectiveDataType dtype,
            int src_gpu,
            int dst_gpu)
        {
            (void)src_buffer;
            (void)dst_buffer;
            (void)count;
            (void)dtype;
            (void)src_gpu;
            (void)dst_gpu;
            return false; // Not supported by default
        }

        // =====================================================================
        // Registered Buffer Operations
        // =====================================================================

        /**
         * @brief In-place AllReduce using registered buffers
         *
         * Uses pre-registered buffer locations instead of explicit pointers.
         *
         * If the backend doesn't require buffer registration, this falls back
         * to the regular allreduce() using the registered buffer pointer.
         *
         * @param collective_id Identifier matching previous registerBuffer() calls
         * @param count Number of elements
         * @param dtype Data type of elements
         * @param op Reduction operation (SUM, MAX, MIN)
         * @return true on success, false if collective_id not found or operation fails
         */
        virtual bool allreduceRegistered(
            const std::string &collective_id,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op)
        {
            // Default implementation: not supported for base backends
            (void)collective_id;
            (void)count;
            (void)dtype;
            (void)op;
            return false;
        }

        // =====================================================================
        // Synchronization
        // =====================================================================

        /**
         * @brief Wait for all pending operations to complete
         * @return true on success
         */
        virtual bool synchronize() = 0;

        // =====================================================================
        // Diagnostics
        // =====================================================================

        /**
         * @brief Get last error message (if any)
         */
        virtual std::string lastError() const { return ""; }

        // =====================================================================
        // IBufferRegistration Default Implementations
        // =====================================================================
        // Most backends (MPI, NCCL, RCCL) don't need buffer registration.
        // These defaults allow them to work without implementing the interface.

        /**
         * @brief Register a buffer (default: always succeeds, no-op)
         */
        bool registerBuffer(const std::string & /*collective_id*/,
                            DeviceId /*device*/,
                            void * /*buffer*/,
                            size_t /*size*/) override
        {
            return true; // No-op success for backends that don't need registration
        }

        /**
         * @brief Unregister a buffer (default: no-op)
         */
        void unregisterBuffer(const std::string & /*collective_id*/,
                              DeviceId /*device*/) override
        {
            // No-op for backends that don't track buffers
        }

        /**
         * @brief Get buffer info (default: not found)
         */
        std::optional<RegisteredBuffer> getBuffer(const std::string & /*collective_id*/,
                                                  DeviceId /*device*/) const override
        {
            return std::nullopt; // No registration info available
        }

        /**
         * @brief Check if registration is required (default: false)
         */
        bool requiresBufferRegistration() const override
        {
            return false; // Most backends don't need registration
        }
        /** @brief Enqueue only an actual original peer edge; unrelated members contribute nothing.
         * @param payload Original local bank. @param bytes Original count/slice binding.
         * @param edge Exact immutable source/consumer coordinates. @param participant Calling coordinate.
         * @param stream Exact endpoint stream. @return Caller-owned enqueue outcome, without alternate routes. */
        virtual NativeCollectiveEnqueueResult nativeTransferBytesOnStream(void* payload,const NativeCollectiveBytes& bytes,
            NativeByteEdge edge,int participant,void* stream) {
            (void)payload;(void)bytes;(void)edge;(void)participant;(void)stream;
            return NativeCollectiveEnqueueResult::failure("Original backend does not implement addressed completed bytes");
        }


    };

    /**
     * @brief Factory for creating collective backends
     */
    class CollectiveBackendFactory
    {
    public:
        /**
         * @brief Create a backend of the specified type
         * @param type Backend type
         * @return Backend instance, or nullptr if type not available
         */
        static std::unique_ptr<ICollectiveBackend> create(CollectiveBackendType type);

        /**
         * @brief Check if a backend type is available
         */
        static bool isAvailable(CollectiveBackendType type);

        /**
         * @brief Get list of available backend types
         */
        static std::vector<CollectiveBackendType> availableBackends();
    };

} // namespace llaminar2

// Hash specialization for CollectiveBackendType (for std::unordered_map)
namespace std
{
    template <>
    struct hash<llaminar2::CollectiveBackendType>
    {
        size_t operator()(const llaminar2::CollectiveBackendType &type) const noexcept
        {
            return std::hash<int>{}(static_cast<int>(type));
        }
    };
} // namespace std
