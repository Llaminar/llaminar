/**
 * @file ITPContext.h
 * @brief Base interface for tensor parallelism contexts
 *
 * ITPContext provides a common interface for all TP scopes:
 *
 * - **LOCAL**:      Intra-rank, multi-device. All participants are devices owned
 *                   by a single MPI rank. Uses NVLink, HOST, or intra-process
 *                   NCCL/RCCL. Lowest latency, highest bandwidth.
 *
 * - **NODE_LOCAL**: Cross-rank, same physical machine. Participants are MPI ranks
 *                   on the same node, communicating via UPI, shared memory, or
 *                   cross-process NCCL. Medium latency, high bandwidth.
 *
 * - **GLOBAL**:     Cross-node, cross-rank. Participants span physical machines,
 *                   communicating via MPI over InfiniBand or Ethernet.
 *                   Highest latency, lowest bandwidth.
 *
 * A nested PP+TP topology might combine all three:
 *
 *   NodeLocalPipelineParallel(
 *       LocalTP(0:cuda:0, 0:cuda:1, 0:cuda:2, 0:cuda:3),
 *       LocalTP(1:cuda:0, 1:cuda:1, 1:cuda:2, 1:cuda:3),
 *       NodeTP(0:cpu, 1:cpu)
 *   )
 *
 * This interface enables stages like TPAllreduceStage to work with any scope
 * without code changes — the scope only matters for backend selection and
 * scope-specific setup (e.g., buffer registration for LOCAL TP).
 *
 * @author David Sanftenberg
 * @date February 2026
 */

#pragma once

#include <stdexcept>
#include <string>
#include "config/OrchestrationConfig.h" // For CollectiveBackendType

namespace llaminar2
{

    // Forward declarations
    class TensorBase;

    // TPScope is defined in config/OrchestrationConfig.h (included above):
    //   LOCAL, NODE_LOCAL, GLOBAL, AUTO, HYBRID

    /**
     * @brief Base interface for tensor parallelism contexts
     *
     * Provides the minimal common interface shared by all TP context scopes:
     * - ILocalTPContext (LOCAL scope)
     * - INodeTPContext (NODE_LOCAL scope)
     * - IGlobalTPContext (GLOBAL scope)
     *
     * Thread safety: All implementations must be thread-safe for collective operations.
     */
    class ITPContext
    {
    public:
        virtual ~ITPContext() = default;

        // =========================================================================
        // Identity & Configuration
        // =========================================================================

        /**
         * @brief Get the scope of this TP context
         *
         * @return TPScope indicating LOCAL, NODE_LOCAL, or GLOBAL
         */
        virtual TPScope scope() const = 0;

        /**
         * @brief Check if this is a LOCAL TP context (intra-rank)
         *
         * Convenience method. Equivalent to scope() == TPScope::RANK_LOCAL.
         * Code needing LOCAL TP-specific features (BAR registration, device lists)
         * should check this before static_cast<ILocalTPContext*>.
         */
        bool isLocal() const { return scope() == TPScope::RANK_LOCAL; }

        /**
         * @brief Check if this is a NODE_LOCAL TP context (cross-rank, same node)
         *
         * Convenience method. Equivalent to scope() == TPScope::NODE_LOCAL.
         */
        bool isNodeLocal() const { return scope() == TPScope::NODE_LOCAL; }

        /**
         * @brief Check if this is a GLOBAL TP context (cross-node)
         *
         * Convenience method. Equivalent to scope() == TPScope::GLOBAL.
         */
        bool isGlobal() const { return scope() == TPScope::GLOBAL; }

        /**
         * @brief Get number of participants in this TP domain
         *
         * For LOCAL TP: number of devices within the rank
         * For NODE_LOCAL TP: number of MPI ranks on the same node
         * For GLOBAL TP: number of MPI ranks in the domain
         *
         * @return TP degree (>= 1)
         */
        virtual int degree() const = 0;

        /**
         * @brief Get this participant's index within the domain
         *
         * For LOCAL TP: device index (0 to degree-1)
         * For NODE_LOCAL TP: rank-in-domain on the node (0 to degree-1)
         * For GLOBAL TP: rank-in-domain (0 to degree-1)
         *
         * Used for sharding calculations and collective operations.
         *
         * @return Index in range [0, degree())
         */
        virtual int myIndex() const = 0;

        /**
         * @brief Get the collective backend type used by this context
         *
         * For LOCAL TP: Returns NCCL, RCCL, HOST, etc.
         * For NODE_LOCAL TP: Returns NCCL, MPI, HOST, etc.
         * For GLOBAL TP: Returns MPI, UPI, etc.
         *
         * @return CollectiveBackendType enum value
         */
        virtual CollectiveBackendType backend() const = 0;

        // =========================================================================
        // Core Collective Operations
        // =========================================================================

        /**
         * @brief All-reduce sum across all participants (in-place)
         *
         * Performs element-wise sum reduction, leaving the same result on all participants.
         * This is the core operation after row-parallel GEMM (e.g., Wo projection, FFN down).
         *
         * @param tensor Tensor to all-reduce (modified in-place, must be same size on all participants)
         * @return true on success, false on error
         */
        virtual bool allreduce(TensorBase *tensor) = 0;

        /**
         * @brief All-reduce sum with stage name and count (in-place)
         *
         * Extended version with stage name and partial reduction support.
         * The count allows reducing a subset of elements (useful for decode phase).
         *
         * Default implementation delegates to allreduce(tensor) ignoring extra params.
         *
         * @param tensor Tensor to all-reduce (modified in-place)
         * @param stage_name Stage identifier for tensor lookup
         * @param count Elements to reduce (0 = use tensor->numel())
         * @return true on success, false on error
         */
        virtual bool allreduce(TensorBase *tensor, const std::string &stage_name, size_t count = 0)
        {
            (void)stage_name;
            (void)count;
            // Default: delegate to simple allreduce, ignore stage_name/count
            return allreduce(tensor);
        }

        /**
         * @brief In-place FP32 sum all-reduce on a pre-resolved host float buffer.
         * @param data Host-resident float buffer modified in-place across all participants.
         * @param count Live float elements to reduce.
         * @return True on success; false if unsupported or failed.
         */
        virtual bool allreduceFloats(float *data, size_t count)
        {
            (void)data;
            (void)count;
            return false;
        }

        /**
         * @brief Precision-aware host all-reduce on a tensor (e.g. FP16/BF16 wire transport on GlobalTP).
         * @param tensor Tensor to all-reduce (modified in-place)
         * @param stage_name Stage identifier for tracing/lookup
         * @param count Elements to reduce (0 = use tensor->numel())
         * @param precision Resolved wire transport precision ("fp32", "fp16", "bf16", or empty)
         * @return true on success, false on error
         */
        virtual bool allreduceWithPrecision(
            TensorBase *tensor,
            const std::string &stage_name,
            size_t count,
            const std::string &precision)
        {
            (void)precision;
            return allreduce(tensor, stage_name, count);
        }

        /**
         * @brief Precision-aware host float-buffer all-reduce for retained CPU teams.
         * @param data Host-resident FP32 buffer modified in-place across all participants.
         * @param count Live float elements to reduce.
         * @param precision Resolved wire transport precision ("fp32", "fp16", "bf16", or empty).
         * @return True on success; false if unsupported or failed.
         */
        virtual bool allreduceFloatsWithPrecision(
            float *data,
            size_t count,
            const std::string &precision)
        {
            (void)precision;
            return allreduceFloats(data, count);
        }

        /**
         * @brief All-reduce sum on a specific GPU stream (graph-capturable)
         *
         * Like allreduce() but issues the collective directly on the provided
         * GPU stream. This makes the operation compatible with GPU graph capture.
         * Passing nullptr is a programming error; GPU collectives must use an
         * explicit producer stream so ordering is visible and graph-capturable.
         *
         * @param tensor Tensor to all-reduce (modified in-place)
         * @param stage_name Stage identifier
         * @param count Elements to reduce (0 = use tensor->numel())
         * @param stream GPU stream (hipStream_t/cudaStream_t cast to void*), or nullptr
         * @param precision Override precision ("fp32", "fp16", "bf16"). Empty string = use global default.
         * @return true on success, false on error
         */
        virtual bool allreduceOnStream(TensorBase *tensor, const std::string &stage_name,
                                       size_t count, void *stream,
                                       const std::string &precision = "")
        {
            (void)tensor;
            (void)stage_name;
            (void)count;
            (void)precision;
            if (!stream)
                throw std::invalid_argument("ITPContext::allreduceOnStream requires a non-null GPU stream");
            throw std::logic_error(
                "ITPContext::allreduceOnStream is not implemented by this context; "
                "blocking collective fallback is forbidden for GPU execution");
        }

        /**
         * @brief Broadcast tensor from source to all participants
         *
         * Copies tensor from source_index participant to all others.
         *
         * @param tensor Tensor to broadcast (overwritten on non-source participants)
         * @param source_index Index of the source participant (default 0)
         * @return true on success, false on error
         */
        virtual bool broadcast(TensorBase *tensor, int source_index = 0) = 0;

        /**
         * @brief All-gather: collect shards from all participants into full tensor
         *
         * Each participant contributes its local_shard, concatenated in index order
         * to produce global_tensor on all participants.
         *
         * @param local_shard This participant's shard (may differ in size for proportional TP)
         * @param global_tensor Pre-allocated output for concatenated result
         * @return true on success, false on error
         */
        virtual bool allgather(const TensorBase *local_shard, TensorBase *global_tensor) = 0;

        /**
         * @brief All-gather a contiguous live float slice from each participant.
         * @param send_data Local participant's contiguous @p send_count floats.
         * @param recv_data Output buffer receiving @c degree() * @p send_count floats.
         * @param send_count Live float count contributed by each participant.
         * @return True on success; false if unsupported or failed.
         */
        virtual bool allgatherFloats(const float *send_data, float *recv_data, size_t send_count)
        {
            (void)send_data;
            (void)recv_data;
            (void)send_count;
            return false;
        }

        /**
         * @brief True when @c allgatherFloats uses an intra-node shared-memory spin-wait
         *        protocol that is safe to call collectively from every thread of an
         *        active OpenMP team with sub-microsecond latency.
         */
        virtual bool hasFastInTeamShmemAllgather() const noexcept { return false; }

        /**
         * @brief Reduce-scatter contiguous SP row slices of an FP32 `[total_rows, row_width]` matrix.
         *
         * Each participant @c r owns `[slice(r).row_start, slice(r).row_start + slice(r).row_count)`
         * as partitioned by @c computeQwen4ExpSPRowSlice(total_rows, r, degree()). On return,
         * @p full_buffer contains the exact rank-ordered FP32 sum in this participant's row slice.
         */
        virtual bool reduceScatterRowSliceFloats(float *full_buffer, int total_rows, int row_width)
        {
            (void)full_buffer;
            (void)total_rows;
            (void)row_width;
            return false;
        }

        /**
         * @brief All-gather contiguous SP row slices of an FP32 `[total_rows, row_width]` matrix in place.
         *
         * Each participant contributes its own `[slice(r).row_start, slice(r).row_start + slice(r).row_count)`
         * rows from @p full_buffer and receives every peer's slice into @p full_buffer.
         */
        virtual bool allgatherRowSlicesFloats(float *full_buffer, int total_rows, int row_width)
        {
            (void)full_buffer;
            (void)total_rows;
            (void)row_width;
            return false;
        }

        /**
         * @brief Broadcast @p count FP32 elements from @p root_rank to all participants.
         */
        virtual bool broadcastFloats(float *data, size_t count, int root_rank)
        {
            (void)data;
            (void)count;
            (void)root_rank;
            return false;
        }

        // =========================================================================
        // Abort (for failure propagation)
        // =========================================================================

        /**
         * @brief Request cancellation/abort of pending collectives.
         *
         * LOCAL TP implementations can abort NCCL/RCCL communicators. GLOBAL or
         * MPI-backed contexts may terminate the MPI job to avoid rank
         * desynchronization. The default is a no-op for single-participant or
         * test-only contexts.
         */
        virtual void requestAbort() {}

        /**
         * @brief Check whether this context has been aborted/canceled.
         */
        virtual bool isAbortRequested() const { return false; }
    };

} // namespace llaminar2
