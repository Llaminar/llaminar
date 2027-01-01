/**
 * @file NCCLBackend.cpp
 * @brief NCCL-based collective backend implementation
 *
 * All CUDA runtime and NCCL API calls are isolated in NCCLBackendCUDA.cu to avoid
 * conflicts with HIP headers when building with both CUDA and ROCm support.
 * This file only uses wrapper functions from the nccl_backend_detail namespace.
 *
 * Setup owns only the requested DeviceGroup. The rank-local coordinator is
 * the sole native communicator owner for both collectives and endpoint-stream
 * copies. Creating a second family would duplicate buffers/proxy resources and
 * could initialize devices excluded by the caller's placement contract.
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#include "NCCLBackend.h"
#include "NCCLNetworkPolicy.h"
#include "../coordinators/NCCLCoordinator.h"
#include "collective/RankOrderedPeerPushOptIn.h"
#include "../../utils/Logger.h"
#include "../../utils/VramBillOfMaterials.h"

#ifdef HAVE_NCCL
#include <mpi.h>
#include <string>
#include <cstring>
#include <algorithm>
#include <limits>

// Forward declarations for CUDA and NCCL wrappers (implemented in NCCLBackendCUDA.cu)
namespace llaminar2
{
    namespace nccl_backend_detail
    {
        // CUDA runtime wrappers
        bool cudaSetDeviceOrdinal(int device_ordinal);
        bool cudaGetDeviceCountWrapper(int *count);
        bool cudaCreateStream(void **stream_ptr);
        bool cudaDestroyStream(void *stream);
        bool cudaSynchronizeStream(void *stream);
        std::string cudaGetLastErrorString();

        // NCCL unique ID
        size_t ncclUniqueIdSize();
        bool ncclGetUniqueIdWrapper(void *id_out);

        // NCCL communicator management
        bool ncclCommInitRankWithPolicyWrapper(
            void **comm_out,
            int nranks,
            void *unique_id,
            int rank,
            NCCLCommunicatorPolicy policy,
            std::string &error_out);
        void ncclCommDestroyWrapper(void *comm);
        void ncclCommAbortWrapper(void *comm);

        // NCCL collective operations
        bool ncclAllReduceWrapper(void *sendbuff, void *recvbuff, size_t count,
                                  int dtype_int, int op_int, void *comm, void *stream,
                                  std::string &error_out);
        bool ncclAllGatherWrapper(const void *sendbuff, void *recvbuff, size_t sendcount,
                                  int dtype_int, void *comm, void *stream,
                                  std::string &error_out);
        bool ncclBroadcastWrapper(void *buff, size_t count, int dtype_int, int root,
                                  void *comm, void *stream, std::string &error_out);
        bool ncclReduceScatterWrapper(const void *sendbuff, void *recvbuff, size_t recvcount,
                                      int dtype_int, int op_int, void *comm, void *stream,
                                      std::string &error_out);

        // NCCL group operations (for multi-GPU single process)
        bool ncclGroupStartWrapper(std::string &error_out);
        bool ncclGroupEndWrapper(std::string &error_out);
        bool ncclAllReduceInGroupWrapper(void *sendbuff, void *recvbuff, size_t count,
                                         int dtype_int, int op_int, void *comm, void *stream,
                                         std::string &error_out);
        bool ncclAllGatherInGroupWrapper(const void *sendbuff, void *recvbuff, size_t sendcount,
                                         int dtype_int, void *comm, void *stream,
                                         std::string &error_out);
        bool ncclBroadcastInGroupWrapper(void *buff, size_t count, int dtype_int, int root,
                                         void *comm, void *stream, std::string &error_out);

        // Reduce operations (for heterogeneous intra-domain reduce)
        bool ncclReduceInGroupWrapper(const void *sendbuff, void *recvbuff, size_t count,
                                      int dtype_int, int op_int, int root,
                                      void *comm, void *stream, std::string &error_out);

        // Reduce-scatter operations (for bandwidth-efficient heterogeneous allreduce)
        bool ncclReduceScatterInGroupWrapper(const void *sendbuff, void *recvbuff, size_t recvcount,
                                             int dtype_int, int op_int, void *comm, void *stream,
                                             std::string &error_out);

        // Point-to-point operations (for allgatherv emulation)
        bool ncclSendWrapper(const void *sendbuff, size_t count, int dtype_int, int peer,
                             void *comm, void *stream, std::string &error_out);
        bool ncclRecvWrapper(void *recvbuff, size_t count, int dtype_int, int peer,
                             void *comm, void *stream, std::string &error_out);

        // Strided deinterleave kernel (for column-parallel AllGather)
        bool launchDeinterleaveKernel(const void *input, void *output,
                                      int seq_len, int local_dim, int world_size,
                                      void *stream);

        // Temporary buffer allocation
        bool cudaAllocTempBuffer(void **ptr, size_t bytes);
        void cudaFreeTempBuffer(void *ptr);

        // Pinned (page-locked) host memory for staging
        bool cudaAllocPinnedBuffer(void **ptr, size_t bytes);
        void cudaFreePinnedBuffer(void *ptr);

        // Device memory copy operations
        bool cudaMemcpySameDevice(void *dst, const void *src, size_t bytes, int device_ordinal);
        bool cudaMemcpyPeerDevice(void *dst, int dst_device, const void *src, int src_device, size_t bytes);
        bool cudaMemcpyAsyncSameDevice(void *dst, const void *src, size_t bytes, int device_ordinal, void *stream);
        bool cudaMemsetAsyncDevice(void *dst, int value, size_t bytes, int device_ordinal, void *stream);
        bool cudaMemcpyPeerAsyncDevice(void *dst, int dst_device, const void *src, int src_device, size_t bytes, void *stream);
        bool cudaCanAccessPeerDevice(int dst_device, int src_device);
        bool cudaEnablePeerAccessDevice(int peer_device);
    } // namespace nccl_backend_detail
} // namespace llaminar2

// Helper macro for CUDA wrapper error checking
#define CUDA_WRAPPER_CHECK(cmd, msg)                                                                      \
    do                                                                                                    \
    {                                                                                                     \
        if (!(cmd))                                                                                       \
        {                                                                                                 \
            last_error_ = std::string(msg) + " failed: " + nccl_backend_detail::cudaGetLastErrorString(); \
            LOG_ERROR(last_error_);                                                                       \
            return false;                                                                                 \
        }                                                                                                 \
    } while (0)

// Convert CollectiveDataType to int for wrapper functions
static int toNcclDataTypeInt(llaminar2::CollectiveDataType dtype)
{
    switch (dtype)
    {
    case llaminar2::CollectiveDataType::FLOAT32:
        return 0;
    case llaminar2::CollectiveDataType::FLOAT16:
        return 1;
    case llaminar2::CollectiveDataType::BFLOAT16:
        return 2;
    case llaminar2::CollectiveDataType::INT32:
        return 3;
    case llaminar2::CollectiveDataType::INT8:
        return 4; // Maps to ncclInt8
    default:
        return 0;
    }
}

static size_t collectiveDataTypeByteSize(llaminar2::CollectiveDataType dtype)
{
    switch (dtype)
    {
    case llaminar2::CollectiveDataType::FLOAT32:
    case llaminar2::CollectiveDataType::INT32:
        return 4;
    case llaminar2::CollectiveDataType::FLOAT16:
    case llaminar2::CollectiveDataType::BFLOAT16:
        return 2;
    case llaminar2::CollectiveDataType::INT8:
        return 1;
    }
    return 0;
}

// Convert CollectiveOp to int for wrapper functions
static int toNcclRedOpInt(llaminar2::CollectiveOp op)
{
    switch (op)
    {
    case llaminar2::CollectiveOp::ALLREDUCE_SUM:
        return 0; // ncclSum
    case llaminar2::CollectiveOp::REDUCE_SCATTER:
        return 0; // Default to sum for reduce-scatter
    // Note: ALLREDUCE_MAX and ALLREDUCE_MIN map to ncclMax and ncclMin
    case llaminar2::CollectiveOp::ALLREDUCE_MAX:
        return 3; // ncclMax
    case llaminar2::CollectiveOp::ALLREDUCE_MIN:
        return 2; // ncclMin
    default:
        return 0; // Default to sum
    }
}

#endif

namespace llaminar2
{

    // =========================================================================
    // Constructor / Destructor
    // =========================================================================

    NCCLBackend::NCCLBackend(std::shared_ptr<IMPIContext> mpi_ctx, RankOrderedQuotePolicy peer_quote)
        : mpi_ctx_(std::move(mpi_ctx)), peer_quote_(peer_quote)
    {
        LOG_DEBUG("NCCLBackend: Created" << (mpi_ctx_ ? " with MPI context (world_size=" + std::to_string(mpi_ctx_->world_size()) + ")" : " (single-process mode)"));
    }

    NCCLBackend::~NCCLBackend()
    {
        if (initialized_)
        {
            shutdown();
        }
    }

    // =========================================================================
    // Availability Check
    // =========================================================================

    bool NCCLBackend::isAvailable() const
    {
#ifdef HAVE_NCCL
        int cuda_device_count = 0;
        if (!nccl_backend_detail::cudaGetDeviceCountWrapper(&cuda_device_count))
        {
            return false;
        }
        return (cuda_device_count > 0);
#else
        return false;
#endif
    }

    // =========================================================================
    // Lifecycle
    // =========================================================================

    bool NCCLBackend::initialize(const DeviceGroup &group)
    {
#ifdef HAVE_NCCL
        if (initialized_)
        {
            LOG_WARN("NCCLBackend::initialize: Already initialized, shutting down first");
            shutdown();
        }

        // Validate all devices are CUDA
        for (const auto &device : group.devices)
        {
            if (device.type != DeviceType::CUDA)
            {
                last_error_ = "NCCLBackend only supports CUDA devices";
                LOG_ERROR(last_error_);
                return false;
            }
        }

        num_ranks_ = static_cast<int>(group.size());
        local_rank_ = group.local_rank;

        if (num_ranks_ < 1)
        {
            last_error_ = "NCCLBackend requires at least 1 device";
            LOG_ERROR(last_error_);
            return false;
        }

        const std::string_view network_module = ncclNetworkModuleName(
            selectNCCLNetworkModule(group.scope));
        const NCCLCommunicatorPolicy policy{.network = selectNCCLNetworkModule(group.scope)};
        LOG_DEBUG("[NCCLNetworkPolicy] group='" << group.name
                                               << "' scope="
                                               << (group.isLocal() ? "local" : (group.isGlobal() ? "global" : "hybrid"))
                                               << " network_module="
                                               << (network_module.empty() ? "automatic" : network_module));

        int cuda_device_count = 0;
        if (!nccl_backend_detail::cudaGetDeviceCountWrapper(&cuda_device_count))
        {
            last_error_ = "NCCLBackend readiness probe failed: cudaGetDeviceCount";
            LOG_ERROR("[NCCLReady] status=not_ready reason=cuda_get_device_count_failed");
            return false;
        }

        LOG_DEBUG("[NCCLReady] status=probing"
                 << " requested_group_size=" << group.size()
                 << " local_rank=" << group.local_rank
                 << " visible_cuda_devices=" << cuda_device_count);

        // Set the CUDA device for this rank BEFORE creating stream/communicator
        DeviceId local_device = group.localDevice();
        CUDA_WRAPPER_CHECK(nccl_backend_detail::cudaSetDeviceOrdinal(local_device.ordinal), "cudaSetDevice");
        LOG_DEBUG("NCCLBackend: Set CUDA device to " << local_device.ordinal);

        // Create CUDA stream on the selected device
        void *stream_ptr = nullptr;
        CUDA_WRAPPER_CHECK(nccl_backend_detail::cudaCreateStream(&stream_ptr), "cudaStreamCreate");
        stream_ = stream_ptr;

        // Determine if we're in multi-process (MPI) mode
        const bool is_multi_process = mpi_ctx_ && mpi_ctx_->world_size() > 1;

        // Allocate buffer for NCCL unique ID (opaque structure, ~128 bytes)
        const size_t unique_id_size = nccl_backend_detail::ncclUniqueIdSize();
        std::vector<char> unique_id_buffer(unique_id_size);

        if (is_multi_process)
        {
            // Multi-process mode: coordinate NCCL unique ID via MPI
            LOG_DEBUG("NCCLBackend: Multi-process mode - MPI rank " << mpi_ctx_->rank()
                                                                    << "/" << mpi_ctx_->world_size());

            // Rank 0 generates the unique ID
            if (mpi_ctx_->rank() == 0)
            {
                if (!nccl_backend_detail::ncclGetUniqueIdWrapper(unique_id_buffer.data()))
                {
                    last_error_ = "ncclGetUniqueId failed";
                    LOG_ERROR(last_error_);
                    nccl_backend_detail::cudaDestroyStream(stream_);
                    stream_ = nullptr;
                    return false;
                }
                LOG_DEBUG("NCCLBackend: Rank 0 generated NCCL unique ID");
            }

            // Broadcast unique ID from rank 0 to all other ranks
            int mpi_err = MPI_Bcast(unique_id_buffer.data(), static_cast<int>(unique_id_size), MPI_BYTE, 0, mpi_ctx_->communicator());
            if (mpi_err != MPI_SUCCESS)
            {
                last_error_ = "MPI_Bcast of NCCL unique ID failed";
                LOG_ERROR(last_error_);
                nccl_backend_detail::cudaDestroyStream(stream_);
                stream_ = nullptr;
                return false;
            }
            LOG_DEBUG("NCCLBackend: NCCL unique ID broadcast complete");

            // Initialize NCCL communicator with the broadcast ID
            // Use MPI world_size and rank for the communicator
            std::string nccl_error;
            void *comm_ptr = nullptr;
            if (!nccl_backend_detail::ncclCommInitRankWithPolicyWrapper(
                    &comm_ptr,
                    mpi_ctx_->world_size(),
                    unique_id_buffer.data(),
                    mpi_ctx_->rank(),
                    policy,
                    nccl_error))
            {
                last_error_ = "ncclCommInitRank failed: " + nccl_error;
                LOG_ERROR(last_error_);
                nccl_backend_detail::cudaDestroyStream(stream_);
                stream_ = nullptr;
                return false;
            }
            comm_ = comm_ptr;

            // Update num_ranks_ to reflect MPI world size
            num_ranks_ = mpi_ctx_->world_size();
            local_rank_ = mpi_ctx_->rank();

            LOG_DEBUG("NCCLBackend: Initialized multi-process communicator with "
                     << num_ranks_ << " ranks, local_rank=" << local_rank_
                     << ", device=" << local_device.ordinal);
        }
        else if (num_ranks_ == 1)
        {
            // Single GPU - create a trivial communicator
            LOG_DEBUG("NCCLBackend: Single-GPU mode");

            if (!nccl_backend_detail::ncclGetUniqueIdWrapper(unique_id_buffer.data()))
            {
                last_error_ = "ncclGetUniqueId failed";
                LOG_ERROR(last_error_);
                nccl_backend_detail::cudaDestroyStream(stream_);
                stream_ = nullptr;
                return false;
            }

            std::string nccl_error;
            void *comm_ptr = nullptr;
            if (!nccl_backend_detail::ncclCommInitRankWithPolicyWrapper(
                    &comm_ptr,
                    1,
                    unique_id_buffer.data(),
                    0,
                    policy,
                    nccl_error))
            {
                last_error_ = "ncclCommInitRankConfig failed: " + nccl_error;
                LOG_ERROR(last_error_);
                nccl_backend_detail::cudaDestroyStream(stream_);
                stream_ = nullptr;
                return false;
            }
            comm_ = comm_ptr;
            LOG_DEBUG("NCCLBackend: Initialized single-GPU communicator");
        }
        else
        {
            // Multi-GPU single process (no MPI)
            // Use NCCLCoordinator which owns all NCCL comms/streams on a dedicated thread
            LOG_DEBUG("NCCLBackend: Single-process multi-GPU mode with " << num_ranks_ << " GPUs (using NCCLCoordinator)");

            is_multi_gpu_single_process_ = true;

            // Store device ordinals from the group
            device_ordinals_.clear();
            for (const auto &device : group.devices)
            {
                device_ordinals_.push_back(device.ordinal);
            }

            // Create and initialize the coordinator
            const auto peer_request = cudaPeerPushRequest(peer_quote_);
            coordinator_ = std::make_unique<NCCLCoordinator>(peer_request);
            if (!coordinator_->initialize(device_ordinals_))
            {
                last_error_ = "NCCLCoordinator initialization failed: " + coordinator_->lastError();
                LOG_ERROR(last_error_);
                LOG_ERROR("[NCCLReady] status=not_ready reason=coordinator_init_failed error='"
                          << coordinator_->lastError() << "'");
                coordinator_.reset();
                nccl_backend_detail::cudaDestroyStream(stream_);
                stream_ = nullptr;
                return false;
            }

            LOG_DEBUG("NCCLBackend: Initialized multi-GPU single-process (via NCCLCoordinator) with "
                     << num_ranks_ << " GPU(s), local_rank=" << local_rank_);
        }

        // Copies already use the group's coordinator and exact endpoint
        // streams. Readiness must not acquire any other visible devices or a
        // duplicate native communicator family for the same participants.
        initialized_ = true;
        LOG_DEBUG("[NCCLReady] status=ready"
                 << " mode=" << (is_multi_gpu_single_process_ ? "multi_gpu_single_process" : (is_multi_process ? "multi_process" : "single_gpu"))
                 << " num_ranks=" << num_ranks_
                 << " local_rank=" << local_rank_);
        return true;
#else
        last_error_ = "NCCL not available (HAVE_NCCL not defined)";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    void NCCLBackend::setComputeStreams(const std::vector<void *> &compute_streams)
    {
        if (coordinator_)
        {
            coordinator_->setComputeStreams(compute_streams);
        }
    }

    void NCCLBackend::retireRankOrderedAttachmentAfterGraphRelease() noexcept
    {
#ifdef HAVE_NCCL
        if (coordinator_)
            coordinator_->retireRankOrderedAttachmentAfterGraphRelease();
#endif
    }

    void NCCLBackend::shutdown()
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            return;
        }

        // Clean up multi-GPU single-process resources
        if (is_multi_gpu_single_process_)
        {
            // Coordinator owns all NCCL comms/streams - just shut it down
            if (coordinator_)
            {
                coordinator_->shutdown();
                coordinator_.reset();
            }
            device_ordinals_.clear();
            is_multi_gpu_single_process_ = false;
        }

        if (comm_)
        {
            nccl_backend_detail::ncclCommDestroyWrapper(comm_);
            comm_ = nullptr;
        }

        if (stream_)
        {
            nccl_backend_detail::cudaDestroyStream(stream_);
            stream_ = nullptr;
        }

        // Free persistent stridedAllgather temp buffer
        if (strided_allgather_temp_buf_ != nullptr)
        {
            nccl_backend_detail::cudaFreeTempBuffer(strided_allgather_temp_buf_);
            strided_allgather_temp_buf_ = nullptr;
            strided_allgather_temp_size_ = 0;
        }

        initialized_ = false;
        LOG_DEBUG("NCCLBackend: Shutdown complete");
#endif
    }

    void NCCLBackend::abort()
    {
#ifdef HAVE_NCCL
        LOG_WARN("NCCLBackend: Aborting all collective operations");

        if (coordinator_)
        {
            coordinator_->abortCommunicators();
        }

        // Abort direct communicators (non-coordinator mode)
        if (comm_)
        {
            nccl_backend_detail::ncclCommAbortWrapper(comm_);
            comm_ = nullptr;
        }
        for (auto &c : all_comms_)
        {
            if (c)
            {
                nccl_backend_detail::ncclCommAbortWrapper(c);
                c = nullptr;
            }
        }

        initialized_ = false;
        LOG_WARN("NCCLBackend: Abort complete");
#endif
    }

    // =========================================================================
    // Collective Operations
    // =========================================================================

    bool NCCLBackend::allreduce(
        void *buffer,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            return false;
        }

        std::string nccl_error;
        if (!nccl_backend_detail::ncclAllReduceWrapper(
                buffer,
                buffer, // In-place: send and recv are the same
                count,
                toNcclDataTypeInt(dtype),
                toNcclRedOpInt(op),
                comm_,
                stream_,
                nccl_error))
        {
            last_error_ = "ncclAllReduce failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::allgather(
        const void *send_buf,
        void *recv_buf,
        size_t send_count,
        CollectiveDataType dtype)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            return false;
        }

        std::string nccl_error;
        if (!nccl_backend_detail::ncclAllGatherWrapper(
                send_buf,
                recv_buf,
                send_count,
                toNcclDataTypeInt(dtype),
                comm_,
                stream_,
                nccl_error))
        {
            last_error_ = "ncclAllGather failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::allgatherv(
        const void *send_buf,
        size_t send_count,
        void *recv_buf,
        const std::vector<int> &recv_counts,
        const std::vector<int> &displacements,
        CollectiveDataType dtype)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            return false;
        }

        // NCCL does not have a native allgatherv. We emulate it using ncclSend/ncclRecv.
        // For now, we use a simpler approach: regular allgather with max count, then extract.
        // This is less efficient but works correctly.

        // Find max recv count to use as uniform count
        int max_count = 0;
        for (int c : recv_counts)
        {
            max_count = std::max(max_count, c);
        }

        // If all counts are equal, use regular allgather
        bool all_equal = true;
        for (int c : recv_counts)
        {
            if (c != recv_counts[0])
            {
                all_equal = false;
                break;
            }
        }

        if (all_equal)
        {
            return allgather(send_buf, recv_buf, send_count, dtype);
        }

        // Variable counts - NCCL doesn't support this natively
        // Fall back to point-to-point sends/recvs
        int dtype_int = toNcclDataTypeInt(dtype);

        std::string error_out;
        if (!nccl_backend_detail::ncclGroupStartWrapper(error_out))
        {
            last_error_ = "ncclGroupStart failed: " + error_out;
            return false;
        }

        size_t dtype_size = 0;
        switch (dtype)
        {
        case CollectiveDataType::FLOAT32:
            dtype_size = 4;
            break;
        case CollectiveDataType::FLOAT16:
        case CollectiveDataType::BFLOAT16:
            dtype_size = 2;
            break;
        case CollectiveDataType::INT32:
            dtype_size = 4;
            break;
        case CollectiveDataType::INT8:
            dtype_size = 1;
            break;
        }

        // Each rank sends to all others and receives from all others
        for (int peer = 0; peer < num_ranks_; ++peer)
        {
            // Send my data to peer
            if (!nccl_backend_detail::ncclSendWrapper(send_buf, send_count, dtype_int, peer, comm_, stream_, error_out))
            {
                nccl_backend_detail::ncclGroupEndWrapper(error_out);
                last_error_ = "ncclSend failed in allgatherv: " + error_out;
                return false;
            }

            // Receive from peer at their offset
            char *recv_ptr = static_cast<char *>(recv_buf) + displacements[peer] * dtype_size;
            if (!nccl_backend_detail::ncclRecvWrapper(recv_ptr, recv_counts[peer], dtype_int, peer, comm_, stream_, error_out))
            {
                nccl_backend_detail::ncclGroupEndWrapper(error_out);
                last_error_ = "ncclRecv failed in allgatherv: " + error_out;
                return false;
            }
        }

        if (!nccl_backend_detail::ncclGroupEndWrapper(error_out))
        {
            last_error_ = "ncclGroupEnd failed: " + error_out;
            return false;
        }

        return true;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::reduceScatter(
        const void *send_buf,
        void *recv_buf,
        size_t recv_count,
        CollectiveDataType dtype,
        CollectiveOp op)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            return false;
        }

        std::string nccl_error;
        if (!nccl_backend_detail::ncclReduceScatterWrapper(
                send_buf,
                recv_buf,
                recv_count,
                toNcclDataTypeInt(dtype),
                toNcclRedOpInt(op),
                comm_,
                stream_,
                nccl_error))
        {
            last_error_ = "ncclReduceScatter failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::broadcast(
        void *buffer,
        size_t count,
        CollectiveDataType dtype,
        int root)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            return false;
        }

        std::string nccl_error;
        if (!nccl_backend_detail::ncclBroadcastWrapper(
                buffer,
                count,
                toNcclDataTypeInt(dtype),
                root,
                comm_,
                stream_,
                nccl_error))
        {
            last_error_ = "ncclBroadcast failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    // =========================================================================
    // Point-to-Point Operations
    // =========================================================================

    bool NCCLBackend::send(void *buffer, size_t count, CollectiveDataType dtype,
                           int peer, int tag)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (peer < 0 || peer >= num_ranks_)
        {
            last_error_ = "send: Invalid peer rank " + std::to_string(peer) +
                          " (valid range: 0-" + std::to_string(num_ranks_ - 1) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        (void)tag; // NCCL doesn't support message tags

        std::string nccl_error;
        int dtype_int = toNcclDataTypeInt(dtype);

        // NCCL send/recv must be paired - use group for safety even in single call
        if (!nccl_backend_detail::ncclGroupStartWrapper(nccl_error))
        {
            last_error_ = "ncclGroupStart failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!nccl_backend_detail::ncclSendWrapper(buffer, count, dtype_int, peer, comm_, stream_, nccl_error))
        {
            nccl_backend_detail::ncclGroupEndWrapper(nccl_error);
            last_error_ = "ncclSend failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!nccl_backend_detail::ncclGroupEndWrapper(nccl_error))
        {
            last_error_ = "ncclGroupEnd failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffer;
        (void)count;
        (void)dtype;
        (void)peer;
        (void)tag;
        last_error_ = "NCCL not available";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    bool NCCLBackend::recv(void *buffer, size_t count, CollectiveDataType dtype,
                           int peer, int tag)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (peer < 0 || peer >= num_ranks_)
        {
            last_error_ = "recv: Invalid peer rank " + std::to_string(peer) +
                          " (valid range: 0-" + std::to_string(num_ranks_ - 1) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        (void)tag; // NCCL doesn't support message tags

        std::string nccl_error;
        int dtype_int = toNcclDataTypeInt(dtype);

        // NCCL send/recv must be paired - use group for safety
        if (!nccl_backend_detail::ncclGroupStartWrapper(nccl_error))
        {
            last_error_ = "ncclGroupStart failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!nccl_backend_detail::ncclRecvWrapper(buffer, count, dtype_int, peer, comm_, stream_, nccl_error))
        {
            nccl_backend_detail::ncclGroupEndWrapper(nccl_error);
            last_error_ = "ncclRecv failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!nccl_backend_detail::ncclGroupEndWrapper(nccl_error))
        {
            last_error_ = "ncclGroupEnd failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffer;
        (void)count;
        (void)dtype;
        (void)peer;
        (void)tag;
        last_error_ = "NCCL not available";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    bool NCCLBackend::sendrecv(void *sendbuf, void *recvbuf, size_t count,
                               CollectiveDataType dtype, int peer)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (peer < 0 || peer >= num_ranks_)
        {
            last_error_ = "sendrecv: Invalid peer rank " + std::to_string(peer) +
                          " (valid range: 0-" + std::to_string(num_ranks_ - 1) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        std::string nccl_error;
        int dtype_int = toNcclDataTypeInt(dtype);

        // Use ncclGroupStart/End to issue send and recv together
        if (!nccl_backend_detail::ncclGroupStartWrapper(nccl_error))
        {
            last_error_ = "ncclGroupStart failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        // Send to peer
        if (!nccl_backend_detail::ncclSendWrapper(sendbuf, count, dtype_int, peer, comm_, stream_, nccl_error))
        {
            nccl_backend_detail::ncclGroupEndWrapper(nccl_error);
            last_error_ = "ncclSend failed in sendrecv: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        // Receive from peer
        if (!nccl_backend_detail::ncclRecvWrapper(recvbuf, count, dtype_int, peer, comm_, stream_, nccl_error))
        {
            nccl_backend_detail::ncclGroupEndWrapper(nccl_error);
            last_error_ = "ncclRecv failed in sendrecv: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!nccl_backend_detail::ncclGroupEndWrapper(nccl_error))
        {
            last_error_ = "ncclGroupEnd failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)sendbuf;
        (void)recvbuf;
        (void)count;
        (void)dtype;
        (void)peer;
        last_error_ = "NCCL not available";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    // =========================================================================
    // Async Point-to-Point Operations
    // =========================================================================

    bool NCCLBackend::sendAsync(void *buffer, size_t count, CollectiveDataType dtype,
                                int peer, void *stream, int tag)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (peer < 0 || peer >= num_ranks_)
        {
            last_error_ = "sendAsync: Invalid peer rank " + std::to_string(peer) +
                          " (valid range: 0-" + std::to_string(num_ranks_ - 1) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        (void)tag; // NCCL doesn't support message tags

        std::string nccl_error;
        int dtype_int = toNcclDataTypeInt(dtype);

        // Use the caller-provided stream for async operation
        void *target_stream = stream ? stream : stream_;

        if (!nccl_backend_detail::ncclGroupStartWrapper(nccl_error))
        {
            last_error_ = "ncclGroupStart failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!nccl_backend_detail::ncclSendWrapper(buffer, count, dtype_int, peer, comm_, target_stream, nccl_error))
        {
            nccl_backend_detail::ncclGroupEndWrapper(nccl_error);
            last_error_ = "ncclSend failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!nccl_backend_detail::ncclGroupEndWrapper(nccl_error))
        {
            last_error_ = "ncclGroupEnd failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffer;
        (void)count;
        (void)dtype;
        (void)peer;
        (void)stream;
        (void)tag;
        last_error_ = "NCCL not available";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    bool NCCLBackend::recvAsync(void *buffer, size_t count, CollectiveDataType dtype,
                                int peer, void *stream, int tag)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (peer < 0 || peer >= num_ranks_)
        {
            last_error_ = "recvAsync: Invalid peer rank " + std::to_string(peer) +
                          " (valid range: 0-" + std::to_string(num_ranks_ - 1) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        (void)tag; // NCCL doesn't support message tags

        std::string nccl_error;
        int dtype_int = toNcclDataTypeInt(dtype);

        // Use the caller-provided stream for async operation
        void *target_stream = stream ? stream : stream_;

        if (!nccl_backend_detail::ncclGroupStartWrapper(nccl_error))
        {
            last_error_ = "ncclGroupStart failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!nccl_backend_detail::ncclRecvWrapper(buffer, count, dtype_int, peer, comm_, target_stream, nccl_error))
        {
            nccl_backend_detail::ncclGroupEndWrapper(nccl_error);
            last_error_ = "ncclRecv failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!nccl_backend_detail::ncclGroupEndWrapper(nccl_error))
        {
            last_error_ = "ncclGroupEnd failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffer;
        (void)count;
        (void)dtype;
        (void)peer;
        (void)stream;
        (void)tag;
        last_error_ = "NCCL not available";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    bool NCCLBackend::sendrecvAsync(void *sendbuf, void *recvbuf, size_t count,
                                    CollectiveDataType dtype, int peer, void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (peer < 0 || peer >= num_ranks_)
        {
            last_error_ = "sendrecvAsync: Invalid peer rank " + std::to_string(peer) +
                          " (valid range: 0-" + std::to_string(num_ranks_ - 1) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        std::string nccl_error;
        int dtype_int = toNcclDataTypeInt(dtype);

        // Use the caller-provided stream for async operation
        void *target_stream = stream ? stream : stream_;

        if (!nccl_backend_detail::ncclGroupStartWrapper(nccl_error))
        {
            last_error_ = "ncclGroupStart failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        // Send to peer
        if (!nccl_backend_detail::ncclSendWrapper(sendbuf, count, dtype_int, peer, comm_, target_stream, nccl_error))
        {
            nccl_backend_detail::ncclGroupEndWrapper(nccl_error);
            last_error_ = "ncclSend failed in sendrecvAsync: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        // Receive from peer
        if (!nccl_backend_detail::ncclRecvWrapper(recvbuf, count, dtype_int, peer, comm_, target_stream, nccl_error))
        {
            nccl_backend_detail::ncclGroupEndWrapper(nccl_error);
            last_error_ = "ncclRecv failed in sendrecvAsync: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!nccl_backend_detail::ncclGroupEndWrapper(nccl_error))
        {
            last_error_ = "ncclGroupEnd failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)sendbuf;
        (void)recvbuf;
        (void)count;
        (void)dtype;
        (void)peer;
        (void)stream;
        last_error_ = "NCCL not available";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    // =========================================================================
    // Column-Parallel (Strided) AllGather Implementation
    // =========================================================================

    bool NCCLBackend::stridedAllgather(
        const void *send_buf,
        void *recv_buf,
        size_t seq_len,
        size_t local_dim,
        CollectiveDataType dtype)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            return false;
        }

        if (dtype != CollectiveDataType::FLOAT32)
        {
            last_error_ = "stridedAllgather only supports FLOAT32";
            return false;
        }

        if (seq_len == 0 || local_dim == 0)
        {
            // Nothing to do
            return true;
        }

        // Total elements per rank = seq_len * local_dim
        // After AllGather, temp buffer has: [num_ranks * seq_len, local_dim]
        // Final output layout: [seq_len, local_dim * num_ranks]

        const size_t send_count = seq_len * local_dim;
        const size_t temp_buffer_bytes = send_count * num_ranks_ * sizeof(float);

        // Use persistent temp buffer to avoid per-call alloc/sync overhead.
        // Only reallocate if current buffer is too small.
        if (strided_allgather_temp_buf_ == nullptr || strided_allgather_temp_size_ < temp_buffer_bytes)
        {
            // Free old buffer if exists
            if (strided_allgather_temp_buf_ != nullptr)
            {
                nccl_backend_detail::cudaFreeTempBuffer(strided_allgather_temp_buf_);
                strided_allgather_temp_buf_ = nullptr;
                strided_allgather_temp_size_ = 0;
            }

            // This compatibility path allocates exactly the requested buffer;
            // production graph setup must pre-materialize its collective BOM.
            const size_t alloc_bytes = temp_buffer_bytes;
            if (!nccl_backend_detail::cudaAllocTempBuffer(&strided_allgather_temp_buf_, alloc_bytes))
            {
                last_error_ = "Failed to allocate temp buffer for stridedAllgather: " +
                              std::to_string(alloc_bytes) + " bytes";
                LOG_ERROR(last_error_);
                return false;
            }
            strided_allgather_temp_size_ = alloc_bytes;
            logVramBomLine(
                "collective_temp_buffer",
                "backend=NCCL name=strided_allgather_temp requested_bytes=" +
                    std::to_string(temp_buffer_bytes) +
                    " requested_mib=" + vramBomMiB(temp_buffer_bytes) +
                    " " + vramBomBytes(alloc_bytes));
            LOG_DEBUG("[NCCLBackend] Allocated persistent stridedAllgather temp buffer: " << alloc_bytes << " bytes");
        }

        // Step 1: NCCL AllGather to contiguous temp buffer (async)
        std::string nccl_error;
        bool success = nccl_backend_detail::ncclAllGatherWrapper(
            send_buf,
            strided_allgather_temp_buf_, // Use persistent buffer
            send_count,
            toNcclDataTypeInt(dtype),
            comm_,
            stream_,
            nccl_error);

        if (!success)
        {
            last_error_ = "ncclAllGather failed in stridedAllgather: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        // Step 2: Launch deinterleave kernel to convert contiguous→strided (async)
        // Kernel is queued AFTER NCCL op on same stream, so ordering is correct.
        success = nccl_backend_detail::launchDeinterleaveKernel(
            strided_allgather_temp_buf_, // Use persistent buffer
            recv_buf,
            static_cast<int>(seq_len),
            static_cast<int>(local_dim),
            num_ranks_,
            stream_);

        if (!success)
        {
            last_error_ = "Deinterleave kernel launch failed in stridedAllgather";
            LOG_ERROR(last_error_);
            return false;
        }

        // NO SYNC NEEDED: Both NCCL op and deinterleave kernel are enqueued on stream_.
        // The persistent temp buffer is safe to reuse because:
        // 1. Next stridedAllgather call will enqueue AFTER this one completes (CUDA stream ordering)
        // 2. The temp buffer is not freed, so no race with cudaFree()
        //
        // This removes the ~200ms sync overhead that was killing decode performance!

        LOG_DEBUG("[NCCLBackend] stridedAllgather completed: seq_len=" << seq_len
                                                                       << " local_dim=" << local_dim << " num_ranks=" << num_ranks_);
        return true;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    // =========================================================================
    // Multi-GPU Single-Process Support
    // =========================================================================

    bool NCCLBackend::isMultiGpuSingleProcess() const
    {
        return is_multi_gpu_single_process_;
    }

    bool NCCLBackend::allreduceMulti(const std::vector<void *> &buffers, size_t count,
                                     CollectiveDataType dtype, CollectiveOp op)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "allreduceMulti requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (buffers.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer count (" + std::to_string(buffers.size()) +
                          ") does not match GPU count (" + std::to_string(num_ranks_) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        // Delegate to coordinator
        if (!coordinator_)
        {
            last_error_ = "NCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allreduceMulti(buffers, count, dtype, op))
        {
            last_error_ = "NCCLCoordinator allreduceMulti failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)op;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::allreduceMultiAndSynchronize(const std::vector<void *> &buffers, size_t count,
                                                   CollectiveDataType dtype, CollectiveOp op)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "allreduceMultiAndSynchronize requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (buffers.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer count (" + std::to_string(buffers.size()) +
                          ") does not match GPU count (" + std::to_string(num_ranks_) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "NCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allreduceMultiAndSynchronize(buffers, count, dtype, op))
        {
            last_error_ = "NCCLCoordinator allreduceMultiAndSynchronize failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)op;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::allreduceMultiWithComputeDeps(
        const std::vector<void *> &buffers,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "allreduceMultiWithComputeDeps requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (buffers.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer count (" + std::to_string(buffers.size()) +
                          ") doesn't match GPU count (" + std::to_string(num_ranks_) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "NCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allreduceMultiWithComputeDeps(buffers, count, dtype, op))
        {
            last_error_ = "NCCLCoordinator allreduceMultiWithComputeDeps failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)op;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::allreduceMultiOnStreams(
        const std::vector<void *> &buffers,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op,
        const std::vector<void *> &streams)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "allreduceMultiOnStreams requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (buffers.size() != static_cast<size_t>(num_ranks_) ||
            streams.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer/stream count does not match GPU count";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "NCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allreduceMultiOnStreams(buffers, count, dtype, op, streams))
        {
            last_error_ = "NCCLCoordinator allreduceMultiOnStreams failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)op;
        (void)streams;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::supportsAllreduceMultiOnStreams() const
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool NCCLBackend::supportsFusedFP32ViaFP16AllreduceMultiOnStreams() const noexcept
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ &&
               coordinator_->supportsFusedFP32ViaFP16AllreduceMultiOnStreams();
#else
        return false;
#endif
    }

    bool NCCLBackend::allreduceFP32ViaFP16MultiOnStreams(
        const std::vector<void *> &buffers,
        size_t count,
        const std::vector<void *> &streams,
        const std::vector<NativeCollectiveRows> &live_rows)
    {
#ifdef HAVE_NCCL
        if (!initialized_ || !is_multi_gpu_single_process_ || !coordinator_)
        {
            last_error_ = "NCCLBackend not ready for fused FP32-via-FP16 allreduce";
            LOG_ERROR(last_error_);
            return false;
        }
        if (buffers.size() != static_cast<size_t>(num_ranks_) ||
            streams.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer/stream count does not match GPU count";
            LOG_ERROR(last_error_);
            return false;
        }
        if (!coordinator_->allreduceFP32ViaFP16MultiOnStreams(buffers, count, streams, live_rows))
        {
            last_error_ = "NCCLCoordinator allreduceFP32ViaFP16MultiOnStreams failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }
        return true;
#else
        (void)buffers; (void)count; (void)streams; (void)live_rows;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::allreduceFP32ViaFP16SingleDeviceOnStream(
        void *buffer,
        size_t count,
        const NativeCollectiveRows *live_rows,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_ || !is_multi_gpu_single_process_ || !coordinator_)
        {
            last_error_ = "NCCLBackend not ready for single-device fused FP32-via-FP16 allreduce";
            LOG_ERROR(last_error_);
            return false;
        }
        if (!coordinator_->allreduceFP32ViaFP16SingleDeviceOnStream(buffer, count, live_rows, device_idx, stream))
        {
            last_error_ = "NCCLCoordinator allreduceFP32ViaFP16SingleDeviceOnStream failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }
        return true;
#else
        (void)buffer; (void)count; (void)live_rows; (void)device_idx; (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::allreduceWithSidebandsMultiOnStreams(
        const std::vector<void *> &buffers,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op,
        const std::vector<CollectiveSidebandMultiOnStreamsOp> &sidebands,
        const std::vector<void *> &streams,
        const std::vector<NativeCollectiveRows> &live_rows)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "allreduceWithSidebandsMultiOnStreams requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (buffers.size() != static_cast<size_t>(num_ranks_) ||
            streams.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer/stream count does not match GPU count";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "NCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allreduceWithSidebandsMultiOnStreams(
                buffers, count, dtype, op, sidebands, streams, live_rows))
        {
            last_error_ = "NCCLCoordinator allreduceWithSidebandsMultiOnStreams failed: " +
                          coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)op;
        (void)sidebands;
        (void)streams;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::supportsAllreduceWithSidebandsMultiOnStreams() const
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool NCCLBackend::collectiveSidebandsMultiOnStreams(
        const std::vector<CollectiveSidebandMultiOnStreamsOp> &sidebands,
        const std::vector<void *> &streams)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }
        if (!is_multi_gpu_single_process_)
        {
            last_error_ =
                "collectiveSidebandsMultiOnStreams requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }
        if (streams.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Stream count does not match GPU count";
            LOG_ERROR(last_error_);
            return false;
        }
        if (!coordinator_)
        {
            last_error_ = "NCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }
        if (!coordinator_->collectiveSidebandsMultiOnStreams(
                sidebands, streams))
        {
            last_error_ =
                "NCCLCoordinator collectiveSidebandsMultiOnStreams failed: " +
                coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }
        return true;
#else
        (void)sidebands;
        (void)streams;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::supportsCollectiveSidebandsMultiOnStreams() const
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool NCCLBackend::allreduceSingleDeviceAsync(
        void *buffer, size_t count,
        CollectiveDataType dtype, CollectiveOp op,
        int device_idx)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "No NCCLCoordinator";
            return false;
        }

        if (!coordinator_->allreduceSingleDeviceAsync(buffer, count, dtype, op, device_idx))
        {
            last_error_ = "NCCLCoordinator allreduceSingleDeviceAsync failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffer;
        (void)count;
        (void)dtype;
        (void)op;
        (void)device_idx;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::allreduceSingleDeviceOnStream(
        void *buffer, size_t count,
        CollectiveDataType dtype, CollectiveOp op,
        int device_idx, void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "No NCCLCoordinator";
            return false;
        }

        if (!coordinator_->allreduceSingleDeviceOnStream(buffer, count, dtype, op, device_idx, stream))
        {
            last_error_ = "NCCLCoordinator allreduceSingleDeviceOnStream failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffer;
        (void)count;
        (void)dtype;
        (void)op;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::supportsAllreduceSingleDeviceOnStream() const
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool NCCLBackend::reduceSingleDeviceOnStream(
        const void *send_buf,
        void *recv_buf,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op,
        int root,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_ || !coordinator_)
        {
            last_error_ = initialized_
                              ? "No NCCLCoordinator"
                              : "NCCLBackend not initialized";
            return false;
        }
        if (!coordinator_->reduceSingleDeviceOnStream(
                send_buf,
                recv_buf,
                count,
                dtype,
                op,
                root,
                device_idx,
                stream))
        {
            last_error_ =
                "NCCLCoordinator reduceSingleDeviceOnStream failed: " +
                coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }
        return true;
#else
        (void)send_buf;
        (void)recv_buf;
        (void)count;
        (void)dtype;
        (void)op;
        (void)root;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::supportsReduceSingleDeviceOnStream() const
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    /** @copydoc ICollectiveBackend::signalNativeCompletionAbort */
    bool NCCLBackend::signalNativeCompletionAbort()
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ && coordinator_->signalNativeCompletionAbort();
#else
        return false;
#endif
    }

    /** @copydoc ICollectiveBackend::nativeCompletionAuthority */
    NativeCompletionAuthority NCCLBackend::nativeCompletionAuthority(int participant)
    {
#ifdef HAVE_NCCL
        if (initialized_ && coordinator_ && is_multi_gpu_single_process_)
            return coordinator_->nativeCompletionAuthority(participant);
#else
        (void)participant;
#endif
        return {};
    }

    /** @copydoc ICollectiveBackend::nativeTransferBytesOnStream */
    NativeCollectiveEnqueueResult NCCLBackend::nativeTransferBytesOnStream(void* payload,const NativeCollectiveBytes& bytes, NativeByteEdge edge, int participant, void* stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_ || !coordinator_ || !is_multi_gpu_single_process_)
            return NativeCollectiveEnqueueResult::failure(
                "NCCL native addressed bytes requires its initialized original local communicator");
        auto result = coordinator_->nativeTransferBytesOnStream(payload, bytes, edge, participant, stream);
        if (!result)
            return NativeCollectiveEnqueueResult::failure("NCCL native addressed bytes failed: " + result.message());
        return result;
#else
        (void)payload; (void)bytes; (void)edge; (void)participant; (void)stream;
        return NativeCollectiveEnqueueResult::failure("NCCL not available");
#endif
    }

    /** @copydoc ICollectiveBackend::nativeBroadcastBytesOnStream */
    NativeCollectiveEnqueueResult NCCLBackend::nativeBroadcastBytesOnStream(const void* send, void* receive,
        const NativeCollectiveBytes& bytes, int root, int participant, void* stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_ || !coordinator_ || !is_multi_gpu_single_process_)
            return NativeCollectiveEnqueueResult::failure(
                "NCCL native byte Broadcast requires its initialized original local communicator");
        auto result = coordinator_->nativeBroadcastBytesOnStream(send, receive, bytes, root, participant, stream);
        if (!result)
            return NativeCollectiveEnqueueResult::failure("NCCL native byte Broadcast failed: " + result.message());
        return result;
#else
        (void)send; (void)receive; (void)bytes; (void)root; (void)participant; (void)stream;
        return NativeCollectiveEnqueueResult::failure("NCCL not available");
#endif
    }

    bool NCCLBackend::hasRankOrderedPeerPush() const noexcept
    {
#ifdef HAVE_NCCL
        return coordinator_ && coordinator_->hasRankOrderedPeerPush();
#else
        return false;
#endif
    }

    std::size_t NCCLBackend::inlinePeerPushChannels() const noexcept
    {
#ifdef HAVE_NCCL
        return coordinator_ ? coordinator_->inlinePeerPushChannels() : 0u;
#else
        return 0u;
#endif
    }

    std::vector<RankOrderedNativeResources> NCCLBackend::rankOrderedResources() const
    {
#ifdef HAVE_NCCL
        return coordinator_ ? coordinator_->rankOrderedResources() : std::vector<RankOrderedNativeResources>{};
#else
        return {};
#endif
    }

    bool NCCLBackend::prepareRankOrderedResources(const std::shared_ptr<PhysicalMemoryAuthority> &memory)
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ && coordinator_->prepareRankOrderedResources(memory);
#else
        (void)memory;
        return false;
#endif
    }

    bool NCCLBackend::rankOrderedFP32OnStream(const void *send, void *banks, void *output,
        const NativeCollectiveRows &rows, int participant, void *stream)
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ &&
            coordinator_->rankOrderedFP32OnStream(send, banks, output, rows, participant, stream);
#else
        (void)send; (void)banks; (void)output; (void)rows; (void)participant; (void)stream;
        return false;
#endif
    }

    bool NCCLBackend::nativeRowsOnStream(
        NativeRowCollective operation, const void *send, void *receive,
        const NativeCollectiveRows &rows, CollectiveDataType dtype,
        CollectiveOp reduction, int participant, void *stream, unsigned long long *payload_bytes)
    {
#ifdef HAVE_NCCL
        if (!initialized_ || !coordinator_ || !is_multi_gpu_single_process_)
        {
            last_error_ = "NCCL live rows require an initialized rank-local communicator";
            return false;
        }
        if (!coordinator_->nativeRowsOnStream(operation, send, receive, rows, dtype,
                reduction, participant, stream, payload_bytes))
        {
            last_error_ = "NCCL live-row enqueue failed: " + coordinator_->lastError();
            return false;
        }
        return true;
#else
        (void)operation; (void)send; (void)receive; (void)rows; (void)dtype;
        (void)reduction; (void)participant; (void)stream; (void)payload_bytes;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::reduceScatterSingleDeviceOnStream(
        const void *send_buf, void *recv_buf, size_t receive_count,
        CollectiveDataType dtype, int device_idx, void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_ || !coordinator_ || !is_multi_gpu_single_process_)
        {
            last_error_ = "NCCL native reduce-scatter requires an initialized rank-local communicator";
            return false;
        }
        // The coordinator records directly on this participant's exact stream;
        // its worker queue and private streams do not participate in capture.
        if (!coordinator_->reduceScatterSingleDeviceOnStream(
                send_buf, recv_buf, receive_count, dtype, device_idx, stream))
        {
            last_error_ = "NCCL reduce-scatter enqueue failed: " + coordinator_->lastError();
            return false;
        }
        return true;
#else
        (void)send_buf; (void)recv_buf; (void)receive_count;
        (void)dtype; (void)device_idx; (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::allgatherSingleDeviceOnStream(
        const void *send_buf,
        void *recv_buf,
        size_t send_count,
        CollectiveDataType dtype,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "No NCCLCoordinator";
            return false;
        }

        if (!coordinator_->allgatherSingleDeviceOnStream(
                send_buf, recv_buf, send_count, dtype, device_idx, stream))
        {
            last_error_ = "NCCLCoordinator allgatherSingleDeviceOnStream failed: " +
                          coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)send_buf;
        (void)recv_buf;
        (void)send_count;
        (void)dtype;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::supportsAllgatherSingleDeviceOnStream() const
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool NCCLBackend::broadcastSingleDeviceOnStream(
        const void *send_buf,
        void *recv_buf,
        size_t count,
        CollectiveDataType dtype,
        int root,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "No NCCLCoordinator";
            return false;
        }

        if (!coordinator_->broadcastSingleDeviceOnStream(
                send_buf, recv_buf, count, dtype, root, device_idx, stream))
        {
            last_error_ = "NCCLCoordinator broadcastSingleDeviceOnStream failed: " +
                          coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)send_buf;
        (void)recv_buf;
        (void)count;
        (void)dtype;
        (void)root;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::supportsBroadcastSingleDeviceOnStream() const
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool NCCLBackend::supportsFusedFP32ViaFP16BroadcastSingleDeviceOnStream() const noexcept
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ &&
               coordinator_->supportsFusedFP32ViaFP16BroadcastSingleDeviceOnStream();
#else
        return false;
#endif
    }

    bool NCCLBackend::broadcastFP32ViaFP16SingleDeviceOnStream(
        const void *send_buf,
        void *recv_buf,
        size_t count,
        int root,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_ || !coordinator_)
        {
            last_error_ = "NCCLBackend not initialized for fused FP32-via-FP16 broadcast";
            return false;
        }
        if (!coordinator_->broadcastFP32ViaFP16SingleDeviceOnStream(
                send_buf, recv_buf, count, root, device_idx, stream))
        {
            last_error_ = "NCCLCoordinator broadcastFP32ViaFP16SingleDeviceOnStream failed: " +
                          coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }
        return true;
#else
        (void)send_buf;
        (void)recv_buf;
        (void)count;
        (void)root;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::supportsPackedBroadcastSingleDeviceOnStream() const
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ &&
               coordinator_->supportsPackedBroadcastSingleDeviceOnStream();
#else
        return false;
#endif
    }

    bool NCCLBackend::supportsPeerPushRowShardedSingleDeviceOnStream() const noexcept
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ &&
               coordinator_->supportsPeerPushRowShardedSingleDeviceOnStream();
#else
        return false;
#endif
    }

    bool NCCLBackend::exportPeerPushBinding(int device_idx, PeerPushBinding &out_binding) const noexcept
    {
#ifdef HAVE_NCCL
        if (!supportsPeerPushRowShardedSingleDeviceOnStream())
            return false;
        return coordinator_->exportPeerPushBinding(device_idx, out_binding);
#else
        (void)device_idx;
        (void)out_binding;
        return false;
#endif
    }

    bool NCCLBackend::announcePeerBank(int device_idx, std::uint16_t *bank)
    {
#ifdef HAVE_NCCL
        return supportsPeerPushRowShardedSingleDeviceOnStream() && coordinator_->announcePeerBank(device_idx, bank);
#else
        (void)device_idx;
        (void)bank;
        return false;
#endif
    }

    bool NCCLBackend::peerPushReduceScatterRowsSingleDeviceOnStream(
        const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
        std::size_t rows, std::size_t columns, bool via_fp16,
        int device_idx, void *stream,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
    {
#ifdef HAVE_NCCL
        if (!initialized_ || !coordinator_)
        {
            last_error_ = "NCCLBackend not initialized for row-sharded PeerPush ReduceScatter";
            return false;
        }
        if (!coordinator_->peerPushReduceScatterRowsSingleDeviceOnStream(
                send_buf, recv_buf, live_rows, rows, columns, via_fp16, device_idx, stream,
                payload_bytes, metadata_bytes))
        {
            last_error_ = coordinator_->lastError();
            return false;
        }
        return true;
#else
        (void)send_buf; (void)recv_buf; (void)live_rows; (void)rows; (void)columns;
        (void)via_fp16; (void)device_idx; (void)stream; (void)payload_bytes; (void)metadata_bytes;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::peerPushAllGatherRowsFP32SingleDeviceOnStream(
        const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
        std::size_t rows, std::size_t columns,
        int device_idx, void *stream,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
    {
#ifdef HAVE_NCCL
        if (!initialized_ || !coordinator_)
        {
            last_error_ = "NCCLBackend not initialized for row-sharded PeerPush AllGather";
            return false;
        }
        if (!coordinator_->peerPushAllGatherRowsFP32SingleDeviceOnStream(
                send_buf, recv_buf, live_rows, rows, columns, device_idx, stream,
                payload_bytes, metadata_bytes))
        {
            last_error_ = coordinator_->lastError();
            return false;
        }
        return true;
#else
        (void)send_buf; (void)recv_buf; (void)live_rows; (void)rows; (void)columns;
        (void)device_idx; (void)stream; (void)payload_bytes; (void)metadata_bytes;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::peerPushBroadcastLastRowFP32SingleDeviceOnStream(
        const float *trunk_shard, float *trunk_row0, std::size_t trunk_cols,
        const float *gates_shard, float *gates_row0, std::size_t gate_cols,
        const std::int32_t *live_rows, std::size_t rows,
        int device_idx, void *stream,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
    {
#ifdef HAVE_NCCL
        if (!initialized_ || !coordinator_)
        {
            last_error_ = "NCCLBackend not initialized for row-sharded PeerPush LastRow broadcast";
            return false;
        }
        if (!coordinator_->peerPushBroadcastLastRowFP32SingleDeviceOnStream(
                trunk_shard, trunk_row0, trunk_cols, gates_shard, gates_row0, gate_cols,
                live_rows, rows, device_idx, stream, payload_bytes, metadata_bytes))
        {
            last_error_ = coordinator_->lastError();
            return false;
        }
        return true;
#else
        (void)trunk_shard; (void)trunk_row0; (void)trunk_cols; (void)gates_shard;
        (void)gates_row0; (void)gate_cols; (void)live_rows; (void)rows;
        (void)device_idx; (void)stream; (void)payload_bytes; (void)metadata_bytes;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::broadcastPackedSingleDeviceOnStream(
        const PeerPushPackedBroadcastPacket &packet,
        int root,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_ || !coordinator_)
        {
            last_error_ = "NCCLBackend not initialized for packed broadcast";
            return false;
        }
        if (!coordinator_->broadcastPackedSingleDeviceOnStream(packet, root, device_idx, stream))
        {
            last_error_ = "NCCLCoordinator broadcastPackedSingleDeviceOnStream failed: " +
                          coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }
        return true;
#else
        (void)packet;
        (void)root;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::groupedP2PSingleDeviceOnStream(
        const std::vector<CollectiveP2POp> &ops,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            return false;
        }
        if (!coordinator_)
        {
            last_error_ = "No NCCLCoordinator";
            return false;
        }
        if (!coordinator_->groupedP2PSingleDeviceOnStream(ops, device_idx, stream))
        {
            last_error_ = "NCCLCoordinator groupedP2PSingleDeviceOnStream failed: " +
                          coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }
        return true;
#else
        (void)ops;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::supportsGroupedP2PSingleDeviceOnStream() const
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool NCCLBackend::broadcastMultiOnStreams(
        const std::vector<const void *> &send_bufs,
        const std::vector<void *> &recv_bufs,
        size_t count,
        CollectiveDataType dtype,
        int root,
        const std::vector<void *> &streams)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "broadcastMultiOnStreams requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (send_bufs.size() != static_cast<size_t>(num_ranks_) ||
            recv_bufs.size() != static_cast<size_t>(num_ranks_) ||
            streams.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer/stream count does not match GPU count";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "NCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->broadcastMultiOnStreams(send_bufs, recv_bufs, count, dtype, root, streams))
        {
            last_error_ = "NCCLCoordinator broadcastMultiOnStreams failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)send_bufs;
        (void)recv_bufs;
        (void)count;
        (void)dtype;
        (void)root;
        (void)streams;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::supportsBroadcastMultiOnStreams() const
    {
#ifdef HAVE_NCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool NCCLBackend::allgatherMulti(const std::vector<const void *> &send_buffers,
                                     const std::vector<void *> &recv_buffers, size_t send_count,
                                     CollectiveDataType dtype)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "allgatherMulti requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (send_buffers.size() != static_cast<size_t>(num_ranks_) ||
            recv_buffers.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer count does not match GPU count";
            LOG_ERROR(last_error_);
            return false;
        }

        // Delegate to coordinator
        if (!coordinator_)
        {
            last_error_ = "NCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allgatherMulti(send_buffers, recv_buffers, send_count, dtype))
        {
            last_error_ = "NCCLCoordinator allgatherMulti failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)send_buffers;
        (void)recv_buffers;
        (void)send_count;
        (void)dtype;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::allgatherMultiWithComputeDeps(
        const std::vector<const void *> &send_buffers,
        const std::vector<void *> &recv_buffers,
        size_t send_count,
        CollectiveDataType dtype)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "allgatherMultiWithComputeDeps requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (send_buffers.size() != static_cast<size_t>(num_ranks_) ||
            recv_buffers.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer count does not match GPU count";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "NCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allgatherMultiWithComputeDeps(send_buffers, recv_buffers, send_count, dtype))
        {
            last_error_ = "NCCLCoordinator allgatherMultiWithComputeDeps failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)send_buffers;
        (void)recv_buffers;
        (void)send_count;
        (void)dtype;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::broadcastMulti(const std::vector<void *> &buffers, size_t count,
                                     CollectiveDataType dtype, int root)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "broadcastMulti requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (buffers.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer count (" + std::to_string(buffers.size()) +
                          ") does not match GPU count (" + std::to_string(num_ranks_) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        if (root < 0 || root >= num_ranks_)
        {
            last_error_ = "Invalid root rank: " + std::to_string(root);
            LOG_ERROR(last_error_);
            return false;
        }

        // Delegate to coordinator
        if (!coordinator_)
        {
            last_error_ = "NCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->broadcastMulti(buffers, count, dtype, root))
        {
            last_error_ = "NCCLCoordinator broadcastMulti failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)root;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::reduceMulti(const std::vector<void *> &buffers, size_t count,
                                  CollectiveDataType dtype, CollectiveOp op, int root)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "reduceMulti requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (buffers.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer count (" + std::to_string(buffers.size()) +
                          ") does not match GPU count (" + std::to_string(num_ranks_) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        if (root < 0 || root >= num_ranks_)
        {
            last_error_ = "Invalid root rank: " + std::to_string(root);
            LOG_ERROR(last_error_);
            return false;
        }

        int dtype_int = toNcclDataTypeInt(dtype);
        int op_int = toNcclRedOpInt(op);
        std::string nccl_error;

        // Use group API for multi-GPU single-process
        if (!nccl_backend_detail::ncclGroupStartWrapper(nccl_error))
        {
            last_error_ = "ncclGroupStart failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        for (int i = 0; i < num_ranks_; ++i)
        {
            nccl_backend_detail::cudaSetDeviceOrdinal(device_ordinals_[i]);
            // Send buffer is each GPU's buffer, receive buffer is root's buffer
            // For non-root GPUs, recvbuff is ignored by NCCL, but we still pass the root's buffer
            void *recvbuff = buffers[root];
            if (!nccl_backend_detail::ncclReduceInGroupWrapper(buffers[i], recvbuff, count,
                                                               dtype_int, op_int, root,
                                                               all_comms_[i], all_streams_[i], nccl_error))
            {
                last_error_ = "ncclReduce failed for GPU " + std::to_string(i) + ": " + nccl_error;
                LOG_ERROR(last_error_);
                nccl_backend_detail::ncclGroupEndWrapper(nccl_error);
                return false;
            }
        }

        if (!nccl_backend_detail::ncclGroupEndWrapper(nccl_error))
        {
            last_error_ = "ncclGroupEnd failed: " + nccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)op;
        (void)root;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::reduceScatterMulti(
        const std::vector<const void *> &send_buffers,
        const std::vector<void *> &recv_buffers,
        size_t recv_count,
        CollectiveDataType dtype,
        CollectiveOp op)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "reduceScatterMulti requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (send_buffers.size() != static_cast<size_t>(num_ranks_) ||
            recv_buffers.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer count mismatch: send=" + std::to_string(send_buffers.size()) +
                          ", recv=" + std::to_string(recv_buffers.size()) +
                          ", expected=" + std::to_string(num_ranks_);
            LOG_ERROR(last_error_);
            return false;
        }

        // Delegate to coordinator
        if (!coordinator_)
        {
            last_error_ = "NCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->reduceScatterMulti(send_buffers, recv_buffers, recv_count, dtype, op))
        {
            last_error_ = "NCCLCoordinator reduceScatterMulti failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)send_buffers;
        (void)recv_buffers;
        (void)recv_count;
        (void)dtype;
        (void)op;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLBackend::sendrecvMulti(
        void *src_buffer,
        void *dst_buffer,
        size_t count,
        CollectiveDataType dtype,
        int src_gpu,
        int dst_gpu)
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            last_error_ = "NCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (count == 0)
            return true;

        if (!src_buffer || !dst_buffer)
        {
            last_error_ = "sendrecvMulti requires non-null buffers for non-zero transfers";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "sendrecvMulti requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (src_gpu < 0 || src_gpu >= num_ranks_ || dst_gpu < 0 || dst_gpu >= num_ranks_)
        {
            last_error_ = "sendrecvMulti: Invalid GPU indices src=" + std::to_string(src_gpu) +
                          ", dst=" + std::to_string(dst_gpu) +
                          " (valid: 0-" + std::to_string(num_ranks_ - 1) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        if (src_gpu == dst_gpu)
        {
            last_error_ = "sendrecvMulti requires distinct source and destination GPUs";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "sendrecvMulti requires an initialized NCCLCoordinator";
            LOG_ERROR(last_error_);
            return false;
        }

        const size_t dtype_bytes = collectiveDataTypeByteSize(dtype);
        if (dtype_bytes == 0 || count > (std::numeric_limits<size_t>::max)() / dtype_bytes)
        {
            last_error_ = "sendrecvMulti invalid transfer size";
            LOG_ERROR(last_error_);
            return false;
        }

        const size_t bytes = count * dtype_bytes;
        if (!coordinator_->copy(dst_buffer, dst_gpu, src_buffer, src_gpu, bytes))
        {
            last_error_ = "sendrecvMulti NCCLCoordinator copy failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }
        return true;
#else
        (void)src_buffer;
        (void)dst_buffer;
        (void)count;
        (void)dtype;
        (void)src_gpu;
        (void)dst_gpu;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    // =========================================================================
    // Synchronization
    // =========================================================================

    bool NCCLBackend::synchronize()
    {
#ifdef HAVE_NCCL
        if (!initialized_)
        {
            return true;
        }

        // In multi-GPU single-process mode, synchronize via coordinator
        if (is_multi_gpu_single_process_)
        {
            if (!coordinator_)
            {
                last_error_ = "NCCLCoordinator not initialized";
                LOG_ERROR(last_error_);
                return false;
            }
            if (!coordinator_->synchronize())
            {
                last_error_ = "NCCLCoordinator synchronize failed: " + coordinator_->lastError();
                LOG_ERROR(last_error_);
                return false;
            }
            return true;
        }

        if (!nccl_backend_detail::cudaSynchronizeStream(stream_))
        {
            last_error_ = "cudaStreamSynchronize failed";
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        return true;
#endif
    }

    // =========================================================================
    // Type Conversion Helpers (removed - now using int-based converters above)
    // =========================================================================
    // See toNcclDataTypeInt() and toNcclRedOpInt() for the portable implementations.

    // =========================================================================
    // Data Copy Operations
    // =========================================================================

    bool NCCLBackend::copy(void *dst_ptr, DeviceId dst_device,
                           const void *src_ptr, DeviceId src_device,
                           size_t bytes)
    {
#ifdef HAVE_NCCL
        // NCCLBackend only supports CUDA↔CUDA copies
        if (!src_device.is_cuda() || !dst_device.is_cuda())
        {
            LOG_DEBUG("NCCLBackend::copy: requires CUDA devices, got "
                      << src_device.toString() << " -> " << dst_device.toString());
            return false;
        }

        if (bytes == 0)
            return true;
        if (!dst_ptr || !src_ptr)
            return false;

        int src_idx = src_device.toKernelDeviceIndex();
        int dst_idx = dst_device.toKernelDeviceIndex();

        // Same-device copy: use cudaMemcpy directly (no coordinator needed)
        if (src_device == dst_device && !coordinator_)
        {
            if (!nccl_backend_detail::cudaMemcpySameDevice(dst_ptr, src_ptr, bytes, src_idx))
            {
                last_error_ = "NCCLBackend::copy: cudaMemcpySameDevice failed: " +
                              nccl_backend_detail::cudaGetLastErrorString();
                LOG_ERROR(last_error_);
                return false;
            }
            return true;
        }

        // Cross-device or coordinator-available: require coordinator
        if (!coordinator_)
        {
            last_error_ = "NCCLBackend::copy: coordinator not initialized for cross-device copy";
            LOG_ERROR(last_error_);
            return false;
        }

        // Delegate to coordinator (handles both same-device and cross-device)
        if (!coordinator_->copy(dst_ptr, dst_idx, src_ptr, src_idx, bytes))
        {
            last_error_ = "NCCLBackend::copy: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }
        return true;
#else
        (void)dst_ptr;
        (void)dst_device;
        (void)src_ptr;
        (void)src_device;
        (void)bytes;
        return false;
#endif
    }

    bool NCCLBackend::copyOnStreams(void *dst_ptr, DeviceId dst_device,
                                const void *src_ptr, DeviceId src_device,
                                size_t bytes, void *source_stream,
                                void *destination_stream)
    {
#ifdef HAVE_NCCL
        if (!source_stream || !destination_stream)
            return false;

        // NCCLBackend only supports CUDA↔CUDA copies
        if (!src_device.is_cuda() || !dst_device.is_cuda())
        {
            LOG_DEBUG("NCCLBackend::copyOnStreams: requires CUDA devices, got "
                      << src_device.toString() << " -> " << dst_device.toString());
            return false;
        }

        if (bytes == 0)
            return true;
        if (!dst_ptr || !src_ptr)
            return false;

        int src_idx = src_device.toKernelDeviceIndex();
        int dst_idx = dst_device.toKernelDeviceIndex();

        // Require coordinator for all copies
        if (!coordinator_)
        {
            last_error_ = "NCCLBackend::copyOnStreams: coordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        // Delegate to coordinator async copy (enqueues work, returns immediately)
        // TransferEngine publishes completion on the exact endpoint streams.
        if (!coordinator_->copyOnStreams(dst_ptr, dst_idx, src_ptr, src_idx, bytes, source_stream, destination_stream))
        {
            last_error_ = "NCCLBackend::copyOnStreams: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }
        return true;
#else
        (void)dst_ptr;
        (void)dst_device;
        (void)src_ptr;
        (void)src_device;
        (void)bytes;
        (void)source_stream;
        (void)destination_stream;
        return false;
#endif
    }

    bool NCCLBackend::supportsCopy(DeviceId src_device, DeviceId dst_device) const
    {
#ifdef HAVE_NCCL
        if (!src_device.is_cuda() || !dst_device.is_cuda())
        {
            return false;
        }

        // Same-device copy is always supported via cudaMemcpy (no coordinator needed)
        if (src_device == dst_device)
        {
            return true;
        }

        // Cross-device copies require coordinator (NCCL send/recv or NVLink)
        // Coordinator handles: cross-device via best available transport (NVLink, P2P, or host staging)
        return coordinator_ != nullptr;
#else
        (void)src_device;
        (void)dst_device;
        return false;
#endif
    }

} // namespace llaminar2
