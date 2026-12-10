/**
 * @file RCCLBackend.cpp
 * @brief RCCL-based collective backend implementation
 *
 * All HIP runtime and RCCL API calls are isolated in RCCLBackendHIP.cpp to avoid
 * conflicts with CUDA headers when building with both CUDA and ROCm support.
 * RCCL is loaded dynamically via dlopen to avoid symbol conflicts with NCCL.
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#include "RCCLBackend.h"
#include "../coordinators/RCCLCoordinator.h"
#include "collective/RankOrderedPeerPushOptIn.h"
#include "../../utils/Logger.h"

#include <algorithm>
#include <exception>
#include <set>

#ifdef HAVE_RCCL
#include <mpi.h>
#include <atomic>
#include <thread>
#include <string>
#include <cstring>
#include <cstdlib> // for setenv
#include <limits>

// Forward declarations for HIP and RCCL wrappers (implemented in RCCLBackendHIP.cpp)
namespace llaminar2
{
    namespace rccl_backend_detail
    {
        // HIP runtime wrappers
        bool hipSetDeviceOrdinal(int device_ordinal);
        bool hipGetDeviceCountWrapper(int *count);
        bool hipCheckP2PAvailable(const std::vector<int> &device_ordinals);
        bool hipEnablePeerAccessForDevices(const std::vector<int> &device_ordinals, std::string &error_out);
        bool hipCreateStream(void **stream_ptr);
        bool hipDestroyStream(void *stream);
        bool hipSynchronizeStream(void *stream);
        std::string hipGetLastErrorString();
        std::string hipErrorToString(int error_code);

        // RCCL pre-initialization (checks P2P, sets env vars, loads RCCL)
        bool rcclPreInitialize(const std::vector<int> &device_ordinals, bool &p2p_available_out);

        // RCCL unique ID
        size_t rcclUniqueIdSize();
        bool rcclGetUniqueIdWrapper(void *id_out);

        // RCCL communicator management
        bool rcclCommInitRankWrapper(void **comm_out, int nranks, void *unique_id, int rank, std::string &error_out);
        bool rcclCommInitAllWrapper(void **comms_out, int ndevs, const int *devlist, std::string &error_out);
        void rcclCommDestroyWrapper(void *comm);
        void rcclCommAbortWrapper(void *comm);
        void rcclPrimeAndDestroyComm(void *comm, void *stream);

        // RCCL collective operations
        bool rcclAllReduceWrapper(void *sendbuff, void *recvbuff, size_t count,
                                  int dtype_int, int op_int, void *comm, void *stream,
                                  std::string &error_out);
        bool rcclAllGatherWrapper(const void *sendbuff, void *recvbuff, size_t sendcount,
                                  int dtype_int, void *comm, void *stream,
                                  std::string &error_out);
        bool rcclBroadcastWrapper(void *buff, size_t count, int dtype_int, int root,
                                  void *comm, void *stream, std::string &error_out);
        bool rcclReduceScatterWrapper(const void *sendbuff, void *recvbuff, size_t recvcount,
                                      int dtype_int, int op_int, void *comm, void *stream,
                                      std::string &error_out);

        // RCCL group operations (for multi-GPU single process)
        bool rcclGroupStartWrapper(std::string &error_out);
        bool rcclGroupEndWrapper(std::string &error_out);

        // Reduce operations (for heterogeneous intra-domain reduce)
        bool rcclReduceInGroupWrapper(const void *sendbuff, void *recvbuff, size_t count,
                                      int dtype_int, int op_int, int root,
                                      void *comm, void *stream, std::string &error_out);

        // Reduce-scatter operations (for bandwidth-efficient heterogeneous allreduce)
        bool rcclReduceScatterInGroupWrapper(const void *sendbuff, void *recvbuff, size_t recvcount,
                                             int dtype_int, int op_int, void *comm, void *stream,
                                             std::string &error_out);

        // Point-to-point operations (for allgatherv emulation)
        bool rcclSendWrapper(const void *sendbuff, size_t count, int dtype_int, int peer,
                             void *comm, void *stream, std::string &error_out);
        bool rcclRecvWrapper(void *recvbuff, size_t count, int dtype_int, int peer,
                             void *comm, void *stream, std::string &error_out);

        // Device memory copy operations
        bool hipMemcpySameDevice(void *dst, const void *src, size_t bytes, int device_ordinal);
        bool hipMemcpyPeerDevice(void *dst, int dst_device, const void *src, int src_device, size_t bytes);
        bool hipMemcpyAsyncSameDevice(void *dst, const void *src, size_t bytes, int device_ordinal, void *stream);
        bool hipMemcpyPeerAsyncDevice(void *dst, int dst_device, const void *src, int src_device, size_t bytes, void *stream);
        bool hipCanAccessPeerDevice(int dst_device, int src_device);
        bool hipEnablePeerAccessDevice(int peer_device);

        // Host staging memory operations (for non-P2P fallback)
        void *hipHostMallocWrapper(size_t bytes);
        bool hipHostFreeWrapper(void *ptr);
        bool hipMemcpyD2H(void *dst_host, const void *src_device, size_t bytes, int src_device_ordinal);
        bool hipMemcpyH2D(void *dst_device, const void *src_host, size_t bytes, int dst_device_ordinal);
        bool hipMemcpyD2HAsync(void *dst_host, const void *src_device, size_t bytes, int src_device_ordinal, void *stream);
        bool hipMemcpyH2DAsync(void *dst_device, const void *src_host, size_t bytes, int dst_device_ordinal, void *stream);
    } // namespace rccl_backend_detail
} // namespace llaminar2

// Helper macro for HIP wrapper error checking
#define HIP_WRAPPER_CHECK(cmd, msg)                                                                      \
    do                                                                                                   \
    {                                                                                                    \
        if (!(cmd))                                                                                      \
        {                                                                                                \
            last_error_ = std::string(msg) + " failed: " + rccl_backend_detail::hipGetLastErrorString(); \
            LOG_ERROR(last_error_);                                                                      \
            return false;                                                                                \
        }                                                                                                \
    } while (0)

#endif // HAVE_RCCL

namespace llaminar2
{

    // =========================================================================
    // Static coordinator pool
    // =========================================================================

    std::mutex RCCLBackend::coordinator_pool_mutex_;
    std::vector<RCCLBackend::PooledCoordinatorEntry>
        RCCLBackend::coordinator_pool_;
    std::unordered_map<std::string, RCCLBackend::ActiveCoordinatorEntry>
        RCCLBackend::active_coordinator_owners_;

    std::string RCCLBackend::makePoolKey(const std::vector<int> &device_ordinals)
    {
        std::string key;
        for (size_t i = 0; i < device_ordinals.size(); ++i)
        {
            if (i > 0)
                key += ",";
            key += std::to_string(device_ordinals[i]);
        }
        return key;
    }

    void RCCLBackend::registerActiveCoordinatorOwnerLocked()
    {
        if (coordinator_owner_registered_ || !coordinator_ ||
            device_ordinals_.empty())
        {
            LOG_ERROR(
                "[RCCLBackend] Invalid active coordinator-owner publication");
            std::terminate();
        }

        const std::string key = makePoolKey(device_ordinals_);
        auto [entry, inserted] = active_coordinator_owners_.try_emplace(
            key,
            ActiveCoordinatorEntry{
                .device_ordinals = device_ordinals_,
                .owners = 0u,
            });
        if (!inserted && entry->second.device_ordinals != device_ordinals_)
        {
            LOG_ERROR(
                "[RCCLBackend] Active coordinator key collision for devices ["
                << key << "]");
            std::terminate();
        }
        ++entry->second.owners;
        coordinator_owner_registered_ = true;
    }

    void RCCLBackend::unregisterActiveCoordinatorOwnerLocked() noexcept
    {
        if (!coordinator_owner_registered_)
            return;

        const std::string key = makePoolKey(device_ordinals_);
        const auto entry = active_coordinator_owners_.find(key);
        if (entry == active_coordinator_owners_.end() ||
            entry->second.owners == 0u ||
            entry->second.device_ordinals != device_ordinals_)
        {
            LOG_ERROR(
                "[RCCLBackend] Lost active coordinator-owner publication for devices ["
                << key << "]");
            std::terminate();
        }

        --entry->second.owners;
        if (entry->second.owners == 0u)
            active_coordinator_owners_.erase(entry);
        coordinator_owner_registered_ = false;
    }

    CollectiveRuntimeRetirementReceipt
    RCCLBackend::retireRuntimeGenerationResources(DeviceId device)
    {
        CollectiveRuntimeRetirementReceipt receipt;
        receipt.device = device;
        if (!device.is_rocm())
        {
            receipt.state =
                CollectiveRuntimeRetirementState::InvalidDevice;
            receipt.diagnostic =
                "RCCL runtime retirement requires one exact ROCm device";
            return receipt;
        }

        std::vector<std::shared_ptr<RCCLCoordinator>> retiring;
        {
            std::lock_guard<std::mutex> lock(coordinator_pool_mutex_);

            /* A pooled clique that intersects the requested device is one
             * indivisible native-runtime owner. Include all of its peer
             * ordinals when checking for a still-live backend so cleanup never
             * tears down a communicator beside another active user. */
            std::set<int> affected_ordinals{device.rocm_ordinal()};
            bool expanded = true;
            while (expanded)
            {
                expanded = false;
                for (const auto &entry : coordinator_pool_)
                {
                    const bool intersects = std::any_of(
                        entry.device_ordinals.begin(),
                        entry.device_ordinals.end(),
                        [&](int ordinal)
                        { return affected_ordinals.contains(ordinal); });
                    if (!intersects)
                        continue;
                    const std::size_t before = affected_ordinals.size();
                    affected_ordinals.insert(
                        entry.device_ordinals.begin(),
                        entry.device_ordinals.end());
                    expanded = expanded ||
                               affected_ordinals.size() != before;
                }
            }

            for (const auto &[key, active] :
                 active_coordinator_owners_)
            {
                (void)key;
                const bool intersects = std::any_of(
                    active.device_ordinals.begin(),
                    active.device_ordinals.end(),
                    [&](int ordinal)
                    { return affected_ordinals.contains(ordinal); });
                if (intersects)
                    receipt.active_owners += active.owners;
            }
            if (receipt.active_owners != 0u)
            {
                receipt.state =
                    CollectiveRuntimeRetirementState::ActiveOwner;
                receipt.diagnostic =
                    "one or more live RCCL backends still own the requested HIP runtime generation";
                return receipt;
            }

            for (auto entry = coordinator_pool_.begin();
                 entry != coordinator_pool_.end();)
            {
                const bool intersects = std::any_of(
                    entry->device_ordinals.begin(),
                    entry->device_ordinals.end(),
                    [&](int ordinal)
                    { return affected_ordinals.contains(ordinal); });
                if (!intersects)
                {
                    ++entry;
                    continue;
                }

                if (entry->coordinator)
                    retiring.push_back(std::move(entry->coordinator));
                entry = coordinator_pool_.erase(entry);
            }
        }

        /* Coordinator shutdown enters HIP/RCCL and joins its owner thread.
         * Never hold the registry mutex across those external runtimes. */
        for (auto &coordinator : retiring)
        {
            coordinator->shutdown();
            coordinator.reset();
        }

        receipt.retired_inactive_owners = retiring.size();
        receipt.state = CollectiveRuntimeRetirementState::Complete;
        return receipt;
    }

    void RCCLBackend::drainCoordinatorPool()
    {
        std::vector<std::shared_ptr<RCCLCoordinator>> retiring;
        {
            std::lock_guard<std::mutex> lock(coordinator_pool_mutex_);
            if (!active_coordinator_owners_.empty())
            {
                LOG_ERROR(
                    "[RCCLBackend] Process shutdown found live coordinator owners");
                std::terminate();
            }
            retiring.reserve(coordinator_pool_.size());
            for (auto &entry : coordinator_pool_)
            {
                if (entry.coordinator)
                    retiring.push_back(std::move(entry.coordinator));
            }
            coordinator_pool_.clear();
        }

        if (!retiring.empty())
        {
            LOG_DEBUG(
                "[RCCLBackend] Draining coordinator pool ("
                << retiring.size() << " entries)");
        }
        for (auto &coordinator : retiring)
        {
            coordinator->shutdown();
            coordinator.reset();
        }
    }

    // =========================================================================
    // Constructor / Destructor
    // =========================================================================

    RCCLBackend::RCCLBackend(std::shared_ptr<IMPIContext> mpi_ctx, RankOrderedQuotePolicy peer_quote)
        : mpi_ctx_(std::move(mpi_ctx)), peer_quote_(peer_quote)
    {
        LOG_DEBUG("RCCLBackend: Created" << (mpi_ctx_ ? " with MPI context (world_size=" + std::to_string(mpi_ctx_->world_size()) + ")" : ""));
    }

    RCCLBackend::~RCCLBackend()
    {
        if (initialized_)
        {
            shutdown();
        }
    }

    // =========================================================================
    // Availability Check
    // =========================================================================

    bool RCCLBackend::isAvailable() const
    {
#ifdef HAVE_RCCL
        int rocm_device_count = 0;
        bool success = rccl_backend_detail::hipGetDeviceCountWrapper(&rocm_device_count);
        return (success && rocm_device_count > 0);
#else
        return false;
#endif
    }

#ifdef HAVE_RCCL

    // =========================================================================
    // Type Conversion Helpers
    // =========================================================================

    int RCCLBackend::toRcclDataTypeInt(CollectiveDataType dtype)
    {
        switch (dtype)
        {
        case CollectiveDataType::FLOAT32:
            return 0;
        case CollectiveDataType::FLOAT16:
            return 1;
        case CollectiveDataType::BFLOAT16:
            return 2;
        case CollectiveDataType::INT32:
            return 3;
        case CollectiveDataType::INT8:
            return 4;
        default:
            return 0;
        }
    }

    static size_t collectiveDataTypeByteSize(CollectiveDataType dtype)
    {
        switch (dtype)
        {
        case CollectiveDataType::FLOAT32:
        case CollectiveDataType::INT32:
            return 4;
        case CollectiveDataType::FLOAT16:
        case CollectiveDataType::BFLOAT16:
            return 2;
        case CollectiveDataType::INT8:
            return 1;
        }
        return 0;
    }

    int RCCLBackend::toRcclRedOpInt(CollectiveOp op)
    {
        switch (op)
        {
        case CollectiveOp::ALLREDUCE_SUM:
            return 0;
        case CollectiveOp::ALLREDUCE_MAX:
            return 3;
        case CollectiveOp::ALLREDUCE_MIN:
            return 2;
        default:
            return 0;
        }
    }

#endif // HAVE_RCCL

    // =========================================================================
    // Lifecycle
    // =========================================================================

    bool RCCLBackend::initialize(const DeviceGroup &group)
    {
#ifdef HAVE_RCCL
        if (initialized_)
        {
            LOG_WARN("RCCLBackend::initialize: Already initialized, shutting down first");
            shutdown();
        }

        // Validate all devices are ROCm
        for (const auto &device : group.devices)
        {
            if (device.type != DeviceType::ROCm)
            {
                last_error_ = "RCCLBackend only supports ROCm devices";
                LOG_ERROR(last_error_);
                return false;
            }
        }

        // Determine if this is multi-process (MPI) or single-process
        const bool is_multi_process = mpi_ctx_ && mpi_ctx_->world_size() > 1;

        if (is_multi_process)
        {
            // Multi-process mode: use MPI world size/rank
            num_ranks_ = mpi_ctx_->world_size();
            local_rank_ = mpi_ctx_->rank();
        }
        else
        {
            // Single-process mode: use DeviceGroup size/rank
            num_ranks_ = static_cast<int>(group.size());
            local_rank_ = group.local_rank;
        }

        if (num_ranks_ < 1)
        {
            last_error_ = "RCCLBackend requires at least 1 device";
            LOG_ERROR(last_error_);
            return false;
        }

        // Set the HIP device for this rank
        DeviceId local_device = group.localDevice();
        HIP_WRAPPER_CHECK(rccl_backend_detail::hipSetDeviceOrdinal(local_device.ordinal),
                          "hipSetDevice(" + std::to_string(local_device.ordinal) + ")");

        // Create HIP stream
        HIP_WRAPPER_CHECK(rccl_backend_detail::hipCreateStream(&stream_),
                          "hipStreamCreate");

        // Create RCCL communicator
        if (is_multi_process)
        {
            // Multi-process: coordinate via MPI
            // Rank 0 generates unique ID, broadcasts to all ranks
            std::vector<char> id_buffer(rccl_backend_detail::rcclUniqueIdSize());

            if (mpi_ctx_->rank() == 0)
            {
                if (!rccl_backend_detail::rcclGetUniqueIdWrapper(id_buffer.data()))
                {
                    last_error_ = "rcclGetUniqueId failed";
                    LOG_ERROR(last_error_);
                    rccl_backend_detail::hipDestroyStream(stream_);
                    stream_ = nullptr;
                    return false;
                }
            }

            // Broadcast the unique ID from rank 0 to all other ranks
            int mpi_err = MPI_Bcast(id_buffer.data(), static_cast<int>(id_buffer.size()),
                                    MPI_BYTE, 0, mpi_ctx_->communicator());
            if (mpi_err != MPI_SUCCESS)
            {
                last_error_ = "MPI_Bcast of ncclUniqueId failed";
                LOG_ERROR(last_error_);
                rccl_backend_detail::hipDestroyStream(stream_);
                stream_ = nullptr;
                return false;
            }

            // All ranks initialize their communicator with the shared unique ID
            std::string rccl_error;
            if (!rccl_backend_detail::rcclCommInitRankWrapper(&comm_, num_ranks_,
                                                              id_buffer.data(), local_rank_, rccl_error))
            {
                last_error_ = "rcclCommInitRank failed (multi-process): " + rccl_error;
                LOG_ERROR(last_error_);
                rccl_backend_detail::hipDestroyStream(stream_);
                stream_ = nullptr;
                return false;
            }

            LOG_DEBUG("RCCLBackend: Initialized multi-process with " << num_ranks_
                                                                    << " MPI ranks, local_rank=" << local_rank_
                                                                    << ", device=" << local_device.ordinal);
        }
        else if (num_ranks_ == 1)
        {
            // Single GPU - create a trivial communicator
            std::string rccl_error;
            if (!rccl_backend_detail::rcclCommInitAllWrapper(&comm_, 1, nullptr, rccl_error))
            {
                last_error_ = "rcclCommInitAll failed: " + rccl_error;
                LOG_ERROR(last_error_);
                rccl_backend_detail::hipDestroyStream(stream_);
                stream_ = nullptr;
                return false;
            }
            LOG_DEBUG("RCCLBackend: Initialized single-GPU mode");
        }
        else
        {
            // Multi-GPU single process (no MPI context)
            // Use RCCLCoordinator which owns all RCCL comms/streams on a dedicated thread
            LOG_DEBUG("RCCLBackend: Single-process multi-GPU mode with " << num_ranks_ << " GPUs (using RCCLCoordinator)");

            is_multi_gpu_single_process_ = true;

            // The coordinator owns its own streams, so the stream_ created above
            // is not needed in multi-GPU mode. Destroy it to avoid orphaned resources.
            if (stream_)
            {
                rccl_backend_detail::hipDestroyStream(stream_);
                stream_ = nullptr;
            }

            // Store device ordinals from the group
            device_ordinals_.clear();
            for (const auto &device : group.devices)
            {
                device_ordinals_.push_back(device.ordinal);
            }

            const auto peer_request = rankOrderedPeerPushRequest(peer_quote_);
            // The immutable admission choice is part of the original communicator identity.
            {
                std::lock_guard<std::mutex> pool_lock(coordinator_pool_mutex_);
                const std::string pool_key = makePoolKey(device_ordinals_);
                const auto pooled = std::find_if(
                    coordinator_pool_.begin(),
                    coordinator_pool_.end(),
                    [&](const PooledCoordinatorEntry &entry)
                    { return entry.device_ordinals == device_ordinals_ && entry.coordinator &&
                             entry.coordinator->rankOrderedPushRequest() == peer_request; });
                if (pooled != coordinator_pool_.end() &&
                    pooled->coordinator)
                {
                    coordinator_ = std::move(pooled->coordinator);
                    coordinator_pool_.erase(pooled);
                    LOG_DEBUG("RCCLBackend: Reused pooled RCCLCoordinator for devices [" << pool_key << "]");
                }
            }
            if (!coordinator_)
            {
                coordinator_ = std::make_shared<RCCLCoordinator>(peer_request);
                if (!coordinator_->initialize(device_ordinals_))
                {
                    last_error_ = "RCCLCoordinator initialization failed: " + coordinator_->lastError();
                    LOG_ERROR(last_error_);
                    coordinator_.reset();
                    device_ordinals_.clear();
                    is_multi_gpu_single_process_ = false;
                    return false;
                }
            }

            {
                std::lock_guard<std::mutex> pool_lock(
                    coordinator_pool_mutex_);
                registerActiveCoordinatorOwnerLocked();
            }

            LOG_DEBUG("RCCLBackend: Initialized multi-GPU single-process (via RCCLCoordinator) with "
                     << num_ranks_ << " GPU(s), local_rank=" << local_rank_);
        }

        initialized_ = true;
        return true;
#else
        (void)group;
        last_error_ = "RCCL not available (HAVE_RCCL not defined)";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    void RCCLBackend::setComputeStreams(const std::vector<void *> &compute_streams)
    {
        if (coordinator_)
        {
            coordinator_->setComputeStreams(compute_streams);
        }
    }

    void RCCLBackend::retireRankOrderedAttachmentAfterGraphRelease() noexcept
    {
#ifdef HAVE_RCCL
        if (coordinator_)
            coordinator_->retireRankOrderedAttachmentAfterGraphRelease();
#endif
    }

    void RCCLBackend::shutdown()
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            if (coordinator_owner_registered_)
            {
                LOG_ERROR(
                    "RCCLBackend: Uninitialized backend retained a live coordinator publication");
                std::terminate();
            }
            return;
        }

        // Clean up multi-GPU single-process resources
        if (is_multi_gpu_single_process_)
        {
            // Park coordinator in pool instead of destroying it.
            // Repeated ncclCommDestroy/ncclCommInit cycles trigger ROCm CLR
            // state accumulation (a known ROCm bug) that causes GPU memory access
            // faults. Pooling keeps the coordinator alive so subsequent RCCLBackend
            // instances reuse it without an init/destroy cycle.
            if (coordinator_)
            {
                if (!coordinator_->rankOrderedAttachmentAllowsPooling())
                {
                    // Unretired or failed attachment lifetimes cannot cross
                    // to a different model. Use the existing abort owner.
                    abort();
                    return;
                }
                std::lock_guard<std::mutex> pool_lock(coordinator_pool_mutex_);
                const std::string pool_key = makePoolKey(device_ordinals_);
                unregisterActiveCoordinatorOwnerLocked();
                coordinator_pool_.push_back(PooledCoordinatorEntry{
                    .device_ordinals = device_ordinals_,
                    .coordinator = std::move(coordinator_),
                });
                LOG_DEBUG("RCCLBackend: Parked RCCLCoordinator in pool for devices [" << pool_key << "]");
            }
            else if (coordinator_owner_registered_)
            {
                LOG_ERROR(
                    "RCCLBackend: Live coordinator publication has no coordinator owner");
                std::terminate();
            }
            coordinator_.reset();
            device_ordinals_.clear();
            is_multi_gpu_single_process_ = false;
        }

        // Destroy single-process communicator.
        // Use rcclPrimeAndDestroyComm which performs a trivial allreduce to force
        // RCCL to allocate its internal buffers, then uses ncclCommDestroy for
        // graceful cleanup. This avoids ROCm CLR crashes from both:
        // - ncclCommAbort/Destroy on unused communicators ("Memobj map" error)
        // - ncclCommAbort corrupting ROCm CLR state across repeated cycles
        if (comm_)
        {
            if (stream_)
            {
                rccl_backend_detail::hipSynchronizeStream(stream_);
            }
            rccl_backend_detail::rcclPrimeAndDestroyComm(comm_, stream_);
            comm_ = nullptr;
        }

        if (stream_)
        {
            rccl_backend_detail::hipDestroyStream(stream_);
            stream_ = nullptr;
        }

        initialized_ = false;
        LOG_DEBUG("RCCLBackend: Shutdown complete");
#endif
    }

    void RCCLBackend::abort()
    {
#ifdef HAVE_RCCL
        LOG_WARN("RCCLBackend: Aborting all collective operations");

        if (coordinator_)
        {
            {
                std::lock_guard<std::mutex> pool_lock(
                    coordinator_pool_mutex_);
                unregisterActiveCoordinatorOwnerLocked();
            }
            coordinator_->abortCommunicators();
            // After abort, the coordinator is non-functional and must not be pooled.
            coordinator_->shutdown();
            coordinator_.reset();
        }
        else if (coordinator_owner_registered_)
        {
            LOG_ERROR(
                "RCCLBackend: Abort found a live publication without a coordinator");
            std::terminate();
        }

        device_ordinals_.clear();
        is_multi_gpu_single_process_ = false;
        initialized_ = false;
        LOG_WARN("RCCLBackend: Abort complete");
#endif
    }

    // =========================================================================
    // Collective Operations
    // =========================================================================

    bool RCCLBackend::allreduce(
        void *buffer,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            return false;
        }

        std::string rccl_error;
        if (!rccl_backend_detail::rcclAllReduceWrapper(
                buffer, buffer, count,
                toRcclDataTypeInt(dtype), toRcclRedOpInt(op),
                comm_, stream_, rccl_error))
        {
            last_error_ = "rcclAllReduce failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffer;
        (void)count;
        (void)dtype;
        (void)op;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::allgather(
        const void *send_buf,
        void *recv_buf,
        size_t send_count,
        CollectiveDataType dtype)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            return false;
        }

        std::string rccl_error;
        if (!rccl_backend_detail::rcclAllGatherWrapper(
                send_buf, recv_buf, send_count,
                toRcclDataTypeInt(dtype),
                comm_, stream_, rccl_error))
        {
            last_error_ = "rcclAllGather failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)send_buf;
        (void)recv_buf;
        (void)send_count;
        (void)dtype;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::allgatherv(
        const void *send_buf,
        size_t send_count,
        void *recv_buf,
        const std::vector<int> &recv_counts,
        const std::vector<int> &displacements,
        CollectiveDataType dtype)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            return false;
        }

        // If all counts are equal, use regular allgather
        bool all_equal = true;
        for (size_t i = 1; i < recv_counts.size(); ++i)
        {
            if (recv_counts[i] != recv_counts[0])
            {
                all_equal = false;
                break;
            }
        }

        if (all_equal)
        {
            return allgather(send_buf, recv_buf, send_count, dtype);
        }

        // Variable counts - RCCL doesn't support this natively
        // Fall back to point-to-point sends/recvs
        std::string rccl_error;
        if (!rccl_backend_detail::rcclGroupStartWrapper(rccl_error))
        {
            last_error_ = "rcclGroupStart failed: " + rccl_error;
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
            if (!rccl_backend_detail::rcclSendWrapper(send_buf, send_count, toRcclDataTypeInt(dtype),
                                                      peer, comm_, stream_, rccl_error))
            {
                rccl_backend_detail::rcclGroupEndWrapper(rccl_error);
                last_error_ = "rcclSend failed in allgatherv: " + rccl_error;
                return false;
            }

            // Receive from peer at their offset
            char *recv_ptr = static_cast<char *>(recv_buf) + displacements[peer] * dtype_size;
            if (!rccl_backend_detail::rcclRecvWrapper(recv_ptr, recv_counts[peer], toRcclDataTypeInt(dtype),
                                                      peer, comm_, stream_, rccl_error))
            {
                rccl_backend_detail::rcclGroupEndWrapper(rccl_error);
                last_error_ = "rcclRecv failed in allgatherv: " + rccl_error;
                return false;
            }
        }

        if (!rccl_backend_detail::rcclGroupEndWrapper(rccl_error))
        {
            last_error_ = "rcclGroupEnd failed: " + rccl_error;
            return false;
        }

        return true;
#else
        (void)send_buf;
        (void)send_count;
        (void)recv_buf;
        (void)recv_counts;
        (void)displacements;
        (void)dtype;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::reduceScatter(
        const void *send_buf,
        void *recv_buf,
        size_t recv_count,
        CollectiveDataType dtype,
        CollectiveOp op)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            return false;
        }

        std::string rccl_error;
        if (!rccl_backend_detail::rcclReduceScatterWrapper(
                send_buf, recv_buf, recv_count,
                toRcclDataTypeInt(dtype), toRcclRedOpInt(op),
                comm_, stream_, rccl_error))
        {
            last_error_ = "rcclReduceScatter failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)send_buf;
        (void)recv_buf;
        (void)recv_count;
        (void)dtype;
        (void)op;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::broadcast(
        void *buffer,
        size_t count,
        CollectiveDataType dtype,
        int root)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            return false;
        }

        std::string rccl_error;
        if (!rccl_backend_detail::rcclBroadcastWrapper(
                buffer, count, toRcclDataTypeInt(dtype), root,
                comm_, stream_, rccl_error))
        {
            last_error_ = "rcclBroadcast failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffer;
        (void)count;
        (void)dtype;
        (void)root;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    // =========================================================================
    // Point-to-Point Operations
    // =========================================================================

    bool RCCLBackend::send(void *buffer, size_t count, CollectiveDataType dtype,
                           int peer, int tag)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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

        (void)tag; // RCCL doesn't support message tags

        std::string rccl_error;
        int dtype_int = toRcclDataTypeInt(dtype);

        // RCCL send/recv must be paired - use group for safety
        if (!rccl_backend_detail::rcclGroupStartWrapper(rccl_error))
        {
            last_error_ = "rcclGroupStart failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!rccl_backend_detail::rcclSendWrapper(buffer, count, dtype_int, peer, comm_, stream_, rccl_error))
        {
            rccl_backend_detail::rcclGroupEndWrapper(rccl_error);
            last_error_ = "rcclSend failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!rccl_backend_detail::rcclGroupEndWrapper(rccl_error))
        {
            last_error_ = "rcclGroupEnd failed: " + rccl_error;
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
        last_error_ = "RCCL not available";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    bool RCCLBackend::recv(void *buffer, size_t count, CollectiveDataType dtype,
                           int peer, int tag)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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

        (void)tag; // RCCL doesn't support message tags

        std::string rccl_error;
        int dtype_int = toRcclDataTypeInt(dtype);

        // RCCL send/recv must be paired - use group for safety
        if (!rccl_backend_detail::rcclGroupStartWrapper(rccl_error))
        {
            last_error_ = "rcclGroupStart failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!rccl_backend_detail::rcclRecvWrapper(buffer, count, dtype_int, peer, comm_, stream_, rccl_error))
        {
            rccl_backend_detail::rcclGroupEndWrapper(rccl_error);
            last_error_ = "rcclRecv failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!rccl_backend_detail::rcclGroupEndWrapper(rccl_error))
        {
            last_error_ = "rcclGroupEnd failed: " + rccl_error;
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
        last_error_ = "RCCL not available";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    bool RCCLBackend::sendrecv(void *sendbuf, void *recvbuf, size_t count,
                               CollectiveDataType dtype, int peer)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (sendbuf == nullptr)
        {
            last_error_ = "sendrecv: send buffer is null";
            LOG_ERROR(last_error_);
            return false;
        }

        if (recvbuf == nullptr)
        {
            last_error_ = "sendrecv: recv buffer is null";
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

        std::string rccl_error;
        int dtype_int = toRcclDataTypeInt(dtype);

        // Use rcclGroupStart/End to issue send and recv together
        if (!rccl_backend_detail::rcclGroupStartWrapper(rccl_error))
        {
            last_error_ = "rcclGroupStart failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        // Send to peer
        if (!rccl_backend_detail::rcclSendWrapper(sendbuf, count, dtype_int, peer, comm_, stream_, rccl_error))
        {
            rccl_backend_detail::rcclGroupEndWrapper(rccl_error);
            last_error_ = "rcclSend failed in sendrecv: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        // Receive from peer
        if (!rccl_backend_detail::rcclRecvWrapper(recvbuf, count, dtype_int, peer, comm_, stream_, rccl_error))
        {
            rccl_backend_detail::rcclGroupEndWrapper(rccl_error);
            last_error_ = "rcclRecv failed in sendrecv: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!rccl_backend_detail::rcclGroupEndWrapper(rccl_error))
        {
            last_error_ = "rcclGroupEnd failed: " + rccl_error;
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
        last_error_ = "RCCL not available";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    // =========================================================================
    // Async Point-to-Point Operations
    // =========================================================================

    bool RCCLBackend::sendAsync(void *buffer, size_t count, CollectiveDataType dtype,
                                int peer, void *stream, int tag)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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

        (void)tag; // RCCL doesn't support message tags

        std::string rccl_error;
        int dtype_int = toRcclDataTypeInt(dtype);

        // Use the caller-provided stream for async operation
        void *target_stream = stream ? stream : stream_;

        if (!rccl_backend_detail::rcclGroupStartWrapper(rccl_error))
        {
            last_error_ = "rcclGroupStart failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!rccl_backend_detail::rcclSendWrapper(buffer, count, dtype_int, peer, comm_, target_stream, rccl_error))
        {
            rccl_backend_detail::rcclGroupEndWrapper(rccl_error);
            last_error_ = "rcclSend failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!rccl_backend_detail::rcclGroupEndWrapper(rccl_error))
        {
            last_error_ = "rcclGroupEnd failed: " + rccl_error;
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
        last_error_ = "RCCL not available";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    bool RCCLBackend::recvAsync(void *buffer, size_t count, CollectiveDataType dtype,
                                int peer, void *stream, int tag)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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

        (void)tag; // RCCL doesn't support message tags

        std::string rccl_error;
        int dtype_int = toRcclDataTypeInt(dtype);

        // Use the caller-provided stream for async operation
        void *target_stream = stream ? stream : stream_;

        if (!rccl_backend_detail::rcclGroupStartWrapper(rccl_error))
        {
            last_error_ = "rcclGroupStart failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!rccl_backend_detail::rcclRecvWrapper(buffer, count, dtype_int, peer, comm_, target_stream, rccl_error))
        {
            rccl_backend_detail::rcclGroupEndWrapper(rccl_error);
            last_error_ = "rcclRecv failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!rccl_backend_detail::rcclGroupEndWrapper(rccl_error))
        {
            last_error_ = "rcclGroupEnd failed: " + rccl_error;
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
        last_error_ = "RCCL not available";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    bool RCCLBackend::sendrecvAsync(void *sendbuf, void *recvbuf, size_t count,
                                    CollectiveDataType dtype, int peer, void *stream)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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

        std::string rccl_error;
        int dtype_int = toRcclDataTypeInt(dtype);

        // Use the caller-provided stream for async operation
        void *target_stream = stream ? stream : stream_;

        if (!rccl_backend_detail::rcclGroupStartWrapper(rccl_error))
        {
            last_error_ = "rcclGroupStart failed: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        // Send to peer
        if (!rccl_backend_detail::rcclSendWrapper(sendbuf, count, dtype_int, peer, comm_, target_stream, rccl_error))
        {
            rccl_backend_detail::rcclGroupEndWrapper(rccl_error);
            last_error_ = "rcclSend failed in sendrecvAsync: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        // Receive from peer
        if (!rccl_backend_detail::rcclRecvWrapper(recvbuf, count, dtype_int, peer, comm_, target_stream, rccl_error))
        {
            rccl_backend_detail::rcclGroupEndWrapper(rccl_error);
            last_error_ = "rcclRecv failed in sendrecvAsync: " + rccl_error;
            LOG_ERROR(last_error_);
            return false;
        }

        if (!rccl_backend_detail::rcclGroupEndWrapper(rccl_error))
        {
            last_error_ = "rcclGroupEnd failed: " + rccl_error;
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
        last_error_ = "RCCL not available";
        LOG_ERROR(last_error_);
        return false;
#endif
    }

    // =========================================================================
    // Multi-GPU Single-Process Collective Operations
    // =========================================================================

    bool RCCLBackend::isMultiGpuSingleProcess() const
    {
        return is_multi_gpu_single_process_;
    }

    bool RCCLBackend::allreduceMulti(
        const std::vector<void *> &buffers,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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
                          ") doesn't match GPU count (" + std::to_string(num_ranks_) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        // Delegate to coordinator
        if (!coordinator_)
        {
            last_error_ = "RCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allreduceMulti(buffers, count, dtype, op))
        {
            last_error_ = "RCCLCoordinator allreduceMulti failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)op;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::allreduceMultiAndSynchronize(
        const std::vector<void *> &buffers,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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
                          ") doesn't match GPU count (" + std::to_string(num_ranks_) + ")";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "RCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allreduceMultiAndSynchronize(buffers, count, dtype, op))
        {
            last_error_ = "RCCLCoordinator allreduceMultiAndSynchronize failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)op;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::allreduceMultiWithComputeDeps(
        const std::vector<void *> &buffers,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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
            last_error_ = "RCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allreduceMultiWithComputeDeps(buffers, count, dtype, op))
        {
            last_error_ = "RCCLCoordinator allreduceMultiWithComputeDeps failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)op;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::allreduceMultiOnStreams(
        const std::vector<void *> &buffers,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op,
        const std::vector<void *> &streams)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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
            last_error_ = "RCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allreduceMultiOnStreams(buffers, count, dtype, op, streams))
        {
            last_error_ = "RCCLCoordinator allreduceMultiOnStreams failed: " + coordinator_->lastError();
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::supportsAllreduceMultiOnStreams() const
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool RCCLBackend::supportsFusedFP32ViaFP16AllreduceMultiOnStreams() const noexcept
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ &&
               coordinator_->supportsFusedFP32ViaFP16AllreduceMultiOnStreams();
#else
        return false;
#endif
    }

    bool RCCLBackend::allreduceFP32ViaFP16MultiOnStreams(
        const std::vector<void *> &buffers,
        size_t count,
        const std::vector<void *> &streams,
        const std::vector<NativeCollectiveRows> &live_rows)
    {
#ifdef HAVE_RCCL
        if (!initialized_ || !is_multi_gpu_single_process_ || !coordinator_)
        {
            last_error_ = "RCCLBackend not ready for fused FP32-via-FP16 allreduce";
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
            last_error_ = "RCCLCoordinator allreduceFP32ViaFP16MultiOnStreams failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }
        return true;
#else
        (void)buffers;
        (void)count;
        (void)streams;
        (void)live_rows;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::allreduceWithSidebandsMultiOnStreams(
        const std::vector<void *> &buffers,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op,
        const std::vector<CollectiveSidebandMultiOnStreamsOp> &sidebands,
        const std::vector<void *> &streams,
        const std::vector<NativeCollectiveRows> &live_rows)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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
            last_error_ = "RCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allreduceWithSidebandsMultiOnStreams(
                buffers, count, dtype, op, sidebands, streams, live_rows))
        {
            last_error_ = "RCCLCoordinator allreduceWithSidebandsMultiOnStreams failed: " +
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::supportsAllreduceWithSidebandsMultiOnStreams() const
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool RCCLBackend::collectiveSidebandsMultiOnStreams(
        const std::vector<CollectiveSidebandMultiOnStreamsOp> &sidebands,
        const std::vector<void *> &streams)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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
            last_error_ = "RCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }
        if (!coordinator_->collectiveSidebandsMultiOnStreams(
                sidebands, streams))
        {
            last_error_ =
                "RCCLCoordinator collectiveSidebandsMultiOnStreams failed: " +
                coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }
        return true;
#else
        (void)sidebands;
        (void)streams;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::supportsCollectiveSidebandsMultiOnStreams() const
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool RCCLBackend::allreduceSingleDeviceAsync(
        void *buffer, size_t count,
        CollectiveDataType dtype, CollectiveOp op,
        int device_idx)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "No RCCLCoordinator";
            return false;
        }

        if (!coordinator_->allreduceSingleDeviceAsync(buffer, count, dtype, op, device_idx))
        {
            last_error_ = "RCCLCoordinator allreduceSingleDeviceAsync failed: " + coordinator_->lastError();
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::allreduceSingleDeviceOnStream(
        void *buffer, size_t count,
        CollectiveDataType dtype, CollectiveOp op,
        int device_idx, void *stream)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "No RCCLCoordinator";
            return false;
        }

        if (!coordinator_->allreduceSingleDeviceOnStream(buffer, count, dtype, op, device_idx, stream))
        {
            last_error_ = "RCCLCoordinator allreduceSingleDeviceOnStream failed: " + coordinator_->lastError();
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::supportsAllreduceSingleDeviceOnStream() const
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool RCCLBackend::reduceSingleDeviceOnStream(
        const void *send_buf,
        void *recv_buf,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op,
        int root,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_RCCL
        if (!initialized_ || !coordinator_)
        {
            last_error_ = initialized_
                              ? "No RCCLCoordinator"
                              : "RCCLBackend not initialized";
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
                "RCCLCoordinator reduceSingleDeviceOnStream failed: " +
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::supportsReduceSingleDeviceOnStream() const
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    /** @copydoc ICollectiveBackend::signalNativeCompletionAbort */
    bool RCCLBackend::signalNativeCompletionAbort()
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ && coordinator_->signalNativeCompletionAbort();
#else
        return false;
#endif
    }

    /** @copydoc ICollectiveBackend::nativeCompletionAuthority */
    NativeCompletionAuthority RCCLBackend::nativeCompletionAuthority(int participant)
    {
#ifdef HAVE_RCCL
        if (initialized_ && coordinator_ && is_multi_gpu_single_process_)
            return coordinator_->nativeCompletionAuthority(participant);
#else
        (void)participant;
#endif
        return {};
    }

    /** @copydoc ICollectiveBackend::nativeTransferBytesOnStream */
    NativeCollectiveEnqueueResult RCCLBackend::nativeTransferBytesOnStream(void* payload,const NativeCollectiveBytes& bytes, NativeByteEdge edge, int participant, void* stream)
    {
#ifdef HAVE_RCCL
        if (!initialized_ || !coordinator_ || !is_multi_gpu_single_process_)
            return NativeCollectiveEnqueueResult::failure(
                "RCCL native addressed bytes requires its initialized original local communicator");
        auto result = coordinator_->nativeTransferBytesOnStream(payload, bytes, edge, participant, stream);
        if (!result)
            return NativeCollectiveEnqueueResult::failure("RCCL native addressed bytes failed: " + result.message());
        return result;
#else
        (void)payload; (void)bytes; (void)edge; (void)participant; (void)stream;
        return NativeCollectiveEnqueueResult::failure("RCCL not available");
#endif
    }

    /** @copydoc ICollectiveBackend::nativeBroadcastBytesOnStream */
    NativeCollectiveEnqueueResult RCCLBackend::nativeBroadcastBytesOnStream(const void* send, void* receive,
        const NativeCollectiveBytes& bytes, int root, int participant, void* stream)
    {
#ifdef HAVE_RCCL
        if (!initialized_ || !coordinator_ || !is_multi_gpu_single_process_)
            return NativeCollectiveEnqueueResult::failure(
                "RCCL native byte Broadcast requires its initialized original local communicator");
        auto result = coordinator_->nativeBroadcastBytesOnStream(send, receive, bytes, root, participant, stream);
        if (!result)
            return NativeCollectiveEnqueueResult::failure("RCCL native byte Broadcast failed: " + result.message());
        return result;
#else
        (void)send; (void)receive; (void)bytes; (void)root; (void)participant; (void)stream;
        return NativeCollectiveEnqueueResult::failure("RCCL not available");
#endif
    }

    bool RCCLBackend::hasRankOrderedPeerPush() const noexcept
    {
#ifdef HAVE_RCCL
        return coordinator_ && coordinator_->hasRankOrderedPeerPush();
#else
        return false;
#endif
    }

    std::vector<RankOrderedNativeResources> RCCLBackend::rankOrderedResources() const
    {
#ifdef HAVE_RCCL
        return coordinator_ ? coordinator_->rankOrderedResources() : std::vector<RankOrderedNativeResources>{};
#else
        return {};
#endif
    }

    bool RCCLBackend::prepareRankOrderedResources(const std::shared_ptr<PhysicalMemoryAuthority> &memory)
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ && coordinator_->prepareRankOrderedResources(memory);
#else
        (void)memory;
        return false;
#endif
    }

    bool RCCLBackend::rankOrderedFP32OnStream(const void *send, void *banks, void *output,
        const NativeCollectiveRows &rows, int participant, void *stream)
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ &&
            coordinator_->rankOrderedFP32OnStream(send, banks, output, rows, participant, stream);
#else
        (void)send; (void)banks; (void)output; (void)rows; (void)participant; (void)stream;
        return false;
#endif
    }

    bool RCCLBackend::nativeRowsOnStream(
        NativeRowCollective operation, const void *send, void *receive,
        const NativeCollectiveRows &rows, CollectiveDataType dtype,
        CollectiveOp reduction, int participant, void *stream, unsigned long long *payload_bytes)
    {
#ifdef HAVE_RCCL
        if (!initialized_ || !coordinator_ || !is_multi_gpu_single_process_)
        {
            last_error_ = "RCCL live rows require an initialized rank-local communicator";
            return false;
        }
        if (!coordinator_->nativeRowsOnStream(operation, send, receive, rows, dtype,
                reduction, participant, stream, payload_bytes))
        {
            last_error_ = "RCCL live-row enqueue failed: " + coordinator_->lastError();
            return false;
        }
        return true;
#else
        (void)operation; (void)send; (void)receive; (void)rows; (void)dtype;
        (void)reduction; (void)participant; (void)stream; (void)payload_bytes;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::reduceScatterSingleDeviceOnStream(
        const void *send_buf, void *recv_buf, size_t receive_count,
        CollectiveDataType dtype, int device_idx, void *stream)
    {
#ifdef HAVE_RCCL
        if (!initialized_ || !coordinator_ || !is_multi_gpu_single_process_)
        {
            last_error_ = "RCCL native reduce-scatter requires an initialized rank-local communicator";
            return false;
        }
        // The coordinator records directly on this participant's exact stream;
        // its worker queue and private streams do not participate in capture.
        if (!coordinator_->reduceScatterSingleDeviceOnStream(
                send_buf, recv_buf, receive_count, dtype, device_idx, stream))
        {
            last_error_ = "RCCL reduce-scatter enqueue failed: " + coordinator_->lastError();
            return false;
        }
        return true;
#else
        (void)send_buf; (void)recv_buf; (void)receive_count;
        (void)dtype; (void)device_idx; (void)stream;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::allgatherSingleDeviceOnStream(
        const void *send_buf,
        void *recv_buf,
        size_t send_count,
        CollectiveDataType dtype,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "No RCCLCoordinator";
            return false;
        }

        if (!coordinator_->allgatherSingleDeviceOnStream(
                send_buf, recv_buf, send_count, dtype, device_idx, stream))
        {
            last_error_ = "RCCLCoordinator allgatherSingleDeviceOnStream failed: " +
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::supportsAllgatherSingleDeviceOnStream() const
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool RCCLBackend::broadcastSingleDeviceOnStream(
        const void *send_buf,
        void *recv_buf,
        size_t count,
        CollectiveDataType dtype,
        int root,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "No RCCLCoordinator";
            return false;
        }

        if (!coordinator_->broadcastSingleDeviceOnStream(
                send_buf, recv_buf, count, dtype, root, device_idx, stream))
        {
            last_error_ = "RCCLCoordinator broadcastSingleDeviceOnStream failed: " +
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::supportsBroadcastSingleDeviceOnStream() const
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool RCCLBackend::supportsFusedFP32ViaFP16BroadcastSingleDeviceOnStream() const noexcept
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ &&
               coordinator_->supportsFusedFP32ViaFP16BroadcastSingleDeviceOnStream();
#else
        return false;
#endif
    }

    bool RCCLBackend::broadcastFP32ViaFP16SingleDeviceOnStream(
        const void *send_buf,
        void *recv_buf,
        size_t count,
        int root,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_RCCL
        if (!initialized_ || !coordinator_)
        {
            last_error_ = "RCCLBackend not initialized for fused FP32-via-FP16 broadcast";
            return false;
        }
        if (!coordinator_->broadcastFP32ViaFP16SingleDeviceOnStream(
                send_buf, recv_buf, count, root, device_idx, stream))
        {
            last_error_ = "RCCLCoordinator broadcastFP32ViaFP16SingleDeviceOnStream failed: " +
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::supportsPackedBroadcastSingleDeviceOnStream() const
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ &&
               coordinator_->supportsPackedBroadcastSingleDeviceOnStream();
#else
        return false;
#endif
    }

    bool RCCLBackend::supportsPeerPushRowShardedSingleDeviceOnStream() const noexcept
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_ &&
               coordinator_->supportsPeerPushRowShardedSingleDeviceOnStream();
#else
        return false;
#endif
    }

    bool RCCLBackend::exportPeerPushBinding(int device_idx, PeerPushBinding &out_binding) const noexcept
    {
#ifdef HAVE_RCCL
        if (!supportsPeerPushRowShardedSingleDeviceOnStream())
            return false;
        return coordinator_->exportPeerPushBinding(device_idx, out_binding);
#else
        (void)device_idx;
        (void)out_binding;
        return false;
#endif
    }

    bool RCCLBackend::peerPushReduceScatterRowsSingleDeviceOnStream(
        const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
        std::size_t rows, std::size_t columns, bool via_fp16,
        int device_idx, void *stream,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
    {
#ifdef HAVE_RCCL
        if (!initialized_ || !coordinator_)
        {
            last_error_ = "RCCLBackend not initialized for row-sharded PeerPush ReduceScatter";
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::peerPushAllGatherRowsFP32SingleDeviceOnStream(
        const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
        std::size_t rows, std::size_t columns,
        int device_idx, void *stream,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
    {
#ifdef HAVE_RCCL
        if (!initialized_ || !coordinator_)
        {
            last_error_ = "RCCLBackend not initialized for row-sharded PeerPush AllGather";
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::peerPushBroadcastLastRowFP32SingleDeviceOnStream(
        const float *trunk_shard, float *trunk_row0, std::size_t trunk_cols,
        const float *gates_shard, float *gates_row0, std::size_t gate_cols,
        const std::int32_t *live_rows, std::size_t rows,
        int device_idx, void *stream,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
    {
#ifdef HAVE_RCCL
        if (!initialized_ || !coordinator_)
        {
            last_error_ = "RCCLBackend not initialized for row-sharded PeerPush LastRow broadcast";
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::broadcastPackedSingleDeviceOnStream(
        const PeerPushPackedBroadcastPacket &packet,
        int root,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_RCCL
        if (!initialized_ || !coordinator_)
        {
            last_error_ = "RCCLBackend not initialized for packed broadcast";
            return false;
        }
        if (!coordinator_->broadcastPackedSingleDeviceOnStream(packet, root, device_idx, stream))
        {
            last_error_ = "RCCLCoordinator broadcastPackedSingleDeviceOnStream failed: " +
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::groupedP2PSingleDeviceOnStream(
        const std::vector<CollectiveP2POp> &ops,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            return false;
        }
        if (!coordinator_)
        {
            last_error_ = "No RCCLCoordinator";
            return false;
        }
        if (!coordinator_->groupedP2PSingleDeviceOnStream(ops, device_idx, stream))
        {
            last_error_ = "RCCLCoordinator groupedP2PSingleDeviceOnStream failed: " +
                          coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }
        return true;
#else
        (void)ops;
        (void)device_idx;
        (void)stream;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::supportsGroupedP2PSingleDeviceOnStream() const
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool RCCLBackend::broadcastMultiOnStreams(
        const std::vector<const void *> &send_bufs,
        const std::vector<void *> &recv_bufs,
        size_t count,
        CollectiveDataType dtype,
        int root,
        const std::vector<void *> &streams)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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
            last_error_ = "RCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->broadcastMultiOnStreams(send_bufs, recv_bufs, count, dtype, root, streams))
        {
            last_error_ = "RCCLCoordinator broadcastMultiOnStreams failed: " + coordinator_->lastError();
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::supportsBroadcastMultiOnStreams() const
    {
#ifdef HAVE_RCCL
        return initialized_ && coordinator_ && is_multi_gpu_single_process_;
#else
        return false;
#endif
    }

    bool RCCLBackend::allgatherMulti(
        const std::vector<const void *> &send_bufs,
        const std::vector<void *> &recv_bufs,
        size_t send_count,
        CollectiveDataType dtype)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "allgatherMulti requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (send_bufs.size() != static_cast<size_t>(num_ranks_) ||
            recv_bufs.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer count doesn't match GPU count";
            LOG_ERROR(last_error_);
            return false;
        }

        // Delegate to coordinator
        if (!coordinator_)
        {
            last_error_ = "RCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allgatherMulti(send_bufs, recv_bufs, send_count, dtype))
        {
            last_error_ = "RCCLCoordinator allgatherMulti failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)send_bufs;
        (void)recv_bufs;
        (void)send_count;
        (void)dtype;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::allgatherMultiWithComputeDeps(
        const std::vector<const void *> &send_bufs,
        const std::vector<void *> &recv_bufs,
        size_t send_count,
        CollectiveDataType dtype)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "allgatherMultiWithComputeDeps requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        if (send_bufs.size() != static_cast<size_t>(num_ranks_) ||
            recv_bufs.size() != static_cast<size_t>(num_ranks_))
        {
            last_error_ = "Buffer count doesn't match GPU count";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_)
        {
            last_error_ = "RCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->allgatherMultiWithComputeDeps(send_bufs, recv_bufs, send_count, dtype))
        {
            last_error_ = "RCCLCoordinator allgatherMultiWithComputeDeps failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)send_bufs;
        (void)recv_bufs;
        (void)send_count;
        (void)dtype;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::broadcastMulti(
        const std::vector<void *> &buffers,
        size_t count,
        CollectiveDataType dtype,
        int root)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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
                          ") doesn't match GPU count (" + std::to_string(num_ranks_) + ")";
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
            last_error_ = "RCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->broadcastMulti(buffers, count, dtype, root))
        {
            last_error_ = "RCCLCoordinator broadcastMulti failed: " + coordinator_->lastError();
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)root;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::reduceMulti(
        const std::vector<void *> &buffers,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op,
        int root)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!is_multi_gpu_single_process_)
        {
            last_error_ = "reduceMulti requires multi-GPU single-process mode";
            LOG_ERROR(last_error_);
            return false;
        }

        // reduceMulti not yet implemented in RCCLCoordinator
        // TODO: Add reduceMulti to RCCLCoordinator when needed
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)op;
        (void)root;
        last_error_ = "reduceMulti not yet implemented in coordinator mode";
        LOG_ERROR(last_error_);
        return false;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)op;
        (void)root;
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::reduceScatterMulti(
        const std::vector<const void *> &send_buffers,
        const std::vector<void *> &recv_buffers,
        size_t recv_count,
        CollectiveDataType dtype,
        CollectiveOp op)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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
            last_error_ = "RCCLCoordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        if (!coordinator_->reduceScatterMulti(send_buffers, recv_buffers, recv_count, dtype, op))
        {
            last_error_ = "RCCLCoordinator reduceScatterMulti failed: " + coordinator_->lastError();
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    bool RCCLBackend::sendrecvMulti(
        void *src_buffer,
        void *dst_buffer,
        size_t count,
        CollectiveDataType dtype,
        int src_gpu,
        int dst_gpu)
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            last_error_ = "RCCLBackend not initialized";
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
            last_error_ = "sendrecvMulti requires an initialized RCCLCoordinator";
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
            last_error_ = "sendrecvMulti RCCLCoordinator copy failed: " + coordinator_->lastError();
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
        last_error_ = "RCCL not available";
        return false;
#endif
    }

    // =========================================================================
    // Synchronization
    // =========================================================================

    bool RCCLBackend::synchronize()
    {
#ifdef HAVE_RCCL
        if (!initialized_)
        {
            return true;
        }

        // In multi-GPU single-process mode, delegate to coordinator
        if (is_multi_gpu_single_process_)
        {
            if (!coordinator_)
            {
                last_error_ = "RCCLCoordinator not initialized";
                LOG_ERROR(last_error_);
                return false;
            }

            if (!coordinator_->synchronize())
            {
                last_error_ = "RCCLCoordinator synchronize failed: " + coordinator_->lastError();
                LOG_ERROR(last_error_);
                return false;
            }
            return true;
        }

        // Single-GPU or MPI mode: just sync the main stream
        if (!rccl_backend_detail::hipSynchronizeStream(stream_))
        {
            last_error_ = "hipStreamSynchronize failed";
            LOG_ERROR(last_error_);
            return false;
        }

        return true;
#else
        return true;
#endif
    }

    // =========================================================================
    // Data Copy Operations
    // =========================================================================

    bool RCCLBackend::copy(void *dst_ptr, DeviceId dst_device,
                           const void *src_ptr, DeviceId src_device,
                           size_t bytes)
    {
#ifdef HAVE_RCCL
        // RCCLBackend only supports ROCm↔ROCm copies
        if (!src_device.is_rocm() || !dst_device.is_rocm())
        {
            LOG_DEBUG("RCCLBackend::copy: requires ROCm devices, got "
                      << src_device.toString() << " -> " << dst_device.toString());
            return false;
        }

        if (bytes == 0)
            return true;
        if (!dst_ptr || !src_ptr)
            return false;

        int src_idx = src_device.toKernelDeviceIndex();
        int dst_idx = dst_device.toKernelDeviceIndex();

        // Same-device copy: use hipMemcpy directly (no coordinator needed)
        if (src_device == dst_device && !coordinator_)
        {
            if (!rccl_backend_detail::hipMemcpySameDevice(dst_ptr, src_ptr, bytes, src_idx))
            {
                last_error_ = "RCCLBackend::copy: hipMemcpySameDevice failed: " +
                              rccl_backend_detail::hipGetLastErrorString();
                LOG_ERROR(last_error_);
                return false;
            }
            return true;
        }

        // Cross-device or coordinator-available: require coordinator
        if (!coordinator_)
        {
            last_error_ = "RCCLBackend::copy: coordinator not initialized for cross-device copy";
            LOG_ERROR(last_error_);
            return false;
        }

        // Delegate to coordinator (handles both same-device and cross-device)
        if (!coordinator_->copy(dst_ptr, dst_idx, src_ptr, src_idx, bytes))
        {
            last_error_ = "RCCLBackend::copy: " + coordinator_->lastError();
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

    bool RCCLBackend::copyOnStreams(void *dst_ptr, DeviceId dst_device,
                                const void *src_ptr, DeviceId src_device,
                                size_t bytes, void *source_stream,
                                void *destination_stream)
    {
#ifdef HAVE_RCCL
        if (!source_stream || !destination_stream)
            return false;

        // RCCLBackend only supports ROCm↔ROCm copies
        if (!src_device.is_rocm() || !dst_device.is_rocm())
        {
            LOG_DEBUG("RCCLBackend::copyOnStreams: requires ROCm devices, got "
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
            last_error_ = "RCCLBackend::copyOnStreams: coordinator not initialized";
            LOG_ERROR(last_error_);
            return false;
        }

        // Delegate to coordinator async copy (enqueues work, returns immediately)
        // TransferEngine publishes completion on the exact endpoint streams.
        if (!coordinator_->copyOnStreams(dst_ptr, dst_idx, src_ptr, src_idx, bytes, source_stream, destination_stream))
        {
            last_error_ = "RCCLBackend::copyOnStreams: " + coordinator_->lastError();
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

    bool RCCLBackend::supportsCopy(DeviceId src_device, DeviceId dst_device) const
    {
#ifdef HAVE_RCCL
        if (!src_device.is_rocm() || !dst_device.is_rocm())
        {
            return false;
        }

        // Same-device copy is always supported via hipMemcpy (no coordinator needed)
        if (src_device == dst_device)
        {
            return true;
        }

        // Cross-device copies require coordinator (RCCL send/recv or xGMI)
        // Coordinator handles: cross-device via best available transport (xGMI, P2P, or host staging)
        return coordinator_ != nullptr;
#else
        (void)src_device;
        (void)dst_device;
        return false;
#endif
    }

} // namespace llaminar2
