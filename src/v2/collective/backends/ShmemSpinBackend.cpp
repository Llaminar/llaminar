/**
 * @file ShmemSpinBackend.cpp
 * @brief Shared-memory spin-wait collective backend implementation
 *
 * Fast-path allreduce for N-rank intra-node CPU tensor parallelism.
 * Uses process-owned shared mmap files, atomic epoch counters and AVX-512 reduction.
 * Large rooted gathers reuse the socket team for disjoint live payload copies;
 * the original caller alone owns header/chunk epochs and slot-reuse authority.
 * Abort is an absorbing shared epoch across every native publication.
 *
 * @author David Sanftenberg
 * @date April 2026
 */

#include "ShmemSpinBackend.h"
#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"
#include "utils/MPISessionSharedDirectory.h"
#include "../CollectiveTimeoutPolicy.h"
#include "../../utils/Assertions.h"
#include "../../utils/CPUFeatures.h"
#include "../../utils/DebugEnv.h"
#include "../../utils/Logger.h"
#include "../../utils/OpenMPUtils.h"
#include "../../kernels/cpu/CPURetainedTeamBarrier.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstring>    // memcpy
#include <fcntl.h>    // O_CREAT, O_RDWR
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <limits>
#include <mpi.h>
#include <omp.h>
#include <sstream>
#include <system_error>
#include <sys/mman.h> // mmap, munmap
#include <unistd.h>   // ftruncate, close

namespace llaminar2
{
    namespace
    {
        constexpr uint64_t kAbortEpoch = std::numeric_limits<uint64_t>::max();
        constexpr int kMaxCreateAttempts = 64;

        std::atomic<uint64_t> g_shmem_name_counter{0};

        int shmemSpinTimeoutMs()
        {
            return collective_timeout_policy::effectiveCollectTimeoutMs(
                debugEnv().tp_collect_timeout_ms);
        }

        std::string makeUniqueShmemName(int domain_id)
        {
            const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
            const uint64_t sequence = g_shmem_name_counter.fetch_add(1, std::memory_order_relaxed) + 1;

            std::ostringstream name;
            name << "llaminar_shmem_ar_u" << static_cast<unsigned long>(getuid())
                 << "_d" << domain_id
                 << "_p" << static_cast<unsigned long>(getpid())
                 << "_t" << static_cast<unsigned long long>(now)
                 << "_s" << sequence;
            return name.str();
        }

        /** Return the byte width of one collective element. */
        size_t collectiveElementSize(CollectiveDataType dtype)
        {
            switch (dtype)
            {
            case CollectiveDataType::FLOAT32:
            case CollectiveDataType::INT32:
                return 4u;
            case CollectiveDataType::FLOAT16:
            case CollectiveDataType::BFLOAT16:
                return 2u;
            case CollectiveDataType::INT8:
                return 1u;
            }
            return 0u;
        }
    } // namespace


    // =========================================================================
    // Constructor / Destructor
    // =========================================================================

    ShmemSpinBackend::ShmemSpinBackend(int domain_id, int my_rank,
                                       std::unique_ptr<UPICollectiveBackend> general_backend,
                                       std::shared_ptr<PhysicalMemoryAuthority> original_memory)
        : domain_id_(domain_id), my_rank_(my_rank),
          general_backend_(std::move(general_backend)), original_memory_(std::move(original_memory))
    {
        LOG_DEBUG("ShmemSpinBackend: Created for domain " << domain_id_
                                                          << " rank " << my_rank_);
    }

    ShmemSpinBackend::~ShmemSpinBackend()
    {
        shutdown();
    }

    // =========================================================================
    // Capability Queries
    // =========================================================================

    bool ShmemSpinBackend::supportsDevice(DeviceType type) const
    {
        return type == DeviceType::CPU;
    }

    bool ShmemSpinBackend::supportsDirectTransfer(DeviceId src, DeviceId dst) const
    {
        return src.type == DeviceType::CPU && dst.type == DeviceType::CPU;
    }

    bool ShmemSpinBackend::isAvailable() const
    {
        return arena_ != nullptr && general_backend_ && general_backend_->isAvailable();
    }

    // =========================================================================
    // Lifecycle
    // =========================================================================

    bool ShmemSpinBackend::initialize(const DeviceGroup &group)
    {
        if (initialized_)
        {
            return true;
        }

        // Derive rank count from device group
        num_ranks_ = static_cast<int>(group.devices.size());
        if (num_ranks_ < 1)
        {
            last_error_ = "Device group must have at least 1 device";
            LOG_ERROR("ShmemSpinBackend::initialize - " << last_error_);
            return false;
        }

        if (my_rank_ >= num_ranks_)
        {
            last_error_ = "my_rank (" + std::to_string(my_rank_) + ") >= num_ranks (" + std::to_string(num_ranks_) + ")";
            LOG_ERROR("ShmemSpinBackend::initialize - " << last_error_);
            return false;
        }

        rooted_publication_element_counts_.assign(
            static_cast<size_t>(num_ranks_),
            0u);
        rooted_publication_element_offsets_.assign(
            static_cast<size_t>(num_ranks_),
            0u);

        // Initialize the general backend first because setupSharedMemory() uses
        // its communicator for one-time construction barriers.
        if (general_backend_ && !general_backend_->isInitialized())
        {
            if (!general_backend_->initialize(group))
            {
                last_error_ = "Failed to initialize general UPI backend";
                LOG_ERROR("ShmemSpinBackend::initialize - " << last_error_);
                return false;
            }
        }

        // Set up shared memory (requires its actual construction communicator)
        if (!setupSharedMemory())
        {
            LOG_ERROR("ShmemSpinBackend::initialize - Failed to set up shared memory");
            return false;
        }

        my_epoch_ = 0;
        has_deferred_slot_barrier_ = false;
        next_double_buffer_slot_ = 0;
        abort_requested_.store(false, std::memory_order_release);
        initialized_ = true;

        LOG_DEBUG("ShmemSpinBackend initialized: domain=" << domain_id_
                                                          << " rank=" << my_rank_
                                                          << " num_ranks=" << num_ranks_
                                                          << " chunk_capacity=" << ShmemSpinArena::CHUNK_CAPACITY
                                                          << " arena_bytes=" << arena_size_);
        return true;
    }

    bool ShmemSpinBackend::isInitialized() const
    {
        return initialized_;
    }

    void ShmemSpinBackend::shutdown()
    {
        if (!initialized_)
        {
            return;
        }

        initialized_ = false;
        has_deferred_slot_barrier_ = false;
        next_double_buffer_slot_ = 0;
        teardownSharedMemory();

        if (general_backend_)
        {
            general_backend_->shutdown();
        }

        LOG_DEBUG("ShmemSpinBackend shutdown: domain=" << domain_id_ << " rank=" << my_rank_);
    }

    void ShmemSpinBackend::abort()
    {
        abort_requested_.store(true, std::memory_order_release);
        if (arena_ && my_rank_ >= 0)
            arena_->epoch_at(my_rank_)->epoch.store(kAbortEpoch, std::memory_order_release);
        if (general_backend_)
            general_backend_->abort();
    }

    // =========================================================================
    // Shared Memory Setup / Teardown
    // =========================================================================

    bool ShmemSpinBackend::setupSharedMemory()
    {
        // Rank 0 creates a fresh per-run segment with O_EXCL, broadcasts the
        // generated name, then unlinks it after every rank has mapped it. The
        // mapping stays alive through open file descriptors, while the name is
        // removed after attachment; pre-unlink failures remain under the existing guardian root.

        arena_size_ = ShmemSpinArena::compute_size(num_ranks_);
        arena_mapping_bytes_=original_memory_?ShmemSpinArena::allocationGeometry(num_ranks_).mapped_bytes:arena_size_;

        if (!general_backend_ || general_backend_->domainComm() == MPI_COMM_NULL)
        {
            last_error_ = "general UPI backend has no domain communicator";
            LOG_ERROR("ShmemSpinBackend::setupSharedMemory - " << last_error_);
            return false;
        }

        MPI_Comm comm = general_backend_->domainComm();
        try {
            shared_directory_=discoverMPISharedDirectory(comm);
            if(!shared_directory_)throw std::runtime_error("Owned shared backing requires llaminar_mpi_session around external mpirun");
        } catch(const std::exception &error) { last_error_=error.what();return false; }
        MPISessionOwner::SharedIdentity creator_identity{};
        int create_success = 1;
        int name_len = 0;

        if (my_rank_ == 0)
        {
            // Admission is exact and creator-only. Other original ranks borrow
            // the same file pages; their mappings are not physical allocations.
            if(original_memory_) {
                try { arena_creator_claim_=original_memory_->claimNewAllocation(DeviceId::cpu(),
                    PhysicalMemoryOwner::ActivationTransportStaging,arena_mapping_bytes_); }
                catch(const std::exception &error) {last_error_=error.what();create_success=0;}
            }
            for (int attempt = 0; create_success && attempt < kMaxCreateAttempts; ++attempt)
            {
                shm_name_ = makeUniqueShmemName(domain_id_);

                try {
                    shared_file_=shared_directory_->createExclusive(shm_name_);
                    creator_identity=shared_file_.identity();
                    break;
                } catch(const std::system_error &error) {
                    if(error.code().value()==EEXIST)continue;
                    last_error_=error.what();break;
                } catch(const std::exception &error) { last_error_=error.what();break; }
            }

            if (shared_file_.descriptor() < 0)
            {
                if (last_error_.empty())
                    last_error_ = "owned shared file create exhausted unique-name attempts";
                LOG_ERROR("ShmemSpinBackend::setupSharedMemory - " << last_error_);
                create_success = 0;
            }
            else if (ftruncate(shared_file_.descriptor(), static_cast<off_t>(arena_size_)) != 0)
            {
                last_error_ = "ftruncate failed for " + shm_name_ + ": " + std::string(strerror(errno));
                LOG_ERROR("ShmemSpinBackend::setupSharedMemory - " << last_error_);
                shared_file_={};
                create_success = 0;
            }

            name_len = static_cast<int>(shm_name_.size());
        }

        MPI_Bcast(&create_success, 1, MPI_INT, 0, comm);
        if (!create_success)
        {
            if (my_rank_ != 0)
                last_error_ = "rank 0 failed to create shared-memory arena";
            return false;
        }

        MPI_Bcast(&name_len, 1, MPI_INT, 0, comm);
        if (name_len <= 0 || name_len >= 240)
        {
            last_error_ = "invalid shared-memory name length " + std::to_string(name_len);
            LOG_ERROR("ShmemSpinBackend::setupSharedMemory - " << last_error_);
            teardownSharedMemory();
            return false;
        }

        if (my_rank_ != 0)
        {
            shm_name_.assign(static_cast<size_t>(name_len), '\0');
        }
        MPI_Bcast(shm_name_.data(), name_len, MPI_CHAR, 0, comm);
        std::array<std::uint64_t,4> creator={creator_identity.device,creator_identity.inode,creator_identity.uid,arena_size_};
        if(MPI_Bcast(creator.data(),creator.size(),MPI_UINT64_T,0,comm)!=MPI_SUCCESS) {
            last_error_="Cannot publish original shared arena identity/extent";teardownSharedMemory();return false;
        }
        creator_identity={creator[0],creator[1],creator[2]};

        if (my_rank_ != 0)
        {
            try {
                if(creator[3]!=arena_size_)throw std::runtime_error("Shared arena creator extent disagrees with participants");
                shared_file_=shared_directory_->openExisting(shm_name_,creator_identity,creator[3]);
            } catch(const std::exception &error) { last_error_=error.what();shared_file_={}; }
            if (shared_file_.descriptor() < 0)
            {
                if(last_error_.empty())last_error_ = "owned shared file open failed for " + shm_name_;
                LOG_ERROR("ShmemSpinBackend::setupSharedMemory - " << last_error_);
            }
        }

        int authenticated=shared_file_.descriptor()>=0?1:0,all_authenticated=0;
        if(authenticated)try { shared_file_.requireExtent(arena_size_); }
            catch(const std::exception &error) {last_error_=error.what();authenticated=0;}
        if(MPI_Allreduce(&authenticated,&all_authenticated,1,MPI_INT,MPI_MIN,comm)!=MPI_SUCCESS || !all_authenticated) {
            if(last_error_.empty())last_error_="A peer rejected original shared arena identity/extent";
            teardownSharedMemory();return false;
        }
        void *ptr = MAP_FAILED;
        if (shared_file_.descriptor() >= 0)
        {
            ptr = mmap(nullptr, arena_mapping_bytes_,
                       PROT_READ | PROT_WRITE, MAP_SHARED,
                       shared_file_.descriptor(), 0);

            if (ptr == MAP_FAILED)
            {
                last_error_ = "mmap failed for " + shm_name_ + ": " + std::string(strerror(errno));
                LOG_ERROR("ShmemSpinBackend::setupSharedMemory - " << last_error_);
                shared_file_={};
            }
            else
            {
                arena_ = static_cast<ShmemSpinArena *>(ptr);
            }
        }

        int local_ready = (arena_ != nullptr) ? 1 : 0;
        int all_ready = 0;
        MPI_Allreduce(&local_ready, &all_ready, 1, MPI_INT, MPI_MIN, comm);
        if (!all_ready)
        {
            if (last_error_.empty())
                last_error_ = "one or more ranks failed to map shared-memory arena " + shm_name_;
            LOG_ERROR("ShmemSpinBackend::setupSharedMemory - " << last_error_);
            teardownSharedMemory();
            return false;
        }

        // Rank 0 initializes only metadata. Touching the complete arena here
        // would place every persistent payload page on NUMA node zero and make
        // every other socket perform remote writes for the backend's lifetime.
        if (my_rank_ == 0)
        {
            const size_t metadata_bytes =
                sizeof(ShmemSpinArena) +
                static_cast<size_t>(num_ranks_) * sizeof(ShmemSpinArena::EpochSlot);
            std::memset(arena_, 0, metadata_bytes);
            arena_->num_ranks = num_ranks_;
        }

        // Publish num_ranks before buffer_at() computes participant offsets.
        if (MPI_Barrier(comm) != MPI_SUCCESS)
        {
            last_error_ = "MPI_Barrier failed after shared-memory initialization";
            LOG_ERROR("ShmemSpinBackend::setupSharedMemory - " << last_error_);
            teardownSharedMemory();
            return false;
        }

        // First-touch each rank's payload region from the socket that owns and
        // writes it during inference. Linux then backs those pages from the
        // appropriate NUMA node instead of concentrating the arena on rank 0.
        std::memset(
            arena_->buffer_at(my_rank_),
            0,
            ShmemSpinArena::CHUNK_CAPACITY * sizeof(float));

        if (MPI_Barrier(comm) != MPI_SUCCESS)
        {
            last_error_ = "MPI_Barrier failed after shared-memory NUMA first-touch";
            LOG_ERROR("ShmemSpinBackend::setupSharedMemory - " << last_error_);
            teardownSharedMemory();
            return false;
        }

        /* `initialize()` promises that the public name is gone on return, not
         * merely that every participant has mapped the segment.  Without the
         * publication below, a non-root rank can leave this method while rank
         * zero is still between the preceding barrier and `typed unlink()`.  A
         * root-authored broadcast is the exact construction edge: observing a
         * successful value proves that unlink already completed, while all
         * open descriptors and mappings continue to own the anonymous object. */
        int unlink_success = 1;
        if (my_rank_ == 0)
        {
            try { shared_file_.unlink(); }
            catch(const std::exception &error) {
                unlink_success = 0;
                last_error_ =
                    "owned shared name unlink failed after every rank mapped " +
                    shm_name_ + ": " + error.what();
            }
        }
        if (MPI_Bcast(&unlink_success, 1, MPI_INT, 0, comm) != MPI_SUCCESS)
        {
            last_error_ =
                "MPI_Bcast failed while publishing shared-memory unlink completion";
            teardownSharedMemory();
            return false;
        }
        if (!unlink_success)
        {
            if (my_rank_ != 0)
            {
                last_error_ =
                    "rank 0 failed to unlink shared-memory arena after every rank mapped it";
            }
            LOG_ERROR(
                "ShmemSpinBackend::setupSharedMemory - " << last_error_);
            teardownSharedMemory();
            return false;
        }

        LOG_DEBUG("ShmemSpinBackend: Shared memory mapped at " << ptr
                                                               << " (" << arena_size_ << " bytes)"
                                                               << " for rank " << my_rank_
                                                               << " of " << num_ranks_
                                                               << " using " << shm_name_);
        return true;
    }

    bool ShmemSpinBackend::closeOriginalExpertMapping() noexcept {
        if(!original_memory_)return false;
        if(original_expert_mapping_closed_)return true;
        if(arena_ && munmap(arena_,arena_mapping_bytes_)!=0)return false;
        arena_=nullptr;original_expert_mapping_closed_=true;
        return true;
    }
    void ShmemSpinBackend::retireOriginalExpertBacking() {
        if(!original_memory_ || !original_expert_mapping_closed_)
            throw std::logic_error("Original shared arena backing cannot retire before exact local unmap");
        if(original_expert_backing_retired_)return;
        shared_file_={};shared_directory_.reset();arena_creator_claim_={};shm_name_.clear();
        original_expert_backing_retired_=true;
    }

    void ShmemSpinBackend::teardownSharedMemory()
    {
        if (arena_)
        {
            if(munmap(arena_, arena_mapping_bytes_)!=0)std::terminate();
            arena_ = nullptr;
        }

        // The typed file owns its descriptor and validates exact name/inode
        // before creator cleanup. A replaced entry is retained for the ancestor,
        // never deleted as though it were the original arena.
        shared_file_={};
        shared_directory_.reset();
        arena_creator_claim_={};
        shm_name_.clear();
    }

    // =========================================================================
    // Fast-Path Check
    // =========================================================================

    bool ShmemSpinBackend::usesSharedMemoryAllreduce(
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op) const
    {
        (void)count;
        if (op != CollectiveOp::ALLREDUCE_SUM)
            return false;

        switch (dtype)
        {
        case CollectiveDataType::FLOAT32:
        case CollectiveDataType::FLOAT16:
        case CollectiveDataType::BFLOAT16:
            return true;
        default:
            return false;
        }
    }

    bool ShmemSpinBackend::publishNextEpoch()
    {
        if (abort_requested_.load(std::memory_order_acquire))
        {
            last_error_ = "local abort rejects shared-memory epoch publication";
            abort();
            return false;
        }
        // The reserved terminal epoch cannot be reached by normal progression.
        if (my_epoch_ >= kAbortEpoch - 1u)
        {
            last_error_ = "shared-memory epoch exhausted before publication";
            abort();
            return false;
        }
        uint64_t expected = my_epoch_;
        const uint64_t next = expected + 1u;
        if (!arena_->epoch_at(my_rank_)->epoch.compare_exchange_strong(
                expected, next, std::memory_order_acq_rel, std::memory_order_acquire))
        {
            last_error_ = expected == kAbortEpoch
                ? "shared-memory abort witness rejects epoch publication"
                : "shared-memory epoch changed outside its original protocol owner";
            abort();
            return false;
        }
        my_epoch_ = next;
        // Abort may have won immediately after the successful CAS. It already
        // owns the shared marker; never clear it or report this phase completed.
        if (abort_requested_.load(std::memory_order_acquire))
        {
            last_error_ = "local abort interrupted shared-memory epoch publication";
            abort();
            return false;
        }
        return true;
    }

    bool ShmemSpinBackend::waitForPeerEpoch(int peer_rank, uint64_t target_epoch, const char *phase, size_t count)
    {
        // Fast path: observe ready peer epochs without paying steady_clock::now() or
        // reading timeout policy when peer arrives within ~25 us (common skew in tight TP2 decode).
        const auto &peer_atomic = arena_->epoch_at(peer_rank)->epoch;
        for (int quick = 0; quick < 512; ++quick)
        {
            const uint64_t peer_epoch = peer_atomic.load(std::memory_order_acquire);
            if (__builtin_expect(peer_epoch >= target_epoch, 1))
            {
                if (__builtin_expect(peer_epoch == kAbortEpoch, 0))
                    break;
                if (__builtin_expect(abort_requested_.load(std::memory_order_acquire), 0))
                    break;
                return true;
            }
            if (quick >= 2)
            {
#if defined(__x86_64__) || defined(__i386__)
                _mm_pause();
#elif defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#endif
            }
        }

        const int timeout_ms = shmemSpinTimeoutMs();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        uint64_t spins = 0;

        while (true)
        {
            if (abort_requested_.load(std::memory_order_acquire))
            {
                last_error_ = "ShmemSpinBackend abort requested while waiting for peer rank " +
                              std::to_string(peer_rank) + " to reach epoch " + std::to_string(target_epoch) +
                              " while " + phase;
                LOG_ERROR("ShmemSpinBackend - " << last_error_);
                abort();
                return false;
            }
            const uint64_t peer_epoch = peer_atomic.load(std::memory_order_acquire);
            if (peer_epoch == kAbortEpoch)
            {
                last_error_ = "peer rank " + std::to_string(peer_rank) +
                              " aborted ShmemSpinBackend domain " + std::to_string(domain_id_) +
                              " while " + phase;
                LOG_ERROR("ShmemSpinBackend - " << last_error_);
                abort();
                return false;
            }
            if (peer_epoch >= target_epoch)
            {
                // A ready peer does not cancel an abort observed on this rank.
                if (abort_requested_.load(std::memory_order_acquire))
                    continue;
                return true;
            }
            if (timeout_ms > 0 && (++spins & 0x3fffU) == 0 && std::chrono::steady_clock::now() >= deadline)
            {
                last_error_ = "ShmemSpinBackend timed out after " + std::to_string(timeout_ms) +
                              "ms on domain " + std::to_string(domain_id_) +
                              " rank " + std::to_string(my_rank_) +
                              " waiting for peer " + std::to_string(peer_rank) +
                              " while " + phase +
                              " (target_epoch=" + std::to_string(target_epoch) +
                              ", peer_epoch=" + std::to_string(peer_epoch) +
                              ", count=" + std::to_string(count) + ")";
                LOG_ERROR("ShmemSpinBackend - " << last_error_
                          << "; aborting MPI job to avoid rank desynchronization");
                abort();
                MPI_Abort(MPI_COMM_WORLD, 1);
                return false;
            }
#if defined(__x86_64__) || defined(__i386__)
            _mm_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
    }

    bool ShmemSpinBackend::drainDeferredSlotBarrier(const char *phase)
    {
        if (!has_deferred_slot_barrier_)
            return true;
        if (!publishNextEpoch())
            return false;
        for (int rank = 0; rank < num_ranks_; ++rank)
        {
            if (rank == my_rank_)
                continue;
            if (!waitForPeerEpoch(rank, my_epoch_, phase, 0))
                return false;
        }
        has_deferred_slot_barrier_ = false;
        next_double_buffer_slot_ = 0;
        return true;
    }

    // =========================================================================
    // Collective Operations
    // =========================================================================

    bool ShmemSpinBackend::allreduce(void *buffer, size_t count,
                                     CollectiveDataType dtype, CollectiveOp op)
    {
        if (abort_requested_.load(std::memory_order_acquire))
        {
            last_error_ = "ShmemSpinBackend abort has been requested";
            return false;
        }

        if (!initialized_ || !arena_)
        {
            last_error_ = "ShmemSpinBackend not initialized";
            return false;
        }

        // The native SUM path is total over payload size. Large tensors are
        // reduced in bounded double-buffered half-arena slots so every chunk
        // requires only one cross-socket barrier (no trailing release barrier).
        if (usesSharedMemoryAllreduce(count, dtype, op))
        {
            // Element size depends on dtype; the support predicate admits only
            // these three representations.
            size_t elem_size;
            switch (dtype)
            {
            case CollectiveDataType::FLOAT32:
                elem_size = sizeof(float);
                break;
            case CollectiveDataType::FLOAT16:
            case CollectiveDataType::BFLOAT16:
                elem_size = sizeof(uint16_t);
                break;
            default:
                LLAMINAR_UNREACHABLE("shared-memory allreduce passed unsupported dtype");
            }

            if (count == 0 || num_ranks_ == 1)
                return true;
            if (!buffer)
            {
                last_error_ = "Shared-memory allreduce received a null non-empty payload";
                LOG_ERROR("ShmemSpinBackend::allreduce - " << last_error_);
                return false;
            }

            constexpr size_t kSlotElements = ShmemSpinArena::DOUBLE_BUFFER_SLOT_CAPACITY;
            auto *payload = static_cast<std::byte *>(buffer);
            const auto publish_epoch = [&](const char *phase,
                                           size_t chunk_count) {
                if (!publishNextEpoch())
                    return false;
                for (int rank = 0; rank < num_ranks_; ++rank)
                {
                    if (rank == my_rank_)
                        continue;
                    if (!waitForPeerEpoch(
                            rank,
                            my_epoch_,
                            phase,
                            chunk_count))
                    {
                        return false;
                    }
                }
                return true;
            };

            const auto reduce_range = [&](
                                          void *chunk_output,
                                          uint64_t slot,
                                          size_t range_begin,
                                          size_t range_count) {
                switch (dtype)
                {
                case CollectiveDataType::FLOAT32:
                {
                    auto *out = static_cast<float *>(chunk_output) + range_begin;
                    const float *buf0 = (my_rank_ == 0)
                        ? out
                        : (arena_->double_buffer_slot_at(0, slot) + range_begin);
                    const float *buf1 = (my_rank_ == 1)
                        ? out
                        : (arena_->double_buffer_slot_at(1, slot) + range_begin);
                    reduce(out, buf0, buf1, range_count);
                    for (int rank = 2; rank < num_ranks_; ++rank)
                    {
                        reduce(
                            out,
                            out,
                            arena_->double_buffer_slot_at(rank, slot) + range_begin,
                            range_count);
                    }
                    return;
                }
                case CollectiveDataType::FLOAT16:
                {
                    auto *out = static_cast<uint16_t *>(chunk_output) + range_begin;
                    const auto *buffer0 =
                        reinterpret_cast<const uint16_t *>(arena_->double_buffer_slot_at(0, slot)) + range_begin;
                    const auto *buffer1 =
                        reinterpret_cast<const uint16_t *>(arena_->double_buffer_slot_at(1, slot)) + range_begin;
                    reduce_fp16(out, buffer0, buffer1, range_count);
                    for (int rank = 2; rank < num_ranks_; ++rank)
                    {
                        const auto *rank_buffer =
                            reinterpret_cast<const uint16_t *>(arena_->double_buffer_slot_at(rank, slot)) + range_begin;
                        reduce_fp16(out, out, rank_buffer, range_count);
                    }
                    return;
                }
                case CollectiveDataType::BFLOAT16:
                {
                    auto *out = static_cast<uint16_t *>(chunk_output) + range_begin;
                    const auto *buffer0 =
                        reinterpret_cast<const uint16_t *>(arena_->double_buffer_slot_at(0, slot)) + range_begin;
                    const auto *buffer1 =
                        reinterpret_cast<const uint16_t *>(arena_->double_buffer_slot_at(1, slot)) + range_begin;
                    reduce_bf16(out, buffer0, buffer1, range_count);
                    for (int rank = 2; rank < num_ranks_; ++rank)
                    {
                        const auto *rank_buffer =
                            reinterpret_cast<const uint16_t *>(arena_->double_buffer_slot_at(rank, slot)) + range_begin;
                        reduce_bf16(out, out, rank_buffer, range_count);
                    }
                    return;
                }
                default:
                    LLAMINAR_UNREACHABLE(
                        "shared-memory allreduce reduction reached unsupported dtype");
                }
            };

            constexpr size_t kParallelThresholdElements = 64u * 1024u;
            const bool parallelize =
                count >= kParallelThresholdElements && omp_in_parallel() == 0;

            if (parallelize)
            {
                bool protocol_ok = true;
                const uint64_t init_slot = next_double_buffer_slot_;
                const size_t total_chunks = (count + kSlotElements - 1u) / kSlotElements;
::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel shared(payload, protocol_ok)
                {
                    const int tid = omp_get_thread_num();
                    const int nt = std::max(1, omp_get_num_threads());
                    for (size_t chunk_idx = 0; chunk_idx < total_chunks; ++chunk_idx)
                    {
                        const size_t chunk_offset = chunk_idx * kSlotElements;
                        const size_t chunk_count = std::min(
                            kSlotElements,
                            count - chunk_offset);
                        const uint64_t cur_slot = init_slot ^ (chunk_idx & 1u);
                        void *chunk_output = payload + chunk_offset * elem_size;
                        // Partition chunk_count directly across the active team in 16-element
                        // vector-aligned contiguous slices so every worker gets balanced work
                        // (eliminating the 32-slice on 28-core 2x tail imbalance in prefill).
                        const size_t total_vecs = (chunk_count + 15u) / 16u;
                        const size_t range_begin = std::min(
                            chunk_count,
                            ((static_cast<size_t>(tid) * total_vecs) / static_cast<size_t>(nt)) * 16u);
                        const size_t range_end = std::min(
                            chunk_count,
                            ((static_cast<size_t>(tid + 1) * total_vecs) / static_cast<size_t>(nt)) * 16u);
                        const size_t range_count = (range_end > range_begin) ? (range_end - range_begin) : 0u;

                        if (range_count > 0u)
                        {
                            std::memcpy(
                                reinterpret_cast<std::byte *>(arena_->double_buffer_slot_at(my_rank_, cur_slot)) +
                                    range_begin * elem_size,
                                static_cast<std::byte *>(chunk_output) +
                                    range_begin * elem_size,
                                range_count * elem_size);
                        }
#pragma omp barrier

#pragma omp master
                        {
                            protocol_ok = publish_epoch(
                                "entering parallel chunked allreduce",
                                chunk_count);
                        }
#pragma omp barrier

                        if (!protocol_ok)
                            break;
                        if (range_count > 0u)
                        {
                            reduce_range(
                                chunk_output,
                                cur_slot,
                                range_begin,
                                range_count);
                        }
                        if (chunk_idx + 1u < total_chunks)
                        {
                            // Wait for all workers to finish reading cur_slot before the
                            // next chunk's publish_epoch can advance past this slot.
#pragma omp barrier
                        }
                    }
                }
                if (protocol_ok)
                {
                    next_double_buffer_slot_ = init_slot ^ (total_chunks & 1u);
                    has_deferred_slot_barrier_ = true;
                }
                return protocol_ok;
            }

            for (size_t chunk_offset = 0; chunk_offset < count;)
            {
                const size_t chunk_count = std::min(
                    kSlotElements,
                    count - chunk_offset);
                const uint64_t cur_slot = next_double_buffer_slot_;
                void *chunk_output = payload + chunk_offset * elem_size;
                std::memcpy(
                    arena_->double_buffer_slot_at(my_rank_, cur_slot),
                    chunk_output,
                    chunk_count * elem_size);
                if (!publish_epoch(
                        "entering chunked allreduce",
                        chunk_count))
                    return false;

                // For FP32 allreduce on rank 0 or rank 1, chunk_output already holds this rank's
                // exact payload in L1d; reading it directly instead of re-reading our shared-memory
                // staging slot preserves identical rank-0 + rank-1 operand order while halving reads.
                if (dtype == CollectiveDataType::FLOAT32 && (my_rank_ == 0 || my_rank_ == 1))
                {
                    auto *out = static_cast<float *>(chunk_output);
                    const float *buf0 = (my_rank_ == 0) ? out : arena_->double_buffer_slot_at(0, cur_slot);
                    const float *buf1 = (my_rank_ == 1) ? out : arena_->double_buffer_slot_at(1, cur_slot);
                    reduce(out, buf0, buf1, chunk_count);
                    for (int rank = 2; rank < num_ranks_; ++rank)
                        reduce(out, out, arena_->double_buffer_slot_at(rank, cur_slot), chunk_count);
                }
                else
                {
                    reduce_range(chunk_output, cur_slot, 0, chunk_count);
                }
                next_double_buffer_slot_ = cur_slot ^ 1u;
                has_deferred_slot_barrier_ = true;
                chunk_offset += chunk_count;
            }
            return true;
        }

        // Other collective semantics are implemented by the general UPI backend.
        if (general_backend_)
        {
            return general_backend_->allreduce(buffer, count, dtype, op);
        }

        last_error_ = "No general backend for non-SUM allreduce";
        return false;
    }

    bool ShmemSpinBackend::allgather(const void *send_buf, void *recv_buf,
                                     size_t send_count, CollectiveDataType dtype)
    {
        if (abort_requested_.load(std::memory_order_acquire))
        {
            last_error_ = "ShmemSpinBackend abort has been requested";
            return false;
        }
        const size_t elem_size = collectiveElementSize(dtype);
        if (initialized_ && arena_ && elem_size > 0u)
        {
            if (send_count == 0u)
                return true;
            if (!send_buf || !recv_buf ||
                send_count > std::numeric_limits<size_t>::max() / elem_size)
            {
                last_error_ = "invalid native shared-memory allgather contract";
                LOG_ERROR("ShmemSpinBackend::allgather - " << last_error_);
                return false;
            }
            const size_t total_send_bytes = send_count * elem_size;
            if (num_ranks_ == 1)
            {
                if (recv_buf != send_buf)
                    std::memcpy(recv_buf, send_buf, total_send_bytes);
                return true;
            }
            constexpr size_t kArenaBytes = ShmemSpinArena::CHUNK_CAPACITY * sizeof(float);
            constexpr size_t kSlotBytes = ShmemSpinArena::DOUBLE_BUFFER_SLOT_CAPACITY * sizeof(float);
            constexpr size_t kParallelThresholdBytes = 128u * 1024u;
            constexpr size_t kWorkSliceBytes = 32u * 1024u;
            const auto *src = static_cast<const std::byte *>(send_buf);
            auto *dst = static_cast<std::byte *>(recv_buf);

            const auto publish_epoch = [&](const char *phase, size_t chunk_bytes) {
                if (!publishNextEpoch())
                    return false;
                for (int rank = 0; rank < num_ranks_; ++rank)
                {
                    if (rank == my_rank_)
                        continue;
                    if (!waitForPeerEpoch(rank, my_epoch_, phase, chunk_bytes))
                        return false;
                }
                return true;
            };

            const bool in_team = ::llaminar::v2::inLexicalWorkshare();
            const bool parallelize =
                total_send_bytes * static_cast<size_t>(num_ranks_) >= kParallelThresholdBytes &&
                (in_team || omp_get_max_threads() > 1);

            // Fast single-barrier double-buffered path when each rank's payload fits in one
            // half-arena slot (<= 2 MiB, e.g. LM-head vocabulary allgather). Shares the exact
            // alternating-slot invariant with allreduce so no drain or trailing barrier is needed.
            if (total_send_bytes <= kSlotBytes)
            {
                const uint64_t cur_slot = next_double_buffer_slot_;
                if (parallelize)
                {
                    // Use member-safe shared protocol status via atomic when invoked collectively
                    // by every thread of a retained OpenMP team (zero fork/join).
                    const size_t send_slices = (total_send_bytes + kWorkSliceBytes - 1u) / kWorkSliceBytes;
                    const size_t total_recv_slices = send_slices * static_cast<size_t>(num_ranks_);
                    auto *my_staging = reinterpret_cast<std::byte *>(
                        arena_->double_buffer_slot_at(my_rank_, cur_slot));
                    auto run_slot_allgather = [&]() {
#pragma omp for schedule(static)
                        for (size_t s = 0u; s < send_slices; ++s)
                        {
                            const size_t off = s * kWorkSliceBytes;
                            const size_t len = std::min(kWorkSliceBytes, total_send_bytes - off);
                            std::memcpy(my_staging + off, src + off, len);
                        }
#pragma omp master
                        {
                            const bool ok = publish_epoch("entering double-buffered parallel allgather", total_send_bytes);
                            if (ok)
                            {
                                next_double_buffer_slot_ = cur_slot ^ 1u;
                                has_deferred_slot_barrier_ = true;
                            }
                            in_team_allgather_ok_.store(ok, std::memory_order_release);
                        }
#pragma omp barrier
                        if (in_team_allgather_ok_.load(std::memory_order_acquire))
                        {
#pragma omp for schedule(static)
                            for (size_t task = 0u; task < total_recv_slices; ++task)
                            {
                                const int rank = static_cast<int>(task / send_slices);
                                const size_t s = task % send_slices;
                                const size_t off = s * kWorkSliceBytes;
                                const size_t len = std::min(kWorkSliceBytes, total_send_bytes - off);
                                const auto *peer_staging = reinterpret_cast<const std::byte *>(
                                    arena_->double_buffer_slot_at(rank, cur_slot));
                                std::memcpy(
                                    dst + static_cast<size_t>(rank) * total_send_bytes + off,
                                    peer_staging + off, len);
                            }
                        }
                    };
                    OMP_WORKSHARE_REGION(run_slot_allgather);
                    return in_team_allgather_ok_.load(std::memory_order_acquire);
                }
                else
                {
                    if (in_team)
                    {
#pragma omp master
                        {
                            std::memcpy(arena_->double_buffer_slot_at(my_rank_, cur_slot), src, total_send_bytes);
                            bool ok = publishNextEpoch();
                            // Overlap local rank's direct copy from L1d-hot src while our epoch
                            // publication propagates across UPI to peer sockets (skipping the copy
                            // completely when caller already wrote directly into its recv slice!).
                            if (ok)
                            {
                                auto *const my_dst = dst + static_cast<size_t>(my_rank_) * total_send_bytes;
                                if (my_dst != src)
                                    std::memcpy(my_dst, src, total_send_bytes);
                                for (int rank = 0; rank < num_ranks_; ++rank)
                                {
                                    if (rank == my_rank_)
                                        continue;
                                    if (!waitForPeerEpoch(
                                            rank, my_epoch_, "entering double-buffered allgather", total_send_bytes))
                                    {
                                        ok = false;
                                        break;
                                    }
                                    const auto *peer_src = reinterpret_cast<const char *>(
                                        arena_->double_buffer_slot_at(rank, cur_slot));
                                    if (total_send_bytes >= 1024u)
                                    {
#if defined(__x86_64__) || defined(__i386__)
                                        const size_t pf_lim = std::min<size_t>(total_send_bytes, 512u);
                                        for (size_t off = 0u; off < pf_lim; off += 64u)
                                            _mm_prefetch(peer_src + off, _MM_HINT_T0);
#endif
                                    }
                                    std::memcpy(
                                        dst + static_cast<size_t>(rank) * total_send_bytes,
                                        peer_src,
                                        total_send_bytes);
                                }
                                if (ok)
                                {
                                    next_double_buffer_slot_ = cur_slot ^ 1u;
                                    has_deferred_slot_barrier_ = true;
                                }
                            }
                            in_team_allgather_ok_.store(ok, std::memory_order_release);
                        }
                        cpu::retainedTeamBarrier();
                        return in_team_allgather_ok_.load(std::memory_order_acquire);
                    }
                    bool protocol_ok = true;
                    std::memcpy(arena_->double_buffer_slot_at(my_rank_, cur_slot), src, total_send_bytes);
                    protocol_ok = publish_epoch("entering double-buffered allgather", total_send_bytes);
                    if (protocol_ok)
                    {
                        for (int rank = 0; rank < num_ranks_; ++rank)
                        {
                            std::memcpy(
                                dst + static_cast<size_t>(rank) * total_send_bytes,
                                arena_->double_buffer_slot_at(rank, cur_slot),
                                total_send_bytes);
                        }
                        next_double_buffer_slot_ = cur_slot ^ 1u;
                        has_deferred_slot_barrier_ = true;
                    }
                    return protocol_ok;
                }
            }

            if (!drainDeferredSlotBarrier("draining deferred slot before multi-chunk native allgather"))
                return false;

            if (parallelize)
            {
                bool protocol_ok = true;
                auto run_allgather = [&]() {
                    for (size_t byte_offset = 0u; byte_offset < total_send_bytes && protocol_ok;)
                    {
                        const size_t chunk_bytes = std::min(kArenaBytes, total_send_bytes - byte_offset);
                        const size_t send_slices = (chunk_bytes + kWorkSliceBytes - 1u) / kWorkSliceBytes;
                        auto *my_staging = reinterpret_cast<std::byte *>(arena_->buffer_at(my_rank_));
#pragma omp for schedule(static)
                        for (size_t s = 0u; s < send_slices; ++s)
                        {
                            const size_t off = s * kWorkSliceBytes;
                            const size_t len = std::min(kWorkSliceBytes, chunk_bytes - off);
                            std::memcpy(my_staging + off, src + byte_offset + off, len);
                        }
#pragma omp master
                        {
                            protocol_ok = publish_epoch("entering parallel native allgather", chunk_bytes);
                        }
#pragma omp barrier
                        if (!protocol_ok)
                            break;
                        const size_t total_recv_slices = send_slices * static_cast<size_t>(num_ranks_);
#pragma omp for schedule(static)
                        for (size_t task = 0u; task < total_recv_slices; ++task)
                        {
                            const int rank = static_cast<int>(task / send_slices);
                            const size_t s = task % send_slices;
                            const size_t off = s * kWorkSliceBytes;
                            const size_t len = std::min(kWorkSliceBytes, chunk_bytes - off);
                            const auto *peer_staging = reinterpret_cast<const std::byte *>(arena_->buffer_at(rank));
                            std::memcpy(
                                dst + static_cast<size_t>(rank) * total_send_bytes + byte_offset + off,
                                peer_staging + off, len);
                        }
#pragma omp master
                        {
                            protocol_ok = publish_epoch("leaving parallel native allgather", chunk_bytes);
                        }
#pragma omp barrier
                        byte_offset += chunk_bytes;
                    }
                };
                OMP_WORKSHARE_REGION(run_allgather);
                return protocol_ok;
            }

            for (size_t byte_offset = 0u; byte_offset < total_send_bytes;)
            {
                const size_t chunk_bytes = std::min(kArenaBytes, total_send_bytes - byte_offset);
                std::memcpy(arena_->buffer_at(my_rank_), src + byte_offset, chunk_bytes);
                if (!publish_epoch("entering native allgather", chunk_bytes))
                    return false;
                for (int rank = 0; rank < num_ranks_; ++rank)
                {
                    std::memcpy(
                        dst + static_cast<size_t>(rank) * total_send_bytes + byte_offset,
                        arena_->buffer_at(rank),
                        chunk_bytes);
                }
                if (!publish_epoch("leaving native allgather", chunk_bytes))
                    return false;
                byte_offset += chunk_bytes;
            }
            return true;
        }
        if (general_backend_)
        {
            return general_backend_->allgather(send_buf, recv_buf, send_count, dtype);
        }
        last_error_ = "No general backend for allgather";
        return false;
    }

    bool ShmemSpinBackend::allgatherv(const void *send_buf, size_t send_count,
                                      void *recv_buf,
                                      const std::vector<int> &recv_counts,
                                      const std::vector<int> &displacements,
                                      CollectiveDataType dtype)
    {
        if (abort_requested_.load(std::memory_order_acquire))
        {
            last_error_ = "ShmemSpinBackend abort has been requested";
            return false;
        }
        const size_t elem_size = collectiveElementSize(dtype);
        if (initialized_ && arena_ && elem_size > 0u &&
            static_cast<int>(recv_counts.size()) == num_ranks_ &&
            static_cast<int>(displacements.size()) == num_ranks_)
        {
            if (num_ranks_ == 1)
            {
                const size_t bytes = send_count * elem_size;
                if (bytes > 0u)
                {
                    auto *dst_r = static_cast<std::byte *>(recv_buf) +
                                  static_cast<size_t>(displacements[0]) * elem_size;
                    if (dst_r != send_buf)
                        std::memcpy(dst_r, send_buf, bytes);
                }
                return true;
            }
            size_t max_rank_bytes = 0u;
            size_t total_recv_bytes = 0u;
            for (int r = 0; r < num_ranks_; ++r)
            {
                if (recv_counts[static_cast<size_t>(r)] < 0 || displacements[static_cast<size_t>(r)] < 0)
                {
                    last_error_ = "negative count or displacement in ShmemSpinBackend::allgatherv";
                    return false;
                }
                const size_t rb = static_cast<size_t>(recv_counts[static_cast<size_t>(r)]) * elem_size;
                max_rank_bytes = std::max(max_rank_bytes, rb);
                total_recv_bytes += rb;
            }
            if (max_rank_bytes == 0u)
                return true;
            if ((!send_buf && send_count > 0u) || !recv_buf)
            {
                last_error_ = "null buffer in ShmemSpinBackend::allgatherv";
                return false;
            }
            constexpr size_t kSlotBytes = ShmemSpinArena::DOUBLE_BUFFER_SLOT_CAPACITY * sizeof(float);
            constexpr size_t kWorkSliceBytes = 32u * 1024u;
            constexpr size_t kParallelThresholdBytes = 128u * 1024u;
            const auto *src = static_cast<const std::byte *>(send_buf);
            auto *dst = static_cast<std::byte *>(recv_buf);
            const size_t my_bytes = static_cast<size_t>(recv_counts[static_cast<size_t>(my_rank_)]) * elem_size;
            const auto publish_epoch = [&](const char *phase, size_t chunk_bytes) {
                if (!publishNextEpoch())
                    return false;
                for (int rank = 0; rank < num_ranks_; ++rank)
                {
                    if (rank == my_rank_)
                        continue;
                    if (!waitForPeerEpoch(rank, my_epoch_, phase, chunk_bytes))
                        return false;
                }
                return true;
            };

            const bool parallelize =
                total_recv_bytes >= kParallelThresholdBytes &&
                (::llaminar::v2::inLexicalWorkshare() || omp_get_max_threads() > 1);

            for (size_t byte_offset = 0u; byte_offset < max_rank_bytes; byte_offset += kSlotBytes)
            {
                const uint64_t cur_slot = next_double_buffer_slot_;
                const size_t my_chunk = byte_offset < my_bytes
                    ? std::min(kSlotBytes, my_bytes - byte_offset)
                    : 0u;
                auto *my_staging = reinterpret_cast<std::byte *>(
                    arena_->double_buffer_slot_at(my_rank_, cur_slot));

                if (parallelize)
                {
                    const size_t send_slices = (my_chunk + kWorkSliceBytes - 1u) / kWorkSliceBytes;
                    auto run_chunk = [&]() {
#pragma omp for schedule(static)
                        for (size_t s = 0u; s < send_slices; ++s)
                        {
                            const size_t off = s * kWorkSliceBytes;
                            const size_t len = std::min(kWorkSliceBytes, my_chunk - off);
                            std::memcpy(my_staging + off, src + byte_offset + off, len);
                        }
#pragma omp master
                        {
                            const bool ok = publish_epoch("entering double-buffered parallel allgatherv", my_chunk);
                            if (ok)
                            {
                                next_double_buffer_slot_ = cur_slot ^ 1u;
                                has_deferred_slot_barrier_ = true;
                            }
                            in_team_allgather_ok_.store(ok, std::memory_order_release);
                        }
#pragma omp barrier
                        if (in_team_allgather_ok_.load(std::memory_order_acquire))
                        {
                            // Copy peer slices into their target displacements (skip self when in-place).
                            for (int rank = 0; rank < num_ranks_; ++rank)
                            {
                                const size_t r_bytes =
                                    static_cast<size_t>(recv_counts[static_cast<size_t>(rank)]) * elem_size;
                                if (byte_offset >= r_bytes)
                                    continue;
                                const size_t r_chunk = std::min(kSlotBytes, r_bytes - byte_offset);
                                auto *r_dst = dst +
                                              static_cast<size_t>(displacements[static_cast<size_t>(rank)]) * elem_size +
                                              byte_offset;
                                if (rank == my_rank_ && r_dst == src + byte_offset)
                                    continue;
                                const auto *peer_staging = reinterpret_cast<const std::byte *>(
                                    arena_->double_buffer_slot_at(rank, cur_slot));
                                const size_t r_slices = (r_chunk + kWorkSliceBytes - 1u) / kWorkSliceBytes;
#pragma omp for schedule(static) nowait
                                for (size_t s = 0u; s < r_slices; ++s)
                                {
                                    const size_t off = s * kWorkSliceBytes;
                                    const size_t len = std::min(kWorkSliceBytes, r_chunk - off);
                                    std::memcpy(r_dst + off, peer_staging + off, len);
                                }
                            }
#pragma omp barrier
                        }
                    };
                    OMP_WORKSHARE_REGION(run_chunk);
                    if (!in_team_allgather_ok_.load(std::memory_order_acquire))
                        return false;
                }
                else
                {
                    if (my_chunk > 0u)
                        std::memcpy(my_staging, src + byte_offset, my_chunk);
                    if (!publish_epoch("entering double-buffered allgatherv", my_chunk))
                        return false;
                    next_double_buffer_slot_ = cur_slot ^ 1u;
                    has_deferred_slot_barrier_ = true;
                    for (int rank = 0; rank < num_ranks_; ++rank)
                    {
                        const size_t r_bytes =
                            static_cast<size_t>(recv_counts[static_cast<size_t>(rank)]) * elem_size;
                        if (byte_offset >= r_bytes)
                            continue;
                        const size_t r_chunk = std::min(kSlotBytes, r_bytes - byte_offset);
                        auto *r_dst = dst +
                                      static_cast<size_t>(displacements[static_cast<size_t>(rank)]) * elem_size +
                                      byte_offset;
                        if (rank == my_rank_ && r_dst == src + byte_offset)
                            continue;
                        std::memcpy(r_dst, arena_->double_buffer_slot_at(rank, cur_slot), r_chunk);
                    }
                }
            }
            return true;
        }
        if (general_backend_)
        {
            return general_backend_->allgatherv(send_buf, send_count, recv_buf,
                                                recv_counts, displacements, dtype);
        }
        last_error_ = "No general backend for allgatherv";
        return false;
    }

    bool ShmemSpinBackend::reduceScatterRowSliceFloats(float *full_buffer, int total_rows, int row_width)
    {
        if (abort_requested_.load(std::memory_order_acquire))
        {
            last_error_ = "ShmemSpinBackend abort has been requested";
            return false;
        }
        if (total_rows <= 0 || row_width <= 0 || !full_buffer)
            return false;
        if (num_ranks_ <= 1)
            return true;
        if (!initialized_ || !arena_)
        {
            return allreduce(full_buffer,
                             static_cast<size_t>(total_rows) * static_cast<size_t>(row_width),
                             CollectiveDataType::FLOAT32,
                             CollectiveOp::ALLREDUCE_SUM);
        }

        const auto my_slice = computeQwen4ExpSPRowSlice(total_rows, my_rank_, num_ranks_);
        const size_t max_slice_floats =
            static_cast<size_t>(qwen4ExpSPLocalRowCapacity(total_rows, num_ranks_)) *
            static_cast<size_t>(row_width);
        const size_t my_slice_floats =
            static_cast<size_t>(my_slice.row_count) * static_cast<size_t>(row_width);
        const size_t my_slice_base =
            static_cast<size_t>(my_slice.row_start) * static_cast<size_t>(row_width);
        if (max_slice_floats == 0u)
            return true;

        constexpr size_t kSlotElements = ShmemSpinArena::DOUBLE_BUFFER_SLOT_CAPACITY;
        const size_t peers = static_cast<size_t>(num_ranks_ - 1);
        const size_t chunk_cap = std::max<size_t>(1u, kSlotElements / peers);
        constexpr size_t kWorkSliceFloats = 8u * 1024u;
        constexpr size_t kParallelThresholdFloats = 32u * 1024u;

        // Precompute peer slot packing offsets inside each rank's double-buffer slot:
        // rank r packs contributions for peer p != r at sub-slot index `slotIdx(r, p)`.
        auto slot_index_for = [](int sender, int receiver) noexcept -> size_t {
            return static_cast<size_t>(receiver < sender ? receiver : receiver - 1);
        };

        const auto publish_epoch = [&](const char *phase, size_t elems) {
            if (!publishNextEpoch())
                return false;
            for (int rank = 0; rank < num_ranks_; ++rank)
            {
                if (rank == my_rank_)
                    continue;
                if (!waitForPeerEpoch(rank, my_epoch_, phase, elems))
                    return false;
            }
            return true;
        };

        const bool parallelize =
            max_slice_floats * peers >= kParallelThresholdFloats &&
            (::llaminar::v2::inLexicalWorkshare() || omp_get_max_threads() > 1);

        for (size_t off = 0u; off < max_slice_floats; off += chunk_cap)
        {
            const size_t cur_chunk_cap = std::min(chunk_cap, max_slice_floats - off);
            const uint64_t cur_slot = next_double_buffer_slot_;
            float *my_staging = arena_->double_buffer_slot_at(my_rank_, cur_slot);

            if (parallelize)
            {
                auto run_chunk = [&]() {
                    for (int peer = 0; peer < num_ranks_; ++peer)
                    {
                        if (peer == my_rank_)
                            continue;
                        const auto p_slice = computeQwen4ExpSPRowSlice(total_rows, peer, num_ranks_);
                        const size_t p_total = static_cast<size_t>(p_slice.row_count) * static_cast<size_t>(row_width);
                        if (off >= p_total)
                            continue;
                        const size_t p_len = std::min(cur_chunk_cap, p_total - off);
                        const float *p_src =
                            full_buffer + static_cast<size_t>(p_slice.row_start) * static_cast<size_t>(row_width) + off;
                        float *p_dst = my_staging + slot_index_for(my_rank_, peer) * cur_chunk_cap;
                        const size_t n_slices = (p_len + kWorkSliceFloats - 1u) / kWorkSliceFloats;
#pragma omp for schedule(static) nowait
                        for (size_t s = 0u; s < n_slices; ++s)
                        {
                            const size_t so = s * kWorkSliceFloats;
                            const size_t sl = std::min(kWorkSliceFloats, p_len - so);
                            std::memcpy(p_dst + so, p_src + so, sl * sizeof(float));
                        }
                    }
#pragma omp barrier
#pragma omp master
                    {
                        const bool ok = publish_epoch("entering double-buffered parallel reduceScatterRowSlice", cur_chunk_cap);
                        if (ok)
                        {
                            next_double_buffer_slot_ = cur_slot ^ 1u;
                            has_deferred_slot_barrier_ = true;
                        }
                        in_team_allgather_ok_.store(ok, std::memory_order_release);
                    }
#pragma omp barrier
                    if (in_team_allgather_ok_.load(std::memory_order_acquire) && off < my_slice_floats)
                    {
                        const size_t my_len = std::min(cur_chunk_cap, my_slice_floats - off);
                        float *my_out = full_buffer + my_slice_base + off;
                        const size_t n_slices = (my_len + kWorkSliceFloats - 1u) / kWorkSliceFloats;
#pragma omp for schedule(static)
                        for (size_t s = 0u; s < n_slices; ++s)
                        {
                            const size_t so = s * kWorkSliceFloats;
                            const size_t sl = std::min(kWorkSliceFloats, my_len - so);
                            const float *b0 = (my_rank_ == 0)
                                ? (my_out + so)
                                : (arena_->double_buffer_slot_at(0, cur_slot) +
                                   slot_index_for(0, my_rank_) * cur_chunk_cap + so);
                            const float *b1 = (my_rank_ == 1)
                                ? (my_out + so)
                                : (arena_->double_buffer_slot_at(1, cur_slot) +
                                   slot_index_for(1, my_rank_) * cur_chunk_cap + so);
                            reduce(my_out + so, b0, b1, sl);
                            for (int r = 2; r < num_ranks_; ++r)
                            {
                                const float *br = (my_rank_ == r)
                                    ? (my_out + so)
                                    : (arena_->double_buffer_slot_at(r, cur_slot) +
                                       slot_index_for(r, my_rank_) * cur_chunk_cap + so);
                                reduce(my_out + so, my_out + so, br, sl);
                            }
                        }
                    }
                };
                OMP_WORKSHARE_REGION(run_chunk);
                if (!in_team_allgather_ok_.load(std::memory_order_acquire))
                    return false;
            }
            else
            {
                for (int peer = 0; peer < num_ranks_; ++peer)
                {
                    if (peer == my_rank_)
                        continue;
                    const auto p_slice = computeQwen4ExpSPRowSlice(total_rows, peer, num_ranks_);
                    const size_t p_total = static_cast<size_t>(p_slice.row_count) * static_cast<size_t>(row_width);
                    if (off >= p_total)
                        continue;
                    const size_t p_len = std::min(cur_chunk_cap, p_total - off);
                    const float *p_src =
                        full_buffer + static_cast<size_t>(p_slice.row_start) * static_cast<size_t>(row_width) + off;
                    float *p_dst = my_staging + slot_index_for(my_rank_, peer) * cur_chunk_cap;
                    std::memcpy(p_dst, p_src, p_len * sizeof(float));
                }
                if (!publish_epoch("entering double-buffered reduceScatterRowSlice", cur_chunk_cap))
                    return false;
                next_double_buffer_slot_ = cur_slot ^ 1u;
                has_deferred_slot_barrier_ = true;
                if (off < my_slice_floats)
                {
                    const size_t my_len = std::min(cur_chunk_cap, my_slice_floats - off);
                    float *my_out = full_buffer + my_slice_base + off;
                    const float *b0 = (my_rank_ == 0)
                        ? my_out
                        : (arena_->double_buffer_slot_at(0, cur_slot) +
                           slot_index_for(0, my_rank_) * cur_chunk_cap);
                    const float *b1 = (my_rank_ == 1)
                        ? my_out
                        : (arena_->double_buffer_slot_at(1, cur_slot) +
                           slot_index_for(1, my_rank_) * cur_chunk_cap);
                    reduce(my_out, b0, b1, my_len);
                    for (int r = 2; r < num_ranks_; ++r)
                    {
                        const float *br = (my_rank_ == r)
                            ? my_out
                            : (arena_->double_buffer_slot_at(r, cur_slot) +
                               slot_index_for(r, my_rank_) * cur_chunk_cap);
                        reduce(my_out, my_out, br, my_len);
                    }
                }
            }
        }
        return true;
    }

    bool ShmemSpinBackend::reduceScatter(const void *send_buf, void *recv_buf,
                                         size_t recv_count, CollectiveDataType dtype,
                                         CollectiveOp op)
    {
        if (general_backend_)
        {
            return general_backend_->reduceScatter(send_buf, recv_buf, recv_count, dtype, op);
        }
        last_error_ = "No general backend for reduceScatter";
        return false;
    }

    bool ShmemSpinBackend::gatherVariableFloatRecordsToRoot(
        const float *local, size_t count, float *root, size_t capacity, size_t width,
        int root_rank, size_t &gathered) {
        return gatherVariableFloatRecordsToRoot(local,count,root,capacity,width,root_rank,gathered,{});
    }

    bool ShmemSpinBackend::gatherVariableFloatRecordsToRoot(
        const float *local_records,
        size_t local_record_count,
        float *root_records,
        size_t root_record_capacity,
        size_t record_width_elements,
        int root_rank,
        size_t &gathered_record_count,
        std::span<RootedFloatRecordRange> source_ranges)
    {
        gathered_record_count = 0u;
        for (auto &range:source_ranges) range={};
        if ((!source_ranges.empty() && my_rank_!=root_rank) ||
            (!source_ranges.empty() && source_ranges.size()!=static_cast<size_t>(num_ranks_))) return false;
        if (abort_requested_.load(std::memory_order_acquire))
        {
            last_error_ = "ShmemSpinBackend abort has been requested";
            return false;
        }
        if (!initialized_ || !arena_ || num_ranks_ <= 1 || root_rank < 0 ||
            root_rank >= num_ranks_ || my_rank_ < 0 ||
            my_rank_ >= num_ranks_ || record_width_elements == 0u ||
            root_record_capacity == 0u ||
            local_record_count > root_record_capacity ||
            (local_record_count > 0u && !local_records) ||
            (my_rank_ == root_rank && !root_records) ||
            rooted_publication_element_counts_.size() !=
                static_cast<size_t>(num_ranks_) ||
            rooted_publication_element_offsets_.size() !=
                static_cast<size_t>(num_ranks_) ||
            root_record_capacity >
                std::numeric_limits<size_t>::max() / record_width_elements ||
            local_record_count >
                std::numeric_limits<size_t>::max() / record_width_elements)
        {
            last_error_ =
                "invalid shared-memory rooted packed-record contract";
            LOG_ERROR("ShmemSpinBackend::gatherVariableFloatRecordsToRoot - "
                      << last_error_ << " domain=" << domain_id_
                      << " rank=" << my_rank_ << "/" << num_ranks_
                      << " root=" << root_rank
                      << " local_records=" << local_record_count
                      << " capacity=" << root_record_capacity
                      << " record_width=" << record_width_elements);
            return false;
        }

        const size_t local_elements =
            local_record_count * record_width_elements;
        if (!drainDeferredSlotBarrier("draining deferred slot before rooted packed-record gather"))
            return false;
        auto *const my_slot = arena_->epoch_at(my_rank_);

        /*
         * Pre-stage chunk 0 before Epoch 1 for non-root participants. Each
         * peer's staging slot was retired by the previous collective's final
         * epoch, so writing it here overlaps cross-socket memory traffic with
         * slower peers still finishing compute and collapses single-chunk
         * gathers (all decode / MTP packets) from 5 cross-socket epochs to 2.
         */
        const size_t inline_local_elements =
            std::min(local_elements, ShmemSpinArena::CHUNK_CAPACITY);
        constexpr size_t kParallelThresholdElements = 64u * 1024u;
        constexpr size_t kWorkSliceElements = 16u * 1024u;
        if (my_rank_ != root_rank && inline_local_elements > 0u)
        {
            if (inline_local_elements >= kParallelThresholdElements &&
                omp_in_parallel() == 0 && omp_get_max_threads() > 1)
            {
                const size_t slices =
                    (inline_local_elements + kWorkSliceElements - 1u) / kWorkSliceElements;
                auto copy_inline = [&]()
                {
#pragma omp for schedule(static)
                    for (size_t slice = 0u; slice < slices; ++slice)
                    {
                        const size_t offset = slice * kWorkSliceElements;
                        const size_t elements =
                            std::min(kWorkSliceElements, inline_local_elements - offset);
                        std::memcpy(
                            arena_->buffer_at(my_rank_) + offset,
                            local_records + offset,
                            elements * sizeof(float));
                    }
                };
                OMP_WORKSHARE_REGION(copy_inline);
            }
            else
            {
                std::memcpy(
                    arena_->buffer_at(my_rank_),
                    local_records,
                    inline_local_elements * sizeof(float));
            }
        }

        /*
         * The size publication is a transaction header (paired with chunk 0).
         * Every participant waits for every header before validating counts and
         * consuming chunk 0, so empty ranks follow the exact same epoch DAG.
         */
        my_slot->payload_elements.store(
            static_cast<uint64_t>(local_elements),
            std::memory_order_relaxed);
        if (!publishNextEpoch())
            return false;
        for (int rank = 0; rank < num_ranks_; ++rank)
        {
            if (rank == my_rank_)
                continue;
            if (!waitForPeerEpoch(
                    rank,
                    my_epoch_,
                    "publishing rooted packed-record sizes",
                    local_elements))
            {
                return false;
            }
        }

        size_t total_elements = 0u;
        size_t maximum_participant_elements = 0u;
        for (int rank = 0; rank < num_ranks_; ++rank)
        {
            const uint64_t rank_elements_u64 =
                arena_->epoch_at(rank)->payload_elements.load(
                    std::memory_order_relaxed);
            if (rank_elements_u64 >
                static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
            {
                last_error_ =
                    "rooted packed-record element count exceeds size_t";
                LOG_ERROR("ShmemSpinBackend::gatherVariableFloatRecordsToRoot - "
                          << last_error_ << " source=" << rank);
                abort();
                return false;
            }
            const size_t rank_elements =
                static_cast<size_t>(rank_elements_u64);
            if (rank_elements % record_width_elements != 0u ||
                rank_elements >
                    root_record_capacity * record_width_elements -
                        total_elements)
            {
                last_error_ =
                    "rooted packed-record sizes are malformed or exceed capacity";
                LOG_ERROR("ShmemSpinBackend::gatherVariableFloatRecordsToRoot - "
                          << last_error_ << " source=" << rank
                          << " source_elements=" << rank_elements
                          << " accumulated_elements=" << total_elements
                          << " capacity_elements="
                          << root_record_capacity * record_width_elements);
                abort();
                return false;
            }
            rooted_publication_element_counts_[static_cast<size_t>(rank)] =
                rank_elements;
            total_elements += rank_elements;
            maximum_participant_elements =
                std::max(maximum_participant_elements, rank_elements);
        }

        /* Root's contribution is always the first packed block. */
        size_t next_offset =
            rooted_publication_element_counts_[
                static_cast<size_t>(root_rank)];
        rooted_publication_element_offsets_[static_cast<size_t>(root_rank)] = 0u;
        for (int rank = 0; rank < num_ranks_; ++rank)
        {
            if (rank == root_rank)
                continue;
            rooted_publication_element_offsets_[static_cast<size_t>(rank)] =
                next_offset;
            next_offset +=
                rooted_publication_element_counts_[static_cast<size_t>(rank)];
        }
        if (next_offset != total_elements)
        {
            last_error_ = "rooted packed-record offset construction diverged";
            LOG_ERROR("ShmemSpinBackend::gatherVariableFloatRecordsToRoot - "
                      << last_error_ << " offsets=" << next_offset
                      << " elements=" << total_elements);
            abort();
            return false;
        }

        if (my_rank_ == root_rank && local_elements > 0u &&
            local_records != root_records)
        {
            const auto src_begin = reinterpret_cast<std::uintptr_t>(local_records);
            const auto dst_begin = reinterpret_cast<std::uintptr_t>(root_records);
            const size_t copy_bytes = local_elements * sizeof(float);
            const bool disjoint =
                (src_begin + copy_bytes <= dst_begin) ||
                (dst_begin + copy_bytes <= src_begin);
            if (disjoint && local_elements >= kParallelThresholdElements &&
                omp_in_parallel() == 0 && omp_get_max_threads() > 1)
            {
                const size_t slices =
                    (local_elements + kWorkSliceElements - 1u) / kWorkSliceElements;
                auto copy_local_root = [&]()
                {
#pragma omp for schedule(static)
                    for (size_t slice = 0u; slice < slices; ++slice)
                    {
                        const size_t offset = slice * kWorkSliceElements;
                        const size_t elements =
                            std::min(kWorkSliceElements, local_elements - offset);
                        std::memcpy(
                            root_records + offset,
                            local_records + offset,
                            elements * sizeof(float));
                    }
                };
                OMP_WORKSHARE_REGION(copy_local_root);
            }
            else
            {
                std::memmove(
                    root_records,
                    local_records,
                    copy_bytes);
            }
        }

        // Consume every peer's pre-staged chunk 0 before retiring Epoch 2.
        if (my_rank_ == root_rank && maximum_participant_elements > 0u)
        {
            size_t max_peer_chunk0 = 0u;
            for (int rank = 0; rank < num_ranks_; ++rank)
            {
                if (rank == root_rank)
                    continue;
                max_peer_chunk0 = std::max(
                    max_peer_chunk0,
                    std::min(
                        ShmemSpinArena::CHUNK_CAPACITY,
                        rooted_publication_element_counts_[static_cast<size_t>(rank)]));
            }
            if (max_peer_chunk0 >= kParallelThresholdElements &&
                omp_in_parallel() == 0 && omp_get_max_threads() > 1)
            {
                auto consume_chunk0 = [&]()
                {
                    for (int rank = 0; rank < num_ranks_; ++rank)
                    {
                        if (rank == root_rank)
                            continue;
                        const size_t chunk_elements = std::min(
                            ShmemSpinArena::CHUNK_CAPACITY,
                            rooted_publication_element_counts_[static_cast<size_t>(rank)]);
                        if (chunk_elements == 0u)
                            continue;
                        const size_t slices =
                            (chunk_elements + kWorkSliceElements - 1u) / kWorkSliceElements;
#pragma omp for schedule(static)
                        for (size_t slice = 0u; slice < slices; ++slice)
                        {
                            const size_t offset = slice * kWorkSliceElements;
                            const size_t elements =
                                std::min(kWorkSliceElements, chunk_elements - offset);
                            std::memcpy(
                                root_records +
                                    rooted_publication_element_offsets_[static_cast<size_t>(rank)] +
                                    offset,
                                arena_->buffer_at(rank) + offset,
                                elements * sizeof(float));
                        }
                    }
                };
                OMP_WORKSHARE_REGION(consume_chunk0);
            }
            else
            {
                for (int rank = 0; rank < num_ranks_; ++rank)
                {
                    if (rank == root_rank)
                        continue;
                    const size_t chunk_elements = std::min(
                        ShmemSpinArena::CHUNK_CAPACITY,
                        rooted_publication_element_counts_[static_cast<size_t>(rank)]);
                    if (chunk_elements == 0u)
                        continue;
                    std::memcpy(
                        root_records +
                            rooted_publication_element_offsets_[static_cast<size_t>(rank)],
                        arena_->buffer_at(rank),
                        chunk_elements * sizeof(float));
                }
            }
        }

        /*
         * Epoch 2 retires BOTH every peer's payload_elements header AND every
         * peer's chunk 0 staging slot (root publishes only after finishing all
         * chunk-0 reads). Single-chunk transactions are completely retired here.
         */
        if (!publishNextEpoch())
            return false;
        for (int rank = 0; rank < num_ranks_; ++rank)
        {
            if (rank == my_rank_)
                continue;
            if (!waitForPeerEpoch(
                    rank,
                    my_epoch_,
                    "retiring rooted packed-record size headers and chunk 0",
                    total_elements))
            {
                return false;
            }
        }

        if (maximum_participant_elements > ShmemSpinArena::CHUNK_CAPACITY)
        {
        // Reuse the native allreduce's work granularity for overflow chunks.
        bool parallelize = false;
        if (maximum_participant_elements >= kParallelThresholdElements &&
            omp_in_parallel() == 0 && omp_get_max_threads() > 1)
        {
            size_t local_copy_elements = local_elements;
            if (my_rank_ == root_rank)
            {
                local_copy_elements = 0u;
                for (int rank = 0; rank < num_ranks_; ++rank)
                    if (rank != root_rank)
                        local_copy_elements = std::max(local_copy_elements,
                            rooted_publication_element_counts_[static_cast<size_t>(rank)]);
            }
            parallelize = local_copy_elements >= kParallelThresholdElements;
        }
        if (parallelize)
        {
            bool protocol_ok = true;
            // Double-buffered overflow gather using the two existing half-slots
            // (DOUBLE_BUFFER_SLOT_CAPACITY = 2 MiB each) of every rank's arena:
            // non-root ranks stage slot `step` into half-buffer `step & 1` IN
            // PARALLEL while root drains slot `step - 1` from `(step - 1) & 1`,
            // cutting cross-socket barriers in half with zero extra memory.
            constexpr size_t kSlotCap = ShmemSpinArena::DOUBLE_BUFFER_SLOT_CAPACITY;
            const size_t overflow_elements =
                maximum_participant_elements - ShmemSpinArena::CHUNK_CAPACITY;
            const size_t total_slots = (overflow_elements + kSlotCap - 1u) / kSlotCap;
            auto copy_chunks = [&]()
            {
                for (size_t step = 0u; step <= total_slots && protocol_ok; ++step)
                {
                    // Producer (non-root): write slot `step` into half-buffer `step & 1`.
                    if (my_rank_ != root_rank && step < total_slots)
                    {
                        const size_t chunk_offset =
                            ShmemSpinArena::CHUNK_CAPACITY + step * kSlotCap;
                        const size_t my_chunk_elements = chunk_offset < local_elements
                            ? std::min(kSlotCap, local_elements - chunk_offset) : 0u;
                        if (my_chunk_elements > 0u)
                        {
                            float *const dst_slot =
                                arena_->buffer_at(my_rank_) + (step & 1u) * kSlotCap;
                            const size_t slices =
                                (my_chunk_elements + kWorkSliceElements - 1u) / kWorkSliceElements;
#pragma omp for schedule(static)
                            for (size_t slice = 0u; slice < slices; ++slice)
                            {
                                const size_t offset = slice * kWorkSliceElements;
                                const size_t elements =
                                    std::min(kWorkSliceElements, my_chunk_elements - offset);
                                std::memcpy(dst_slot + offset,
                                    local_records + chunk_offset + offset,
                                    elements * sizeof(float));
                            }
                        }
                    }

                    // Consumer (root): concurrently drain previous slot `step - 1`
                    // from disjoint half-buffer `(step - 1) & 1`.
                    if (my_rank_ == root_rank && step > 0u)
                    {
                        const size_t prev_step = step - 1u;
                        const size_t chunk_offset =
                            ShmemSpinArena::CHUNK_CAPACITY + prev_step * kSlotCap;
                        const size_t slot_base = (prev_step & 1u) * kSlotCap;
                        for (int rank = 0; rank < num_ranks_; ++rank)
                        {
                            if (rank == root_rank) continue;
                            const size_t rank_elements =
                                rooted_publication_element_counts_[static_cast<size_t>(rank)];
                            const size_t chunk_elements = chunk_offset < rank_elements
                                ? std::min(kSlotCap, rank_elements - chunk_offset) : 0u;
                            if (chunk_elements == 0u) continue;
                            const float *const src_slot =
                                arena_->buffer_at(rank) + slot_base;
                            const size_t slices =
                                (chunk_elements + kWorkSliceElements - 1u) / kWorkSliceElements;
#pragma omp for schedule(static)
                            for (size_t slice = 0u; slice < slices; ++slice)
                            {
                                const size_t offset = slice * kWorkSliceElements;
                                const size_t elements =
                                    std::min(kWorkSliceElements, chunk_elements - offset);
                                std::memcpy(
                                    root_records +
                                        rooted_publication_element_offsets_[static_cast<size_t>(rank)] +
                                        chunk_offset + offset,
                                    src_slot + offset,
                                    elements * sizeof(float));
                            }
                        }
                    }

                    // Single all-to-all epoch barrier both publishes slot `step`
                    // to root and retires slot `step - 1` for producer reuse.
#pragma omp master
                    {
                        protocol_ok = publishNextEpoch();
                        if (protocol_ok)
                        {
                            for (int rank = 0; rank < num_ranks_ && protocol_ok; ++rank)
                            {
                                if (rank == my_rank_) continue;
                                protocol_ok = waitForPeerEpoch(
                                    rank, my_epoch_,
                                    "double-buffered packed-record overflow chunk",
                                    total_elements);
                            }
                        }
                    }
#pragma omp barrier
                }
            };
            OMP_WORKSHARE_REGION(copy_chunks);
            if (!protocol_ok) return false;
        }
        else
        {
            for (size_t chunk_offset = ShmemSpinArena::CHUNK_CAPACITY;
                 chunk_offset < maximum_participant_elements;
                 chunk_offset += ShmemSpinArena::CHUNK_CAPACITY)
            {
                const size_t my_chunk_elements =
                    chunk_offset < local_elements
                        ? std::min(
                              ShmemSpinArena::CHUNK_CAPACITY,
                              local_elements - chunk_offset)
                        : 0u;
                if (my_rank_ != root_rank && my_chunk_elements > 0u)
                {
                    std::memcpy(
                        arena_->buffer_at(my_rank_),
                        local_records + chunk_offset,
                        my_chunk_elements * sizeof(float));
                }

                if (!publishNextEpoch())
                    return false;
                if (my_rank_ == root_rank)
                {
                    for (int rank = 0; rank < num_ranks_; ++rank)
                    {
                        if (rank == root_rank)
                            continue;
                        if (!waitForPeerEpoch(
                                rank,
                                my_epoch_,
                                "waiting for a packed-record chunk",
                                total_elements))
                        {
                            return false;
                        }
                    }

                    for (int rank = 0; rank < num_ranks_; ++rank)
                    {
                        if (rank == root_rank)
                            continue;
                        const size_t rank_elements =
                            rooted_publication_element_counts_[
                                static_cast<size_t>(rank)];
                        const size_t rank_chunk_elements =
                            chunk_offset < rank_elements
                                ? std::min(
                                      ShmemSpinArena::CHUNK_CAPACITY,
                                      rank_elements - chunk_offset)
                                : 0u;
                        if (rank_chunk_elements == 0u)
                            continue;
                        std::memcpy(
                            root_records +
                                rooted_publication_element_offsets_[
                                    static_cast<size_t>(rank)] +
                                chunk_offset,
                            arena_->buffer_at(rank),
                            rank_chunk_elements * sizeof(float));
                    }

                    // Release every peer to reuse its sole staging buffer.
                    if (!publishNextEpoch())
                        return false;
                }
                else
                {
                    const uint64_t consumed_epoch = my_epoch_ + 1u;
                    if (!waitForPeerEpoch(
                            root_rank,
                            consumed_epoch,
                            "waiting for root to consume a packed-record chunk",
                            my_chunk_elements))
                    {
                        return false;
                    }
                    if (!publishNextEpoch())
                        return false;
                }
            }
        }

        /*
         * Root waits for the final peer acknowledgement so successful return
         * means the complete multi-chunk transaction is done.
         */
        if (my_rank_ == root_rank)
        {
            for (int rank = 0; rank < num_ranks_; ++rank)
            {
                if (rank == root_rank)
                    continue;
                if (!waitForPeerEpoch(
                        rank,
                        my_epoch_,
                        "completing rooted packed-record publication",
                        total_elements))
                {
                    return false;
                }
            }
        }
        }

        if (my_rank_ == root_rank) {
            if (!source_ranges.empty()) {
                for (int rank=0;rank<num_ranks_;++rank)
                    source_ranges[static_cast<size_t>(rank)]={rank,
                        rooted_publication_element_offsets_[static_cast<size_t>(rank)]/record_width_elements,
                        rooted_publication_element_counts_[static_cast<size_t>(rank)]/record_width_elements};
                if (!validRootedFloatRecordRanges(source_ranges,total_elements/record_width_elements)) return false;
            }
            gathered_record_count = total_elements / record_width_elements;
        }
        return true;
    }

    bool ShmemSpinBackend::broadcast(void *buffer, size_t count,
                                     CollectiveDataType dtype, int root_rank)
    {
        if (abort_requested_.load(std::memory_order_acquire))
        {
            last_error_ = "ShmemSpinBackend abort has been requested";
            return false;
        }
        const size_t element_size = collectiveElementSize(dtype);
        if (!initialized_ || !arena_ || root_rank < 0 ||
            root_rank >= num_ranks_ || my_rank_ < 0 ||
            my_rank_ >= num_ranks_ || element_size == 0u ||
            (count > 0u && !buffer) ||
            count > std::numeric_limits<size_t>::max() / element_size)
        {
            last_error_ = "invalid native shared-memory broadcast contract";
            LOG_ERROR("ShmemSpinBackend::broadcast - " << last_error_
                      << " domain=" << domain_id_
                      << " rank=" << my_rank_ << "/" << num_ranks_
                      << " root=" << root_rank << " count=" << count
                      << " element_size=" << element_size);
            return false;
        }
        if (count == 0u || num_ranks_ == 1)
            return true;
        if (!drainDeferredSlotBarrier("draining deferred slot before native broadcast"))
            return false;

        constexpr size_t kArenaBytes =
            ShmemSpinArena::CHUNK_CAPACITY * sizeof(float);
        constexpr size_t kParallelBroadcastThresholdBytes = 256u * 1024u;
        constexpr size_t kParallelBroadcastSliceBytes = 64u * 1024u;
        const size_t chunk_capacity_elements = kArenaBytes / element_size;
        auto *const payload = static_cast<std::byte *>(buffer);
        auto *const root_staging = reinterpret_cast<std::byte *>(
            arena_->buffer_at(root_rank));
        const size_t total_bytes = count * element_size;
        if (total_bytes >= kParallelBroadcastThresholdBytes &&
            omp_in_parallel() == 0 && omp_get_max_threads() > 1)
        {
            bool protocol_ok = true;
            auto run_parallel_broadcast = [&]()
            {
                for (size_t chunk_offset = 0u; chunk_offset < count && protocol_ok;)
                {
                    const size_t chunk_elements = std::min(
                        chunk_capacity_elements,
                        count - chunk_offset);
                    const size_t chunk_bytes = chunk_elements * element_size;
                    const size_t byte_offset = chunk_offset * element_size;
                    const uint64_t transaction_epoch = my_epoch_ + 1u;
                    const size_t slices =
                        (chunk_bytes + kParallelBroadcastSliceBytes - 1u) /
                        kParallelBroadcastSliceBytes;

                    if (my_rank_ == root_rank)
                    {
#pragma omp for schedule(static)
                        for (size_t slice = 0u; slice < slices; ++slice)
                        {
                            const size_t off = slice * kParallelBroadcastSliceBytes;
                            const size_t len = std::min(kParallelBroadcastSliceBytes, chunk_bytes - off);
                            std::memcpy(root_staging + off, payload + byte_offset + off, len);
                        }
#pragma omp master
                        {
                            protocol_ok = publishNextEpoch();
                            for (int rank = 0; rank < num_ranks_ && protocol_ok; ++rank)
                            {
                                if (rank == root_rank)
                                    continue;
                                protocol_ok = waitForPeerEpoch(
                                    rank,
                                    transaction_epoch,
                                    "waiting for shared-memory broadcast consumption",
                                    chunk_elements);
                            }
                        }
#pragma omp barrier
                    }
                    else
                    {
#pragma omp master
                        {
                            protocol_ok = waitForPeerEpoch(
                                root_rank,
                                transaction_epoch,
                                "waiting for shared-memory broadcast publication",
                                chunk_elements);
                        }
#pragma omp barrier
                        if (!protocol_ok)
                            break;
#pragma omp for schedule(static)
                        for (size_t slice = 0u; slice < slices; ++slice)
                        {
                            const size_t off = slice * kParallelBroadcastSliceBytes;
                            const size_t len = std::min(kParallelBroadcastSliceBytes, chunk_bytes - off);
                            std::memcpy(payload + byte_offset + off, root_staging + off, len);
                        }
#pragma omp master
                        {
                            protocol_ok = publishNextEpoch();
                        }
#pragma omp barrier
                    }
                    chunk_offset += chunk_elements;
                }
            };
            OMP_WORKSHARE_REGION(run_parallel_broadcast);
            return protocol_ok;
        }
        for (size_t chunk_offset = 0u; chunk_offset < count;)
        {
            const size_t chunk_elements = std::min(
                chunk_capacity_elements,
                count - chunk_offset);
            const size_t chunk_bytes = chunk_elements * element_size;
            const size_t byte_offset = chunk_offset * element_size;
            const uint64_t transaction_epoch = my_epoch_ + 1u;

            if (my_rank_ == root_rank)
            {
                std::memcpy(
                    root_staging,
                    payload + byte_offset,
                    chunk_bytes);
                if (!publishNextEpoch())
                    return false;
                for (int rank = 0; rank < num_ranks_; ++rank)
                {
                    if (rank == root_rank)
                        continue;
                    if (!waitForPeerEpoch(
                            rank,
                            transaction_epoch,
                            "waiting for shared-memory broadcast consumption",
                            chunk_elements))
                    {
                        return false;
                    }
                }
            }
            else
            {
                if (!waitForPeerEpoch(
                        root_rank,
                        transaction_epoch,
                        "waiting for shared-memory broadcast publication",
                        chunk_elements))
                {
                    return false;
                }
                std::memcpy(
                    payload + byte_offset,
                    root_staging,
                    chunk_bytes);
                if (!publishNextEpoch())
                    return false;
            }
            chunk_offset += chunk_elements;
        }
        return true;
    }

    bool ShmemSpinBackend::synchronize()
    {
        if (general_backend_)
        {
            return general_backend_->synchronize();
        }
        // Without a general backend, use the native epoch-based N-way barrier.
        if (!arena_)
        {
            return false;
        }
        if (!publishNextEpoch())
            return false;
        for (int r = 0; r < num_ranks_; ++r)
        {
            if (r == my_rank_)
                continue;
            if (!waitForPeerEpoch(r, my_epoch_, "synchronizing", 0))
                return false;
        }
        has_deferred_slot_barrier_ = false;
        next_double_buffer_slot_ = 0;
        return true;
    }

    // =========================================================================
    // Vectorized Reduction — three ISA paths + runtime dispatch
    // =========================================================================

    // ---- FP16/BF16 conversion helpers (file-local) -------------------------

    namespace
    {
        // BF16 ↔ FP32: upper 16 bits of IEEE-754 float
        inline float bf16_to_float(uint16_t bf)
        {
            uint32_t f = static_cast<uint32_t>(bf) << 16;
            float result;
            std::memcpy(&result, &f, sizeof(float));
            return result;
        }

        inline uint16_t float_to_bf16(float val)
        {
            uint32_t bits;
            std::memcpy(&bits, &val, sizeof(float));
            return static_cast<uint16_t>(bits >> 16); // truncation
        }

        // FP16 ↔ FP32: IEEE-754 half-precision (software, no F16C required)
        inline float fp16_to_float(uint16_t h)
        {
            uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
            uint32_t exp = (h >> 10) & 0x1Fu;
            uint32_t mant = h & 0x3FFu;
            uint32_t f;

            if (exp == 0)
            {
                if (mant == 0)
                {
                    f = sign; // ±0
                }
                else
                {
                    // Subnormal: normalize
                    exp = 1;
                    while (!(mant & 0x400u))
                    {
                        mant <<= 1;
                        exp--;
                    }
                    mant &= 0x3FFu;
                    f = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
                }
            }
            else if (exp == 31)
            {
                f = sign | 0x7F800000u | (mant << 13); // Inf/NaN
            }
            else
            {
                f = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
            }

            float result;
            std::memcpy(&result, &f, sizeof(float));
            return result;
        }

        inline uint16_t float_to_fp16(float val)
        {
            uint32_t bits;
            std::memcpy(&bits, &val, sizeof(float));
            uint32_t sign = (bits >> 16) & 0x8000u;
            int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = bits & 0x7FFFFFu;

            if (exp <= 0)
            {
                if (exp < -10)
                    return static_cast<uint16_t>(sign); // ±0
                // Subnormal
                mant |= 0x800000u;
                uint32_t shift = static_cast<uint32_t>(1 - exp + 13);
                uint32_t round_bit = 1u << (shift - 1);
                uint32_t remainder = mant & ((1u << shift) - 1);
                mant >>= shift;
                if (remainder > round_bit || (remainder == round_bit && (mant & 1)))
                    mant++;
                return static_cast<uint16_t>(sign | mant);
            }
            else if (exp >= 31)
            {
                if (exp == (0xFF - 127 + 15) && mant)
                    return static_cast<uint16_t>(sign | 0x7C00u | (mant >> 13)); // NaN
                return static_cast<uint16_t>(sign | 0x7C00u);                    // Inf
            }

            // Round to nearest even
            uint32_t round_bit = 1u << 12;
            uint32_t remainder = mant & 0x1FFFu;
            mant >>= 13;
            if (remainder > round_bit || (remainder == round_bit && (mant & 1)))
                mant++;
            if (mant >= 0x400u)
            {
                mant = 0;
                exp++;
                if (exp >= 31)
                    return static_cast<uint16_t>(sign | 0x7C00u);
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
        }
    } // anonymous namespace

    // ---- FP32 reduce (existing) --------------------------------------------

    void ShmemSpinBackend::reduce_scalar(float *out,
                                         const float *a,
                                         const float *b,
                                         size_t count)
    {
        for (size_t i = 0; i < count; ++i)
        {
            out[i] = a[i] + b[i];
        }
    }

    void ShmemSpinBackend::reduce_avx2(float *out,
                                       const float *a,
                                       const float *b,
                                       size_t count)
    {
#if defined(__AVX2__)
        size_t i = 0;
        const size_t vec_end = count & ~size_t(7); // Round down to multiple of 8
        for (; i < vec_end; i += 8)
        {
            __m256 va = _mm256_loadu_ps(a + i);
            __m256 vb = _mm256_loadu_ps(b + i);
            _mm256_storeu_ps(out + i, _mm256_add_ps(va, vb));
        }
        // Scalar tail
        for (; i < count; ++i)
        {
            out[i] = a[i] + b[i];
        }
#else
        reduce_scalar(out, a, b, count);
#endif
    }

    void ShmemSpinBackend::reduce_avx512(float *out,
                                          const float *a,
                                          const float *b,
                                          size_t count)
    {
#if defined(__AVX512F__)
        size_t i = 0;
        const size_t vec32_end = count & ~size_t(31);
        for (; i < vec32_end; i += 32)
        {
            if (i + 144 < vec32_end)
            {
                _mm_prefetch(reinterpret_cast<const char *>(a + i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(a + i + 144), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(b + i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(b + i + 144), _MM_HINT_T0);
            }
            __m512 va0 = _mm512_loadu_ps(a + i);
            __m512 vb0 = _mm512_loadu_ps(b + i);
            __m512 va1 = _mm512_loadu_ps(a + i + 16);
            __m512 vb1 = _mm512_loadu_ps(b + i + 16);
            _mm512_storeu_ps(out + i, _mm512_add_ps(va0, vb0));
            _mm512_storeu_ps(out + i + 16, _mm512_add_ps(va1, vb1));
        }
        const size_t vec_end = count & ~size_t(15); // Round down to multiple of 16
        for (; i < vec_end; i += 16)
        {
            __m512 va = _mm512_loadu_ps(a + i);
            __m512 vb = _mm512_loadu_ps(b + i);
            _mm512_storeu_ps(out + i, _mm512_add_ps(va, vb));
        }
        // Masked tail (0-15 remaining elements)
        if (i < count)
        {
            const __mmask16 mask = (__mmask16)((1u << (count - i)) - 1);
            __m512 va = _mm512_maskz_loadu_ps(mask, a + i);
            __m512 vb = _mm512_maskz_loadu_ps(mask, b + i);
            _mm512_mask_storeu_ps(out + i, mask, _mm512_add_ps(va, vb));
        }
#else
        reduce_avx2(out, a, b, count);
#endif
    }

#if defined(__aarch64__) && defined(__ARM_NEON)
    void ShmemSpinBackend::reduce_neon(float *out,
                                       const float *a,
                                       const float *b,
                                       size_t count)
    {
        // Elementwise FP32 add: byte-identical to the scalar program. out may
        // alias a; each lane is loaded before its store.
        size_t i = 0;
        for (; i + 4 <= count; i += 4)
            vst1q_f32(out + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        for (; i < count; ++i)
            out[i] = a[i] + b[i];
    }
#endif

    void ShmemSpinBackend::reduce(float *out,
                                  const float *a,
                                  const float *b,
                                  size_t count)
    {
        switch (activeISALevel())
        {
        case ISALevel::AVX512:
            reduce_avx512(out, a, b, count);
            break;
        case ISALevel::AVX2:
            reduce_avx2(out, a, b, count);
            break;
#if defined(__aarch64__) && defined(__ARM_NEON)
        case ISALevel::NEON:
        case ISALevel::NEONDotProd:
            reduce_neon(out, a, b, count);
            break;
#endif
        default:
            reduce_scalar(out, a, b, count);
            break;
        }
    }

    // ---- FP16 reduce -------------------------------------------------------

    void ShmemSpinBackend::reduce_fp16_scalar(uint16_t *out,
                                              const uint16_t *a,
                                              const uint16_t *b,
                                              size_t count)
    {
#if defined(__F16C__)
        for (size_t i = 0; i < count; ++i)
        {
            float fa = _cvtsh_ss(a[i]);
            float fb = _cvtsh_ss(b[i]);
            out[i] = static_cast<uint16_t>(
                _cvtss_sh(fa + fb, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
#else
        for (size_t i = 0; i < count; ++i)
        {
            out[i] = float_to_fp16(fp16_to_float(a[i]) + fp16_to_float(b[i]));
        }
#endif
    }

    void ShmemSpinBackend::reduce_fp16_avx2(uint16_t *out,
                                            const uint16_t *a,
                                            const uint16_t *b,
                                            size_t count)
    {
#if defined(__AVX2__) && defined(__F16C__)
        size_t i = 0;
        const size_t vec_end = count & ~size_t(7); // 8 FP16 at a time
        for (; i < vec_end; i += 8)
        {
            __m128i ha = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i));
            __m128i hb = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i));
            __m256 fa = _mm256_cvtph_ps(ha);
            __m256 fb = _mm256_cvtph_ps(hb);
            __m128i result = _mm256_cvtps_ph(_mm256_add_ps(fa, fb),
                                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), result);
        }
        // Scalar tail (F16C available since AVX2 implies it)
        for (; i < count; ++i)
        {
            float fa = _cvtsh_ss(a[i]);
            float fb = _cvtsh_ss(b[i]);
            out[i] = static_cast<uint16_t>(
                _cvtss_sh(fa + fb, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
#else
        reduce_fp16_scalar(out, a, b, count);
#endif
    }

    void ShmemSpinBackend::reduce_fp16_avx512(uint16_t *out,
                                              const uint16_t *a,
                                              const uint16_t *b,
                                              size_t count)
    {
#if defined(__AVX512F__)
        size_t i = 0;
        const size_t vec_end = count & ~size_t(15); // 16 FP16 at a time
        for (; i < vec_end; i += 16)
        {
            __m256i ha = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
            __m256i hb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
            __m512 fa = _mm512_cvtph_ps(ha);
            __m512 fb = _mm512_cvtph_ps(hb);
            __m256i result = _mm512_cvtps_ph(_mm512_add_ps(fa, fb),
                                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i), result);
        }
        // F16C scalar tail
        for (; i < count; ++i)
        {
            float fa = _cvtsh_ss(a[i]);
            float fb = _cvtsh_ss(b[i]);
            out[i] = static_cast<uint16_t>(
                _cvtss_sh(fa + fb, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
#else
        reduce_fp16_avx2(out, a, b, count);
#endif
    }

    void ShmemSpinBackend::reduce_fp16(uint16_t *out,
                                       const uint16_t *a,
                                       const uint16_t *b,
                                       size_t count)
    {
        switch (activeISALevel())
        {
        case ISALevel::AVX512:
            reduce_fp16_avx512(out, a, b, count);
            break;
        case ISALevel::AVX2:
            reduce_fp16_avx2(out, a, b, count);
            break;
        default:
            reduce_fp16_scalar(out, a, b, count);
            break;
        }
    }

    // ---- BF16 reduce (bit-shift, no native BF16 ops) -----------------------

    void ShmemSpinBackend::reduce_bf16_scalar(uint16_t *out,
                                              const uint16_t *a,
                                              const uint16_t *b,
                                              size_t count)
    {
        for (size_t i = 0; i < count; ++i)
        {
            out[i] = float_to_bf16(bf16_to_float(a[i]) + bf16_to_float(b[i]));
        }
    }

    void ShmemSpinBackend::reduce_bf16_avx2(uint16_t *out,
                                            const uint16_t *a,
                                            const uint16_t *b,
                                            size_t count)
    {
#if defined(__AVX2__)
        size_t i = 0;
        const size_t vec_end = count & ~size_t(7); // 8 BF16 at a time
        for (; i < vec_end; i += 8)
        {
            // Load 8 × uint16 → zero-extend to 8 × uint32
            __m128i raw_a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i));
            __m128i raw_b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i));
            __m256i a32 = _mm256_cvtepu16_epi32(raw_a);
            __m256i b32 = _mm256_cvtepu16_epi32(raw_b);

            // BF16 → FP32: shift left 16
            __m256 fa = _mm256_castsi256_ps(_mm256_slli_epi32(a32, 16));
            __m256 fb = _mm256_castsi256_ps(_mm256_slli_epi32(b32, 16));
            __m256 sum = _mm256_add_ps(fa, fb);

            // FP32 → BF16: shift right 16 (truncation)
            __m256i sum_i = _mm256_srli_epi32(_mm256_castps_si256(sum), 16);

            // Pack 8 × uint32 → 8 × uint16 via SSE4.1 packus
            __m128i lo = _mm256_castsi256_si128(sum_i);
            __m128i hi = _mm256_extracti128_si256(sum_i, 1);
            __m128i packed = _mm_packus_epi32(lo, hi);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), packed);
        }
        // Scalar tail
        for (; i < count; ++i)
        {
            out[i] = float_to_bf16(bf16_to_float(a[i]) + bf16_to_float(b[i]));
        }
#else
        reduce_bf16_scalar(out, a, b, count);
#endif
    }

    void ShmemSpinBackend::reduce_bf16_avx512(uint16_t *out,
                                              const uint16_t *a,
                                              const uint16_t *b,
                                              size_t count)
    {
#if defined(__AVX512F__)
        size_t i = 0;
        const size_t vec_end = count & ~size_t(15); // 16 BF16 at a time
        for (; i < vec_end; i += 16)
        {
            // Load 16 × uint16 → zero-extend to 16 × uint32
            __m256i raw_a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
            __m256i raw_b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
            __m512i a32 = _mm512_cvtepu16_epi32(raw_a);
            __m512i b32 = _mm512_cvtepu16_epi32(raw_b);

            // BF16 → FP32: shift left 16
            __m512 fa = _mm512_castsi512_ps(_mm512_slli_epi32(a32, 16));
            __m512 fb = _mm512_castsi512_ps(_mm512_slli_epi32(b32, 16));
            __m512 sum = _mm512_add_ps(fa, fb);

            // FP32 → BF16: shift right 16 (truncation)
            __m512i sum_i = _mm512_srli_epi32(_mm512_castps_si512(sum), 16);

            // Pack 16 × uint32 → 16 × uint16
            // Extract 256-bit halves, use SSE4.1 packus per half
            __m256i lo256 = _mm512_castsi512_si256(sum_i);
            __m256i hi256 = _mm512_extracti64x4_epi64(sum_i, 1);
            __m128i a128 = _mm256_castsi256_si128(lo256);
            __m128i b128 = _mm256_extracti128_si256(lo256, 1);
            __m128i c128 = _mm256_castsi256_si128(hi256);
            __m128i d128 = _mm256_extracti128_si256(hi256, 1);
            __m256i packed = _mm256_set_m128i(_mm_packus_epi32(c128, d128),
                                             _mm_packus_epi32(a128, b128));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i), packed);
        }
        // Scalar tail
        for (; i < count; ++i)
        {
            out[i] = float_to_bf16(bf16_to_float(a[i]) + bf16_to_float(b[i]));
        }
#else
        reduce_bf16_avx2(out, a, b, count);
#endif
    }

    void ShmemSpinBackend::reduce_bf16(uint16_t *out,
                                       const uint16_t *a,
                                       const uint16_t *b,
                                       size_t count)
    {
        switch (activeISALevel())
        {
        case ISALevel::AVX512:
            reduce_bf16_avx512(out, a, b, count);
            break;
        case ISALevel::AVX2:
            reduce_bf16_avx2(out, a, b, count);
            break;
        default:
            reduce_bf16_scalar(out, a, b, count);
            break;
        }
    }

} // namespace llaminar2
