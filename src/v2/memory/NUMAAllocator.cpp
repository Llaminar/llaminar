/**
 * @file NUMAAllocator.cpp
 * @brief NUMA-aware memory allocation implementation
 *
 * Uses an exact thread-placement scope, page revocation, first touch, and
 * placement certification so requested NUMA placement either succeeds or fails
 * closed. Binding the memory policy during the fault prevents Linux from
 * choosing a remote free node instead of reclaiming local file cache.
 * Batched page-table observations are resolved through a fault-capable lookup
 * when Linux reports a migration/non-present entry; unknown placement is never
 * treated as the requested node. Certification does not move application bytes.
 * The placement owner is armed before native writes; restoration failure is
 * fatal, and allocation storage remains owned until its record is published.
 *
 * @author David Sanftenberg
 * @date 2026-01-21
 */

#include "utils/NUMATopology.h"
#include "NUMAAllocator.h"
#include "FirstTouchBoundary.h"
#include "NUMAPageQuery.h"
#include "../utils/Logger.h"

#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <exception>
#include <memory>
#include <cstring>
#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include <numa.h>
#include <numaif.h>
#include <sched.h>
#include <sys/mman.h>
#include "utils/HostPageSize.h"

namespace llaminar2
{

    namespace
    {
        // Minimum alignment for cache line efficiency
        constexpr size_t MIN_ALIGNMENT = 64;

        /**
         * Round up to alignment boundary
         */
        size_t alignUp(size_t value, size_t alignment)
        {
            return (value + alignment - 1) & ~(alignment - 1);
        }

        /**
         * Check if a value is a power of two
         */
        bool isPowerOfTwo(size_t value)
        {
            return value > 0 && (value & (value - 1)) == 0;
        }

        /**
         * @brief Own exact CPU affinity and memory policy during first touch.
         *
         * CPU affinity alone does not guarantee locality: with local file cache
         * and zone_reclaim_mode=0, Linux may fault onto a remote free node. A
         * temporary MPOL_BIND constrains the fault to the target node, while
         * the page write remains the actual placement operation. Both original
         * thread settings are restored before certification or on scope exit.
         */
        class ScopedThreadNodePlacement final
        {
        public:
            /**
             * @brief Bind CPU execution and page faults to one NUMA node.
             * @param numa_node Exact target node.
             * @return Armed scope, or `std::nullopt` after restoration on failure.
             */
            static std::optional<ScopedThreadNodePlacement> acquire(
                int numa_node)
            {
                cpu_set_t original{};
                if (sched_getaffinity(0, sizeof(original), &original) != 0)
                {
                    LOG_ERROR("NUMAAllocator: sched_getaffinity failed before first touch: "
                              << std::strerror(errno));
                    return std::nullopt;
                }

                constexpr unsigned long word_bits =
                    std::numeric_limits<unsigned long>::digits;
                const unsigned long max_nodes = std::max(
                    word_bits,
                    static_cast<unsigned long>(
                        std::max(numa_max_node(), numa_node) + 1));
                std::vector<unsigned long> original_nodes(
                    (max_nodes + word_bits - 1) / word_bits, 0);
                int original_mode = MPOL_DEFAULT;
                if (get_mempolicy(&original_mode, original_nodes.data(),
                                  max_nodes, nullptr, 0) != 0)
                {
                    LOG_ERROR("NUMAAllocator: Could not observe first-touch thread memory policy: "
                              << std::strerror(errno));
                    return std::nullopt;
                }

                std::unique_ptr<bitmask, decltype(&numa_free_cpumask)> node_cpus(
                    numa_allocate_cpumask(), &numa_free_cpumask);
                if (!node_cpus)
                {
                    LOG_ERROR("NUMAAllocator: Could not allocate the first-touch CPU mask");
                    return std::nullopt;
                }
                if (numa_node_to_cpus(numa_node, node_cpus.get()) != 0)
                {
                    LOG_ERROR("NUMAAllocator: Could not resolve CPUs for NUMA node "
                              << numa_node);
                    return std::nullopt;
                }

                cpu_set_t target{};
                CPU_ZERO(&target);
                bool has_target_cpu = false;
                for (unsigned long cpu = 0;
                     cpu < node_cpus->size && cpu < CPU_SETSIZE;
                     ++cpu)
                {
                    if (numa_bitmask_isbitset(node_cpus.get(), cpu) != 0)
                    {
                        CPU_SET(static_cast<int>(cpu), &target);
                        has_target_cpu = true;
                    }
                }
                node_cpus.reset();
                if (!has_target_cpu)
                {
                    LOG_ERROR("NUMAAllocator: Topology exposes no CPU on requested NUMA node "
                              << numa_node);
                    return std::nullopt;
                }

                // Prepare every owned byte before borrowing the caller. The saved
                // owner exists before either native write, including error paths
                // whose diagnostic construction can itself throw.
                std::vector<unsigned long> target_nodes(original_nodes.size(), 0);
                target_nodes[static_cast<size_t>(numa_node) / word_bits] |=
                    1ul << (static_cast<unsigned long>(numa_node) % word_bits);
                ScopedThreadNodePlacement placement(
                    original, original_mode, std::move(original_nodes),
                    std::move(target_nodes), max_nodes);
                if (sched_setaffinity(0, sizeof(target), &target) != 0)
                {
                    LOG_ERROR("NUMAAllocator: Could not bind first-touch thread to NUMA node "
                              << numa_node << ": " << std::strerror(errno));
                    return std::nullopt;
                }
                placement.affinity_installed_ = true;
                if (set_mempolicy(MPOL_BIND, placement.observed_nodes_.data(), max_nodes) != 0)
                {
                    const int error = errno;
                    // The rejected policy was never published. Restore only the
                    // CPU write before constructing a potentially throwing log.
                    placement.restore();
                    LOG_ERROR("NUMAAllocator: Could not bind first-touch memory policy to NUMA node "
                              << numa_node << ": " << std::strerror(error));
                    return std::nullopt;
                }
                placement.policy_installed_ = true;
                return std::move(placement);
            }

            ScopedThreadNodePlacement(
                const ScopedThreadNodePlacement &) = delete;
            ScopedThreadNodePlacement &operator=(
                const ScopedThreadNodePlacement &) = delete;

            /** @brief Transfer restoration ownership into another scope. */
            ScopedThreadNodePlacement(
                ScopedThreadNodePlacement &&other) noexcept
                : original_affinity_(other.original_affinity_),
                  original_mode_(other.original_mode_),
                  original_nodes_(std::move(other.original_nodes_)),
                  observed_nodes_(std::move(other.observed_nodes_)),
                  max_nodes_(other.max_nodes_),
                  affinity_installed_(std::exchange(other.affinity_installed_, false)),
                  policy_installed_(std::exchange(other.policy_installed_, false))
            {
            }

            /** @brief Restore published settings before scope exit; uncertain caller ownership is fatal. */
            ~ScopedThreadNodePlacement() noexcept { restore(); }

            /**
             * @brief Restore and authenticate every setting this scope published.
             *
             * Both owned settings are attempted even if one fails. Observation
             * uses preallocated storage, and fatal diagnostics cannot allocate
             * through Logger or retry a failed restoration during unwinding.
             */
            void restore() noexcept
            {
                int policy_error = 0;
                int affinity_error = 0;
                if (policy_installed_)
                {
                    const bool has_nodes = std::any_of(
                        original_nodes_.begin(), original_nodes_.end(),
                        [](unsigned long word) { return word != 0; });
                    if (set_mempolicy(original_mode_,
                                      has_nodes ? original_nodes_.data() : nullptr,
                                      has_nodes ? max_nodes_ : 0) != 0)
                    {
                        policy_error = errno ? errno : EIO;
                    }
                    else
                    {
                        int observed_mode = MPOL_DEFAULT;
                        std::fill(observed_nodes_.begin(), observed_nodes_.end(), 0);
                        if (get_mempolicy(&observed_mode, observed_nodes_.data(),
                                          max_nodes_, nullptr, 0) != 0)
                            policy_error = errno ? errno : EIO;
                        else if (observed_mode != original_mode_ ||
                                 observed_nodes_ != original_nodes_)
                            policy_error = EPROTO;
                    }
                }
                if (affinity_installed_)
                {
                    if (sched_setaffinity(0, sizeof(original_affinity_), &original_affinity_) != 0)
                    {
                        affinity_error = errno ? errno : EIO;
                    }
                    else
                    {
                        cpu_set_t observed{};
                        if (sched_getaffinity(0, sizeof(observed), &observed) != 0)
                            affinity_error = errno ? errno : EIO;
                        else if (!CPU_EQUAL(&observed, &original_affinity_))
                            affinity_error = EPROTO;
                    }
                }
                if (policy_error != 0 || affinity_error != 0)
                {
                    std::fprintf(stderr,
                                 "Fatal: NUMAAllocator cannot restore exact first-touch caller placement "
                                 "(policy_error=%d affinity_error=%d)\n",
                                 policy_error, affinity_error);
                    std::terminate();
                }
                policy_installed_ = false;
                affinity_installed_ = false;
            }

        private:
            /**
             * @brief Retain exact saved settings and preallocated readback storage before any native write.
             * @param original_affinity Incoming calling-thread scheduler mask.
             * @param original_mode Incoming NUMA policy, including policy flags.
             * @param original_nodes Incoming exact policy nodemask.
             * @param observed_nodes Prepared target mask reused only after policy publication for verification.
             * @param max_nodes Native nodemask bit extent shared by both retained masks.
             */
            explicit ScopedThreadNodePlacement(
                const cpu_set_t &original_affinity,
                int original_mode,
                std::vector<unsigned long> original_nodes,
                std::vector<unsigned long> observed_nodes,
                unsigned long max_nodes) noexcept
                : original_affinity_(original_affinity),
                  original_mode_(original_mode),
                  original_nodes_(std::move(original_nodes)),
                  observed_nodes_(std::move(observed_nodes)),
                  max_nodes_(max_nodes)
            {
            }

            cpu_set_t original_affinity_{}; ///< Exact incoming CPU mask, never a topology estimate.
            int original_mode_ = MPOL_DEFAULT; ///< Exact incoming native policy and flags.
            std::vector<unsigned long> original_nodes_; ///< Sole saved policy nodemask.
            std::vector<unsigned long> observed_nodes_; ///< Prepared target then allocation-free restoration scratch.
            unsigned long max_nodes_ = 0; ///< Native bit extent of both masks.
            bool affinity_installed_ = false; ///< CPU restoration is owned immediately after its successful write.
            bool policy_installed_ = false; ///< Rejected policy writes never acquire restoration ownership.
        };
    } // anonymous namespace

    // ============================================================================
    // Singleton Implementation
    // ============================================================================

    NUMAAllocator &NUMAAllocator::instance()
    {
        static NUMAAllocator instance;
        return instance;
    }

    NUMAAllocator::NUMAAllocator()
    {
        initializeNUMA();
    }

    NUMAAllocator::~NUMAAllocator()
    {
        // Nothing to clean up - all memory should be freed by callers
    }

    void NUMAAllocator::initializeNUMA()
    {
        if (numa_available() < 0)
        {
            if (nonNUMAKernelSingleNode(0))
                LOG_INFO("NUMAAllocator: kernel has no NUMA support; node 0 is the whole machine");
            else
                LOG_ERROR("NUMAAllocator: libnuma is present but NUMA policy APIs are unavailable");
            numa_available_ = false;
            num_numa_nodes_ = 1;
            allocated_per_node_.resize(1, 0);
            return;
        }

        numa_available_ = true;
        num_numa_nodes_ = numa_num_configured_nodes();

        if (num_numa_nodes_ < 1)
        {
            num_numa_nodes_ = 1;
        }

        allocated_per_node_.resize(num_numa_nodes_, 0);

        LOG_DEBUG("NUMAAllocator: NUMA available with " << num_numa_nodes_ << " node(s)");

        // Log memory per node
        for (int i = 0; i < num_numa_nodes_; ++i)
        {
            long long node_size = numa_node_size64(i, nullptr);
            if (node_size > 0)
            {
                LOG_DEBUG("  Node " << i << ": " << (node_size / (1024 * 1024 * 1024)) << " GB");
            }
        }
    }

    // ============================================================================
    // Allocation Methods
    // ============================================================================

    int NUMAAllocator::resolveNUMANode(int numa_node) const
    {
        if (numa_node == -1)
        {
            return getCurrentNUMANode();
        }

        if (!numa_available_ && nonNUMAKernelSingleNode(numa_node))
            return 0;
        if (!numa_available_)
        {
            LOG_ERROR("NUMAAllocator: NUMA node " << numa_node
                                                  << " requested but NUMA policy APIs are unavailable");
            return -1;
        }

        if (numa_node < 0 || numa_node >= num_numa_nodes_)
        {
            LOG_ERROR("NUMAAllocator: Invalid NUMA node " << numa_node
                                                          << " (valid range: 0-" << (num_numa_nodes_ - 1) << ")");
            return -1;
        }

        return numa_node;
    }

    void *NUMAAllocator::allocateOnNode(size_t bytes, int numa_node, size_t alignment)
    {
        // Handle zero-byte allocation
        if (bytes == 0)
        {
            return nullptr;
        }

        // Validate and fix alignment
        if (!isPowerOfTwo(alignment))
        {
            LOG_WARN("NUMAAllocator: Alignment " << alignment << " is not power of 2, using 64");
            alignment = MIN_ALIGNMENT;
        }
        if (alignment < MIN_ALIGNMENT)
        {
            alignment = MIN_ALIGNMENT;
        }

        // Resolve NUMA node (-1 means local)
        int resolved_node = resolveNUMANode(numa_node);
        if (resolved_node < 0)
        {
            return nullptr;
        }

        size_t allocation_alignment = std::max(alignment, hostPageBytes());
        size_t aligned_bytes = alignUp(bytes, allocation_alignment);
        std::unique_ptr<void, decltype(&std::free)> allocation(
            std::aligned_alloc(allocation_alignment, aligned_bytes), &std::free);
        void *ptr = allocation.get();
        if (!ptr)
        {
            LOG_ERROR("NUMAAllocator: aligned_alloc failed for " << bytes << " bytes");
            return nullptr;
        }

        // aligned_alloc may recycle already-resident arena pages. Revoke and
        // fault the complete owned capacity while the current thread is scoped
        // to the requested node; a successful policy syscall alone is not a
        // page-placement proof on this platform.
        if (!firstTouchPageRangeOnNode(ptr, aligned_bytes, resolved_node))
        {
            return nullptr;
        }

        // Finish throwing preparation/diagnostics before publication. Record
        // insertion may allocate; its success precedes the nonthrowing counter
        // update, and the local owner releases storage only after both complete.
        LOG_TRACE("NUMAAllocator: Allocated " << bytes << " bytes on node " << resolved_node);
        {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            allocation_records_[ptr] = AllocationRecord{resolved_node, bytes};
            allocated_per_node_[resolved_node] += bytes;
        }
        return allocation.release();
    }

    void *NUMAAllocator::allocateLocal(size_t bytes, size_t alignment)
    {
        if (bytes == 0)
        {
            return nullptr;
        }

        return allocateOnNode(bytes, getCurrentNUMANode(), alignment);
    }

    void *NUMAAllocator::allocateAndTouch(size_t bytes, int numa_node, uint8_t init_value)
    {
        if (bytes == 0)
        {
            return nullptr;
        }

        void *ptr = allocateOnNode(bytes, numa_node, MIN_ALIGNMENT);
        if (!ptr)
        {
            return nullptr;
        }

        // allocateOnNode() has already certified every physical page. This
        // initialization changes contents only; it is not another placement
        // authority and therefore does not create an unbound OpenMP team.
        std::memset(ptr, init_value, bytes);

        LOG_TRACE("NUMAAllocator: Allocated and touched " << bytes << " bytes on node " << numa_node);
        return ptr;
    }

    bool NUMAAllocator::prepareExternalReceiveRangeOnNode(
        void *ptr, size_t bytes, int numa_node) const
    {
        if (!ptr || bytes == 0)
            return true;
        // No NUMA kernel: the single implicit node owns every page already.
        if (!numa_available_ && nonNUMAKernelSingleNode(numa_node))
            return true;
        if (!numa_available_)
        {
            LOG_ERROR("NUMAAllocator: Cannot prepare an external receive range because NUMA APIs are unavailable");
            return false;
        }
        if (numa_node < 0 || numa_node >= num_numa_nodes_)
        {
            LOG_ERROR("NUMAAllocator: External receive range requires an exact NUMA node; got "
                      << numa_node);
            return false;
        }

        const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
        if ((address % hostPageBytes()) != 0)
        {
            LOG_ERROR("NUMAAllocator: External receive range " << ptr
                                                               << " is not page aligned");
            return false;
        }
        if (bytes > std::numeric_limits<size_t>::max() - (hostPageBytes() - 1))
        {
            LOG_ERROR("NUMAAllocator: External receive range byte extent overflows page rounding");
            return false;
        }
        const size_t page_bytes = alignUp(bytes, hostPageBytes());
        return firstTouchPageRangeOnNode(ptr, page_bytes, numa_node);
    }

    bool NUMAAllocator::canBindExternalRangeOnNode(int numa_node) const
    {
        if (numa_node < 0)
            return false;
        {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            if (const auto it = external_bind_probe_cache_.find(numa_node);
                it != external_bind_probe_cache_.end())
                return it->second;
        }
        bool supported = false;
        if (!numa_available_)
        {
            supported = nonNUMAKernelSingleNode(numa_node);
        }
        else if (numa_node < num_numa_nodes_)
        {
            // Probe mempolicy syscall permission quietly before running full first-touch
            // certification so seccomp-restricted containers do not emit spurious ERROR logs
            // when --ngram-storage auto probes host capability.
            int mode = MPOL_DEFAULT;
            if (get_mempolicy(&mode, nullptr, 0, nullptr, 0) == 0)
            {
                const size_t page_bytes = hostPageBytes();
                void *page = ::mmap(nullptr, page_bytes, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (page != MAP_FAILED)
                {
                    supported = prepareExternalReceiveRangeOnNode(page, page_bytes, numa_node);
                    (void)::munmap(page, page_bytes);
                }
            }
        }
        std::lock_guard<std::mutex> lock(stats_mutex_);
        external_bind_probe_cache_[numa_node] = supported;
        return supported;
    }

    bool NUMAAllocator::firstTouchPageRangeOnNode(
        void *ptr, size_t page_bytes, int numa_node) const
    {
        // No NUMA kernel: the single implicit node owns every page; first
        // touch needs no policy window or placement certification.
        if (!numa_available_ && nonNUMAKernelSingleNode(numa_node))
        {
            if (ptr && page_bytes)
                std::memset(ptr, 0, page_bytes);
            return ptr != nullptr;
        }
        if (!ptr || page_bytes == 0 ||
            (reinterpret_cast<uintptr_t>(ptr) % hostPageBytes()) != 0 ||
            (page_bytes % hostPageBytes()) != 0 ||
            numa_node < 0 || numa_node >= num_numa_nodes_)
        {
            LOG_ERROR("NUMAAllocator: Invalid exact page range supplied to first-touch authority");
            return false;
        }

        // Recycled aligned_alloc storage can already own pages on another node.
        // The caller promises every byte will be overwritten, so dropping the
        // old contents is both safe and necessary before first touch can be the
        // sole placement authority.
        if (madvise(ptr, page_bytes, MADV_DONTNEED) != 0)
        {
            LOG_ERROR("NUMAAllocator: Could not revoke " << page_bytes
                                                          << " bytes before first touch on node "
                                                          << numa_node << ": "
                                                          << std::strerror(errno));
            return false;
        }

        const size_t page_size = hostPageBytes();
        const size_t page_count = page_bytes / page_size;
        const auto touchAndCertifyRange = [&](size_t first_range_page, size_t end_range_page) -> bool
        {
            if (first_range_page >= end_range_page)
                return true;
            auto placement = ScopedThreadNodePlacement::acquire(numa_node);
            if (!placement)
                return false;

            volatile auto *pages = static_cast<volatile uint8_t *>(ptr);
            for (size_t page = first_range_page; page < end_range_page; ++page)
            {
                // One store per revoked page establishes the physical owner; the
                // subsequent transport overwrites the complete logical range.
                pages[page * page_size] = 0;
            }
            placement->restore();

            constexpr size_t kCertificationBatchPages = 1024;
            std::array<void *, kCertificationBatchPages> page_addresses{};
            std::array<int, kCertificationBatchPages> page_status{};
            for (size_t first_page = first_range_page;
                 first_page < end_range_page;
                 first_page += kCertificationBatchPages)
            {
                const size_t batch_pages = std::min(
                    kCertificationBatchPages, end_range_page - first_page);
                for (size_t index = 0; index < batch_pages; ++index)
                {
                    page_addresses[index] = static_cast<uint8_t *>(ptr) +
                        ((first_page + index) * page_size);
                    page_status[index] = -1;
                }
                if (move_pages(
                        0,
                        static_cast<unsigned long>(batch_pages),
                        page_addresses.data(),
                        nullptr,
                        page_status.data(),
                        0) != 0)
                {
                    LOG_ERROR("NUMAAllocator: Batched first-touch certification failed on node "
                              << numa_node << ": " << std::strerror(errno));
                    return false;
                }
                for (size_t index = 0; index < batch_pages; ++index)
                {
                    // Linux's batched query ignores migration entries. Resolve only
                    // that incomplete observation through get_user_pages-backed
                    // MPOL_F_ADDR|MPOL_F_NODE: it joins kernel page migration rather
                    // than assuming placement, re-touching bytes, or polling/retrying.
                    const int observed_node = resolveObservedNUMANode(
                        page_status[index], page_addresses[index],
                        [this](const void *address) { return getNUMANodeForAddress(address); });
                    if (observed_node != numa_node)
                    {
                        const size_t offset =
                            (first_page + index) * page_size;
                        LOG_ERROR("NUMAAllocator: First-touch certification observed node "
                                  << observed_node << " (batch status " << page_status[index]
                                  << ") instead of "
                                  << numa_node << " at page offset " << offset);
                        return false;
                    }
                }
            }
            return true;
        };

        constexpr size_t kParallelFirstTouchThresholdBytes = 32u * 1024u * 1024u;
        constexpr size_t kParallelFirstTouchChunkBytes = 16u * 1024u * 1024u;
        if (page_bytes < kParallelFirstTouchThresholdBytes)
            return touchAndCertifyRange(0, page_count);

        const size_t max_workers = std::min<size_t>(
            16u, std::max<size_t>(1u, std::thread::hardware_concurrency()));
        const size_t worker_count = std::min(
            max_workers, std::max<size_t>(1u, page_bytes / kParallelFirstTouchChunkBytes));
        if (worker_count <= 1u)
            return touchAndCertifyRange(0, page_count);

        // Align partition boundaries to 2 MiB so workers never contend on a shared THP.
        const size_t pages_per_thp = std::max<size_t>(1u, (2u * 1024u * 1024u) / page_size);
        const size_t thp_blocks = (page_count + pages_per_thp - 1u) / pages_per_thp;
        const size_t thp_per_worker = (thp_blocks + worker_count - 1u) / worker_count;

        std::atomic<bool> all_ok{true};
        std::vector<std::thread> workers;
        workers.reserve(worker_count - 1u);
        for (size_t w = 1u; w < worker_count; ++w)
        {
            const size_t begin_page = std::min(page_count, w * thp_per_worker * pages_per_thp);
            const size_t end_page = std::min(page_count, (w + 1u) * thp_per_worker * pages_per_thp);
            workers.emplace_back([&, begin_page, end_page]()
            {
                if (!touchAndCertifyRange(begin_page, end_page))
                    all_ok.store(false, std::memory_order_relaxed);
            });
        }
        const size_t main_end = std::min(page_count, thp_per_worker * pages_per_thp);
        if (!touchAndCertifyRange(0, main_end))
            all_ok.store(false, std::memory_order_relaxed);
        for (auto &worker : workers)
            worker.join();
        return all_ok.load(std::memory_order_relaxed);
    }

    void NUMAAllocator::free(void *ptr, size_t bytes)
    {
        if (!ptr || bytes == 0)
        {
            return;
        }

        int node = -1;
        size_t recorded_bytes = bytes;
        {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            auto it = allocation_records_.find(ptr);
            if (it != allocation_records_.end())
            {
                node = it->second.node;
                recorded_bytes = it->second.bytes;
                if (node >= 0 && node < static_cast<int>(allocated_per_node_.size()) &&
                    allocated_per_node_[node] >= recorded_bytes)
                {
                    allocated_per_node_[node] -= recorded_bytes;
                }
                allocation_records_.erase(it);
            }
        }

        std::free(ptr);

        LOG_TRACE("NUMAAllocator: Freed " << recorded_bytes << " bytes from node " << node);
    }

    // ============================================================================
    // Query Methods
    // ============================================================================

    int NUMAAllocator::getCurrentNUMANode() const
    {
        if (numa_available_)
        {
            // Get the NUMA node of the current CPU
            int cpu = sched_getcpu();
            if (cpu >= 0)
            {
                int node = numa_node_of_cpu(cpu);
                if (node >= 0)
                {
                    return node;
                }
            }
            // Fallback: preferred node
            return numa_preferred();
        }
        return 0;
    }

    int NUMAAllocator::getNUMANodeForAddress(const void *ptr) const
    {
        if (!ptr)
        {
            return -1;
        }

        if (numa_available_)
        {
            int node = -1;
            // Query the physical page, not the VMA's preferred-node policy.
            // The kernel takes a temporary page reference and resolves migration
            // entries, unlike the non-faulting move_pages observation API.
            if (get_mempolicy(&node, nullptr, 0, const_cast<void *>(ptr),
                              MPOL_F_ADDR | MPOL_F_NODE) == 0 && node >= 0)
                return node;
        }

        return -1; // Cannot determine
    }

    bool NUMAAllocator::migrateToNode(void *ptr, size_t bytes, int numa_node)
    {
        if (!ptr || bytes == 0)
        {
            return false;
        }

        if (!numa_available_ && nonNUMAKernelSingleNode(numa_node))
            return true;
        if (!numa_available_)
        {
            LOG_ERROR("NUMAAllocator: Cannot migrate pages because NUMA policy APIs are unavailable");
            return false;
        }

        int resolved_node = resolveNUMANode(numa_node);
        if (resolved_node < 0)
        {
            return false;
        }

        // Create a nodemask for the target node
        struct bitmask *nodemask = numa_allocate_nodemask();
        if (!nodemask)
        {
            LOG_ERROR("NUMAAllocator: Failed to allocate nodemask for migration");
            return false;
        }

        numa_bitmask_clearall(nodemask);
        numa_bitmask_setbit(nodemask, resolved_node);

        // Migrate pages - this is expensive!
        errno = 0;
        int result = mbind(ptr, bytes, MPOL_BIND, nodemask->maskp,
                           nodemask->size, MPOL_MF_MOVE | MPOL_MF_STRICT);
        int bind_errno = errno;

        numa_free_nodemask(nodemask);

        if (result != 0)
        {
            LOG_ERROR("NUMAAllocator: Page migration to node " << resolved_node
                                                               << " failed: " << strerror(bind_errno));
            return false;
        }

        LOG_DEBUG("NUMAAllocator: Migrated " << bytes << " bytes to node " << resolved_node);
        return true;
    }

    bool NUMAAllocator::bindThreadToNode(int numa_node)
    {
        if (!numa_available_)
        {
            LOG_ERROR("NUMAAllocator: Cannot bind thread because NUMA policy APIs are unavailable");
            return false;
        }

        int resolved_node = resolveNUMANode(numa_node);
        if (resolved_node < 0)
        {
            return false;
        }

        // Bind this thread to run only on CPUs of the target NUMA node
        int result = numa_run_on_node(resolved_node);

        if (result != 0)
        {
            LOG_ERROR("NUMAAllocator: Failed to bind thread to node " << resolved_node);
            return false;
        }

        // Also set memory policy for this thread
        numa_set_preferred(resolved_node);

        LOG_DEBUG("NUMAAllocator: Bound thread to NUMA node " << resolved_node);
        return true;
    }

    NUMAAllocator::NUMAStats NUMAAllocator::getNodeStats(int numa_node) const
    {
        NUMAStats stats;

        int resolved_node = resolveNUMANode(numa_node);
        if (resolved_node < 0)
        {
            return stats;
        }

        if (numa_available_)
        {
            long long free_bytes = 0;
            long long total_bytes = numa_node_size64(resolved_node, &free_bytes);

            if (total_bytes > 0)
            {
                stats.total_bytes = static_cast<size_t>(total_bytes);
                stats.free_bytes = static_cast<size_t>(free_bytes);
            }
        }

        // Add our tracked allocation
        {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            if (resolved_node >= 0 && resolved_node < static_cast<int>(allocated_per_node_.size()))
            {
                stats.allocated_by_us = allocated_per_node_[resolved_node];
            }
        }

        return stats;
    }

} // namespace llaminar2
