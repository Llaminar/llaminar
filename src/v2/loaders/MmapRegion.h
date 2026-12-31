#pragma once

/**
 * @file MmapRegion.h
 * @brief RAII mapping, provenance, prefault, and page-reclaim authority.
 *
 * Used by ModelLoader to memory-map GGUF files for zero-syscall tensor loading.
 * Besides owning the mapping, this class records immutable file provenance and
 * the backing filesystem's reclaim semantics.  Durable files may drop process
 * PTEs with MADV_DONTNEED after prepared weights become authoritative.  A model
 * staged in tmpfs/ramfs already *is* the page store: advising its complete
 * mapping cannot release the cached file bytes, but can spend seconds walking
 * page tables and force later refaults.  Those mappings therefore use a typed
 * retain policy consistently across whole-region and per-tensor advice.
 *
 * Usage:
 *   auto region = MmapRegion::create("/path/to/model.gguf");
 *   if (region) {
 *       const uint8_t* tensor_data = region->data() + data_offset + tensor_offset;
 *       std::memcpy(dst, tensor_data, tensor_size);
 *   }
 */

#include "utils/NUMATopology.h"
#include "utils/HostPageSize.h"
#include "../backends/HostMemoryCapacity.h"
#include "../utils/DebugEnv.h"
#include "../utils/Logger.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <iomanip>
#include <memory>
#include <mutex>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#ifdef __linux__
#include <linux/magic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <fcntl.h>
#include <unistd.h>
#endif

#include <numaif.h>
#include <numa.h>

#include <omp.h>

namespace llaminar2
{

    /**
     * @brief RAII wrapper for a memory-mapped file region
     *
     * Maps an entire file into the process address space. CPU paths may use
     * MAP_POPULATE to pre-fault pages, while GPU upload paths can demand-page
     * the mapping to avoid blocking on a whole-file cold fault before H2D copy.
     * MAP_PRIVATE ensures the mapping is read-only and copy-on-write (safe for concurrent access).
     *
     * Lifetime: The mapped region stays valid until this object is destroyed.
     * Thread safety: Read access to the mapped region is inherently thread-safe.
     */
    class MmapRegion
    {
    public:
        /**
         * @brief Backing-specific policy for post-preparation process mappings.
         *
         * This policy is detected once from the opened file descriptor.  It is
         * carried with address provenance so broad and incremental reclaim
         * callers cannot disagree about the same mapping.
         */
        enum class PageReclaimPolicy : std::uint8_t
        {
            AdviseDontneed, ///< Durable file: process PTEs may be discarded asynchronously.
            RetainMemoryFilesystemPages, ///< tmpfs/ramfs file: retain PTEs and avoid useless refault work.
        };

        /**
         * @brief File coordinates for an address inside a live mmap region.
         *
         * GPU startup loading uses this descriptor to replace serialized mmap
         * faults with exact buffered pread() calls into its fixed pinned
         * staging ring. The descriptor owns its path string, so callers do not
         * retain a pointer into the registry after the lookup lock is released.
         */
        struct FileSource
        {
            std::string path;
            uint64_t offset = 0;
            size_t available_bytes = 0;
            PageReclaimPolicy page_reclaim_policy =
                PageReclaimPolicy::AdviseDontneed;
        };

        /**
         * @brief Controls whether mmap creation eagerly faults file pages.
         *
         * CPU weight paths benefit from eager prefaulting because decode may read
         * directly from the mapped file. GPU paths usually upload tensors to
         * device memory immediately, so eager whole-file prefaulting can turn a
         * cold 16+ GB model load into a long blocking page-fault stall before the
         * first H2D copy even starts.
         */
        enum class PrefaultPolicy
        {
            Auto,          ///< Preserve historical behavior for this mapping mode.
            EagerPopulate, ///< Use MAP_POPULATE when NUMA binding is not requested.
            DemandPaged,   ///< Map lazily and rely on sequential readahead hints.
        };

        ~MmapRegion()
        {
#ifdef __linux__
            unregisterFileSource(base_);
            if (base_ != MAP_FAILED && base_ != nullptr)
            {
                ::munmap(base_, length_);
            }
            if (fd_ >= 0)
            {
                ::close(fd_);
            }
#endif
        }

        // Non-copyable
        MmapRegion(const MmapRegion &) = delete;
        MmapRegion &operator=(const MmapRegion &) = delete;

        // Movable
        MmapRegion(MmapRegion &&other) noexcept
            : base_(other.base_), length_(other.length_), fd_(other.fd_), path_(std::move(other.path_)),
              eager_prefaulted_(other.eager_prefaulted_),
              page_reclaim_policy_(other.page_reclaim_policy_)
        {
            other.base_ = nullptr;
            other.length_ = 0;
            other.fd_ = -1;
            other.eager_prefaulted_ = false;
            other.page_reclaim_policy_ = PageReclaimPolicy::AdviseDontneed;
        }

        MmapRegion &operator=(MmapRegion &&other) noexcept
        {
            if (this != &other)
            {
#ifdef __linux__
                unregisterFileSource(base_);
                if (base_ != MAP_FAILED && base_ != nullptr)
                {
                    ::munmap(base_, length_);
                }
                if (fd_ >= 0)
                {
                    ::close(fd_);
                }
#endif
                base_ = other.base_;
                length_ = other.length_;
                fd_ = other.fd_;
                path_ = std::move(other.path_);
                eager_prefaulted_ = other.eager_prefaulted_;
                page_reclaim_policy_ = other.page_reclaim_policy_;
                other.base_ = nullptr;
                other.length_ = 0;
                other.fd_ = -1;
                other.eager_prefaulted_ = false;
                other.page_reclaim_policy_ = PageReclaimPolicy::AdviseDontneed;
            }
            return *this;
        }

        /** @brief Get base pointer to mapped region */
        const uint8_t *data() const { return static_cast<const uint8_t *>(base_); }

        /** @brief Get total size of mapped region in bytes */
        size_t size() const { return length_; }

        /** @brief Get the file path that was mapped */
        const std::string &path() const { return path_; }

        /**
         * @brief Resolve an arbitrary live mmap pointer to file path and offset.
         *
         * Tensor classes intentionally retain only a type-erased lifetime owner
         * for their mmap backing. This process-wide registry lets the bounded GPU
         * loader recover immutable file coordinates without adding file-system
         * concerns to every quantized tensor type.
         *
         * @param addr First source byte requested by the caller.
         * @param len Number of contiguous bytes required.
         * @return File coordinates when the complete range belongs to one live
         *         MmapRegion; std::nullopt for heap data or invalid ranges.
         */
        static std::optional<FileSource> resolveFileSource(const void *addr, size_t len)
        {
#ifdef __linux__
            if (!addr || len == 0)
                return std::nullopt;

            const auto raw = reinterpret_cast<uintptr_t>(addr);
            if (raw > std::numeric_limits<uintptr_t>::max() - len)
                return std::nullopt;
            const uintptr_t raw_end = raw + len;

            std::lock_guard<std::mutex> lock(fileSourceRegistryMutex());
            for (const auto &entry : fileSourceRegistry())
            {
                if (raw >= entry.begin && raw_end <= entry.end)
                {
                    return FileSource{
                        .path = entry.path,
                        .offset = static_cast<uint64_t>(raw - entry.begin),
                        .available_bytes = static_cast<size_t>(entry.end - raw),
                        .page_reclaim_policy = entry.page_reclaim_policy,
                    };
                }
            }
#else
            (void)addr;
            (void)len;
#endif
            return std::nullopt;
        }

        /**
         * @brief Whether create() used a synchronous eager prefault path.
         *
         * This is intentionally exposed for diagnostics and regression tests:
         * GPU-target model loading must stay demand-paged, while CPU/NUMA model
         * loading can deliberately prefault to stabilize host-side decode.
         */
        bool wasEagerPrefaulted() const { return eager_prefaulted_; }

        /** @return Immutable reclaim policy detected for the backing file. */
        [[nodiscard]] PageReclaimPolicy pageReclaimPolicy() const noexcept
        {
            return page_reclaim_policy_;
        }

        /**
         * @brief Classify a Linux filesystem type into model-page semantics.
         *
         * Exposed as a pure classifier so unit tests can cover every supported
         * memory-filesystem magic without mounting filesystems. Unknown and
         * durable filesystem types retain the historical advice behavior.
         *
         * @param filesystem_type Value returned by statfs/fstatfs in @c f_type.
         * @return Typed policy shared by every reclaim entry point.
         */
        [[nodiscard]] static constexpr PageReclaimPolicy
        classifyPageReclaimPolicy(long filesystem_type) noexcept
        {
#ifdef __linux__
            if (filesystem_type == static_cast<long>(TMPFS_MAGIC)
#ifdef RAMFS_MAGIC
                || filesystem_type == static_cast<long>(RAMFS_MAGIC)
#endif
            )
            {
                return PageReclaimPolicy::RetainMemoryFilesystemPages;
            }
#else
            (void)filesystem_type;
#endif
            return PageReclaimPolicy::AdviseDontneed;
        }

        /**
         * @brief Release physical pages backing this mmap region.
         *
         * Calls madvise(MADV_DONTNEED) for durable mappings so the kernel can
         * discard their process PTEs. The virtual range remains valid and later
         * reads re-fault from the underlying file/page cache. Memory-filesystem
         * mappings return immediately: their cached file pages are the physical
         * storage, so a page-table walk cannot free the model and is uneconomical.
         *
         * This is safe to call after all tensor data has been copied to owned
         * buffers (e.g., VNNI interleaved format). Small weights like FP32 norms
         * (~0.7 MB) will transparently re-fault on next access with negligible cost.
         *
         * @return Number of bytes advised, or 0 on failure/unsupported platform
         */
        [[nodiscard]] size_t adviseDontneed() const
        {
#ifdef __linux__
            if (page_reclaim_policy_ ==
                PageReclaimPolicy::RetainMemoryFilesystemPages)
            {
                return 0;
            }
            if (base_ && length_ > 0)
            {
                if (::madvise(base_, length_, MADV_DONTNEED) == 0)
                {
                    return length_;
                }
                LOG_WARN("[MmapRegion] madvise(MADV_DONTNEED) failed: errno=" << errno);
            }
#endif
            return 0;
        }

        /**
         * @brief Release physical pages for an arbitrary address range within any mmap'd region.
         *
         * Resolves the range through the live mapping registry, applies the
         * mapping's immutable reclaim policy, then page-aligns and advises only
         * durable mappings. Heap/expired ranges and tmpfs/ramfs ranges are no-ops.
         *
         * Use this to incrementally release mmap pages after tensor data has been
         * copied to owned buffers (e.g., VNNI interleaved engines), reducing peak RSS
         * during weight preparation.
         *
         * @param addr Start of the range (need not be page-aligned)
         * @param len  Length in bytes
         * @return Number of bytes advised (page-aligned), or 0 on failure
         */
        static size_t adviseDontneedRange(const void *addr, size_t len)
        {
#ifdef __linux__
            if (!addr || len == 0)
                return 0;

            const auto source = resolveFileSource(addr, len);
            if (!source ||
                source->page_reclaim_policy ==
                    PageReclaimPolicy::RetainMemoryFilesystemPages)
            {
                return 0;
            }

            const long configured_page_size = ::sysconf(_SC_PAGESIZE);
            if (configured_page_size <= 0)
                return 0;
            const auto page_size = static_cast<uintptr_t>(configured_page_size);
            const auto raw = reinterpret_cast<uintptr_t>(addr);
            const uintptr_t raw_end = raw + len;
            if (raw_end > std::numeric_limits<uintptr_t>::max() - (page_size - 1))
                return 0;
            const uintptr_t aligned_start = raw - (raw % page_size);
            const uintptr_t aligned_end =
                ((raw_end + page_size - 1) / page_size) * page_size;
            const size_t aligned_len = aligned_end - aligned_start;

            if (::madvise(reinterpret_cast<void *>(aligned_start), aligned_len, MADV_DONTNEED) == 0)
            {
                return aligned_len;
            }
            // Silently ignore failures (addr might not be in an mmap'd region)
#endif
            return 0;
        }

        /**
         * @brief Pre-populate the OS page cache for a file using sequential I/O
         *
         * Reads the file sequentially with large buffers to warm the page cache
         * at full disk bandwidth. Call this on a single rank before multi-rank
         * mmap to avoid each rank independently thrashing the disk.
         *
         * @param file_path Path to the file
         * @return true if successful, false on error
         */
        static bool prepopulatePageCache(const std::string &file_path)
        {
#ifdef __linux__
            int fd = ::open(file_path.c_str(), O_RDONLY);
            if (fd < 0)
            {
                LOG_WARN("[MmapRegion] prepopulatePageCache: failed to open " << file_path);
                return false;
            }

            struct stat st;
            if (::fstat(fd, &st) != 0)
            {
                ::close(fd);
                return false;
            }
            const size_t file_size = static_cast<size_t>(st.st_size);

            struct statfs filesystem;
            if (::fstatfs(fd, &filesystem) != 0)
            {
                LOG_WARN("[MmapRegion] prepopulatePageCache: failed to inspect backing filesystem for "
                         << file_path << " (errno=" << errno << ")");
                ::close(fd);
                return false;
            }
            if (classifyPageReclaimPolicy(static_cast<long>(filesystem.f_type)) ==
                PageReclaimPolicy::RetainMemoryFilesystemPages)
            {
                // tmpfs/ramfs contents are already represented by resident (or
                // explicitly swappable) memory pages; sequentially rereading the
                // entire model cannot warm a separate block-device page cache.
                ::close(fd);
                return true;
            }

            // Use large sequential reads for maximum disk throughput.
            // 8MB buffer aligns with typical SSD/NVMe command queue depth.
            ::posix_fadvise(fd, 0, file_size, POSIX_FADV_SEQUENTIAL);

            constexpr size_t BUF_SIZE = 8 * 1024 * 1024; // 8 MB
            // Use mmap for the read buffer to avoid stack overflow and get page-aligned memory
            void *buf = ::mmap(nullptr, BUF_SIZE, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (buf == MAP_FAILED)
            {
                ::close(fd);
                return false;
            }

            size_t total_read = 0;
            auto start = std::chrono::steady_clock::now();
            while (total_read < file_size)
            {
                size_t to_read = std::min(BUF_SIZE, file_size - total_read);
                ssize_t n = ::read(fd, buf, to_read);
                if (n <= 0)
                    break;
                total_read += static_cast<size_t>(n);
            }
            auto elapsed = std::chrono::steady_clock::now() - start;
            double secs = std::chrono::duration<double>(elapsed).count();
            double mbps = (total_read / (1024.0 * 1024.0)) / (secs > 0 ? secs : 1e-9);

            ::munmap(buf, BUF_SIZE);
            ::close(fd);

            LOG_DEBUG("[MmapRegion] Page cache pre-populated: " << file_path
                                                                << " (" << (total_read / (1024 * 1024)) << " MB in "
                                                                << std::fixed << std::setprecision(1) << secs << "s, "
                                                                << std::fixed << std::setprecision(0) << mbps << " MB/s)");
            return total_read == file_size;
#else
            (void)file_path;
            return false;
#endif
        }

        /**
         * @brief Create an MmapRegion by memory-mapping an entire file
         *
         * When numa_node >= 0, uses mbind(MPOL_BIND) to ensure pages are allocated
         * on the specified NUMA node, then parallel first-touch to pre-fault.
         * When numa_node < 0, Auto/EagerPopulate uses MAP_POPULATE for immediate
         * pre-faulting. DemandPaged maps lazily and issues readahead hints instead.
         *
         * @param file_path Path to the file to map
         * @param numa_node Target NUMA node for page placement (-1 = default)
         * @param skip_cache_eviction When true, skip POSIX_FADV_DONTNEED before NUMA
         *        mmap. Set this when the page cache has been pre-populated by
         *        prepopulatePageCache() — the first-touch loop will fault from the
         *        warm page cache instead of disk, giving ~10× faster loading.
         * @param prefault_policy Controls whole-file prefault behavior.
         * @return Unique pointer to MmapRegion, or nullptr on failure
         */
        static std::unique_ptr<MmapRegion> create(const std::string &file_path, int numa_node = -1,
                                                  bool skip_cache_eviction = false,
                                                  PrefaultPolicy prefault_policy = PrefaultPolicy::Auto)
        {
#ifdef __linux__
            // Open file read-only
            int fd = ::open(file_path.c_str(), O_RDONLY);
            if (fd < 0)
            {
                LOG_ERROR("[MmapRegion] Failed to open file: " << file_path << " (errno=" << errno << ")");
                return nullptr;
            }

            // Get file size
            struct stat st;
            if (::fstat(fd, &st) != 0)
            {
                LOG_ERROR("[MmapRegion] Failed to stat file: " << file_path << " (errno=" << errno << ")");
                ::close(fd);
                return nullptr;
            }

            size_t file_size = static_cast<size_t>(st.st_size);
            if (file_size == 0)
            {
                LOG_ERROR("[MmapRegion] File is empty: " << file_path);
                ::close(fd);
                return nullptr;
            }

            struct statfs filesystem;
            if (::fstatfs(fd, &filesystem) != 0)
            {
                LOG_ERROR("[MmapRegion] Failed to inspect backing filesystem: "
                          << file_path << " (errno=" << errno << ")");
                ::close(fd);
                return nullptr;
            }
            const PageReclaimPolicy page_reclaim_policy =
                classifyPageReclaimPolicy(static_cast<long>(filesystem.f_type));

            const bool numa_bind = (numa_node >= 0);

            if (numa_bind &&
                prefault_policy != PrefaultPolicy::DemandPaged &&
                !skip_cache_eviction &&
                page_reclaim_policy == PageReclaimPolicy::AdviseDontneed)
            {
                // Evict any stale page-cache pages for this file so that our
                // first-touch loop below allocates fresh pages on the target
                // NUMA node. Without this, cached pages from a prior run (or
                // another process) may reside on the wrong node.
                //
                // SKIP this in multi-rank mode (skip_cache_eviction=true):
                // prepopulatePageCache() has already warmed the cache, and
                // evicting it would force re-reading from disk via the OMP
                // parallel first-touch loop, which creates N concurrent page
                // fault streams that destroy disk readahead throughput.
                ::posix_fadvise(fd, 0, file_size, POSIX_FADV_DONTNEED);
            }

            // Hint for sequential access (improves kernel readahead)
            ::posix_fadvise(fd, 0, file_size, POSIX_FADV_SEQUENTIAL);

            // Choose mmap strategy based on NUMA binding requirement:
            // - With NUMA binding: mmap without MAP_POPULATE, then mbind() to target node.
            // - Without NUMA binding: historical Auto eagerly prefaults with MAP_POPULATE.
            // - GPU upload paths select DemandPaged to avoid a whole-file cold-fault stall.
            const bool eager_populate =
                !numa_bind &&
                prefault_policy != PrefaultPolicy::DemandPaged;
            int mmap_flags = MAP_PRIVATE;
            if (eager_populate)
            {
                mmap_flags |= MAP_POPULATE;
            }

            void *base = ::mmap(nullptr, file_size, PROT_READ, mmap_flags, fd, 0);
            if (base == MAP_FAILED)
            {
                LOG_ERROR("[MmapRegion] mmap failed for " << file_path
                                                          << " (" << (file_size / (1024 * 1024)) << " MB)"
                                                          << " (errno=" << errno << ")");
                ::close(fd);
                return nullptr;
            }

            const bool allow_numa_bind_fallback =
                debugEnv().runtime_debug.allow_numa_bind_fallback;
            auto handle_requested_numa_bind_failure = [&](const std::string &reason) -> bool
            {
                // Two separate facts: the parsed allowed-node observation and
                // the syscall result in `reason`. No cause is inferred from
                // errno alone; EPERM may indicate a seccomp/container policy
                // but by itself does not establish one.
                const std::string allowed =
                    describeAllowedMemoryNodes(observeProcessAllowedMemoryNodes());
                if (allow_numa_bind_fallback)
                {
                    LOG_WARN("[MmapRegion] NUMA bind requested for " << file_path
                                                                      << " on node " << numa_node
                                                                      << " but " << reason
                                                                      << "; the memory nodes this process may allocate on are " << allowed
                                                                      << "; continuing only because LLAMINAR_ALLOW_NUMA_BIND_FALLBACK=1");
                    return true;
                }

                LOG_ERROR("[MmapRegion] NUMA bind requested for " << file_path
                                                                  << " on node " << numa_node
                                                                  << " but " << reason
                                                                  << "; the memory nodes this process may allocate on are " << allowed
                                                                  << "; refusing to continue with unbound model pages. "
                                                                  << "The syscall result above is reported without inferring its cause; "
                                                                  << "EPERM may indicate a seccomp or container policy, but that is only one possibility. "
                                                                  << "Set LLAMINAR_ALLOW_NUMA_BIND_FALLBACK=1 only to explicitly accept degraded CPU NUMA placement.");
                ::munmap(base, file_size);
                ::close(fd);
                return false;
            };

            // Authenticate the requested NUMA node and install its VMA policy
            // for eager and demand-paged mappings alike. Clean file-backed
            // reads still share Linux's page cache: their physical placement
            // follows faulting-task/system policy and any existing cached pages,
            // not a VMA-locality guarantee from mbind. Binding must not imply
            // whole-file prefault or let an invalid node bypass validation.
            if (numa_bind && !nonNUMAKernelSingleNode(numa_node))
            {
                if (numa_available() < 0)
                {
                    if (!handle_requested_numa_bind_failure("libnuma reports NUMA is unavailable"))
                    {
                        return nullptr;
                    }
                }
                else if (numa_node > numa_max_node())
                {
                    if (!handle_requested_numa_bind_failure(
                            "NUMA node " + std::to_string(numa_node) +
                            " is outside the configured range 0-" + std::to_string(numa_max_node())))
                    {
                        return nullptr;
                    }
                }
                else
                {
                    struct bitmask *nodemask = numa_allocate_nodemask();
                    if (!nodemask)
                    {
                        if (!handle_requested_numa_bind_failure("failed to allocate NUMA nodemask"))
                        {
                            return nullptr;
                        }
                    }
                    else
                    {
                        numa_bitmask_clearall(nodemask);
                        numa_bitmask_setbit(nodemask, numa_node);
                        errno = 0;
                        long rc = ::mbind(base, file_size, MPOL_BIND, nodemask->maskp,
                                          nodemask->size, 0);
                        int bind_errno = errno;
                        numa_free_nodemask(nodemask);

                        if (rc != 0)
                        {
                            if (!handle_requested_numa_bind_failure(
                                    "mbind failed with errno=" + std::to_string(bind_errno) +
                                    " (" + std::strerror(bind_errno) + ")"))
                            {
                                return nullptr;
                            }
                        }
                        else
                        {
                            LOG_DEBUG("[MmapRegion] Bound " << (file_size / (1024 * 1024))
                                                            << " MB to NUMA node " << numa_node);
                        }
                    }
                }
            }

            if (numa_bind &&
                prefault_policy != PrefaultPolicy::DemandPaged)
            {
                // Explicit parallel first-touch: OMP threads inherit the process's
                // cpu-set binding (e.g. cores 28-55 for cpu:1), so page faults from
                // these threads allocate on the target NUMA node. This is more
                // reliable than madvise(MADV_WILLNEED), whose async readahead
                // completes on kernel worker threads that may be on any node.
                const size_t page_size = hostPageBytes();
                const size_t num_pages = (file_size + page_size - 1) / page_size;
                const volatile uint8_t *p = static_cast<const volatile uint8_t *>(base);
#pragma omp parallel for schedule(static)
                for (size_t i = 0; i < num_pages; i++)
                {
                    (void)p[i * page_size];
                }

                // Request transparent huge pages after first-touch. In "madvise"
                // mode, khugepaged will collapse 4KB pages into 2MB pages in the
                // background, reducing TLB misses for the 7+ GB model weights.
                ::madvise(base, file_size, MADV_HUGEPAGE);

                LOG_DEBUG("[MmapRegion] Mapped " << file_path << " (" << (file_size / (1024 * 1024))
                                                 << " MB) with NUMA first-touch on node " << numa_node
                                                 << " (" << num_pages << " pages"
                                                 << (skip_cache_eviction ? ", cache-warm" : ", cold")
                                                 << ", THP requested)");
            }
            else
            {
                if (!eager_populate)
                {
                    // Demand-paged staging and selected source reads must not
                    // request whole-file prefault or prefetch. VMA/node policy
                    // validation does not certify shared file-cache placement
                    // and never reads unselected tensor pages.
                    ::madvise(base, file_size, MADV_SEQUENTIAL);
                }
                else
                {
                    ::madvise(base, file_size, MADV_WILLNEED);
                }
                ::madvise(base, file_size, MADV_HUGEPAGE);
                LOG_DEBUG("[MmapRegion] Mapped " << file_path
                                                 << " (" << (file_size / (1024 * 1024)) << " MB"
                                                 << (eager_populate ? ", eager-prefault" : ", demand-paged")
                                                 << ", THP requested)");
            }

            const bool fully_resident =
                (numa_bind &&
                 prefault_policy != PrefaultPolicy::DemandPaged) ||
                eager_populate;
            return std::unique_ptr<MmapRegion>(
                new MmapRegion(
                    base,
                    file_size,
                    fd,
                    file_path,
                    fully_resident,
                    page_reclaim_policy));
#else
            (void)numa_node;
            (void)skip_cache_eviction;
            (void)prefault_policy;
            LOG_WARN("[MmapRegion] mmap not supported on this platform, falling back to ifstream");
            return nullptr;
#endif
        }

    private:
        struct RegisteredFileSource
        {
            uintptr_t begin = 0;
            uintptr_t end = 0;
            std::string path;
            PageReclaimPolicy page_reclaim_policy =
                PageReclaimPolicy::AdviseDontneed;
        };

        static std::mutex &fileSourceRegistryMutex()
        {
            // Deliberately process-lifetime: model mappings can be destroyed from
            // late static teardown paths where normal static destruction order is
            // not reliable.
            static auto *mutex = new std::mutex();
            return *mutex;
        }

        static std::vector<RegisteredFileSource> &fileSourceRegistry()
        {
            static auto *registry = new std::vector<RegisteredFileSource>();
            return *registry;
        }

        static void unregisterFileSource(const void *base)
        {
#ifdef __linux__
            if (!base || base == MAP_FAILED)
                return;
            const auto begin = reinterpret_cast<uintptr_t>(base);
            std::lock_guard<std::mutex> lock(fileSourceRegistryMutex());
            auto &registry = fileSourceRegistry();
            registry.erase(
                std::remove_if(
                    registry.begin(), registry.end(),
                    [begin](const RegisteredFileSource &entry)
                    { return entry.begin == begin; }),
                registry.end());
#else
            (void)base;
#endif
        }

        /**
         * @brief Adopt a successful mapping and publish its immutable provenance.
         *
         * @param base Page-aligned mapping base.
         * @param length Logical file length covered by the mapping.
         * @param fd Owned file descriptor retained for mapping lifetime.
         * @param path Stable source path used by buffered GPU loading.
         * @param eager_prefaulted Whether creation synchronously faulted all pages.
         * @param page_reclaim_policy Backing-filesystem policy detected at open.
         */
        MmapRegion(
            void *base,
            size_t length,
            int fd,
            const std::string &path,
            bool eager_prefaulted,
            PageReclaimPolicy page_reclaim_policy)
            : base_(base),
              length_(length),
              fd_(fd),
              path_(path),
              eager_prefaulted_(eager_prefaulted),
              page_reclaim_policy_(page_reclaim_policy)
        {
#ifdef __linux__
            if (base_ && base_ != MAP_FAILED && length_ > 0)
            {
                const auto begin = reinterpret_cast<uintptr_t>(base_);
                std::lock_guard<std::mutex> lock(fileSourceRegistryMutex());
                fileSourceRegistry().push_back({
                    .begin = begin,
                    .end = begin + length_,
                    .path = path_,
                    .page_reclaim_policy = page_reclaim_policy_,
                });
            }
#endif
        }

        void *base_ = nullptr;
        size_t length_ = 0;
        int fd_ = -1;
        std::string path_;
        bool eager_prefaulted_ = false;
        PageReclaimPolicy page_reclaim_policy_ =
            PageReclaimPolicy::AdviseDontneed;
    };

} // namespace llaminar2
