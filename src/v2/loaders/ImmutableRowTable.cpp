/**
 * @file ImmutableRowTable.cpp
 * @brief Native row-table in RAM, or read row by row from its file.
 *
 * File descriptors are opened once. RAM mode owns one anonymous, native-format
 * payload using explicit task first-touch or certified exact-node placement. The
 * file mode owns nothing but a reader: its rows stay in the page cache of the
 * system, which can drop them at any time and places them by its own policy.
 * There is no model-wide prefault, checksum, float expansion or accelerator allocation.
 */
#include "ImmutableRowTable.h"
#include "memory/NUMAAllocator.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace llaminar2
{
namespace
{
/** @brief Checked physical/file arithmetic shared by planning and materialization. */
std::size_t multiply(std::uint64_t a, std::uint64_t b)
{
    if (a == 0 || b == 0 || a > std::numeric_limits<std::size_t>::max() / b)
        throw std::invalid_argument("immutable row table has zero or overflowing extent");
    return static_cast<std::size_t>(a * b);
}

/**
 * @brief Validate the complete native gather metadata/response spans before reading or writing them.
 * @param metadata Caller-owned IDs or compact scatter targets.
 * @param count Exact number of metadata records, excluding allocation capacity.
 * @param element_bytes Native metadata record width.
 * @param response Exact caller-owned response span for this operation.
 * @throws std::invalid_argument For byte/address overflow, null nonempty spans or overlap.
 * @details Gather rereads IDs while copying. Even valid row bytes can overwrite a
 * later ID if spans alias. Both contiguous and scattered operations must reject
 * that frame before source authentication, resolver work or output mutation.
 */
void requireDisjointNativeResponse(const void *metadata, std::size_t count,
    std::size_t element_bytes, std::span<std::byte> response)
{
    if (!element_bytes || count > std::numeric_limits<std::size_t>::max() / element_bytes)
        throw std::invalid_argument("immutable row gather metadata extent overflows");
    const auto bytes = count * element_bytes;
    const auto a = reinterpret_cast<std::uintptr_t>(metadata);
    const auto b = reinterpret_cast<std::uintptr_t>(response.data());
    if ((bytes && !metadata) || (!response.empty() && !response.data()) ||
        bytes > std::numeric_limits<std::uintptr_t>::max() - a ||
        response.size() > std::numeric_limits<std::uintptr_t>::max() - b ||
        (bytes && !response.empty() && a < b + response.size() && b < a + bytes))
        throw std::invalid_argument("immutable row gather metadata aliases or exceeds its response address range");
}

/** @brief Report the failing syscall without erasing its native error. */
[[noreturn]] void ioError(const char *operation, const std::string &path)
{
    throw std::runtime_error(std::string("immutable row table ") + operation +
                             " failed for " + path + ": " + std::strerror(errno));
}

/** @brief Authenticate regular-file identity using metadata only. */
ImmutableRowFileIdentity fileIdentity(const struct stat &value)
{
    if (!S_ISREG(value.st_mode) || value.st_size < 0)
        throw std::invalid_argument("immutable row table requires a regular file");
    return {static_cast<std::uint64_t>(value.st_dev),
            static_cast<std::uint64_t>(value.st_ino),
            static_cast<std::uint64_t>(value.st_size),
            value.st_mtim.tv_sec, value.st_mtim.tv_nsec,
            value.st_ctim.tv_sec, value.st_ctim.tv_nsec};
}

/** @brief Round a RAM extent to whole pages. */
std::size_t pageAligned(std::size_t bytes)
{
    const auto native = ::sysconf(_SC_PAGESIZE);
    const auto page = static_cast<std::size_t>(native);
    if (native <= 0 || bytes > std::numeric_limits<std::size_t>::max() - (page - 1))
        throw std::invalid_argument("immutable row table page-rounded extent overflow");
    return (bytes + page - 1) / page * page;
}
}

std::size_t ImmutableRowTableSource::rowBytes() const
{
    GGUFTensorInfo tensor{};
    tensor.type = format;
    const auto block = tensor.isQuantized() ? tensor.getBlockSize() : 1;
    const auto bytes = tensor.getTypeSize();
    if (block == 0 || bytes == 0 || row_elements == 0 || row_elements % block != 0)
        throw std::invalid_argument("immutable row table requires complete native quantization blocks");
    return multiply(row_elements / block, bytes);
}

std::size_t ImmutableRowTableSource::tensorBytes() const
{
    return multiply(rows, rowBytes());
}

std::size_t ImmutableRowTable::physicalBytes(
    const ImmutableRowTableSource &source, const ImmutableRowTableStoragePolicy &policy)
{
    const auto table_bytes = source.tensorBytes();
    if (source.path.empty() || source.tensor_name.empty())
        throw std::invalid_argument("immutable row table requires file and tensor identities");
    return physicalBytesForNativeExtent(table_bytes, policy);
}

std::size_t ImmutableRowTable::physicalBytesForNativeExtent(
    std::size_t table_bytes, const ImmutableRowTableStoragePolicy &policy)
{
    if (table_bytes == 0)
        throw std::invalid_argument("immutable row table requires a positive exact native extent");
    if (policy.storage() == ImmutableRowStorage::VRAM)
        return table_bytes;
    if (policy.storage() == ImmutableRowStorage::RAM)
        return pageAligned(table_bytes);
    return ImmutableRowFileReader::physicalBytes();
}

struct ImmutableRowTable::Impl
{
    ImmutableRowTableSource source;
    ImmutableRowTableStoragePolicy policy = ImmutableRowTableStoragePolicy::forStorage(ImmutableRowStorage::RAM);
    DeviceId host_device;
    ImmutableRowTableHostPlacement host_placement = ImmutableRowTableHostPlacement::taskPolicy();
    std::optional<ImmutableRowTableSourceRange> source_range;
    std::uint64_t row_begin = 0;
    std::uint64_t row_count = 0;
    ImmutableRowFileIdentity identity;
    // Authority/lease outlive every mapping and the anonymous RAM owner.
    std::shared_ptr<PhysicalMemoryAuthority> memory;
    PhysicalMemoryAllocationLease lease;
    int fd = -1;
    void *ram = MAP_FAILED;
    std::unique_ptr<ImmutableRowFileReader> reader; ///< Memory-mapped mode only; gone before fd is closed.
    mutable std::mutex mutex; ///< Guards the counters and the checks of the source, never a read.
    ImmutableRowTableStats counters;

    /** @brief Retire physical storage even when construction fails partway through. */
    ~Impl()
    {
        reader.reset();
        if (ram != MAP_FAILED)
            ::munmap(ram, counters.physical_budget_bytes);
        if (fd >= 0)
            ::close(fd);
    }

    /** @brief Reject external replacement/mutation before reading. */
    void requireUnchanged()
    {
        struct stat opened{}, named{};
        if (::fstat(fd, &opened) != 0)
            ioError("fstat", source.path);
        if (::stat(source.path.c_str(), &named) != 0)
            ioError("stat", source.path);
        if (counters.source_metadata_checks == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("immutable source metadata observation counter exhausted");
        ++counters.source_metadata_checks;
        if (fileIdentity(opened) != identity || fileIdentity(named) != identity)
            throw std::runtime_error("immutable row table source changed: " + source.path);
    }

};

ImmutableRowTable::ImmutableRowTable(ImmutableRowTableSource source,
                                   ImmutableRowTableStoragePolicy policy,
                                   DeviceId host_device,
                                   std::shared_ptr<PhysicalMemoryAuthority> memory,
                                   ImmutableRowTableHostPlacement host_placement,
                                   std::optional<ImmutableRowTableSourceRange> source_range)
    : impl_(std::make_unique<Impl>())
{
    if (policy.storage() == ImmutableRowStorage::VRAM)
        throw std::invalid_argument("Host row service cannot materialize a VRAM placement");
    if (source.path.empty() || source.tensor_name.empty())
        throw std::invalid_argument("immutable row table requires file and tensor identities");
    const auto full_table_bytes = source.tensorBytes();
    const auto row_bytes = source.rowBytes();
    std::uint64_t row_begin = 0;
    std::uint64_t row_count = source.rows;
    std::size_t load_bytes = full_table_bytes;
    if (source_range.has_value())
    {
        if (policy.storage() != ImmutableRowStorage::RAM)
            throw std::invalid_argument("Partial immutable row table range requires RAM storage");
        const auto expected_extent = ImmutableRowTableExtent::fromNative(source.format, source.rows, row_bytes);
        if (source_range->sourceExtent() != expected_extent)
            throw std::invalid_argument("Partial immutable row table range disagrees with source extent");
        row_begin = source_range->firstRow();
        row_count = source_range->rows();
        load_bytes = source_range->nativeBytes();
    }
    const auto physical = physicalBytesForNativeExtent(load_bytes, policy);
    if (!host_device.is_valid() || !host_device.is_cpu())
        throw std::invalid_argument("immutable row table requires an explicit CPU/NUMA host resource");
    if (!memory)
        throw std::invalid_argument("immutable row table requires canonical physical admission");
    auto &state = *impl_;
    state.source = std::move(source);
    state.policy = policy;
    state.host_device = host_device;
    state.host_placement = host_placement;
    state.source_range = source_range;
    state.row_begin = row_begin;
    state.row_count = row_count;
    state.memory = std::move(memory);
    state.counters.storage = policy.storage();
    state.counters.table_file_bytes = load_bytes;
    state.counters.physical_budget_bytes = physical;
    state.fd = ::open(state.source.path.c_str(), O_RDONLY | O_CLOEXEC);
    if (state.fd < 0)
        ioError("open", state.source.path);
    struct stat info{};
    if (::fstat(state.fd, &info) != 0)
        ioError("fstat", state.source.path);
    state.identity = fileIdentity(info);
    if (state.source.file_offset > state.identity.file_bytes ||
        full_table_bytes > state.identity.file_bytes - state.source.file_offset)
        throw std::invalid_argument("immutable row table tensor exceeds source file extent");
    if (policy.storage() != ImmutableRowStorage::RAM && !host_placement.lentParts().empty())
        throw std::invalid_argument("Only a table in RAM can lie on several nodes");
    // The ranks that lend memory hold the claims of their parts.
    const auto home = host_placement.homeBytes(physical);
    state.lease = state.memory->claimNewAllocation(host_device,
        PhysicalMemoryOwner::ImmutableTableStorage, home);
    if (policy.storage() == ImmutableRowStorage::MemoryMapped)
    {
        state.reader = std::make_unique<ImmutableRowFileReader>(state.fd, state.source.path, state.source.file_offset, state.source.rowBytes());
        return;
    }
    state.ram = ::mmap(nullptr, physical, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (state.ram == MAP_FAILED)
        ioError("anonymous mmap", state.source.path);
#ifdef MADV_HUGEPAGE
    // Only task policy may carry the hint. Some kernels (seen on 4.18 el8)
    // satisfy a hinted fault with a huge page from another node once the bound
    // node has no free one, even under strict MPOL_BIND. A hint given after
    // certification is no alternative: khugepaged could rebuild the pages and
    // nobody would check their node again. AlignedVector follows the same rule.
    if (!host_placement.numaNode() && physical >= 4u * 1024u * 1024u)
        (void)::madvise(state.ram, physical, MADV_HUGEPAGE);
#endif
    // Exact-node locality uses the existing first-touch/certification authority
    // before any source read. Task policy deliberately leaves fresh pages
    // untouched: pread faults them under inherited Linux task/system policy.
    // CPU allocator ordinals never select physical memory placement.
    auto *part = static_cast<std::byte *>(state.ram);
    const auto place = [&](std::size_t bytes, int node)
    {
        if (!NUMAAllocator::instance().prepareExternalReceiveRangeOnNode(part, bytes, node))
            throw std::runtime_error("immutable row table RAM NUMA placement failed for node " +
                                     std::to_string(node));
        part += bytes;
    };
    if (const auto node = host_placement.numaNode()) place(home, *node);
    for (const auto &lent : host_placement.lentParts()) place(lent.bytes, lent.node);
    const std::uint64_t range_file_offset = state.source.file_offset + row_begin * row_bytes;
    const auto readSpan = [&](std::size_t begin, std::size_t end)
    {
        std::size_t done = begin;
        while (done < end)
        {
            // Large sequential reads are setup work, not captured execution.
            const auto wanted = std::min<std::size_t>(end - done, 16u * 1024u * 1024u);
            const auto result = ::pread(state.fd, static_cast<std::byte *>(state.ram) + done,
                wanted, static_cast<off_t>(range_file_offset + done));
            if (result < 0 && errno == EINTR)
                continue;
            if (result < 0)
                ioError("pread", state.source.path);
            if (result == 0)
                throw std::runtime_error("immutable row table truncated during RAM load");
            done += static_cast<std::size_t>(result);
        }
    };
    const std::size_t total_bytes = load_bytes;
    constexpr std::size_t kParallelReadThresholdBytes = 32u * 1024u * 1024u;
    constexpr std::size_t kParallelReadChunkBytes = 16u * 1024u * 1024u;
    if (total_bytes < kParallelReadThresholdBytes)
    {
        readSpan(0, total_bytes);
    }
    else
    {
        const std::size_t max_workers = std::min<std::size_t>(
            16u, std::max<std::size_t>(1u, std::thread::hardware_concurrency()));
        const std::size_t worker_count = std::min(
            max_workers, std::max<std::size_t>(1u, total_bytes / kParallelReadChunkBytes));
        const std::size_t chunks = (total_bytes + kParallelReadChunkBytes - 1u) / kParallelReadChunkBytes;
        const std::size_t chunks_per_worker = (chunks + worker_count - 1u) / worker_count;
        std::mutex err_mutex;
        std::exception_ptr first_error;
        std::atomic<bool> failed{false};
        const auto runWorker = [&](std::size_t w)
        {
            const std::size_t begin = std::min(total_bytes, w * chunks_per_worker * kParallelReadChunkBytes);
            const std::size_t end = std::min(total_bytes, (w + 1u) * chunks_per_worker * kParallelReadChunkBytes);
            if (begin >= end || failed.load(std::memory_order_relaxed))
                return;
            try
            {
                readSpan(begin, end);
            }
            catch (...)
            {
                failed.store(true, std::memory_order_relaxed);
                std::lock_guard lock(err_mutex);
                if (!first_error)
                    first_error = std::current_exception();
            }
        };
        std::vector<std::thread> workers;
        workers.reserve(worker_count - 1u);
        for (std::size_t w = 1u; w < worker_count; ++w)
            workers.emplace_back(runWorker, w);
        runWorker(0u);
        for (auto &worker : workers)
            worker.join();
        if (first_error)
            std::rethrow_exception(first_error);
    }
    state.requireUnchanged();
    if (::mprotect(state.ram, physical, PROT_READ) != 0)
        ioError("mprotect", state.source.path);
}

ImmutableRowTable::~ImmutableRowTable() = default;
std::size_t ImmutableRowTable::physicalBytes() const noexcept { return impl_->lease.bytes(); }
HostImmutableRowOwnerObservation ImmutableRowTable::retainedOwnerObservation() const
{
    std::lock_guard lock(impl_->mutex);
    impl_->requireUnchanged();
    if (!impl_->memory || !impl_->host_device.is_cpu() || !impl_->lease.valid() ||
        impl_->lease.owner() != PhysicalMemoryOwner::ImmutableTableStorage)
        throw std::logic_error("Immutable row table has no exact live PMA storage lease");
    return {impl_->memory, {impl_->memory->worldRank(), impl_->host_device},
        impl_->host_placement, impl_->lease.bytes(), 0u};
}

void ImmutableRowTable::authenticateSource() const
{
    std::lock_guard lock(impl_->mutex);
    impl_->requireUnchanged();
}


DeviceId ImmutableRowTable::hostDevice() const noexcept { return impl_->host_device; }
ImmutableRowTableHostPlacement ImmutableRowTable::hostPlacement() const noexcept { return impl_->host_placement; }
ImmutableRowStorage ImmutableRowTable::storage() const noexcept { return impl_->policy.storage(); }

ImmutableRowGatherObservation ImmutableRowTable::gather(std::span<const std::int64_t> ids,
                               std::span<std::byte> destination)
{
    auto &state = *impl_;
    const auto row_bytes = state.source.rowBytes();
    if (ids.size() > std::numeric_limits<std::size_t>::max() / row_bytes ||
        destination.size() != ids.size() * row_bytes)
        throw std::invalid_argument("immutable row gather requires exact destination extent");
    requireDisjointNativeResponse(ids.data(), ids.size(), sizeof(std::int64_t), destination);
    const std::uint64_t range_begin = state.row_begin;
    const std::uint64_t range_end = state.row_begin + state.row_count;
    for (const auto id : ids)
        if (id < 0 || static_cast<std::uint64_t>(id) < range_begin ||
            static_cast<std::uint64_t>(id) >= range_end)
            throw std::out_of_range("immutable row gather ID exceeds table rows");
    if (state.policy.storage() == ImmutableRowStorage::RAM && state.ram != MAP_FAILED)
    {
        {
            std::lock_guard lock(state.mutex);
            state.requireUnchanged();
        }
        // The rows never change; releasing state.mutex
        // lets concurrent GPU lookup workers gather in parallel with software prefetch.
        const auto *ram_base = static_cast<const std::byte *>(state.ram);
        auto *out = destination.data();
        const std::size_t n = ids.size();
        constexpr std::size_t kPrefetchDist = 16;
        for (std::size_t i = 0; i < n; ++i)
        {
            if (i + kPrefetchDist < n)
            {
                const auto pf_off = (static_cast<std::uint64_t>(ids[i + kPrefetchDist]) - range_begin) * row_bytes;
                __builtin_prefetch(ram_base + pf_off, 0, 0);
                if (row_bytes > 64)
                    __builtin_prefetch(ram_base + pf_off + 64, 0, 0);
            }
            const auto off = (static_cast<std::uint64_t>(ids[i]) - range_begin) * row_bytes;
            std::memcpy(out, ram_base + off, row_bytes);
            out += row_bytes;
        }
        std::lock_guard lock(state.mutex);
        ++state.counters.requests;
        state.counters.rows += n;
        state.counters.copied_bytes += destination.size();
        return {};
    }
    {
        std::lock_guard lock(state.mutex);
        state.requireUnchanged();
    }
    // The reader keeps no state between calls, so the lanes of several cards read at the same time.
    const auto seen = state.reader->read(ids, destination.data());
    std::lock_guard lock(state.mutex);
    ++state.counters.requests;
    state.counters.rows += ids.size();
    state.counters.copied_bytes += destination.size();
    state.counters.ready_rows += seen.readyRows;
    state.counters.waited_rows += seen.waitedRows;
    return seen;
}

ImmutableRowGatherObservation ImmutableRowTable::gatherScattered(
    std::span<const ImmutableRowTableScatterRow> rows, std::span<std::byte> destination)
{
    auto &state = *impl_;
    const auto row_bytes = state.source.rowBytes();
    if (rows.size() > std::numeric_limits<std::size_t>::max() / sizeof(ImmutableRowTableScatterRow) ||
        destination.size() % row_bytes != 0 || rows.size() > destination.size() / row_bytes)
        throw std::invalid_argument("native scatter requires complete caller response rows");
    requireDisjointNativeResponse(rows.data(), rows.size(), sizeof(ImmutableRowTableScatterRow), destination);
    std::size_t previous = 0;
    bool first = true;
    const std::uint64_t range_begin = state.row_begin;
    const std::uint64_t range_end = state.row_begin + state.row_count;
    for (const auto &row : rows)
    {
        if (row.source_row < 0 || static_cast<std::uint64_t>(row.source_row) < range_begin ||
            static_cast<std::uint64_t>(row.source_row) >= range_end)
            throw std::out_of_range("native scatter source row exceeds original table");
        if (row.response_row >= destination.size() / row_bytes || (!first && row.response_row <= previous))
            throw std::invalid_argument("native scatter response positions must be increasing and nonoverlapping");
        previous = row.response_row;
        first = false;
    }
    std::lock_guard lock(state.mutex);
    if (state.counters.requests == std::numeric_limits<std::uint64_t>::max() ||
        rows.size() > std::numeric_limits<std::uint64_t>::max() - state.counters.rows ||
        rows.size() * row_bytes > std::numeric_limits<std::uint64_t>::max() - state.counters.copied_bytes)
        throw std::overflow_error("native scatter observation counter exhausted");
    state.requireUnchanged();
    ImmutableRowGatherObservation seen;
    if (state.reader) seen = state.reader->read(rows, destination.data());
    else
        for (const auto &row : rows)
            std::memcpy(destination.data() + row.response_row * row_bytes,
                static_cast<const std::byte *>(state.ram) + (static_cast<std::uint64_t>(row.source_row) - range_begin) * row_bytes, row_bytes);
    state.requireUnchanged();
    ++state.counters.requests;
    state.counters.rows += rows.size();
    state.counters.copied_bytes += rows.size() * row_bytes;
    state.counters.ready_rows += seen.readyRows;
    state.counters.waited_rows += seen.waitedRows;
    return seen;
}

const ImmutableRowTableSource &ImmutableRowTable::source() const noexcept
{
    return impl_->source;
}

std::optional<ImmutableRowTableSourceRange> ImmutableRowTable::sourceRange() const noexcept
{
    return impl_->source_range;
}

const ImmutableRowFileIdentity &ImmutableRowTable::identity() const noexcept
{
    return impl_->identity;
}

ImmutableRowTableStats ImmutableRowTable::stats() const
{
    std::lock_guard lock(impl_->mutex);
    return impl_->counters;
}
} // namespace llaminar2
