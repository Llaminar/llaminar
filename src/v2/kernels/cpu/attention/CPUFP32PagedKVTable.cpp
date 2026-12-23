/**
 * @file CPUFP32PagedKVTable.cpp
 * @brief One PMA-backed CPU page-table lifecycle shared by native FP32 and Q16_1.
 */
#include "CPUFP32PagedKVTable.h"
#include <atomic>
#include <bit>
#include <limits>
#include <new>
#include <utility>

namespace llaminar2
{
void CPUFP32PagedKVTableGeometry::validate() const
{
    if (!page_capacity || !bank_count || !readers_per_bank || page_tokens <= 0)
        throw std::invalid_argument("CPU page table requires positive exact metadata/concurrency geometry");
    if (format != KVStorageFormat::FP32 && format != KVStorageFormat::Q16_1)
        throw std::invalid_argument("CPU page table requires an implemented native format");
    if (bank_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        bank_count > std::numeric_limits<std::size_t>::max() / readers_per_bank)
        throw std::overflow_error("CPU page-table bank hint or reader capacity overflows");
    // Tagged 32-bit index links reserve the high bit for branches. Zero
    // descriptors is valid only for provisional BOMs; create() rejects it.
    if (frame_capacity > kMaximumDescriptorCapacity)
        throw std::overflow_error("CPU page-table descriptors exceed tagged ordinal range");
}
std::size_t CPUFP32PagedKVTable::chunkCapacity(const CPUFP32PagedKVTableGeometry &geometry)
{
    // Each live bank could own a completely independent dense history. A
    // shared subtree occupies fewer cells than those independent histories,
    // including during a copy: the old path already belongs to a live root.
    auto count = 1 + (geometry.page_capacity - 1) / Chunk::kFanout;
    std::size_t per_root = count;
    while (count > 1)
    {
        count = 1 + (count - 1) / Chunk::kFanout;
        per_root += count; // Geometric series bounded by page_capacity.
    }
    if (per_root > Chunk::kEmpty / geometry.bank_count)
        throw std::overflow_error("CPU page-table chunk capacity exceeds its ordinal range");
    return per_root * geometry.bank_count;
}

unsigned CPUFP32PagedKVTable::chunkHeight(std::size_t page_capacity) noexcept
{
    const auto bits = std::bit_width(page_capacity - 1);
    return bits ? static_cast<unsigned>(bits - 1) / Chunk::kBits : 0;
}

size_t CPUFP32PagedKVTable::physicalBytes(CPUFP32PagedKVTableGeometry geometry, DeviceId device, CPUStoragePlacement placement)
{
    geometry.validate();
    // Every distinct live incarnation owns a descriptor. Its exact index
    // needs at most one internal node less than the descriptor capacity.
    if (geometry.frame_capacity > std::numeric_limits<std::size_t>::max() / sizeof(FrameDescriptor))
        throw std::overflow_error("CPU page-table descriptor storage overflows");
    const auto frame_cells = CPUStorageRoot<std::byte>(
        geometry.frame_capacity * sizeof(FrameDescriptor),
        PhysicalMemoryOwner::KVCache, device, placement).physicalBytes();
    const auto index_cells = CPUStorageRoot<DescriptorBranch>(
        geometry.frame_capacity ? geometry.frame_capacity - 1 : 0,
        PhysicalMemoryOwner::KVCache, device, placement).physicalBytes();
    const auto map_cells = CPUStorageRoot<Chunk>(
        chunkCapacity(geometry), PhysicalMemoryOwner::KVCache, device, placement).physicalBytes();
    const auto banks = CPUStorageRoot<Bank>(geometry.bank_count, PhysicalMemoryOwner::KVCache, device, placement).physicalBytes();
    auto total = frame_cells;
    // Checked accumulation (no overflow on any metadata term).
    for (const auto term : {index_cells, map_cells, banks})
    {
        if (total > std::numeric_limits<size_t>::max() - term)
            throw std::overflow_error("CPU page-table physical BOM overflows");
        total += term;
    }
    return total;
}
std::shared_ptr<CPUFP32PagedKVTable> CPUFP32PagedKVTable::create(std::shared_ptr<PhysicalMemoryAuthority> authority,
    DeviceId device, CPUFP32PagedKVTableGeometry geometry, CPUStoragePlacement placement)
{
    if (!authority || !device.is_cpu()) throw std::invalid_argument("CPU page table requires its original PMA CPU allocator");
    if (geometry.frame_capacity == 0)
        throw std::invalid_argument("CPU page-table D4 geometry requires a positive frame descriptor capacity");
    return std::shared_ptr<CPUFP32PagedKVTable>(new CPUFP32PagedKVTable(std::move(authority), device, geometry, placement));
}
namespace
{
    /** @brief Process-wide atomic table incarnation counter (K1: unique, non-zero). */
    std::atomic<std::uint64_t> &nextTableIncarnation()
    {
        static std::atomic<std::uint64_t> counter{0};
        return counter;
    }
} // namespace

CPUFP32PagedKVTable::CPUFP32PagedKVTable(std::shared_ptr<PhysicalMemoryAuthority> authority, DeviceId device,
    CPUFP32PagedKVTableGeometry geometry, CPUStoragePlacement placement)
    : authority_(authority), geometry_(geometry), authority_identity_(
          nextTableIncarnation().fetch_add(1, std::memory_order_relaxed) + 1)
{
    (void)physicalBytes(geometry, device, placement);
    static_assert(alignof(CPUFP32KVPage) <= AlignedVector<std::byte>::ALIGNMENT);
    frames_bytes_ = CPUStorageRoot<std::byte>(
        geometry.frame_capacity * sizeof(FrameDescriptor),
        PhysicalMemoryOwner::KVCache, device, placement,
        CPUStorageInitialization::Uninitialized).allocate(authority);
    descriptor_branches_ = CPUStorageRoot<DescriptorBranch>(
        geometry.frame_capacity - 1, PhysicalMemoryOwner::KVCache, device, placement,
        CPUStorageInitialization::Uninitialized).allocate(authority);
    chunk_height_ = chunkHeight(geometry.page_capacity);
    chunks_ = CPUStorageRoot<Chunk>(
        chunkCapacity(geometry), PhysicalMemoryOwner::KVCache, device, placement,
        CPUStorageInitialization::Uninitialized).allocate(authority);
    banks_ = CPUStorageRoot<Bank>(geometry.bank_count, PhysicalMemoryOwner::KVCache, device, placement,
        CPUStorageInitialization::Uninitialized).allocate(authority);
    // Initialize typed empty roots and their intrusive admission order.
    // Zero-filled storage would incorrectly refer to chunk zero.
    for (auto i = banks_.size(); i-- != 0;)
    {
        banks_[i] = Bank{.next_free = free_bank_};
        free_bank_ = static_cast<int>(i);
    }
    // Placement array construction starts real object lifetimes in the exact
    // admitted root; inactive cells own no pages and allocate no payload.
    free_descriptor_count_ = geometry.frame_capacity;
    for (auto i = geometry.frame_capacity; i-- != 0;)
    {
        std::construct_at(&descriptor(i))->next_free = free_descriptor_;
        free_descriptor_ = static_cast<DescriptorLink>(i);
    }
    for (auto i = descriptor_branches_.size(); i-- != 0;)
    {
        descriptor_branches_[i].children[0] = free_branch_;
        free_branch_ = kBranchTag | static_cast<DescriptorLink>(i);
    }
    for (auto i = chunks_.size(); i-- != 0;)
    {
        chunks_[i].owners = 0;
        chunks_[i].entries[0] = free_chunk_;
        free_chunk_ = static_cast<ChunkLink>(i);
    }
}
CPUFP32PagedKVTable::~CPUFP32PagedKVTable()
{
    for (const auto &bank : banks_) if (bank.phase != Phase::Free) std::terminate();
    for (std::size_t i = 0; i < geometry_.frame_capacity; ++i)
        std::destroy_at(&descriptor(i));
}
CPUFP32PagedKVTable::Bank &CPUFP32PagedKVTable::require(size_t bank, std::uint64_t version, Phase phase)
{
    if (bank >= banks_.size() || !version || banks_[bank].version != version || banks_[bank].phase != phase)
        throw std::logic_error("CPU page-table access has a foreign, stale or wrong-phase bank");
    return banks_[bank];
}
CPUFP32PagedKVTable::FrameDescriptor &CPUFP32PagedKVTable::descriptor(
    std::size_t ordinal) noexcept
{
    return *reinterpret_cast<FrameDescriptor *>(
        frames_bytes_.data() + ordinal * sizeof(FrameDescriptor));
}

CPUFP32PagedKVTable::DescriptorKey CPUFP32PagedKVTable::descriptorKey(const CPUNativeKVPage &page) noexcept
{
    const auto frame = page.frameIdentity();
    return {frame.pool_identity, frame.index, frame.generation, page.contentVersion()};
}

unsigned CPUFP32PagedKVTable::keyBit(const DescriptorKey &key, unsigned bit) noexcept
{
    return static_cast<unsigned>((key[bit / 64] >> (63 - bit % 64)) & 1);
}

CPUFP32PagedKVTable::DescriptorLink CPUFP32PagedKVTable::frameOrdinal(CPUFP32KVPage &&page, bool seated)
{
    const auto key = descriptorKey(page);
    auto *insertion = &descriptor_root_;
    unsigned differing_bit = 0;
    if (descriptor_root_ != kNoLink)
    {
        // Each discriminator increases strictly: the key width, not the
        // admitted capacity, bounds the path to the only possible match.
        auto candidate = descriptor_root_;
        while (isBranch(candidate))
        {
            ++descriptor_lookup_work_.branch_steps;
            const auto &node = branch(candidate);
            candidate = node.children[keyBit(key, node.bit)];
        }
        ++descriptor_lookup_work_.candidates;
        auto &existing = descriptor(candidate);
        const auto existing_key = descriptorKey(existing.page);
        if (existing_key == key)
        {
            if (page.heads() != existing.page.heads() ||
                page.dimension() != existing.page.dimension() || page.rows() != existing.page.rows() ||
                page.layerCount() != existing.page.layerCount())
                throw std::invalid_argument("CPU page-table descriptor has incompatible native geometry");
            if (existing.references == std::numeric_limits<std::size_t>::max())
                throw std::overflow_error("CPU page-table descriptor reference count exhausted");
            ++existing.references;
            page = CPUFP32KVPage{};
            return candidate;
        }

        for (std::size_t word = 0; word < key.size(); ++word)
        {
            if (const auto difference = key[word] ^ existing_key[word]; difference)
            {
                differing_bit = static_cast<unsigned>(word * 64 + std::countl_zero(difference));
                break;
            }
        }
        // Splice above the first subtree that tests a later bit. Its leaves
        // already agree on the new discriminator, opposite to the new leaf.
        while (isBranch(*insertion))
        {
            ++descriptor_lookup_work_.branch_steps;
            auto &node = branch(*insertion);
            if (node.bit >= differing_bit) break;
            insertion = &node.children[keyBit(key, node.bit)];
        }
    }
    if (free_descriptor_ == kNoLink || (!seated && free_descriptor_count_ == seated_descriptors_))
        throw std::logic_error("CPU page-table frame descriptor capacity exhausted");
    --free_descriptor_count_;

    const auto ordinal = free_descriptor_;
    auto &fresh = descriptor(ordinal);
    free_descriptor_ = fresh.next_free;
    if (*insertion == kNoLink)
        *insertion = ordinal;
    else
    {
        // In a full binary tree the spare leaf implies a spare branch.
        if (free_branch_ == kNoLink) std::terminate();
        const auto link = free_branch_;
        auto &node = branch(link);
        free_branch_ = node.children[0];
        node.bit = differing_bit;
        const auto direction = keyBit(key, differing_bit);
        node.children[direction] = ordinal;
        node.children[direction ^ 1] = *insertion;
        *insertion = link;
    }
    fresh.page = std::move(page);
    fresh.references = 1;
    return ordinal;
}

void CPUFP32PagedKVTable::releaseOrdinal(DescriptorLink ordinal) noexcept
{
    auto &entry = descriptor(ordinal);
    if (!entry.references) std::terminate();
    if (--entry.references) return;

    // Unlink the leaf and its parent before releasing the physical pin.
    const auto key = descriptorKey(entry.page);
    auto *edge = &descriptor_root_;
    DescriptorLink *parent = nullptr;
    unsigned direction = 0;
    while (isBranch(*edge))
    {
        parent = edge;
        auto &node = branch(*edge);
        direction = keyBit(key, node.bit);
        edge = &node.children[direction];
    }
    if (*edge != ordinal) std::terminate();
    if (parent)
    {
        const auto link = *parent;
        auto &node = branch(link);
        *parent = node.children[direction ^ 1];
        node.children[0] = free_branch_;
        free_branch_ = link;
    }
    else
        descriptor_root_ = kNoLink;
    entry.page = CPUNativeKVPage{};
    entry.next_free = free_descriptor_;
    free_descriptor_ = ordinal;
    ++free_descriptor_count_;
}

void CPUFP32PagedKVTable::releaseDescriptorSeat(Bank &bank) noexcept
{
    seated_descriptors_ -= std::exchange(bank.descriptor_seat, 0u);
}

CPUFP32PagedKVTable::ChunkLink CPUFP32PagedKVTable::acquireChunk() noexcept
{
    // The admitted dense geometry seats even disjoint full roots. Exhaustion
    // at this point signals corrupted ownership, not recoverable pressure.
    if (free_chunk_ == Chunk::kEmpty) std::terminate();
    const auto link = free_chunk_;
    auto &chunk = chunks_[link];
    free_chunk_ = chunk.entries[0];
    chunk.entries.fill(Chunk::kEmpty);
    chunk.owners = 1;
    return link;
}

void CPUFP32PagedKVTable::retainChunk(ChunkLink link) noexcept
{
    if (link == Chunk::kEmpty) return;
    auto &chunk = chunks_[link];
    if (!chunk.owners || chunk.owners == Chunk::kEmpty) std::terminate();
    ++chunk.owners;
}

void CPUFP32PagedKVTable::releaseChunk(ChunkLink link, unsigned height) noexcept
{
    if (link == Chunk::kEmpty) return;
    auto &chunk = chunks_[link];
    if (!chunk.owners) std::terminate();
    if (--chunk.owners) return;
    for (const auto child : chunk.entries)
    {
        if (child == Chunk::kEmpty) break; // Dense prefix, no live entries after a gap.
        if (height) releaseChunk(child, height - 1);
        else releaseOrdinal(child);
    }
    chunk.entries[0] = free_chunk_;
    free_chunk_ = link;
}

CPUFP32PagedKVTable::Chunk &CPUFP32PagedKVTable::writableChunk(ChunkLink &link, unsigned height) noexcept
{
    if (link == Chunk::kEmpty)
        link = acquireChunk();
    else if (chunks_[link].owners > 1)
    {
        const auto shared = link;
        link = acquireChunk();
        auto &copy = chunks_[link];
        copy.entries = chunks_[shared].entries;
        // Only the edited path is copied. Unchanged subtrees keep their
        // counts; a copied leaf retains its existing descriptors directly.
        for (const auto child : copy.entries)
        {
            if (child == Chunk::kEmpty) break;
            if (height) retainChunk(child);
            else
            {
                auto &count = descriptor(child).references;
                if (!count || count == std::numeric_limits<std::size_t>::max()) std::terminate();
                ++count;
            }
        }
        --chunks_[shared].owners;
        ++descriptor_lookup_work_.map_chunk_copies;
    }
    return chunks_[link];
}

void CPUFP32PagedKVTable::appendOrdinal(Bank &bank, DescriptorLink ordinal) noexcept
{
    auto *link = &bank.root;
    for (auto height = chunk_height_;; --height)
    {
        auto &chunk = writableChunk(*link, height);
        auto &entry = chunk.entries[Chunk::digit(bank.pages, height)];
        if (!height)
        {
            if (entry != Chunk::kEmpty) std::terminate();
            entry = ordinal;
            ++bank.pages;
            ++descriptor_lookup_work_.page_entries_installed;
            return;
        }
        link = &entry;
    }
}

void CPUFP32PagedKVTable::trimChunks(ChunkLink &root, unsigned height, std::size_t last_page) noexcept
{
    auto &chunk = writableChunk(root, height);
    const auto keep = Chunk::digit(last_page, height);
    for (auto i = keep + 1; i < Chunk::kFanout; ++i)
    {
        const auto child = std::exchange(chunk.entries[i], Chunk::kEmpty);
        if (child == Chunk::kEmpty) break;
        if (height) releaseChunk(child, height - 1);
        else releaseOrdinal(child);
    }
    if (height)
    {
        const auto mask = (std::size_t{1} << (height * Chunk::kBits)) - 1;
        if ((last_page & mask) != mask)
            trimChunks(chunk.entries[keep], height - 1, last_page);
    }
}

void CPUFP32PagedKVTable::retainFullPrefix(Bank &destination, const Snapshot &source, std::size_t pages)
{
    if (destination.pages || source.table_.get() != this)
        throw std::invalid_argument("CPU page-table prefix requires an empty update and an original snapshot");
    const auto &prior = require(source.bank_, source.version_, Phase::Published);
    if (pages > static_cast<std::size_t>(prior.rows / geometry_.page_tokens))
        throw std::invalid_argument("CPU page-table prefix contains an incomplete or absent page");
    if (!pages) return;
    destination.root = prior.root;
    retainChunk(destination.root);
    if (pages != prior.pages)
        trimChunks(destination.root, chunk_height_, pages - 1);
    destination.pages = pages;
    destination.rows = static_cast<int>(pages * geometry_.page_tokens);
}

CPUFP32PagedKVTable::DescriptorLink CPUFP32PagedKVTable::pageOrdinal(const Bank &bank, std::size_t page) const noexcept
{
    return CPUNativePagedKVView::chunkOrdinal(chunks_, bank.root, chunk_height_, page);
}

void CPUFP32PagedKVTable::clear(size_t bank) noexcept
{
    auto &state = banks_[bank];
    if (state.phase == Phase::Free || !occupied_banks_) std::terminate();
    releaseChunk(state.root, chunk_height_);
    releaseDescriptorSeat(state);
    state = Bank{.next_free = free_bank_};
    free_bank_ = static_cast<int>(bank);
    --occupied_banks_;
}

std::optional<CPUFP32PagedKVTable::Update> CPUFP32PagedKVTable::tryBeginUpdate(std::size_t new_descriptors)
{
    if (free_bank_ < 0 || next_version_ == std::numeric_limits<std::uint64_t>::max() ||
        new_descriptors > free_descriptor_count_ - seated_descriptors_)
        return std::nullopt;
    const auto bank = static_cast<std::size_t>(free_bank_);
    auto &state = banks_[bank];
    if (state.phase != Phase::Free) std::terminate();
    auto self = shared_from_this();
    free_bank_ = std::exchange(state.next_free, -1);
    ++occupied_banks_;
    state.version = ++next_version_;
    state.phase = Phase::Preparing;
    state.descriptor_seat = new_descriptors;
    seated_descriptors_ += new_descriptors;
    return Update(std::move(self), bank, state.version);
}

void CPUFP32PagedKVTable::closeBorrowers(const Snapshot &snapshot)
{
    if (snapshot.table_.get() != this)
        throw std::logic_error("CPU page-table closure has a foreign publication owner");
    auto &state = require(snapshot.bank_, snapshot.version_, Phase::Published);
    state.accepting_readers = false;
}
void CPUFP32PagedKVTable::releaseSnapshot(size_t bank, std::uint64_t version) noexcept
{
    try
    {
        auto &state = require(bank, version, Phase::Published);
        if (!state.readers) std::terminate();
        if (--state.readers == 0) clear(bank);
    }
    catch (...) { std::terminate(); }
}
CPUFP32PagedKVTable::Update::Update(std::shared_ptr<CPUFP32PagedKVTable> table, size_t bank, std::uint64_t version)
    : table_(std::move(table)), bank_(bank), version_(version) {}
CPUFP32PagedKVTable::Update::~Update() { release(); }
CPUFP32PagedKVTable::Update::Update(Update &&other) noexcept
    : table_(std::move(other.table_)), bank_(other.bank_), version_(other.version_) {}
CPUFP32PagedKVTable::Update &CPUFP32PagedKVTable::Update::operator=(Update &&other) noexcept
{
    if (this != &other) { release(); table_ = std::move(other.table_); bank_ = other.bank_; version_ = other.version_; }
    return *this;
}
void CPUFP32PagedKVTable::Update::retainFullPrefix(const Snapshot &source, std::size_t full_pages)
{
    if (!table_) throw std::logic_error("CPU page-table prefix fork uses an empty update");
    table_->retainFullPrefix(table_->require(bank_, version_, Phase::Preparing), source, full_pages);
}

CPUNativePagedKVView CPUFP32PagedKVTable::Update::stagedView(PhysicalPagePool::FrameLayer layer,
    std::span<const PhysicalPagePool::StagedLayer> suffix, int heads, int dimension) const
{
    if (!table_) throw std::logic_error("CPU staged attention requires its original update");
    const auto &state = table_->require(bank_, version_, Phase::Preparing);
    const auto block = table_->geometry_.page_tokens;
    if (suffix.empty() || suffix.size() > table_->geometry_.page_capacity - state.pages ||
        state.rows % block != 0)
        throw std::invalid_argument("CPU staged attention requires a complete prefix and a live suffix");
    if (state.pages)
    {
        const auto &first = table_->descriptor(table_->pageOrdinal(state, 0)).page;
        if (first.heads() != heads || first.dimension() != dimension || layer.index >= first.layerCount())
            throw std::invalid_argument("CPU staged attention mismatches the retained prefix geometry");
    }
    const auto format = table_->geometry_.format;
    if (format == KVStorageFormat::Q16_1 && !Q16KVBlockLayout::forHead(dimension).wholeHeadBlocks())
        throw std::invalid_argument("CPU staged Q16 attention requires whole native head blocks");
    const auto layout = KVNativeStorageLayout::resolve(
        KVCacheFamily::AttentionOnly, heads, dimension, format, DeviceId::cpu());
    const auto stride = layout.pagePayload(1).totalBytes();
    int rows = state.rows;
    for (std::size_t i = 0; i < suffix.size(); ++i)
    {
        const auto &borrow = suffix[i];
        const auto bank = borrow.bytes();
        const auto count = bank.size() / stride;
        if (borrow.issuer() != table_->authority_.get() || borrow.layer().index != layer.index ||
            count == 0 || count > static_cast<std::size_t>(block) || bank.size() % stride ||
            reinterpret_cast<std::uintptr_t>(bank.data()) % alignof(float) ||
            (i + 1 < suffix.size() && count != static_cast<std::size_t>(block)) ||
            count > static_cast<std::size_t>(std::numeric_limits<int>::max() - rows))
            throw std::invalid_argument("CPU staged attention suffix has foreign, incomplete or malformed layers");
        rows += static_cast<int>(count);
    }
    return CPUNativePagedKVView(table_->chunks_, state.root, table_->chunk_height_,
        table_->frames_bytes_, sizeof(FrameDescriptor), block, rows, layer, heads, dimension,
        format, stride, state.pages, suffix);
}

void CPUFP32PagedKVTable::Update::appendShared(PhysicalPagePool::SharedPage &&shared, int heads, int dimension)
{
    if (!table_) throw std::logic_error("CPU page-table shared append uses an empty update");
    auto &state = table_->require(bank_, version_, Phase::Preparing);
    if (state.pages == table_->geometry_.page_capacity)
        throw std::logic_error("CPU page-table shared append exceeds its admitted metadata cells");
    append(CPUNativeKVPage(std::move(shared), heads, dimension, table_->geometry_.format));
}

void CPUFP32PagedKVTable::Update::append(CPUNativeKVPage &&page)
{
    if (!table_) throw std::logic_error("CPU page-table append uses an empty update");
    auto &state = table_->require(bank_, version_, Phase::Preparing);
    if (page.issuer() != table_->authority_.get() || page.format() != table_->geometry_.format)
        throw std::invalid_argument("CPU page-table attachment has a foreign physical authority or native format");
    if (state.pages == table_->geometry_.page_capacity)
        throw std::logic_error("CPU page-table append exceeds its admitted metadata cells");
    // Only the newest page may be partial. Compare with the first page,
    // not with every prior descriptor: the root invariant holds inductively.
    const auto rows = page.rows();
    const int block = table_->geometry_.page_tokens;
    if (rows <= 0 || rows > block || state.rows % block != 0 ||
        rows > std::numeric_limits<int>::max() - state.rows)
        throw std::invalid_argument("CPU page-table append has a partial predecessor or invalid live rows");
    if (state.pages)
    {
        const auto &first = table_->descriptor(table_->pageOrdinal(state, 0)).page;
        if (page.heads() != first.heads() || page.dimension() != first.dimension() ||
            page.layerCount() != first.layerCount())
            throw std::invalid_argument("CPU page-table append has incompatible native or layer geometry");
    }
    const auto ordinal = table_->frameOrdinal(std::move(page), state.descriptor_seat != 0);
    if (state.descriptor_seat)
    {
        --state.descriptor_seat;
        --table_->seated_descriptors_;
    }
    table_->appendOrdinal(state, ordinal);
    state.rows += rows;
}
CPUFP32PagedKVTable::Snapshot CPUFP32PagedKVTable::Update::commit()
{
    if (!table_) throw std::logic_error("CPU page-table commit uses an empty update");
    auto &state = table_->require(bank_, version_, Phase::Preparing);
    if (!state.pages)
        throw std::invalid_argument("CPU page table cannot publish empty history");
    table_->releaseDescriptorSeat(state);
    state.phase = Phase::Published;
    state.accepting_readers = true;
    state.readers = 1;
    return Snapshot(std::move(table_), bank_, version_);
}
void CPUFP32PagedKVTable::Update::release() noexcept
{
    if (!table_) return;
    try { (void)table_->require(bank_, version_, Phase::Preparing); table_->clear(bank_); }
    catch (...) { std::terminate(); }
    table_.reset();
}
CPUFP32PagedKVTable::Snapshot::Snapshot(std::shared_ptr<CPUFP32PagedKVTable> table, size_t bank, std::uint64_t version)
    : table_(std::move(table)), bank_(bank), version_(version) {}
CPUFP32PagedKVTable::Snapshot::~Snapshot() { release(); }
CPUFP32PagedKVTable::Snapshot::Snapshot(Snapshot &&other) noexcept
    : table_(std::move(other.table_)), bank_(other.bank_), version_(other.version_) {}
CPUFP32PagedKVTable::Snapshot &CPUFP32PagedKVTable::Snapshot::operator=(Snapshot &&other) noexcept
{
    if (this != &other)
    {
        release();
        table_ = std::move(other.table_);
        bank_ = other.bank_;
        version_ = other.version_;
    }
    return *this;
}
CPUNativePagedKVView CPUFP32PagedKVTable::Snapshot::view() const
{
    if (pageAt(0)->layerCount() != 1)
        throw std::logic_error("CPU layered publication requires a named native layer");
    return view(PhysicalPagePool::FrameLayer{0});
}
CPUNativePagedKVView CPUFP32PagedKVTable::Snapshot::view(PhysicalPagePool::FrameLayer layer) const
{
    if (!table_) throw std::logic_error("CPU page-table view uses an empty snapshot");
    const auto &state = table_->require(bank_, version_, Phase::Published);
    const auto &first = table_->descriptor(table_->pageOrdinal(state, 0)).page;
    if (layer.index >= first.layerCount())
        throw std::out_of_range("CPU snapshot layer is outside the admitted block");
    return CPUNativePagedKVView(table_->chunks_, state.root, table_->chunk_height_,
        table_->frames_bytes_, sizeof(FrameDescriptor), table_->geometry_.page_tokens, state.rows, layer,
        first.heads(), first.dimension(), first.format(), first.tokenStrideBytes());
}
const CPUNativeKVPage *CPUFP32PagedKVTable::Snapshot::pageAt(std::size_t index) const
{
    if (!table_) throw std::logic_error("CPU page-table page access uses an empty snapshot");
    const auto &state = table_->require(bank_, version_, Phase::Published);
    if (index >= state.pages)
        throw std::out_of_range("CPU page-table page index exceeds the retained bank extent");
    const auto ordinal = table_->pageOrdinal(state, index);
    return &table_->descriptor(ordinal).page;
}
std::size_t CPUFP32PagedKVTable::Snapshot::pageCount() const
{
    if (!table_) throw std::logic_error("CPU page-table page count uses an empty snapshot");
    const auto &state = table_->require(bank_, version_, Phase::Published);
    return state.pages;
}
bool CPUFP32PagedKVTable::bindPublication(Snapshot &snapshot,
    std::uint64_t request_id, int slot)
{
    // L2: only THIS table's live published snapshot can be bound. A foreign
    // table's snapshot (or an unpublished version) refuses.
    if (snapshot.table_.get() != this)
        return false;
    auto &state = require(snapshot.bank_, snapshot.version_, Phase::Published);
    // M5: bind exactly once. A published bank is owned by one request
    // publication; rebinding would reassign shared history under a new
    // identity while existing readers still hold the old refs. clear()
    // resets the binding when the bank returns to Free. Unbound means
    // request_id == 0 (request identities are always non-zero; K1 refuses
    // request_id 0 at resolve time), so the slot sentinel is irrelevant here.
    if (state.request_id != 0)
        return false;
    if (request_id == 0)
        return false; // A zero request can never own a publication.
    state.request_id = request_id;
    state.slot = slot;
    return true;
}

std::optional<CPUFP32PagedKVTable::Snapshot> CPUFP32PagedKVTable::resolveSnapshotRef(
    const PagedKVSnapshotRef &ref)
{
    if (!ref.valid() || ref.authority_id != authority_identity_ || !ref.request_id ||
        ref.bank_hint < 0 || static_cast<std::size_t>(ref.bank_hint) >= banks_.size())
        return std::nullopt;
    // A minted CPU ref always has a locator. The locator never authenticates
    // a borrow: check the full publication and request identity at that slot.
    const auto bank = static_cast<std::size_t>(ref.bank_hint);
    auto &state = banks_[bank];
    if (state.phase != Phase::Published || state.version != ref.publication_version ||
        state.request_id != ref.request_id || state.slot != ref.slot ||
        !state.accepting_readers || state.readers >= geometry_.readers_per_bank)
        return std::nullopt;
    auto self = shared_from_this();
    ++state.readers;
    return Snapshot(std::move(self), bank, state.version);
}

std::optional<CPUFP32PagedKVTable::Snapshot> CPUFP32PagedKVTable::Snapshot::tryBorrow() const
{
    if (!table_) throw std::logic_error("CPU page-table borrow uses an empty snapshot");
    auto &state = table_->require(bank_, version_, Phase::Published);
    if (!state.accepting_readers || state.readers == table_->geometry_.readers_per_bank) return std::nullopt;
    auto self = table_;
    ++state.readers;
    // A borrow CONTAINS NO touch capability: the borrower must touch and own
    // its own lease to acknowledge anything (R11 independent consumers).
    return Snapshot(std::move(self), bank_, version_);
}
void CPUFP32PagedKVTable::Snapshot::release() noexcept
{
    if (table_) { table_->releaseSnapshot(bank_, version_); table_.reset(); }
}
}
