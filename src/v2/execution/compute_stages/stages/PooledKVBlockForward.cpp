/**
 * @file PooledKVBlockForward.cpp
 * @brief PMA-backed preparation, synchronous layer writes and one block-root commit.
 */
#include "PooledKVBlockForward.h"
#include "kernels/cpu/attention/CPUPagedKVAppend.h"
#include "kernels/kvcache/KVStorageLayout.h"
#include "memory/CPUStorageRoot.h"
#include <algorithm>
#include <limits>
#include <memory>
#include <utility>

namespace llaminar2
{
namespace
{
/** @return Exact checked backing bytes for one bounded table of move-only cells. */
template <typename T>
std::size_t cellBytes(std::size_t count)
{
    static_assert(alignof(T) <= AlignedVector<std::byte>::ALIGNMENT);
    if (!count || count > std::numeric_limits<std::size_t>::max() / sizeof(T))
        throw std::invalid_argument("Pooled block forward requires representable positive workspace capacity");
    return count * sizeof(T);
}

/** @brief Add the bytes of the next section, joined to the previous piece when memory continues. A section without complete rows adds none. */
template <typename Byte>
void addPiece(std::vector<std::span<Byte>> &pieces, std::span<Byte> bytes)
{
    if (bytes.empty()) return;
    if (!pieces.empty() && pieces.back().data() + pieces.back().size() == bytes.data())
        pieces.back() = {pieces.back().data(), pieces.back().size() + bytes.size()};
    else
        pieces.push_back(bytes);
}

/** @brief Fill a fresh write with the first @p rows rows of a page. */
void copyRows(PhysicalPagePool::AppendPlan &write, const CPUNativeKVPage &source, int rows)
{
    for (std::size_t index = 0; index < source.sectionCount(); ++index)
    {
        const PhysicalPagePool::FrameSection section{index};
        const auto bytes = source.storage(section, rows);
        std::copy(bytes.begin(), bytes.end(), write.target(section).begin());
    }
    write.completeAll();
}

}

std::size_t PooledKVBlockForward::physicalBytes(std::size_t blocks, std::size_t mapped_pages, DeviceId device,
    CPUStoragePlacement placement)
{
    const auto writes = CPUStorageRoot<std::byte>(cellBytes<WriteCell>(blocks),
        PhysicalMemoryOwner::KVCache, device, placement).physicalBytes();
    const auto borrows = CPUStorageRoot<std::byte>(cellBytes<PhysicalPagePool::StagedSection>(blocks),
        PhysicalMemoryOwner::KVCache, device, placement).physicalBytes();
    const auto map = mapped_pages ? CPUStorageRoot<std::byte *>(mapped_pages,
        PhysicalMemoryOwner::KVCache, device, placement).physicalBytes() : 0;
    if (writes > std::numeric_limits<std::size_t>::max() - borrows ||
        map > std::numeric_limits<std::size_t>::max() - writes - borrows)
        throw std::overflow_error("Pooled block forward workspace BOM overflows");
    return writes + borrows + map;
}

PooledKVBlockForward::PooledKVBlockForward(PhysicalPagePool &pool, CPUFP32PagedKVTable &table,
    DeviceId device, CPUStoragePlacement placement, std::size_t max_suffix_blocks,
    int slot, int heads, int dimension)
    : pool_(pool), table_(table), max_suffix_blocks_(max_suffix_blocks), slot_(slot), heads_(heads), dimension_(dimension), block_(table.tableGeometry().page_tokens),
      row_width_(static_cast<std::size_t>(heads) * dimension),
      page_(heads ? KVNativeStorageLayout::forCPUPages(table.tableGeometry().format, heads, dimension).page() : KVPageLayout{}),
      head_rotations_(format() == KVStorageFormat::TQ4 || format() == KVStorageFormat::TQ8 ? heads : 0)
{
    const auto &authority = pool_.admissionAuthority();
    const auto &sections = pageLayout().sections;
    const auto with_kv = heads_ ? std::count(sections.begin(), sections.end(), page_.section()) : 0;
    const bool mapped = with_kv != static_cast<std::ptrdiff_t>(sections.size());
    const auto mapped_pages = mapped ? table_.tableGeometry().page_capacity : 0;
    if (table_.issuerForAdmission() != authority.get() || !device.is_cpu() || slot_ < 0 || (heads_ && !with_kv) ||
        max_suffix_blocks_ > table_.tableGeometry().page_capacity ||
        max_suffix_blocks_ > pool_.geometry().max_pages_per_request ||
        pageLayout().tokens != block_)
        throw std::invalid_argument("Pooled block forward requires original authorities and exact native geometry");
    (void)physicalBytes(max_suffix_blocks_, mapped_pages, device, placement);
    write_storage_ = CPUStorageRoot<std::byte>(cellBytes<WriteCell>(max_suffix_blocks_),
        PhysicalMemoryOwner::KVCache, device, placement, CPUStorageInitialization::Uninitialized).allocate(authority);
    borrow_storage_ = CPUStorageRoot<std::byte>(cellBytes<PhysicalPagePool::StagedSection>(max_suffix_blocks_),
        PhysicalMemoryOwner::KVCache, device, placement, CPUStorageInitialization::Uninitialized).allocate(authority);
    cells_ = reinterpret_cast<WriteCell *>(write_storage_.data());
    borrows_ = reinterpret_cast<PhysicalPagePool::StagedSection *>(borrow_storage_.data());
    std::uninitialized_value_construct_n(cells_, max_suffix_blocks_);
    std::uninitialized_value_construct_n(borrows_, max_suffix_blocks_);
    if (mapped)
        frame_map_ = CPUStorageRoot<std::byte *>(mapped_pages, PhysicalMemoryOwner::KVCache, device, placement)
            .allocate(authority);
}

void PooledKVBlockForward::open(std::uint64_t request)
{
    if (!request || request_ || current_.live() || update_)
        throw std::logic_error("Pooled block forward requires a nonzero request in an idle seat");
    request_ = request;
}

PooledKVBlockForward::~PooledKVBlockForward()
{
    clear();
    std::destroy_n(borrows_, max_suffix_blocks_);
    std::destroy_n(cells_, max_suffix_blocks_);
}

void PooledKVBlockForward::addWrite(PhysicalPagePool::AppendPlan write, int rows, int prefix_rows,
    std::optional<PhysicalPagePool::FrameHandle> fresh_frame)
{
    if (writes_ >= max_suffix_blocks_) std::terminate();
    auto &cell = cells_[writes_++];
    cell.plan.emplace(std::move(write));
    cell.fresh_rows = rows;
    cell.prefix_rows = prefix_rows;
    cell.fresh_frame = fresh_frame;
}

PooledKVBlockForward::SuffixPlan PooledKVBlockForward::planSuffix(int rows) const
{
    SuffixPlan plan;
    plan.prior_full = static_cast<std::size_t>(position_ / block_);
    plan.prefix_tail = position_ % block_;
    plan.suffix = 1 + (static_cast<std::size_t>(plan.prefix_tail) + rows - 1) / block_;
    plan.tail = plan.prefix_tail ? current_.snapshot.pageAt(plan.prior_full) : nullptr;
    // Choose the concrete ownership path before protecting fresh demand.
    // Imported or shared tails are copied without changing the old root or
    // converting its frame ownership, including on abort.
    plan.extend = plan.tail && plan.tail->privatePublication() && private_tail_grant_ &&
        pool_.tailFrameExclusive(*private_tail_grant_, plan.tail->frameIdentity());
    return plan;
}

std::size_t PooledKVBlockForward::freshFramesFor(int rows) const
{
    if (!request_ || update_ || rows <= 0 || rows > std::numeric_limits<int>::max() - position_)
        return 0;
    return planSuffix(rows).fresh();
}

std::size_t PooledKVBlockForward::growthFramesTo(int target_rows) const
{
    if (!request_ || target_rows <= position_)
        return 0;
    return planSuffix(target_rows - position_).fresh();
}

bool PooledKVBlockForward::prepare(int rows)
{
    if (!request_ || update_ || rows <= 0 || rows > std::numeric_limits<int>::max() - position_)
        throw std::invalid_argument("Pooled block prepare requires a live idle request and representable positive rows");
    const auto plan = planSuffix(rows);
    const auto prior_full = plan.prior_full;
    const int prefix_tail = plan.prefix_tail;
    const auto suffix = plan.suffix;
    // The bound constrains logical extent even when shared whole blocks do
    // not consume a private grant in this transaction.
    const auto capacity = std::min(table_.tableGeometry().page_capacity,
        pool_.geometry().max_pages_per_request);
    if (suffix > max_suffix_blocks_ || prior_full > capacity || suffix > capacity - prior_full)
        return false;

    const auto *tail = plan.tail;
    const bool extend = plan.extend;
    try
    {
        update_ = table_.tryBeginUpdate(suffix);
        if (!update_) return false;
        const auto fresh = plan.fresh();
        staged_work_.fresh_frames = fresh;
        if (fresh)
        {
            fresh_grant_ = pool_.tryAdmit(fresh);
            if (!fresh_grant_)
            {
                cancel();
                return false;
            }
        }
        if (current_.live()) update_->retainFullPrefix(current_.snapshot, prior_full);
        int remaining = rows;
        if (tail)
        {
            const int added = std::min(block_ - prefix_tail, remaining);
            if (extend)
            {
                auto write = private_tail_grant_->prepareExclusiveTail(tail->frameIdentity(),
                    *tail->privatePublication(), added);
                if (!write) throw std::logic_error("Admitted exclusive block tail became unavailable");
                addWrite(std::move(*write), added, 0, std::nullopt);
                extended_tail_ = true;
            }
            else
            {
                const auto frame = fresh_grant_->assignFrame();
                auto write = fresh_grant_->prepareFreshWrite(frame, prefix_tail + added);
                if (!write) throw std::logic_error("Admitted private block copy destination became unavailable");
                addWrite(std::move(*write), added, prefix_tail, frame);
                copied_tail_ = tail;
            }
            remaining -= added;
        }
        while (remaining)
        {
            const int added = std::min(block_, remaining);
            const auto frame = fresh_grant_->assignFrame();
            auto write = fresh_grant_->prepareFreshWrite(frame, added);
            if (!write) throw std::logic_error("Admitted fresh block destination became unavailable");
            addWrite(std::move(*write), added, 0, frame);
            remaining -= added;
        }
        step_rows_ = rows;
        if (!frame_map_.empty()) mapFrames();
        return true;
    }
    catch (...)
    {
        cancel();
        throw;
    }
}

void PooledKVBlockForward::mapFrames()
{
    const PhysicalPagePool::FrameSection first{0};
    const auto full = static_cast<std::size_t>(position_ / block_);
    for (; mapped_pages_ < full; ++mapped_pages_)
        frame_map_[mapped_pages_] = const_cast<std::byte *>(
            current_.snapshot.pageAt(mapped_pages_)->storage(first, 0).data());
    for (std::size_t i = 0; i < writes_; ++i)
        // A write that extends the last page starts behind its rows, any other at the frame.
        frame_map_[full + i] = i == 0 && extended_tail_
            ? const_cast<std::byte *>(current_.snapshot.pageAt(full)->storage(first, 0).data())
            : cells_[i].plan->target(first).data();
}

void PooledKVBlockForward::requireNext(PhysicalPagePool::FrameSection section, bool with_kv) const
{
    const auto &sections = pageLayout().sections;
    if (!update_ || native_view_ || section.index < next_section_ || section.index >= sections.size())
        throw std::logic_error("A pooled step writes each of its sections once, in order");
    if ((heads_ && sections[section.index] == page_.section()) != with_kv)
        throw std::logic_error(with_kv ? "This page section holds no K and V" : "K and V are written by their codec");
}

CPUPagedRows PooledKVBlockForward::openRows(PhysicalPagePool::FrameSection section)
{
    requireNext(section, false);
    if (copied_tail_)
    {
        const auto kept = copied_tail_->storage(section);
        const auto target = cells_[0].plan->target(section);
        if (target.size() >= kept.size()) std::memcpy(target.data(), kept.data(), kept.size());
    }
    return rowsOf(section, position_);
}

PhysicalPagePool::FrameSection PooledKVBlockForward::kvSection(int layer) const noexcept
{
    const auto &sections = pageLayout().sections;
    std::size_t index = 0;
    for (; index < sections.size(); ++index)
        if (heads_ && sections[index] == page_.section() && layer-- == 0) break;
    return {index};
}

const float *PooledKVBlockForward::keyBasis(PhysicalPagePool::FrameSection section) const
{
    return reinterpret_cast<const float *>(readRows(section)(0) - page_.basis_bytes);
}

CPUPagedRows PooledKVBlockForward::readRows(PhysicalPagePool::FrameSection section) const
{
    if (!update_ || section.index >= next_section_ || frame_map_.empty())
        throw std::logic_error("Only the completed sections of a running step can be read");
    return rowsOf(section, position_ + step_rows_);
}

CPUPagedRows PooledKVBlockForward::rowsOf(PhysicalPagePool::FrameSection section, int fresh_from) const
{
    const auto &layout = pageLayout().sections[section.index];
    std::size_t offset = layout.lead_bytes;
    for (std::size_t i = 0; i < section.index; ++i) offset += pageLayout().sections[i].bytes(block_);
    return {frame_map_.data(), offset, layout.row_bytes, layout.rows(block_),
        layout.rows(position_ + step_rows_), layout.rows(fresh_from)};
}

void PooledKVBlockForward::completeRows(PhysicalPagePool::FrameSection section)
{
    requireNext(section, false);
    if (section.index != next_section_)
        throw std::logic_error("Sections of a pooled step complete in their declared order");
    for (std::size_t i = 0; i < writes_; ++i) cells_[i].plan->complete(section);
    ++next_section_;
}

void PooledKVBlockForward::writeLayer(PhysicalPagePool::FrameSection section,
    std::span<const float> keys, std::span<const float> values, const ActivationRotation *rotation,
    const TurboQuantContext *value_rotations)
{
    requireNext(section, true);
    if (section.index != next_section_)
        throw std::logic_error("Pooled block append requires the next section");
    if (keys.size() != static_cast<std::size_t>(step_rows_) * row_width_ || values.size() != keys.size())
        throw std::invalid_argument("Pooled block append requires exact live projection rows");
    if (head_rotations_.empty() != !value_rotations || (value_rotations && value_rotations->head_dim() != dimension_))
        throw std::invalid_argument("Pooled block append requires the value rotations of a tq4 or tq cache, and no others");
    const TurboQuantContext *layer_rotations = nullptr;
    if (value_rotations)
    {
        layer_rotations = &value_rotations->for_layer(static_cast<int>(section.index));
        layer_rotations->resolve_layer_contexts(heads_, head_rotations_.data(), head_rotations_.size());
    }
    // The first key of a request is the basis of all its pages, however its prompt was split.
    std::span<const float> basis;
    if (page_.basis_bytes)
        basis = position_ ? std::span(reinterpret_cast<const float *>(
            current_.snapshot.pageAt(0)->storage(section, 0).data()), row_width_) : keys.first(row_width_);
    for (std::size_t i = 0; i < writes_; ++i)
    {
        auto &write = *cells_[i].plan;
        if (write.overlaps(std::as_bytes(keys)) || write.overlaps(std::as_bytes(values)))
            throw std::invalid_argument("Pooled block append source aliases its exclusive destination");
        auto target = write.target(section);
        const auto put = [&](std::span<const std::byte> bytes) {
            std::memcpy(target.data(), bytes.data(), bytes.size());
            target = target.subspan(bytes.size());
        };
        if (i == 0 && copied_tail_)
        {
            put(copied_tail_->storage(section));
        }
        else if (!basis.empty() && !(i == 0 && extended_tail_))
            put(std::as_bytes(basis));
        cells_[i].target = target.data();
    }
    // Only the first write can hold fewer fresh rows than a page before the last one.
    const int first_rows = cells_[0].fresh_rows;
    appendCPUPagedKVRows({format(), heads_, dimension_, rotation, head_rotations_}, keys, values, basis,
        [&](int row) {
            const int later = row - first_rows;
            return later < 0 ? cells_[0].target + static_cast<std::size_t>(row) * page_.rowBytes()
                             : cells_[1 + later / block_].target +
                                   static_cast<std::size_t>(later % block_) * page_.rowBytes();
        });
    for (std::size_t i = 0; i < writes_; ++i)
    {
        cells_[i].plan->complete(section);
        borrows_[i] = cells_[i].plan->stagedSection(section);
    }
    native_view_ = update_->stagedView(section, {borrows_, writes_}, heads_, dimension_);
    native_view_->bindValueRotations(layer_rotations);
}

std::optional<PooledKVBlockForward::SpeculationScope> PooledKVBlockForward::speculate()
{
    if (!request_ || update_ || speculation_.open)
        throw std::logic_error("Pooled speculation requires a live idle request without an open scope");
    SpeculationOrigin origin;
    if (current_.live())
    {
        // The scope holds its own reader of the opening bank, so the root
        // survives every in-scope install and can be reinstalled unchanged.
        auto borrowed = current_.snapshot.tryBorrow();
        if (!borrowed) return std::nullopt;
        origin.root.snapshot = std::move(*borrowed);
        origin.root.ref = current_.ref;
    }
    origin.open = true;
    origin.rows = position_;
    // Hold the opening private tail aside: no in-scope transaction may extend
    // the opening tail frame in place (that would advance its valid extent
    // beyond the opening root). The first in-scope append copies the tail
    // into an in-scope frame instead; later ones extend that frame.
    origin.tail_grant = std::exchange(private_tail_grant_, std::nullopt);
    speculation_ = std::move(origin);
    return SpeculationScope(*this);
}

void PooledKVBlockForward::SpeculationScope::close() noexcept
{
    if (auto *owner = std::exchange(owner_, nullptr)) owner->endSpeculation();
}

void PooledKVBlockForward::endSpeculation() noexcept
{
    if (!speculation_.open) return; // The seat was cleared inside the scope.
    if (update_) std::terminate();  // A scope never closes under a staged transaction.
    const bool moved = position_ != speculation_.rows;
    // Reinstall exactly the opening root. Replacing the in-scope root drops
    // its last reader (in-scope roots admit no borrower), so its bank and
    // every in-scope page reference retire here.
    current_ = std::move(speculation_.root);
    position_ = speculation_.rows;
    // Restoring the opening tail ownership releases the in-scope private
    // tail grant: its frames return to the pool once unpinned.
    private_tail_grant_ = std::move(speculation_.tail_grant);
    speculation_ = SpeculationOrigin{};
    mapped_pages_ = std::min(mapped_pages_, static_cast<std::size_t>(position_ / block_));
    if (moved) advanceCursorEpoch();
}

PooledKVBlockForward::PooledKVReadViewLease::PooledKVReadViewLease(
    PooledKVBlockForward &owner, PhysicalPagePool::FrameSection section)
{
    if (!owner.update_ || !owner.native_view_ || owner.borrowed_ || section.index != owner.next_section_)
        throw std::logic_error("Pooled block attention requires its next completed, unborrowed section");
    owner.borrowed_ = true;
    owner_ = &owner;
}

PooledKVBlockForward::PooledKVReadViewLease::~PooledKVReadViewLease() { release(); }

PooledKVBlockForward::PooledKVReadViewLease::PooledKVReadViewLease(PooledKVReadViewLease &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)) {}

PooledKVBlockForward::PooledKVReadViewLease &PooledKVBlockForward::PooledKVReadViewLease::operator=(
    PooledKVReadViewLease &&other) noexcept
{
    if (this != &other)
    {
        release();
        owner_ = std::exchange(other.owner_, nullptr);
    }
    return *this;
}

void PooledKVBlockForward::PooledKVReadViewLease::release() noexcept
{
    if (auto *owner = std::exchange(owner_, nullptr))
        owner->borrowed_ = false;
}

void PooledKVBlockForward::PooledKVReadViewLease::finish() noexcept
{
    auto &owner = *owner_;
    release();
    owner.dropBorrows();
    ++owner.next_section_;
}

void PooledKVBlockForward::dropBorrows() noexcept
{
    if (borrowed_) std::terminate();
    native_view_.reset();
    for (std::size_t i = 0; i < writes_; ++i) borrows_[i] = {};
}

void PooledKVBlockForward::retireWrites() noexcept
{
    dropBorrows();
    for (std::size_t i = writes_; i-- != 0;) cells_[i].plan.reset();
    fresh_grant_.reset();
    writes_ = next_section_ = 0;
    copied_tail_ = nullptr;
    extended_tail_ = false;
    step_rows_ = 0;
    staged_work_ = {};
}

bool PooledKVBlockForward::ready() const noexcept
{
    return update_ && !native_view_ && next_section_ == pageLayout().sections.size();
}

void PooledKVBlockForward::commit()
{
    if (!ready())
        throw std::logic_error("Pooled block commit requires every section to be complete");
    commit(step_rows_);
}

void PooledKVBlockForward::commit(int visible_rows)
{
    if (!ready())
        throw std::logic_error("Pooled block commit requires every section to be complete");
    if (visible_rows < 0 || visible_rows > step_rows_)
        throw std::logic_error("Pooled block commit can publish at most the staged rows");
    if (!visible_rows)
    {
        cancel();
        return;
    }
    // The cells holding visible rows form a prefix of the staged writes.
    std::size_t visible_writes = 0;
    int covered = 0;
    while (covered < visible_rows) covered += cells_[visible_writes++].fresh_rows;
    const int last_cell_rows = cells_[visible_writes - 1].fresh_rows - (covered - visible_rows);
    // Fresh frames with no visible row return to the grant unpublished,
    // before anything is published. Their staged pins were dropped when
    // their last section was consumed, so each frame is reclaimed at once.
    for (std::size_t i = writes_; i-- > visible_writes;)
    {
        auto &cell = cells_[i];
        if (!cell.fresh_frame || !fresh_grant_) std::terminate();
        cell.plan.reset();
        fresh_grant_->discardFrame(*cell.fresh_frame);
    }
    const int end = position_ + visible_rows;
    const bool partial = end % block_ != 0;
    const bool keep_old_grant = partial && extended_tail_ && visible_writes == 1;
    const auto prior_entries = table_.descriptorLookupWork().page_entries_installed;
    for (std::size_t i = 0; i < visible_writes; ++i)
    {
        auto &cell = cells_[i];
        const int rows = i + 1 == visible_writes ? last_cell_rows : cell.fresh_rows;
        // A partly visible write publishes only its visible rows; the later
        // ones stay invalid and the next append overwrites them.
        auto committed = rows == cell.fresh_rows
            ? cell.plan->commit() : cell.plan->commitVisible(cell.prefix_rows + rows);
        if (partial && i + 1 == visible_writes)
            update_->append(CPUNativeKVPage(std::move(committed), heads_, dimension_, format()));
        else
            update_->appendShared(committed.share(), heads_, dimension_);
    }
    // Report what an accepted-rows-only transaction would have done.
    if (copied_tail_) staged_work_.copied_prefix_bytes = pageBytes(cells_[0].prefix_rows);
    for (const auto &section : pageLayout().sections)
        staged_work_.projection_bytes += section.row_bytes *
            static_cast<std::size_t>(section.rows(end) - section.rows(position_));
    install(update_->commit(), end);
    if (!frame_map_.empty()) mapped_pages_ = static_cast<std::size_t>(end / block_);
    staged_work_.fresh_frames = visible_writes - static_cast<std::size_t>(extended_tail_);
    staged_work_.block_entries = table_.descriptorLookupWork().page_entries_installed - prior_entries;
    published_work_ = staged_work_;
    if (!keep_old_grant)
    {
        private_tail_grant_.reset();
        if (partial)
        {
            private_tail_grant_ = std::move(fresh_grant_);
            // The tail grant keeps only the frame it occupies; promises of
            // discarded invisible frames return to the pool now.
            private_tail_grant_->returnUnassigned();
        }
    }
    update_.reset();
    retireWrites();
}

void PooledKVBlockForward::cancel() noexcept
{
    update_.reset();
    retireWrites();
}

void PooledKVBlockForward::clear() noexcept
{
    cancel();
    if (current_.live()) table_.closeBorrowers(current_.snapshot);
    current_ = Publication{};
    private_tail_grant_.reset();
    published_work_ = {};
    position_ = 0;
    mapped_pages_ = 0;
    // A seat retired inside a speculation scope drops the opening root and
    // tail ownership too; the scope's later close is then a no-op.
    speculation_ = SpeculationOrigin{};
    if (std::exchange(request_, 0)) advanceCursorEpoch();
}

void PooledKVBlockForward::advanceCursorEpoch() noexcept
{
    if (cursor_epoch_ == std::numeric_limits<std::uint64_t>::max()) std::terminate();
    ++cursor_epoch_;
}

void PooledKVBlockForward::install(CPUFP32PagedKVTable::Snapshot next, int rows)
{
    if (!table_.bindPublication(next, request_, slot_)) std::terminate();
    const auto ref = table_.refFor(next, request_, slot_);
    if (!ref.valid()) std::terminate();
    // The replaced root admits no new readers, except a speculation scope's
    // opening root: the scope reinstalls it, and later scopes borrow it.
    const bool replacing_origin = speculation_.open && speculation_.root.live() &&
        current_.live() && current_.snapshot.version() == speculation_.root.snapshot.version();
    if (current_.live() && !replacing_origin) table_.closeBorrowers(current_.snapshot);
    current_.snapshot = std::move(next);
    current_.ref = ref;
    position_ = rows;
    // In-scope roots are seat-private: nothing outside the seat can borrow
    // one, so the scope's close never strands an outside reader.
    if (speculation_.open) table_.closeBorrowers(current_.snapshot);
}

bool PooledKVBlockForward::attachPrefix(const PooledKVBlockForward &source, int rows)
{
    if (current_.live() || this == &source || source.update_ || source.speculation_.open ||
        source.role() != role() ||
        &pool_ != &source.pool_ || &table_ != &source.table_ ||
        format() != source.format() || heads_ != source.heads_ ||
        dimension_ != source.dimension_ || rows > source.position_)
        return false;
    return replaceFrom(source.current_.snapshot, rows);
}

PooledKVBlockForward::ResidentPrefix::ResidentPrefix(const PooledKVBlockForward &owner,
    CPUFP32PagedKVTable::Snapshot snapshot, int rows)
    : snapshot_(std::move(snapshot)), table_(&owner.table_), pool_(&owner.pool_),
      rows_(rows), heads_(owner.heads_),
      dimension_(owner.dimension_), block_(owner.block_), format_(owner.format()), role_(owner.role())
{
}

PooledKVBlockForward::ResidentPrefix::ResidentPrefix(const ResidentPrefix &like,
    CPUFP32PagedKVTable::Snapshot snapshot, int rows)
    : snapshot_(std::move(snapshot)), table_(like.table_), pool_(like.pool_),
      rows_(rows), heads_(like.heads_),
      dimension_(like.dimension_), block_(like.block_), format_(like.format_), role_(like.role_)
{
}

std::vector<std::span<const std::byte>> PooledKVBlockForward::ResidentPrefix::pageBytes(std::size_t page,
    int rows) const
{
    const auto &content = *snapshot_.pageAt(page);
    std::vector<std::span<const std::byte>> pieces;
    for (std::size_t section = 0; section < content.sectionCount(); ++section)
        addPiece(pieces, content.storage(PhysicalPagePool::FrameSection{section}, rows));
    return pieces;
}

std::optional<PooledKVBlockForward::ResidentPrefix> PooledKVBlockForward::ResidentPrefix::firstPages(
    std::size_t pages) const
{
    if (!pages || pages > static_cast<std::size_t>(rows() / block_))
        throw std::invalid_argument("A resident prefix can be cut only to some of its whole pages");
    auto update = table_->tryBeginUpdate();
    if (!update) return std::nullopt;
    update->retainFullPrefix(snapshot_, pages);
    return ResidentPrefix(*this, update->commit(), static_cast<int>(pages) * block_);
}

std::optional<PooledKVBlockForward::ResidentImport> PooledKVBlockForward::importResident(
    std::shared_ptr<const ResidentPrefix> head, int rows) const
{
    const int resident = head ? head->rows() : 0;
    if (rows <= resident || resident % block_ ||
        (head && (head->table_ != &table_ || head->pool_ != &pool_ || head->role() != role())))
        throw std::invalid_argument("A resident import extends whole pages of the same pool");
    ResidentImport import;
    import.geometry_ = this;
    import.head_ = std::move(head);
    import.first_page_ = static_cast<std::size_t>(resident / block_);
    import.rows_ = rows;
    const auto pages = static_cast<std::size_t>(1 + (rows - 1) / block_) - import.first_page_;
    import.grant_ = pool_.tryAdmit(pages);
    if (!import.grant_) return std::nullopt;
    import.writes_.reserve(pages);
    for (int at = resident; at < rows; at += block_)
    {
        auto write = import.grant_->prepareFreshWrite(import.grant_->assignFrame(),
            std::min(block_, rows - at));
        if (!write) throw std::logic_error("A granted import frame cannot open its write");
        import.writes_.push_back(std::move(*write));
    }
    return import;
}

std::vector<std::span<std::byte>> PooledKVBlockForward::ResidentImport::pageTarget(std::size_t page)
{
    auto &write = writes_.at(page - first_page_);
    std::vector<std::span<std::byte>> pieces;
    for (std::size_t section = 0; section < geometry_->pageLayout().sections.size(); ++section)
        addPiece(pieces, write.target(PhysicalPagePool::FrameSection{section}));
    return pieces;
}

std::optional<PooledKVBlockForward::ResidentPrefix> PooledKVBlockForward::ResidentImport::commit()
{
    const auto &seat = *geometry_;
    auto update = seat.table_.tryBeginUpdate(writes_.size());
    if (!update) return std::nullopt;
    if (head_) update->retainFullPrefix(head_->snapshot(), first_page_);
    int at = static_cast<int>(first_page_) * seat.block_;
    for (auto &write : writes_)
    {
        write.completeAll();
        auto page = write.commit();
        at += seat.block_;
        if (at <= rows_)
            update->appendShared(page.share(), seat.heads_, seat.dimension_);
        else
            update->append(CPUNativeKVPage(std::move(page), seat.heads_, seat.dimension_, seat.format()));
    }
    ResidentPrefix backing(seat, update->commit(), rows_);
    // The published root owns the frames now.
    writes_.clear();
    grant_.reset();
    head_.reset();
    return backing;
}

std::optional<PooledKVBlockForward::ResidentPrefix>
PooledKVBlockForward::retainResidentPrefix(int rows) const
{
    if (!current_.live() || update_ || speculation_.open || rows <= 0 || rows > position_)
        return std::nullopt;
    // Give the cache its own immutable frontier: the complete blocks stay
    // shared by reference, and exactly ONE clipped block is copied privately
    // if the boundary ends mid-block (the backing never aliases a producer
    // suffix frame nor a user mutating seat).
    const auto full = static_cast<std::size_t>(rows / block_);
    const auto tail = rows % block_;
    auto backing = table_.tryBeginUpdate(tail ? 1 : 0);
    if (!backing) return std::nullopt;
    if (full)
        backing->retainFullPrefix(current_.snapshot, full);
    if (tail)
    {
        auto grant = pool_.tryAdmit(1);
        if (!grant) return std::nullopt;
        const auto &src = *current_.snapshot.pageAt(full);
        auto write = grant->prepareFreshWrite(grant->assignFrame(), tail);
        if (!write) throw std::logic_error("Retained clipped backing could not open its original write");
        copyRows(*write, src, tail);
        backing->append(CPUNativeKVPage(write->commit(), heads_, dimension_, format()));
    }
    auto snapshot = backing->commit();
    auto result = ResidentPrefix(*this, std::move(snapshot), rows);
    // The private clipped page is now owned by the snapshot; the transient
    // grant has no unassigned frames left.
    return result;
}

PooledKVBlockForward::ResidentPrefix PooledKVBlockForward::detach()
{
    if (!current_.live() || update_ || speculation_.open)
        throw std::logic_error("Only the committed rows of an idle seat can be detached");
    ResidentPrefix rows(*this, std::move(current_.snapshot), position_);
    current_ = Publication{};
    const auto request = request_;
    clear();
    open(request);
    return rows;
}

bool PooledKVBlockForward::attachPrefix(const ResidentPrefix &source, int rows)
{
    if (current_.live() || rows <= 0 || rows > source.rows() || source.role() != role() ||
        source.table_ != &table_ || source.pool_ != &pool_ ||
        source.format() != format() || source.heads_ != heads_ || source.dimension_ != dimension_)
        return false;
    return replaceFrom(source.snapshot_, rows);
}

bool PooledKVBlockForward::truncate(int rows)
{
    if (!request_ || update_ || speculation_.open || rows < 0 || rows > position_) return false;
    if (!rows)
    {
        // A one-token full hit restores P-1 == 0. Retire the prefix and its
        // receipt without opening a new request or allocating a new seat.
        const auto request = request_;
        clear();
        open(request);
        return true;
    }
    return rows == position_ || replaceFrom(current_.snapshot, rows);
}

bool PooledKVBlockForward::replaceFrom(const CPUFP32PagedKVTable::Snapshot &source, int rows)
{
    if (!request_ || update_ || rows <= 0) return false;
    const auto full = static_cast<std::size_t>(rows / block_);
    const auto tail_rows = rows % block_;
    auto replacement = table_.tryBeginUpdate(tail_rows ? 1 : 0);
    if (!replacement) return false;
    std::optional<PhysicalPagePool::Grant> grant;
    if (tail_rows)
    {
        grant = pool_.tryAdmit(1);
        if (!grant) return false;
    }
    replacement->retainFullPrefix(source, full);
    if (tail_rows)
    {
        const auto &src = *source.pageAt(full);
        auto write = grant->prepareFreshWrite(grant->assignFrame(), tail_rows);
        if (!write) throw std::logic_error("Protected clipped block cannot open its original write");
        copyRows(*write, src, tail_rows);
        replacement->append(CPUNativeKVPage(write->commit(), heads_, dimension_, format()));
    }
    install(replacement->commit(), rows);
    private_tail_grant_ = std::move(grant);
    mapped_pages_ = 0;
    advanceCursorEpoch();
    return true;
}

} // namespace llaminar2
