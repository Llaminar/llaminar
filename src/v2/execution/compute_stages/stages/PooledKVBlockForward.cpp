/**
 * @file PooledKVBlockForward.cpp
 * @brief PMA-backed preparation, synchronous layer writes and one block-root commit.
 */
#include "PooledKVBlockForward.h"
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

/** @return Native K row width; one interleaved token row contains K followed by V. */
std::size_t nativeRowWidth(int heads, int dimension)
{
    return KVNativeStorageLayout::resolve(KVCacheFamily::AttentionOnly, heads, dimension,
        "fp32", DeviceId::cpu()).pagePayload(1).k_bytes / sizeof(float);
}
}

std::size_t PooledKVBlockForward::physicalBytes(std::size_t blocks, DeviceId device,
    CPUStoragePlacement placement)
{
    const auto writes = CPUStorageRoot<std::byte>(cellBytes<WriteCell>(blocks),
        PhysicalMemoryOwner::KVCache, device, placement).physicalBytes();
    const auto borrows = CPUStorageRoot<std::byte>(cellBytes<PhysicalPagePool::StagedLayer>(blocks),
        PhysicalMemoryOwner::KVCache, device, placement).physicalBytes();
    if (writes > std::numeric_limits<std::size_t>::max() - borrows)
        throw std::overflow_error("Pooled block forward workspace BOM overflows");
    return writes + borrows;
}

PooledKVBlockForward::PooledKVBlockForward(PhysicalPagePool &pool, CPUFP32PagedKVTable &table,
    DeviceId device, CPUStoragePlacement placement, std::size_t max_suffix_blocks,
    std::uint64_t request, int slot, int heads, int dimension)
    : pool_(pool), table_(table), max_suffix_blocks_(max_suffix_blocks), request_(request),
      slot_(slot), heads_(heads), dimension_(dimension), block_(table.tableGeometry().page_tokens),
      row_width_(nativeRowWidth(heads, dimension))
{
    const auto &authority = pool_.admissionAuthority();
    const auto block_bytes = KVNativeStorageLayout::resolve(KVCacheFamily::AttentionOnly,
        heads, dimension, "fp32", device).pagePayload(block_).totalBytes();
    if (table_.issuerForAdmission() != authority.get() || !device.is_cpu() || !request_ || slot_ < 0 ||
        max_suffix_blocks_ > table_.tableGeometry().page_capacity ||
        pool_.geometry().layerBytes() != block_bytes)
        throw std::invalid_argument("Pooled block forward requires original authorities and exact native geometry");
    (void)physicalBytes(max_suffix_blocks_, device, placement);
    write_storage_ = CPUStorageRoot<std::byte>(cellBytes<WriteCell>(max_suffix_blocks_),
        PhysicalMemoryOwner::KVCache, device, placement, CPUStorageInitialization::Uninitialized).allocate(authority);
    borrow_storage_ = CPUStorageRoot<std::byte>(cellBytes<PhysicalPagePool::StagedLayer>(max_suffix_blocks_),
        PhysicalMemoryOwner::KVCache, device, placement, CPUStorageInitialization::Uninitialized).allocate(authority);
    cells_ = reinterpret_cast<WriteCell *>(write_storage_.data());
    borrows_ = reinterpret_cast<PhysicalPagePool::StagedLayer *>(borrow_storage_.data());
    std::uninitialized_value_construct_n(cells_, max_suffix_blocks_);
    std::uninitialized_value_construct_n(borrows_, max_suffix_blocks_);
}

PooledKVBlockForward::~PooledKVBlockForward()
{
    cancel();
    std::destroy_n(borrows_, max_suffix_blocks_);
    std::destroy_n(cells_, max_suffix_blocks_);
}

void PooledKVBlockForward::addWrite(PhysicalPagePool::AppendPlan write, int rows)
{
    if (writes_ >= max_suffix_blocks_) std::terminate();
    auto &cell = cells_[writes_++];
    cell.plan.emplace(std::move(write));
    cell.fresh_rows = rows;
}

bool PooledKVBlockForward::prepare(int rows)
{
    if (update_ || rows <= 0 || rows > std::numeric_limits<int>::max() - position_)
        throw std::invalid_argument("Pooled block prepare requires idle state and representable positive live rows");
    const auto prior_full = static_cast<std::size_t>(position_ / block_);
    const int prefix_tail = position_ % block_;
    const auto suffix = 1 + (static_cast<std::size_t>(prefix_tail) + rows - 1) / block_;
    if (suffix > max_suffix_blocks_ || suffix > table_.tableGeometry().page_capacity - prior_full)
        return false;

    const auto *tail = prefix_tail ? current_.snapshot.pageAt(prior_full) : nullptr;
    // Choose the concrete ownership path before protecting fresh demand.
    // Imported or shared tails are copied without changing the old root or
    // converting its frame ownership, including on abort.
    const bool extend = tail && tail->privatePublication() && private_tail_grant_ &&
        pool_.tailFrameExclusive(*private_tail_grant_, tail->frameIdentity());
    try
    {
        update_ = table_.tryBeginUpdate(suffix);
        if (!update_) return false;
        const auto fresh = suffix - static_cast<std::size_t>(extend);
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
        const auto stride = 2 * row_width_ * sizeof(float);
        if (tail)
        {
            const int added = std::min(block_ - prefix_tail, remaining);
            if (extend)
            {
                auto write = private_tail_grant_->prepareExclusiveTail(tail->frameIdentity(),
                    *tail->privatePublication(), added * stride);
                if (!write) throw std::logic_error("Admitted exclusive block tail became unavailable");
                addWrite(std::move(*write), added);
                extended_tail_ = true;
            }
            else
            {
                auto write = fresh_grant_->prepareFreshWrite(fresh_grant_->assignFrame(),
                    (prefix_tail + added) * stride);
                if (!write) throw std::logic_error("Admitted private block copy destination became unavailable");
                addWrite(std::move(*write), added);
                copied_tail_ = tail;
            }
            remaining -= added;
        }
        while (remaining)
        {
            const int added = std::min(block_, remaining);
            auto write = fresh_grant_->prepareFreshWrite(fresh_grant_->assignFrame(), added * stride);
            if (!write) throw std::logic_error("Admitted fresh block destination became unavailable");
            addWrite(std::move(*write), added);
            remaining -= added;
        }
        step_rows_ = rows;
        return true;
    }
    catch (...)
    {
        cancel();
        throw;
    }
}

void PooledKVBlockForward::writeLayer(PhysicalPagePool::FrameLayer layer,
    std::span<const float> keys, std::span<const float> values)
{
    if (!update_ || layer_ready_ || layer.index != next_layer_ || layer.index >= pool_.geometry().layers)
        throw std::logic_error("Pooled block append requires the next named layer");
    if (keys.size() != static_cast<std::size_t>(step_rows_) * row_width_ || values.size() != keys.size())
        throw std::invalid_argument("Pooled block append requires exact live projection rows");
    std::size_t row = 0;
    for (std::size_t i = 0; i < writes_; ++i)
    {
        auto &cell = cells_[i];
        auto &write = *cell.plan;
        if (i == 0 && copied_tail_)
            write.copyLayerNext(layer, copied_tail_->storage(layer));
        for (int j = 0; j < cell.fresh_rows; ++j, ++row)
        {
            write.copyLayerNext(layer, std::as_bytes(keys.subspan(row * row_width_, row_width_)));
            write.copyLayerNext(layer, std::as_bytes(values.subspan(row * row_width_, row_width_)));
        }
        borrows_[i] = write.stagedLayer(layer);
    }
    layer_ready_ = true;
}

void PooledKVBlockForward::dropBorrows() noexcept
{
    for (std::size_t i = 0; i < writes_; ++i) borrows_[i] = {};
    layer_ready_ = false;
}

void PooledKVBlockForward::retireWrites() noexcept
{
    dropBorrows();
    for (std::size_t i = writes_; i-- != 0;) cells_[i].plan.reset();
    fresh_grant_.reset();
    writes_ = next_layer_ = 0;
    copied_tail_ = nullptr;
    extended_tail_ = false;
    step_rows_ = 0;
}

void PooledKVBlockForward::commit()
{
    if (!update_ || layer_ready_ || next_layer_ != pool_.geometry().layers)
        throw std::logic_error("Pooled block commit requires every layer to be consumed");
    const bool partial = (position_ + step_rows_) % block_ != 0;
    const bool keep_old_grant = partial && extended_tail_ && writes_ == 1;
    for (std::size_t i = 0; i < writes_; ++i)
    {
        auto committed = cells_[i].plan->commit();
        if (partial && i + 1 == writes_)
            update_->append(CPUFP32KVPage(std::move(committed), heads_, dimension_));
        else
            update_->appendShared(committed.share(), heads_, dimension_);
    }
    auto next = update_->commit();
    if (!table_.bindPublication(next, request_, slot_)) std::terminate();
    const auto ref = table_.refFor(next, request_, slot_);
    if (!ref.valid()) std::terminate();
    current_.snapshot = std::move(next);
    current_.ref = ref;
    position_ += step_rows_;
    if (!keep_old_grant)
    {
        private_tail_grant_.reset();
        if (partial) private_tail_grant_ = std::move(fresh_grant_);
    }
    update_.reset();
    retireWrites();
}

void PooledKVBlockForward::cancel() noexcept
{
    update_.reset();
    retireWrites();
}
} // namespace llaminar2
