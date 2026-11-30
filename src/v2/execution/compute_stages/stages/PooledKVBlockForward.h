/**
 * @file PooledKVBlockForward.h
 * @brief One request's CPU block-root publication and layered forward transaction.
 *
 * The committed root never names an incomplete layer. During a forward, each
 * layer writes the same admitted block destinations and attention borrows those
 * completed slices synchronously. The old root remains the request's authority
 * until all layers are consumed and one new root commits. Operation storage is
 * materialized once from PMA; neither a layer nor a token allocates scratch.
 */
#pragma once
#include "PooledKVAppendStage.h"

namespace llaminar2
{
class PooledKVBlockForward final
{
public:
    /** @brief Bind the original authorities and reserve the largest live suffix workspace. */
    PooledKVBlockForward(PhysicalPagePool &pool, CPUFP32PagedKVTable &table,
        DeviceId device, CPUStoragePlacement placement, std::size_t max_suffix_blocks,
        std::uint64_t request, int slot, int heads, int dimension);
    ~PooledKVBlockForward();
    PooledKVBlockForward(const PooledKVBlockForward &) = delete;
    PooledKVBlockForward &operator=(const PooledKVBlockForward &) = delete;

    /** @return Exact physical workspace BOM for the same constructor geometry. */
    static std::size_t physicalBytes(std::size_t blocks, DeviceId device, CPUStoragePlacement placement);
    /** @brief Protect and prepare the complete suffix before any layer executes; false on pressure. */
    bool prepare(int rows);
    /** @brief Append the exact projected token rows from the next named layer, in native layout. */
    void writeLayer(PhysicalPagePool::FrameLayer layer, std::span<const float> keys,
        std::span<const float> values);
    /** @brief Consume the original completed layer once, without publishing a per-layer ref. */
    template <typename Consumer>
    bool consumeLayer(PhysicalPagePool::FrameLayer layer, Consumer &&consumer)
    {
        if (!update_ || !layer_ready_ || layer.index != next_layer_)
            throw std::logic_error("Pooled block attention requires its next completed layer");
        if (!update_->consumeStagedLayer(layer, {borrows_, writes_}, heads_, dimension_,
                std::forward<Consumer>(consumer)))
            return false;
        dropBorrows();
        ++next_layer_;
        return true;
    }
    /** @brief Publish one new root only after every expected layer has completed. */
    void commit();
    /** @brief Retire unpublished work without changing the committed root. */
    void cancel() noexcept;
    /** @brief Close the published request root and return its holds after the final reader. */
    void clear() noexcept;
    /**
     * @brief Attach an exact resident prefix of a live peer to an empty request.
     * @return False on incompatible identity/shape or publication/frame pressure.
     */
    bool attachPrefix(const PooledKVBlockForward &source, int rows);
    /**
     * @brief Replace the current root with its exact prefix, preserving old readers.
     * @return False if the extent is invalid or the replacement cannot be admitted.
     */
    bool truncate(int rows);
    /**
     * @brief Authenticate all layer sections before materializing any all-layer destination.
     * @return False on provenance, geometry, membership or admission refusal.
     */
    bool importPrefix(std::span<const PagedKVArchive> layers,
        std::uint64_t trust_domain, std::uint64_t ancestry);
    /** @return The original live publication, empty before the first successful forward. */
    const PooledPublicationCell &publication() const noexcept { return current_; }
    /** @return Absolute next append position from the committed root. */
    int position() const noexcept { return position_; }

private:
    struct WriteCell
    {
        std::optional<PhysicalPagePool::AppendPlan> plan;
        int fresh_rows = 0;
    };
    /** @brief Validate and clear the operation-local borrowed pins before releasing any writers. */
    void dropBorrows() noexcept;
    /** @brief Stage one ordered write with a known extent from an admitted grant. */
    void addWrite(PhysicalPagePool::AppendPlan write, int rows);
    /** @brief Attach complete existing chunks, copying at most one clipped private block. */
    bool replaceFrom(const CPUFP32PagedKVTable::Snapshot &source, int rows);
    /** @brief Publish the complete root and retire the old admission frontier. */
    void install(CPUFP32PagedKVTable::Snapshot next, int rows);
    /** @brief Retire every plan and transient grant in dependency order. */
    void retireWrites() noexcept;

    PhysicalPagePool &pool_;
    CPUFP32PagedKVTable &table_;
    const std::size_t max_suffix_blocks_;
    const std::uint64_t request_;
    const int slot_, heads_, dimension_, block_;
    const std::size_t row_width_;
    AlignedVector<std::byte> write_storage_, borrow_storage_;
    WriteCell *cells_ = nullptr;
    PhysicalPagePool::StagedLayer *borrows_ = nullptr;
    PooledPublicationCell current_;
    std::optional<PhysicalPagePool::Grant> private_tail_grant_;
    std::optional<PhysicalPagePool::Grant> fresh_grant_;
    std::optional<CPUFP32PagedKVTable::Update> update_;
    const CPUFP32KVPage *copied_tail_ = nullptr;
    bool extended_tail_ = false;
    bool layer_ready_ = false;
    int position_ = 0, step_rows_ = 0;
    std::size_t writes_ = 0, next_layer_ = 0;
};
} // namespace llaminar2
