/**
 * @file DeepSeekV41AuxiliaryState.h
 * @brief Cache-owned lifecycle of the DeepSeek-V4.1 state banks and of the conversations saved beside them.
 *
 * The canonical cache owns the frontier; this extension borrows the arena banks. Every read of them is bounded by that
 * frontier, so a new request sees nothing of the previous one and a reset clears no byte.
 *
 * Behind the last KV source a bounded prefill leaves the window rings valid only at the end of the prompt. Nothing inside a prompt can
 * therefore be continued, and no block of it can be archived: a saved conversation is one whole copy, taken at the end of its prompt
 * (ICacheSequenceSlots). The archive calls of the storage tiers stay errors.
 */
#pragma once

#include "../../kernels/kvcache/CacheAuxiliaryState.h"
#include "../../memory/BufferId.h"
#include "DeepSeekV41MemoryGeometry.h"

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace llaminar2
{
class TensorBase;

/** @brief Borrowed arena banks of one request, in the memory of its participant. */
class DeepSeekV41AuxiliaryState final : public ICacheAuxiliaryState, private ICacheSequenceSlots
{
public:
    /** @brief One admitted bank. */
    struct Bank
    {
        TensorBase *tensor = nullptr;
        BufferId id{};
        std::size_t bytes = 0;
    };
    /** @brief Saved conversations: their number, and the bank that holds them behind each other. */
    struct Slots
    {
        DeepSeekV41StateLayout state;
        int count = 0;
    };
    /**
     * @param slots Absent when no conversation is kept. Otherwise @p banks holds every state bank of the layout and BufferId::DSV41_PREFIX_SLOTS.
     * @throws std::invalid_argument for another device, several requests or a bank of the wrong extent.
     */
    DeepSeekV41AuxiliaryState(const IKVCache &cache, DeviceId device, std::vector<Bank> banks, std::optional<Slots> slots = {});

    const IKVCache &cache() const noexcept override { return cache_; }
    ICacheSequenceSlots *sequenceSlots() noexcept override { return slots_ ? this : nullptr; }
    void initialize(void *exactStream) override;
    void requireReady(void *exactStream) const override;
    CacheAuxiliaryStateKind kind() const noexcept override { return CacheAuxiliaryStateKind::DeepSeekV41; }
    DeviceId device() const noexcept override { return device_; }
    void reset(CacheAuxiliaryResetRange range, void *exactStream) override;
    /** @return 0: nothing rolls back, because no drafter is admitted. */
    std::size_t checkpointCapacity(int sequence) const override;

    /** @name Not implemented
     * @throws std::logic_error always.
     * @{ */
    std::size_t blockArchiveBytes(CacheAuxiliaryBlockRange range) const override;
    std::size_t endpointArchiveBytes(int sequence, int logicalTokens) const override;
    void captureCheckpoint(int sequence, CacheAuxiliaryMemory destination, void *exactStream) const override;
    void restoreCheckpoint(int sequence, CacheAuxiliaryMemory source, void *exactStream) override;
    void exportEndpoint(int sequence, int logicalTokens, CacheAuxiliaryMemory destination, void *exactStream) const override;
    void importEndpoint(int sequence, int logicalTokens, CacheAuxiliaryMemory source, void *exactStream) override;
    void exportBlock(CacheAuxiliaryBlockRange range, CacheAuxiliaryMemory destination, void *exactStream) const override;
    void importBlock(CacheAuxiliaryBlockRange range, CacheAuxiliaryMemory source, void *exactStream) override;
    /** @} */

private:
    /** @brief Words that a copy of one length moves: from @c live words into a bank to @c saved words into a slot. */
    struct Section
    {
        BufferId bank{};
        std::size_t live = 0, saved = 0, words = 0;
    };
    int count() const noexcept override { return slots_->count; }
    std::size_t liveBytes(int tokens) const override;
    void save(int slot, int tokens, std::span<const std::byte> logits, void *exactStream) override;
    void restore(int slot, int tokens, void *exactStream) override;
    CacheAuxiliaryMemory terminalLogits(int slot) const override;

    std::vector<Section> sections(int tokens) const;
    void copy(int slot, int tokens, bool saving, std::span<const std::byte> logits, void *exactStream);
    TensorBase &bank(BufferId id) const;
    std::byte *address(TensorBase &tensor) const;

    const IKVCache &cache_;
    DeviceId device_;
    std::vector<Bank> banks_;
    std::optional<Slots> slots_;
    bool initialized_ = false;
};
} // namespace llaminar2
