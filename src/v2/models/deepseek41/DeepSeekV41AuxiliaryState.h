/**
 * @file DeepSeekV41AuxiliaryState.h
 * @brief Cache-owned lifecycle of the DeepSeek-V4.1 state banks.
 *
 * The canonical cache owns the frontier; this extension borrows the arena banks. Every read of them is bounded by that
 * frontier, so a new request sees nothing of the previous one and a reset clears no byte. There is no prefix archive: behind the last KV source a bounded prefill leaves the window rings
 * valid only at the end of the prompt, so an archive must record that frontier per endpoint. Until it does, admission
 * refuses the prefix cache (ModelCapabilities::prefix_archive) and every archive call here is an error.
 */
#pragma once

#include "../../kernels/kvcache/CacheAuxiliaryState.h"
#include "../../memory/BufferId.h"

#include <cstddef>
#include <vector>

namespace llaminar2
{
class TensorBase;

/** @brief Borrowed arena banks of one request, in the memory of its participant. */
class DeepSeekV41AuxiliaryState final : public ICacheAuxiliaryState
{
public:
    /** @brief One admitted bank. */
    struct Bank
    {
        TensorBase *tensor = nullptr;
        BufferId id{};
        std::size_t bytes = 0;
    };
    /** @throws std::invalid_argument for another device, several requests or a bank of the wrong extent. */
    DeepSeekV41AuxiliaryState(const IKVCache &cache, DeviceId device, std::vector<Bank> banks);

    const IKVCache &cache() const noexcept override { return cache_; }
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
    const IKVCache &cache_;
    DeviceId device_;
    std::vector<Bank> banks_;
    bool initialized_ = false;
};
} // namespace llaminar2
