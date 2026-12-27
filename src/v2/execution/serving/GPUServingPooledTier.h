/**
 * @file GPUServingPooledTier.h
 * @brief RAM and disk below a GPU: the prefix cache of the CPU pool, filled with pages of the device.
 *
 * The cache decides what stays, what goes to disk and what is found again, as it does for a CPU pool. A page has the
 * same rows on both sides. Only the place of its sections in a frame differs, and this class translates it.
 */
#pragma once

#include "execution/prefix_cache/PooledPrefixCache.h"
#include "execution/serving/GPUServingPages.h"
#include "execution/serving/IServingLowerTier.h"
#include "execution/serving/ServingSeatState.h"

#include <memory>
#include <optional>
#include <vector>

namespace llaminar2
{
class PagedKVInstance;

/** @brief Lets the checkpoint bank of the cache read recurrent state from the page buffer of the device. */
class CollectedSeatState final : public IServingSeatState
{
public:
    CollectedSeatState(int seats, std::size_t bytes, std::vector<std::uint64_t> identity) : seats_(seats), floats_(bytes / sizeof(float)), identity_(std::move(identity)) {}
    int seats() const noexcept override { return seats_; }
    std::size_t seatFloats() const noexcept override { return floats_; }
    bool copySeat(int seat, std::span<float> image) const noexcept override;
    bool loadSeat(int, std::span<const float>) noexcept override { return false; } ///< The device loads its state from the page buffer.
    bool resetSeat(int seat) noexcept override { return seat >= 0 && seat < seats_; }
    void resetAll() noexcept override {}
    std::vector<std::uint64_t> layoutIdentity() const override { return identity_; }
    std::span<const std::uint8_t> collected; ///< What copySeat() reads.

private:
    const int seats_;
    const std::size_t floats_;
    const std::vector<std::uint64_t> identity_;
};

class GPUServingPooledTier final : public IServingLowerTier
{
public:
    /**
     * @param instance Pool in RAM with the codec and the page size of the device; outlives the tier.
     * @param pages How the device lays out a frame; for several cards GPUServingGeometry::joinedPages(). @param page_rows Tokens of a page.
     * @param prompts Most prompts that the cache keeps.
     */
    GPUServingPooledTier(PagedKVInstance &instance, GPUServingPages pages, std::uint32_t page_rows, int seats, std::size_t prompts, PooledPrefixCache::Clock clock = PooledPrefixCache::wallSeconds);
    ~GPUServingPooledTier() override;
    /** @brief The model has recurrent state of @p bytes for each request. Before the first request. */
    void bindRecurrent(std::size_t bytes, std::vector<std::uint64_t> identity, std::size_t images, std::shared_ptr<PhysicalMemoryAuthority> authority);
    /** @brief For its logits, telemetry and disk. */
    PooledPrefixCache &cache() noexcept { return cache_; }

    Opening open(int seat, const ServingBatchRequest &request, Found &found, std::string &error) override;
    Opening resume(int seat, Found &found, std::string &error) override;
    std::uint32_t rows(int seat) const override { return slots_.at(static_cast<std::size_t>(seat)).rows; }
    bool read(int seat, std::uint32_t first, std::uint32_t rows, ServingPageBuffer &to, bool image, bool logits, std::string &error) override;
    bool write(int seat, std::uint32_t first, std::uint32_t rows, const ServingPageBuffer &from, std::string &error) override;
    void writeState(int seat, std::span<const std::uint8_t> image) override;
    void writeLogits(int seat, std::span<const float> logits) override;
    void publish(int seat) override;
    void close(int seat) override;
    void poll() override { (void)cache_.poll(); }
    void wait() override { cache_.wait(); }

private:
    struct Slot
    {
        PrefixContent content;                                ///< The prompt and what later requests can use of it.
        std::shared_ptr<const PooledPages> pages;
        std::uint32_t rows = 0;
        PooledRecurrentCheckpointBank::Image image;           ///< Recurrent state behind the last row.
        std::shared_ptr<PooledPrefixCache::Load> load;
        std::uint64_t source = 0;                             ///< The entry that is pinned while it is read from disk.
        bool from_disk = false;
    };
    void unpin(Slot &slot);

    PooledHistories histories_;
    const GPUServingPages layout_;
    const std::uint32_t page_rows_;
    std::unique_ptr<CollectedSeatState> state_; ///< Before the cache, whose bank reads it.
    PooledPrefixCache cache_;
    std::vector<Slot> slots_;                   ///< After the cache, which owns their images.
};
} // namespace llaminar2
