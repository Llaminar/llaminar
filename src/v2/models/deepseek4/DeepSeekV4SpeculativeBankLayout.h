/**
 * @file DeepSeekV4SpeculativeBankLayout.h
 * @brief Admission geometry for target-bank writes that may be rejected.
 *
 * All retained child graphs for one serial transaction family share these
 * roots. They cover no committed history. The largest possible width sizes
 * allocation only; the selected leaf and acceptance receipt own live work.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4ArchiveGeometry.h"
#include "kernels/deepseek4/DeepSeekV4SpeculativeBankGeometry.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace llaminar2::deepseek4
{
/** @brief One layer's subview of an admitted root. Zero capacity means no physical bank. */
struct DeepSeekV4PendingBankView
{
    std::size_t offsetBytes = 0;
    int capacityRows = 0;
    std::size_t rowBytes = 0;

    /** @return Whether both views denote the same checked native interval. */
    bool operator==(const DeepSeekV4PendingBankView &) const noexcept = default;

    /** @return Allocation extent of this checked view; never send or launch this extent. */
    [[nodiscard]] std::size_t allocationBytes() const noexcept { return static_cast<std::size_t>(capacityRows) * rowBytes; }
};

/** @brief Immutable mapping from the target's authentic layer order into bounded pending roots. */
class DeepSeekV4SpeculativeBankLayout
{
public:
    /**
     * @brief Size one verifier family without allocating or inspecting mutable device state.
     * @param target Exact committed target-bank geometry for this participant.
     * @param maxVerifierRows Largest child width including its anchor, not retained context length.
     * @throws std::invalid_argument For invalid verifier size or non-word-aligned packed records.
     * @throws std::overflow_error If a materializable root cannot contain all layer views.
     */
    DeepSeekV4SpeculativeBankLayout(const DeepSeekV4ArchiveGeometry &target, int maxVerifierRows)
        : context_(target.contextTokens), window_(target.window), maxRows_(maxVerifierRows)
    {
        target.validate();
        if (maxRows_ <= 0 || maxRows_ > context_ || target.kvEntryBytes % sizeof(std::int32_t) ||
            target.indexerEntryBytes % sizeof(std::int32_t))
            throw std::invalid_argument("DeepSeek-V4 verifier requires an admitted width and word-aligned bank entries");
        layers_.reserve(target.layers.size());
        for (const auto &layer : target.layers)
        {
            Layer out{.ratio = layer.ratio};
            bind(out, DeepSeekV4PendingBank::Raw, maxRows_, target.kvEntryBytes);
            if (layer.ratio != 0)
            {
                // An arbitrary frontier may complete a block on its first
                // row. The launch still covers only the block rows it completes.
                const int completed = std::min(context_ / layer.ratio, 1 + (maxRows_ - 1) / layer.ratio);
                bind(out, DeepSeekV4PendingBank::AttentionPool, completed, target.kvEntryBytes);
                const auto carry = product(sizeof(float), static_cast<std::size_t>(layer.compressorWidth));
                bind(out, DeepSeekV4PendingBank::AttentionKV, maxRows_, carry);
                bind(out, DeepSeekV4PendingBank::AttentionScoreWithAPE, maxRows_, carry);
                if (layer.indexerWidth > 0)
                {
                    bind(out, DeepSeekV4PendingBank::IndexerPool, completed, target.indexerEntryBytes);
                    const auto indexed = product(sizeof(float), static_cast<std::size_t>(layer.indexerWidth));
                    bind(out, DeepSeekV4PendingBank::IndexerKV, maxRows_, indexed);
                    bind(out, DeepSeekV4PendingBank::IndexerScoreWithAPE, maxRows_, indexed);
                }
            }
            layers_.push_back(out);
        }
    }

    /** @return Whether both quotes carry the exact same original and pending geometry. */
    bool operator==(const DeepSeekV4SpeculativeBankLayout &) const noexcept = default;

    /** @return Actual original layer count on this participant. */
    [[nodiscard]] std::size_t layers() const noexcept { return layers_.size(); }
    /** @return Admitted request context, independent of the checkpoint's RoPE envelope. */
    [[nodiscard]] int contextLimit() const noexcept { return context_; }
    /** @return Original target raw-window slot count. */
    [[nodiscard]] int rawWindow() const noexcept { return window_; }
    /** @return Largest admitted verifier width including its anchor. */
    [[nodiscard]] int maxVerifierRows() const noexcept { return maxRows_; }
    /** @return Exact allocated root extent for admission and binding, never a work extent. */
    [[nodiscard]] std::size_t rootBytes(DeepSeekV4PendingBank bank) const { return bytes_.at(index(bank)); }
    /** @return Checked sum of pending arena roots for the physical-memory admission BOM. */
    [[nodiscard]] std::size_t totalPendingBytes() const noexcept { return totalBytes_; }
    /** @return Checked pending layer view inside the bank's independently owned root. */
    [[nodiscard]] DeepSeekV4PendingBankView view(std::size_t layer, DeepSeekV4PendingBank bank) const
    {
        return layers_.at(layer).banks.at(index(bank));
    }
    /** @return Existing target compression ratio for this original layer. */
    [[nodiscard]] int ratio(std::size_t layer) const { return layers_.at(layer).ratio; }
    /** @return Original backing extent in rows, or zero when no write can name that bank. */
    [[nodiscard]] int committedRows(std::size_t layer, DeepSeekV4PendingBank bank) const
    {
        if (view(layer, bank).capacityRows == 0) return 0;
        if (bank == DeepSeekV4PendingBank::Raw) return window_;
        if (bank == DeepSeekV4PendingBank::AttentionPool || bank == DeepSeekV4PendingBank::IndexerPool)
            return context_ / ratio(layer);
        return 2 * ratio(layer);
    }
    /** @return Frame of one exact live leaf; foreign widths fail before any bank read. */
    [[nodiscard]] DeepSeekV4VerifierFrame frame(int frontier, int liveRows) const noexcept
    {
        return DeepSeekV4VerifierFrame::fromFrontier(frontier, liveRows <= maxRows_ ? liveRows : 0, context_, window_);
    }

private:
    static constexpr auto kBanks = static_cast<std::size_t>(DeepSeekV4PendingBank::Count);
    struct Layer
    {
        int ratio;
        std::array<DeepSeekV4PendingBankView, kBanks> banks{};
        /** @return Whether the original ratio and every pending bank interval agree. */
        bool operator==(const Layer &) const noexcept = default;
    };

    /** @return Cardinal address of a typed bank validated by the checked array accessor. */
    static std::size_t index(DeepSeekV4PendingBank bank) noexcept { return static_cast<std::size_t>(bank); }
    /** @return Checked geometry for a byte extent, not a physical reservation. */
    static std::size_t product(std::size_t a, std::size_t b)
    {
        if (a && b > std::numeric_limits<std::size_t>::max() / a)
            throw std::overflow_error("DeepSeek-V4 verifier layer extent overflow");
        return a * b;
    }
    /** @brief Include exactly one layer subview in its owner root without alignment gaps. */
    void bind(Layer &out, DeepSeekV4PendingBank bank, int rows, std::size_t rowBytes)
    {
        if (rows == 0) return;
        auto &bytes = bytes_[index(bank)];
        const auto append = product(static_cast<std::size_t>(rows), rowBytes);
        if (append > std::numeric_limits<std::size_t>::max() - totalBytes_)
            throw std::overflow_error("DeepSeek-V4 verifier bank extent overflow");
        out.banks[index(bank)] = {bytes, rows, rowBytes};
        bytes += append;
        totalBytes_ += append;
    }

    int context_, window_, maxRows_;
    std::vector<Layer> layers_;
    std::array<std::size_t, kBanks> bytes_{};
    std::size_t totalBytes_ = 0;
};
} // namespace llaminar2::deepseek4
