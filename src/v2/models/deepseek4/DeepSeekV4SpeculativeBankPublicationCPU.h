/**
 * @file DeepSeekV4SpeculativeBankPublicationCPU.h
 * @brief Publish the accepted target prefix into the original CPU-owned DeepSeek-V4 banks.
 *
 * Binding validates original layout and aliasing once, before any frame can
 * execute. This operation never updates the logical frontier: the parent
 * generation timeline publishes that once the target and draft both commit.
 * CUDA uses the same extent rules but may not call this host byte mover.
 */
#pragma once

#include "DeepSeekV4SpeculativeBankLayout.h"

#include <array>
#include <cstring>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace llaminar2::deepseek4
{
/** @brief Topology-independent CPU transaction publisher borrowing the original arena roots. */
class DeepSeekV4SpeculativeBankPublicationCPU
{
public:
    static constexpr auto kBankCount = static_cast<std::size_t>(DeepSeekV4PendingBank::Count);
    using PendingRoots = std::array<std::span<const std::byte>, kBankCount>;
    using OriginalLayer = std::array<std::span<std::byte>, kBankCount>;

    /**
     * @brief Seal the canonical committed and pending views for this model instance.
     * @param layout Exact participant-local admission geometry, moved into this cold binding.
     * @param pending Borrowed, distinct admitted roots, one per pending bank kind.
     * @param original Borrowed non-overlapping subviews of the original committed arenas in model order.
     * @pre The original owners outlive the resulting publication object and its execution.
     * @throws std::invalid_argument On missing, mis-sized, misaligned or aliasing native views.
     */
    DeepSeekV4SpeculativeBankPublicationCPU(DeepSeekV4SpeculativeBankLayout layout,
                                           PendingRoots pending, std::span<const OriginalLayer> original)
        : layout_(std::move(layout))
    {
        if (original.size() != layout_.layers())
            throw std::invalid_argument("DeepSeek-V4 verifier commit lost its original layer order");
        std::vector<std::span<const std::byte>> owners;
        const auto appendOwner = [&](std::span<const std::byte> bytes) {
            if (bytes.empty()) return;
            if (reinterpret_cast<std::uintptr_t>(bytes.data()) % alignof(std::int32_t))
                throw std::invalid_argument("DeepSeek-V4 verifier bank is not native word aligned");
            const std::less<const std::byte *> less;
            for (const auto other : owners)
                if (less(bytes.data(), other.data() + other.size()) && less(other.data(), bytes.data() + bytes.size()))
                    throw std::invalid_argument("DeepSeek-V4 verifier banks overlap their original CPU owners");
            owners.push_back(bytes);
        };
        for (std::size_t b = 0; b < kBankCount; ++b)
        {
            if (pending[b].size() != layout_.rootBytes(static_cast<DeepSeekV4PendingBank>(b)))
                throw std::invalid_argument("DeepSeek-V4 verifier pending CPU root has foreign capacity");
            appendOwner(pending[b]);
        }
        layers_.reserve(original.size());
        for (std::size_t l = 0; l < original.size(); ++l)
        {
            Layer out;
            for (std::size_t b = 0; b < kBankCount; ++b)
            {
                const auto bank = static_cast<DeepSeekV4PendingBank>(b);
                const auto def = layout_.view(l, bank);
                const auto rows = static_cast<std::size_t>(layout_.committedRows(l, bank));
                if (rows > 0 && def.rowBytes > std::numeric_limits<std::size_t>::max() / rows)
                    throw std::overflow_error("DeepSeek-V4 original CPU bank extent overflow");
                if (original[l][b].size() != rows * def.rowBytes)
                    throw std::invalid_argument("DeepSeek-V4 verifier received a noncanonical committed CPU view");
                appendOwner(original[l][b]);
                out[b] = {def.rowBytes, pending[b].subspan(def.offsetBytes, def.allocationBytes()), original[l][b]};
            }
            layers_.push_back(out);
        }
    }

    /**
     * @brief Store only the accepted input prefix; commits neither tokens nor the logical frontier.
     * @param originalFrontier Frontier borrowed from the original CPU request owner.
     * @param verifierRows Exact input width of the executed leaf, including its anchor.
     * @param acceptedInputRows Number of target inputs that commit, including the anchor if executed.
     * @return Actual bytes written into durable target banks for measurement.
     * @throws std::invalid_argument If the receipt does not fit the pending leaf or request context.
     * @pre Every admitted pending producer has finished; no reader can enter until the parent publishes.
     */
    [[nodiscard]] std::size_t publish(int originalFrontier, int verifierRows, int acceptedInputRows) const
    {
        const auto frame = layout_.frame(originalFrontier, verifierRows);
        if (!frame.admitsCommit(acceptedInputRows))
            throw std::invalid_argument("DeepSeek-V4 verifier cannot publish a foreign accepted prefix");
        std::size_t copied = 0;
        for (std::size_t l = 0; l < layers_.size(); ++l)
            for (std::size_t b = 0; b < kBankCount; ++b)
            {
                const auto &binding = layers_[l][b];
                const auto bank = static_cast<DeepSeekV4PendingBank>(b);
                if (binding.rowBytes == 0) continue;
                const auto runs = frame.copyRuns(bank, layout_.ratio(l), acceptedInputRows);
                for (const auto run : {runs.first, runs.second})
                {
                    if (run.rows == 0) continue;
                    const auto bytes = static_cast<std::size_t>(run.rows) * binding.rowBytes;
                    std::memcpy(binding.original.data() + static_cast<std::size_t>(run.destinationRow) * binding.rowBytes,
                                binding.pending.data() + static_cast<std::size_t>(run.sourceRow) * binding.rowBytes, bytes);
                    copied += bytes;
                }
            }
        return copied;
    }

private:
    /** @brief Stable byte transport across two disjoint native views; arithmetic happened at their producers. */
    struct Bank
    {
        std::size_t rowBytes;
        std::span<const std::byte> pending;
        std::span<std::byte> original;
    };
    using Layer = std::array<Bank, kBankCount>;

    const DeepSeekV4SpeculativeBankLayout layout_;
    std::vector<Layer> layers_;
};
} // namespace llaminar2::deepseek4
