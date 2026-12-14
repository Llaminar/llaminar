#pragma once
/** @file DeepSeekV4PrefillK64Layout.h
 * @brief Device-free geometry witness for a capacity-bounded counted K64 owner.
 * Not a production admission predicate: topology and recipe remain caller policy.
 */
#include "kernels/deepseek4/DeepSeekV4FusedWoAOperandLayout.h"
#include "kernels/deepseek4/DeepSeekV4PrefillSparseRecipe.h"

#include <algorithm>
#include <limits>
#include <span>

namespace llaminar2::deepseek4
{
    /** @brief Physical layout shared by a future quote, capture and live-grid calculation. */
    class PrefillK64Layout final
    {
    public:
        struct ByteRange { std::uintptr_t base; std::size_t bytes; };
        static constexpr auto tailBytesPerCTA = kR4K64TailFloatsPerCTA * sizeof(float);

        /** @brief Build an address-independent quote using the actual Wo-a result shape. */
        static PrefillK64Layout quote(unsigned physicalRows, unsigned woColumns,
            std::size_t stripeBackingBytes, unsigned availableResident)
        {
            if (!physicalRows)
                throw std::invalid_argument("K64 layout requires positive physical rows");
            constexpr unsigned heads = 32, headDim = 512, groups = 4, reduction = 4096;
            const auto stripe = FusedWoAOperandLayout::bind(physicalRows, heads, headDim,
                groups, reduction, stripeBackingBytes);
            constexpr auto max = std::numeric_limits<std::size_t>::max();
            if (!woColumns || !availableResident || woColumns > max / groups / sizeof(float) / physicalRows)
                throw std::invalid_argument("K64 layout has invalid Wo-a result geometry or residency");
            const auto resultBytes = std::size_t(physicalRows) * groups * woColumns * sizeof(float);
            const auto limit = std::min<std::size_t>(availableResident, resultBytes / tailBytesPerCTA);
            if (!limit)
                throw std::invalid_argument("K64 layout cannot own one CTA tail");
            return {stripe, physicalRows, resultBytes, static_cast<unsigned>(limit)};
        }

        /** @brief Check the existing fused binding contract: 256B stripe and 16B FP32 Wo-a base alignment.
         * The whole logical Wo-a result must be disjoint during sparse.
         */
        void requireBinding(ByteRange stripe, ByteRange woResult, std::span<const ByteRange> otherLive) const
        {
            if (!valid(stripe) || stripe.base % kSplitOutputAlignment || stripe.bytes < stripe_.bytes() ||
                !valid(woResult) || woResult.base % 16u || woResult.bytes < resultBytes_)
                throw std::invalid_argument("K64 layout lost aligned original stripe or Wo-a result ownership");
            const ByteRange boundStripe{stripe.base, stripe_.bytes()}, boundResult{woResult.base, resultBytes_};
            if (overlaps(boundStripe, boundResult))
                throw std::invalid_argument("K64 stripe aliases its Wo-a result loan");
            for (const auto live : otherLive)
                if (live.bytes && (!valid(live) || overlaps(boundStripe, live) || overlaps(boundResult, live)))
                    throw std::invalid_argument("K64 stripe or Wo-a result aliases a live operand");
        }

        [[nodiscard]] constexpr unsigned physicalRows() const noexcept { return physicalRows_; }
        [[nodiscard]] constexpr std::size_t resultBytes() const noexcept { return resultBytes_; }
        [[nodiscard]] constexpr FusedWoAOperandLayout stripe() const noexcept { return stripe_; }
        [[nodiscard]] constexpr unsigned ctaLimit() const noexcept { return ctaLimit_; }

        /** @brief Zero live rows retire all scratch; a replay never borrows capacity beyond its sealed limit. */
        [[nodiscard]] unsigned liveCTAs(unsigned liveRows) const
        {
            if (liveRows > physicalRows_) throw std::invalid_argument("K64 live rows exceed physical rows");
            return r4K64Grid(liveRows, ctaLimit_);
        }

        /** @brief Half-open loan slice for one launched CTA. Inactive CTAs own no slice. */
        [[nodiscard]] std::size_t tailOffset(unsigned liveRows, unsigned cta) const
        {
            if (cta >= liveCTAs(liveRows)) throw std::out_of_range("K64 CTA has no live tail loan");
            return std::size_t(cta) * tailBytesPerCTA;
        }

    private:
        constexpr PrefillK64Layout(FusedWoAOperandLayout stripe, unsigned rows,
            std::size_t bytes, unsigned limit) noexcept
            : stripe_(stripe), physicalRows_(rows), resultBytes_(bytes), ctaLimit_(limit) {}

        static constexpr bool valid(ByteRange r) noexcept
        { return r.base && r.bytes <= std::numeric_limits<std::uintptr_t>::max() - r.base; }
        static constexpr bool overlaps(ByteRange a, ByteRange b) noexcept
        { return a.base < b.base + b.bytes && b.base < a.base + a.bytes; }

        FusedWoAOperandLayout stripe_;
        unsigned physicalRows_;
        std::size_t resultBytes_;
        unsigned ctaLimit_;
    };
}
