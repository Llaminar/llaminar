/**
 * @file DeepSeekV4DSparkCUDAControl.h
 * @brief Word layout of the one admitted CUDA DSpark selector root.
 *
 * The generation controller row (`MTP_GENERATION_CONTROL`) remains the sole
 * request authority: response counts, remaining budget, the carried-output
 * flag and completion live there. This INT32 root only holds the transient
 * selector outputs and immutable per-request schedule that the native
 * device-controlled parent consumes:
 *
 *   [0]                  selected exact target width (anchor included)
 *   [1]                  live active requests (always 1 for this continuation)
 *   [2]                  live stop-ID count, bounded by the admitted stop root
 *   [3]                  draft predicate (nonzero: run the fixed draft block)
 *   [4]                  window boundary (DSparkBudgetBoundary in its low byte)
 *   [5, 5 + R)           one exact-width predicate per retained target leaf
 *   [5 + R, 5 + R + 3B)  B contiguous DSparkDepthBand rows
 *   then, 8-byte aligned: R UINT64 transaction prices (adaptive depth only reads
 *   them) and R - 1 DSparkVerificationRow results (sampled requests only)
 *
 * The selector words are 32 bits; the two tail tables start on an 8-byte
 * boundary of the root, whose allocation is aligned far beyond that. The layout is quoted by cold admission and
 * consumed unchanged by preparation; no second copy exists on the host.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4DSparkDepthPolicy.h"
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace llaminar2::deepseek4
{
static_assert(sizeof(DSparkDepthBand) == 3 * sizeof(std::int32_t) && alignof(DSparkDepthBand) <= alignof(std::int32_t),
    "DSpark depth bands must be three packed INT32 words");
static_assert(sizeof(DSparkVerificationRow) % sizeof(std::uint64_t) == 0 && alignof(DSparkVerificationRow) <= sizeof(std::uint64_t),
    "comparison rows must pack behind an 8-byte aligned table");

/**
 * @brief Admitted depth schedule rows for the single-request CUDA continuation.
 * @details One request is live, so one band covering batch 1 and above fully
 * determines the scheduled cap. Its depth is the request's comparison cap,
 * published at admission; the captured selectors read it on device.
 */
inline constexpr int kDSparkCUDADepthBandCapacity = 1;

/** @brief Checked offsets of the CUDA DSpark selector root for one retained width and band table. */
class DSparkCUDAControlLayout final
{
public:
    static constexpr int kTargetInputRows = 0;
    static constexpr int kActiveRequests = 1;
    static constexpr int kActiveStopCount = 2;
    static constexpr int kDraftPredicate = 3;
    static constexpr int kBudgetBoundary = 4;
    static constexpr int kWidthPredicates = 5;

    /**
     * @param retainedRows Largest exact target leaf including its anchor.
     * @param bandCount Admitted depth schedule rows; at least one.
     */
    DSparkCUDAControlLayout(int retainedRows, int bandCount) : rows_(retainedRows), bands_(bandCount)
    {
        if (retainedRows <= 0 || bandCount <= 0)
            throw std::invalid_argument("DeepSeek-V4 DSpark CUDA control requires a retained width and depth schedule");
    }

    /** @return Number of retained exact target leaves. */
    [[nodiscard]] int retainedRows() const noexcept { return rows_; }
    /** @return Number of admitted depth schedule rows. */
    [[nodiscard]] int bandCount() const noexcept { return bands_; }
    /** @return First band word. */
    [[nodiscard]] int bandOffset() const noexcept { return kWidthPredicates + rows_; }
    /** @return Total INT32 words of the admitted root. */
    [[nodiscard]] std::size_t words() const noexcept
    {
        return comparisonOffset() + static_cast<std::size_t>(rows_ - 1) * (sizeof(DSparkVerificationRow) / sizeof(std::int32_t));
    }
    /** @return First word of the price curve, K = 0 through rows - 1. */
    [[nodiscard]] std::size_t priceOffset() const noexcept
    {
        return (static_cast<std::size_t>(bandOffset()) + 3u * static_cast<std::size_t>(bands_) + 1u) / 2u * 2u;
    }
    /** @return First word of the comparison rows; empty for an anchor-only family. */
    [[nodiscard]] std::size_t comparisonOffset() const noexcept { return priceOffset() + 2u * static_cast<std::size_t>(rows_); }
    /** @return Price curve view inside an admitted root. */
    [[nodiscard]] std::uint64_t *prices(std::int32_t *root) const noexcept
    {
        return reinterpret_cast<std::uint64_t *>(root + priceOffset());
    }
    /** @return Comparison rows inside an admitted root, or null when no width compares. */
    [[nodiscard]] DSparkVerificationRow *comparisons(std::int32_t *root) const noexcept
    {
        return rows_ > 1 ? reinterpret_cast<DSparkVerificationRow *>(root + comparisonOffset()) : nullptr;
    }

    /** @return Width predicate view inside an admitted root. */
    [[nodiscard]] static std::uint32_t *predicates(std::int32_t *root) noexcept
    {
        return reinterpret_cast<std::uint32_t *>(root + kWidthPredicates);
    }
    /** @return Draft predicate view inside an admitted root. */
    [[nodiscard]] static std::uint32_t *draftPredicate(std::int32_t *root) noexcept
    {
        return reinterpret_cast<std::uint32_t *>(root + kDraftPredicate);
    }
    /** @return Window boundary view; the INT32 word holds the enum in its little-endian low byte. */
    [[nodiscard]] static const DSparkBudgetBoundary *budgetBoundary(const std::int32_t *root) noexcept
    {
        static_assert(sizeof(DSparkBudgetBoundary) == 1);
        return reinterpret_cast<const DSparkBudgetBoundary *>(root + kBudgetBoundary);
    }
    /** @return Depth band view inside an admitted root. */
    [[nodiscard]] DSparkDepthBand *bands(std::int32_t *root) const noexcept
    {
        return reinterpret_cast<DSparkDepthBand *>(root + bandOffset());
    }

private:
    int rows_, bands_;
};
} // namespace llaminar2::deepseek4
