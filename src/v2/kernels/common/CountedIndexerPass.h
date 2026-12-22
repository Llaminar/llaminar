/** @file CountedIndexerPass.h
 * @brief Device-live view of the bounded FP32 score slab for counted prefill.
 */
#pragma once

#include <cstddef>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_INDEXER_PASS_HD __host__ __device__
#else
#define LLAMINAR_INDEXER_PASS_HD
#endif

namespace llaminar2::deepseek4
{
    /** @brief One chunk's compact score pitch and rows per pass.
     * @details The packed key pool keeps its admitted layout. Only the ephemeral
     * score view is pitched to live keys, identically in producer and consumer.
     * A zero pitch describes an all-fit chunk: selection must not read scores.
     */
    struct CountedIndexerPass
    {
        unsigned pitch, rows;

        /** @brief Project bounded slab ownership onto validated contiguous live work. */
        [[nodiscard]] static LLAMINAR_INDEXER_PASS_HD constexpr CountedIndexerPass forChunk(
            unsigned start, unsigned liveRows, unsigned ratio, unsigned topK,
            unsigned poolRows, unsigned slabRows) noexcept
        {
            if (!liveRows) return {};
            const unsigned lastVisible = (start + liveRows) / ratio;
            const unsigned visible = lastVisible < poolRows ? lastVisible : poolRows;
            if (visible <= topK) return {0, liveRows};
            const auto admitted = std::size_t(slabRows) * poolRows / visible;
            return {visible, admitted < liveRows ? static_cast<unsigned>(admitted) : liveRows};
        }

        /** @brief Radix publication is the largest wave; clip the resident grid to its live tasks. */
        [[nodiscard]] LLAMINAR_INDEXER_PASS_HD constexpr unsigned blocks(unsigned resident) const noexcept
        {
            return rows < resident ? rows : resident;
        }
    };
}

#undef LLAMINAR_INDEXER_PASS_HD
