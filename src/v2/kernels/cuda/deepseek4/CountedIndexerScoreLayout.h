/** @file CountedIndexerScoreLayout.h
 * @brief Device-free admission predicate for the two ordered CUDA score entries.
 */
#pragma once

namespace llaminar2::deepseek4::cuda::counted_indexer
{
    /** @brief The immutable operand schedule embedded in a captured kernel entry. */
    enum class ScoreLayout : unsigned { General, Sm90Fixed };

    /** @brief The model dimensions and exact physical tile chosen by cold admission. */
    struct ScoreGeometry
    {
        unsigned heads, headDim, tileRows, tileWarps, queryRowWords;
    };

    inline constexpr ScoreGeometry kFixedScoreGeometry{64, 128, 16, 16, 2308};

    [[nodiscard]]
#if defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr bool isFixedScoreGeometry(ScoreGeometry g) noexcept
    {
        const auto fixed = kFixedScoreGeometry;
        return g.heads == fixed.heads && g.headDim == fixed.headDim && g.tileRows == fixed.tileRows &&
            g.tileWarps == fixed.tileWarps && g.queryRowWords == fixed.queryRowWords;
    }

    /** @brief Select fixed pitches only on Hopper; all other admitted tiles are general. */
    [[nodiscard]]
#if defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr ScoreLayout resolveScoreLayout(unsigned smMajor, unsigned smMinor, ScoreGeometry g) noexcept
    {
        return smMajor == 9 && smMinor == 0 && isFixedScoreGeometry(g) ? ScoreLayout::Sm90Fixed : ScoreLayout::General;
    }
}
