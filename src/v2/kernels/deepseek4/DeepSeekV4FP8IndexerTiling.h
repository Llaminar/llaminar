#pragma once

namespace llaminar2::deepseek4
{
/** @brief Work ownership within the byte-identical FP8 shortlist arithmetic. */
enum class FP8IndexerTiling { QueryMajor, KeyMajor };

// M4096 on H100 NVL: key-major lost at 6144 live keys (2.645 vs
// 2.416 ms), won at 7168 (2.684 vs 2.726 ms), and won at 60416.
// Evidence: day1211/d93/indexer-keypipeline-32k-01 and
// indexer-keypipeline-deep-01. The first measured win bounds the cut.
inline constexpr unsigned kFP8IndexerKeyMajorMinimum = 7168;

#if defined(__CUDACC__)
__host__ __device__
#endif
[[nodiscard]] constexpr FP8IndexerTiling fp8IndexerTiling(unsigned liveKeys) noexcept
{
    return liveKeys < kFP8IndexerKeyMajorMinimum ? FP8IndexerTiling::QueryMajor
                                                 : FP8IndexerTiling::KeyMajor;
}

/** @brief Largest live scoring or selection wave in the cooperative node. */
#if defined(__CUDACC__)
__host__ __device__
#endif
[[nodiscard]] constexpr unsigned fp8IndexerGrid(unsigned liveKeys, unsigned passRows,
                                                  unsigned resident) noexcept
{
    const unsigned keyTiles = liveKeys / 64u + (liveKeys % 64u != 0u);
    const unsigned tasks = fp8IndexerTiling(liveKeys) == FP8IndexerTiling::KeyMajor &&
                                   keyTiles > passRows ? keyTiles : passRows;
    return tasks < resident ? tasks : resident;
}
}
