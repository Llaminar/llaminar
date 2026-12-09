/**
 * @file CUDADeepSeekV4FixedDecodeGrid.h
 * @brief Original fixed-position CSA decode grid shared by selector and work node.
 */
#pragma once

#include "kernels/common/OrderedVisibleTileWork.h"

namespace llaminar2::deepseek4::cuda
{
/** @brief Bound the original fixed-row score and sparse waves by physical residency.
 * Score CTAs still own key tiles, not prefill's adjacent query groups. Even an
 * all-fit row needs a shortlist publisher; the sparse wave and score wave
 * reuse the same cooperative CTAs in order.
 */
[[nodiscard]]
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr unsigned fixedSelectedDecodeBlocks(OrderedVisibleTileWork scoreWork,
    unsigned start, unsigned firstCompetitivePosition, unsigned sparseBlocks, unsigned resident) noexcept
{
    const auto scoreTiles = scoreWork.count(OrderedVisibleTileSpan::atOrAfter(start, 1, firstCompetitivePosition));
    const auto scoreBlocks = scoreTiles ? scoreTiles : 1u;
    const auto peak = scoreBlocks > sparseBlocks ? scoreBlocks : sparseBlocks;
    return peak < resident ? static_cast<unsigned>(peak) : resident;
}
}
