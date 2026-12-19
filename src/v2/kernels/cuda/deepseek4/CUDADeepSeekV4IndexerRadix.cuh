#pragma once
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4IndexerOrderedKey.cuh"

namespace llaminar2::deepseek4::cuda::counted_indexer {
inline constexpr unsigned kRadixFixedWidth = 512;
struct alignas(16) RadixBank
{
    unsigned histogram[256], prefix, prefixMask, remaining, wholeBucket;
    int aboveBefore[kRadixFixedWidth], tiesBefore[kRadixFixedWidth];
};

/** @brief Rebind the aligned staging storage after all score producers have joined. */
__device__ __forceinline__ RadixBank &radixBank(std::uint8_t *scoreShared)
{
    return *reinterpret_cast<RadixBank *>(scoreShared);
}

__device__ __forceinline__ int visibleKeys(const IndexerTopKArgs &a, unsigned position)
{
    return min(static_cast<int>((position + 1u) / static_cast<unsigned>(a.ratio)), a.poolRows);
}

/** @brief Original ascending shortlist and smallest-ID ties at the admitted CTA width.
 * FixedWidth folds the scan stride and tile division only; the reduction order is unchanged.
 */
template<unsigned FixedWidth = 0>
__device__ __forceinline__ void publishShortlistRow(const IndexerTopKArgs &a, int r, int passRow,
    int visible, bool skipAllFitScores, unsigned scorePitch, RadixBank &bank)
{
    static_assert(FixedWidth == 0 || FixedWidth == kRadixFixedWidth);
    const unsigned width = FixedWidth ? FixedWidth : blockDim.x;
    const auto threads = static_cast<int>(width);
    const int keep = min(a.topK, visible);
    std::int32_t *out = a.selected + static_cast<std::size_t>(r) * a.topK;
    if (skipAllFitScores && visible <= a.topK)
    {
        for (auto k = static_cast<int>(threadIdx.x); k < a.topK; k += threads) out[k] = k < keep ? k : -1;
        return;
    }
    const float *scores = a.scores + static_cast<std::size_t>(passRow) * scorePitch;
    auto &histogram = bank.histogram;
    auto &prefix = bank.prefix;
    auto &prefixMask = bank.prefixMask;
    auto &remaining = bank.remaining;
    if (threadIdx.x == 0) { prefix = 0; prefixMask = 0; remaining = static_cast<unsigned>(keep); bank.wholeBucket = 0; }
    __syncthreads();
    for (int shift = 24; shift >= 0 && keep > 0; shift -= 8)
    {
        for (auto digit = threadIdx.x; digit < 256u; digit += width) histogram[digit] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < visible; b += threads)
        {
            const unsigned key = cuda_detail::orderedKey(scores[b]);
            if ((key & prefixMask) == prefix) atomicAdd(&histogram[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (threadIdx.x < 32u)
        {
            // First warp searches disjoint descending ranges. Only the lane
            // owning the cutoff publishes the next prefix and remaining rank.
            const unsigned lane = threadIdx.x;
            const unsigned high = 255u - lane * 8u;
            const unsigned rank = remaining;
            unsigned total = 0;
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) total += histogram[high - i];
            unsigned cumulative = total;
            #pragma unroll
            for (unsigned step = 1; step < 32; step *= 2) {
                const unsigned prior = __shfl_up_sync(0xffffffffu, cumulative, step);
                if (lane >= step) cumulative += prior;
            }
            const unsigned earlier = cumulative - total;
            // Every lane must snapshot the old shared rank before the winner
            // can publish the next one (shuffles do not order shared memory).
            __syncwarp();
            if (earlier < rank && rank <= cumulative) {
                unsigned need = rank - earlier;
                unsigned digit = high;
                for (; histogram[digit] < need; --digit) need -= histogram[digit];
                prefix |= digit << shift;
                prefixMask |= 0xFFu << shift;
                remaining = need;
                bank.wholeBucket = histogram[digit] == need;
            }
        }
        __syncthreads();
        if (bank.wholeBucket) break;
    }
    auto &aboveBefore = bank.aboveBefore;
    auto &tiesBefore = bank.tiesBefore;
    if (keep > 0)
    {
        const auto span = 1u + (static_cast<unsigned>(visible) - 1u) / width;
        const int begin = static_cast<int>(min(static_cast<unsigned>(visible), threadIdx.x * span));
        const int end = begin + min(visible - begin, static_cast<int>(span));
        int above = 0, ties = 0;
        for (int b = begin; b < end; ++b)
        {
            const unsigned key = cuda_detail::orderedKey(scores[b]) & prefixMask;
            above += key > prefix;
            ties += key == prefix;
        }
        const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
        int aInc = above, tInc = ties;
        for (unsigned delta = 1; delta < 32; delta <<= 1)
        {
            const int da = __shfl_up_sync(0xffffffffu, aInc, delta);
            const int dt = __shfl_up_sync(0xffffffffu, tInc, delta);
            if (lane >= delta) { aInc += da; tInc += dt; }
        }
        if (lane == 31) { aboveBefore[warp] = aInc; tiesBefore[warp] = tInc; }
        __syncthreads();
        if (warp == 0)
        {
            int wa = lane < width / 32u ? aboveBefore[lane] : 0;
            int wt = lane < width / 32u ? tiesBefore[lane] : 0;
            const int ownA = wa, ownT = wt;
            for (unsigned delta = 1; delta < 32; delta <<= 1)
            {
                const int da = __shfl_up_sync(0xffffffffu, wa, delta);
                const int dt = __shfl_up_sync(0xffffffffu, wt, delta);
                if (lane >= delta) { wa += da; wt += dt; }
            }
            if (lane < width / 32u) { aboveBefore[lane] = wa-ownA; tiesBefore[lane] = wt-ownT; }
        }
        __syncthreads();
        int tie = tiesBefore[warp] + tInc - ties;
        int at = aboveBefore[warp] + aInc - above + min(tie, static_cast<int>(remaining));
        for (int b = begin; b < end; ++b)
        {
            const unsigned key = cuda_detail::orderedKey(scores[b]) & prefixMask;
            if (key > prefix)
                out[at++] = b;
            else if (key == prefix && tie++ < static_cast<int>(remaining))
                out[at++] = b;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < a.topK; i += threads)
        if (i >= keep) out[i] = -1;
}

}
