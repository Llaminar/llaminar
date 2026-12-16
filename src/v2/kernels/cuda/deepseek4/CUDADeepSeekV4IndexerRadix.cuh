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

/** @brief First byte of the ordered-key stage that follows the radix bank in the CTA's dynamic shared bank. */
inline constexpr unsigned kRadixStageOffset = (sizeof(RadixBank) + 15u) & ~15u;

/**
 * @return Ordered keys that fit after the radix bank in this launch's dynamic shared memory.
 * @pre The radix bank is the base of the CTA's dynamic shared allocation (both shortlist owners).
 */
__device__ __forceinline__ unsigned radixStageWords()
{
    unsigned bytes;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(bytes));
    return bytes > kRadixStageOffset ? (bytes - kRadixStageOffset) / 4u : 0u;
}

/**
 * @brief Original ascending shortlist and smallest-ID ties at the admitted CTA width.
 *
 * Selection contract: the top `keep = min(topK, visible)` block IDs by ordered FP32 key, the cutoff
 * key's ties taken in ascending ID, published in ascending ID; slots past `keep` hold -1. Output
 * position of a selected ID b is (#above-cutoff IDs before b) + min(#cutoff ties before b, remaining).
 *
 * Every step below is an exact integer count or rank, so its work partition cannot change a byte:
 *  - the radix histograms count matching digits with one shared atomic per distinct digit per warp
 *    (lanes with equal digits are merged by __match_any_sync), the integer counts are unchanged;
 *  - when the row's ordered keys fit after the radix bank (radixStageWords), the first pass stores
 *    them once and every later pass and both final sweeps read shared memory instead of global scores;
 *  - the two final sweeps give each warp a contiguous ID range walked in coalesced 32-ID groups and
 *    rank lanes with ballots, the cross-warp exclusive scan is unchanged.
 * FixedWidth folds the CTA width only.
 */
template<unsigned FixedWidth = 0>
__device__ __forceinline__ void publishShortlistRow(const IndexerTopKArgs &a, int r, int passRow,
    int visible, bool skipAllFitScores, unsigned scorePitch, RadixBank &bank, unsigned stageWords = 0u)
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
    unsigned *staged = reinterpret_cast<unsigned *>(reinterpret_cast<std::uint8_t *>(&bank) + kRadixStageOffset);
    const bool stage = static_cast<unsigned>(visible) <= stageWords; // CTA-uniform
    auto &histogram = bank.histogram;
    auto &prefix = bank.prefix;
    auto &prefixMask = bank.prefixMask;
    auto &remaining = bank.remaining;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, warps = width / 32u;
    if (threadIdx.x == 0) { prefix = 0; prefixMask = 0; remaining = static_cast<unsigned>(keep); bank.wholeBucket = 0; }
    __syncthreads();
    for (int shift = 24; shift >= 0 && keep > 0; shift -= 8)
    {
        for (auto digit = threadIdx.x; digit < 256u; digit += width) histogram[digit] = 0;
        __syncthreads();
        const unsigned mask = prefixMask, want = prefix;
        const bool fromGlobal = !stage || shift == 24;
        // Warp-uniform trip count: each warp owns 32 consecutive IDs per step.
        for (int base = static_cast<int>(warp * 32u); base < visible; base += threads)
        {
            const int b = base + static_cast<int>(lane);
            const bool live = b < visible;
            unsigned key = 0u;
            if (live)
            {
                key = fromGlobal ? cuda_detail::orderedKey(scores[b]) : staged[b];
                if (stage && shift == 24) staged[b] = key;
            }
            const bool match = live && (key & mask) == want;
            const unsigned active = __ballot_sync(0xffffffffu, match);
            if (match)
            {
                const unsigned digit = (key >> shift) & 0xFFu;
                const unsigned peers = __match_any_sync(active, digit);
                if (lane == static_cast<unsigned>(__ffs(peers) - 1)) atomicAdd(&histogram[digit], __popc(peers));
            }
        }
        __syncthreads();
        if (threadIdx.x < 32u)
        {
            // First warp searches disjoint descending ranges. Only the lane
            // owning the cutoff publishes the next prefix and remaining rank.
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
        const unsigned mask = prefixMask, cutoff = prefix, rest = remaining;
        // Contiguous warp ranges of whole 32-ID groups; the last may be ragged or empty.
        const unsigned groups = (static_cast<unsigned>(visible) + 31u) / 32u;
        const unsigned perWarp = (groups + warps - 1u) / warps;
        const int begin = static_cast<int>(min(groups, warp * perWarp) * 32u);
        const int end = min(visible, static_cast<int>(min(groups, (warp + 1u) * perWarp) * 32u));
        const auto classify = [&](int b, bool &above, bool &tie) {
            above = tie = false;
            if (b < end)
            {
                const unsigned key = (stage ? staged[b] : cuda_detail::orderedKey(scores[b])) & mask;
                above = key > cutoff;
                tie = key == cutoff;
            }
        };
        int above = 0, ties = 0;
        for (int base = begin; base < end; base += 32)
        {
            bool isAbove, isTie;
            classify(base + static_cast<int>(lane), isAbove, isTie);
            above += __popc(__ballot_sync(0xffffffffu, isAbove));
            ties += __popc(__ballot_sync(0xffffffffu, isTie));
        }
        if (lane == 0u) { aboveBefore[warp] = above; tiesBefore[warp] = ties; }
        __syncthreads();
        if (warp == 0)
        {
            int wa = lane < warps ? aboveBefore[lane] : 0;
            int wt = lane < warps ? tiesBefore[lane] : 0;
            const int ownA = wa, ownT = wt;
            for (unsigned delta = 1; delta < 32; delta <<= 1)
            {
                const int da = __shfl_up_sync(0xffffffffu, wa, delta);
                const int dt = __shfl_up_sync(0xffffffffu, wt, delta);
                if (lane >= delta) { wa += da; wt += dt; }
            }
            if (lane < warps) { aboveBefore[lane] = wa - ownA; tiesBefore[lane] = wt - ownT; }
        }
        __syncthreads();
        int aboveRun = aboveBefore[warp], tieRun = tiesBefore[warp];
        const unsigned below = (1u << lane) - 1u;
        for (int base = begin; base < end; base += 32)
        {
            const int b = base + static_cast<int>(lane);
            bool isAbove, isTie;
            classify(b, isAbove, isTie);
            const unsigned aboveMask = __ballot_sync(0xffffffffu, isAbove);
            const unsigned tieMask = __ballot_sync(0xffffffffu, isTie);
            const int myAbove = aboveRun + __popc(aboveMask & below);
            const int myTie = tieRun + __popc(tieMask & below);
            if (isAbove)
                out[myAbove + min(myTie, static_cast<int>(rest))] = b;
            else if (isTie && myTie < static_cast<int>(rest))
                out[myAbove + myTie] = b;
            aboveRun += __popc(aboveMask);
            tieRun += __popc(tieMask);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < a.topK; i += threads)
        if (i >= keep) out[i] = -1;
}

}
