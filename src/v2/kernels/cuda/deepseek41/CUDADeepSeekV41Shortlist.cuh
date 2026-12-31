/**
 * @file CUDADeepSeekV41Shortlist.cuh
 * @brief Index scores and the exact best-of selection inside a cooperative DeepSeek-V4.1 grid.
 *
 * Order: higher score, then lower entry. A radix descent over the ordered score bits finds the threshold with integer counters only,
 * then every block writes its share of the result in ascending order. The result does not depend on the grid.
 */
#pragma once

#include "CUDADeepSeekV41Tiles.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
/** @brief Entries that one row scores, in ascending order; all candidate blocks but the newest are full. */
struct ScoredEntries
{
    const std::int32_t *kept = nullptr; ///< Candidate blocks, or null for every visible entry.
    int blockSize = 1, count = 0;
    __device__ __forceinline__ int entry(int i) const { return kept ? kept[i / blockSize] * blockSize + i % blockSize : i; }
};
/** @return Leading values that are not -1, in a list whose unused end is -1. */
__device__ __forceinline__ int usedSlots(const std::int32_t *list, int capacity)
{
    int low = 0, high = capacity;
    while (low < high)
    {
        const int middle = (low + high) / 2;
        if (list[middle] >= 0) low = middle + 1;
        else high = middle;
    }
    return low;
}
template <class G> __device__ __forceinline__ ScoredEntries scoredEntries(const PreGridArguments &a, int position)
{
    const int visible = (position + 1) / a.ratio;
    if (visible > a.poolRows) __trap();
    if (a.candidateUse != CandidateUse::Restrict) return {nullptr, 1, visible};
    const int blocks = usedSlots(a.candidates, G::candidateBlocks);
    if (blocks == 0) return {a.candidates, G::candidateBlockSize, 0};
    const int newest = visible - a.candidates[blocks - 1] * G::candidateBlockSize;
    return {a.candidates, G::candidateBlockSize, (blocks - 1) * G::candidateBlockSize + min(G::candidateBlockSize, newest)};
}

/** @brief Queries and head weights of the row, shared by the 256 entries of a tile. */
template <class G> struct ScoreScratch
{
    float query[G::indexHeads][IndexKeyFormat::kBlock]; ///< One block of channels at a time.
    float weight[G::indexHeads];
    float dot[G::indexHeads][kThreads]; ///< One chain per head and entry.
};
/** @brief One entry per thread: `sum over heads of relu(q . k) * (w * scale)` with the serial chains of the CPU, so equal inputs give equal bits. */
template <class G> __device__ __forceinline__ void scoreWave(const PreGridArguments &a, const ScoredEntries &entries, ScoreScratch<G> &scratch)
{
    constexpr int kValues = G::indexHeads * G::indexDim, kBlock = IndexKeyFormat::kBlock, kBlocks = G::indexDim / kBlock;
    constexpr IndexKeyFormat format{G::indexDim};
    const unsigned tiles = static_cast<unsigned>(entries.count + static_cast<int>(kThreads) - 1) / kThreads;
    if (blockIdx.x >= tiles) return;
    const float scale = divide(1.0f, __fsqrt_rn(static_cast<float>(kValues)));
    for (int h = static_cast<int>(threadIdx.x); h < G::indexHeads; h += static_cast<int>(kThreads)) scratch.weight[h] = v4qat::mulRn(a.indexWeightRow[h], scale);
    __syncthreads();
    for (unsigned tile = blockIdx.x; tile < tiles; tile += gridDim.x)
    {
        // Threads behind the last entry repeat it and store nothing; the block joins once per channel block.
        const int own = static_cast<int>(tile * kThreads + threadIdx.x), i = min(own, entries.count - 1);
        const std::uint8_t *record = a.indexPool + static_cast<std::size_t>(entries.entry(i)) * format.bytes();
#pragma unroll 1
        for (int h = 0; h < G::indexHeads; ++h) scratch.dot[h][threadIdx.x] = 0;
#pragma unroll 1
        for (int b = 0; b < kBlocks; ++b)
        {
            for (int q = static_cast<int>(threadIdx.x); q < G::indexHeads * kBlock; q += static_cast<int>(kThreads))
                scratch.query[q / kBlock][q % kBlock] = a.indexQueryRow[q / kBlock * G::indexDim + b * kBlock + q % kBlock];
            __syncthreads();
            float key[kBlock];
            const auto *words = reinterpret_cast<const std::uint32_t *>(record + b * kBlock / 2);
#pragma unroll
            for (int w = 0; w < kBlock / 8; ++w)
            {
                const std::uint32_t codes = words[w];
#pragma unroll
                for (int n = 0; n < 8; ++n) key[8 * w + n] = v4qat::decodeE2M1(static_cast<std::uint8_t>(codes >> 4 * n & 15u));
            }
            const float blockScale = v4qat::exp2i(static_cast<int>(record[format.scaleOffset() + b]) - 127);
#pragma unroll 1
            for (int h = 0; h < G::indexHeads; ++h)
            {
                const float *query = scratch.query[h];
                float partial = 0;
#pragma unroll
                for (int c = 0; c < kBlock; ++c) partial = v4qat::fmaRn(query[c], key[c], partial);
                scratch.dot[h][threadIdx.x] = v4qat::fmaRn(partial, blockScale, scratch.dot[h][threadIdx.x]);
            }
            __syncthreads();
        }
        float score = 0;
#pragma unroll 1
        for (int h = 0; h < G::indexHeads; ++h) score = v4qat::fmaRn(v4qat::reluBits(scratch.dot[h][threadIdx.x]), scratch.weight[h], score);
        if (own == i) a.scores[i] = score;
    }
}

/** @brief One selection: keep the best @c keep of @c count scores. */
struct SelectionJob
{
    const float *scores = nullptr;
    int count = 0, keep = 0;
    std::uint32_t *words = nullptr; ///< SelectionScratch::kWordsPerJob counters, zero before the first step.
    std::int32_t *output = nullptr;
};
/** @brief FP32 order as unsigned order; both zeros are equal, as in a comparison. */
__device__ __forceinline__ std::uint32_t orderedBits(float score)
{
    const std::uint32_t bits = v4qat::bitsOf(score);
    if ((bits & 0x7fffffffu) == 0) return 0x80000000u;
    return bits >> 31 ? ~bits : bits | 0x80000000u;
}
struct SelectionScratchBlock
{
    std::uint32_t bins[SelectionScratch::kBins];
    std::uint32_t greater[kWarps], equal[kWarps];
};
/** @brief Digits fixed by the first @p steps histograms, and the scores above them. Every thread computes the same. */
struct Threshold
{
    std::uint32_t bits = 0, above = 0;
};
__device__ __forceinline__ Threshold thresholdAfter(const SelectionJob &job, int steps)
{
    Threshold t;
#pragma unroll 1
    for (int step = 0; step < steps; ++step)
    {
        const std::uint32_t *bins = job.words + step * SelectionScratch::kBins;
        int bin = SelectionScratch::kBins - 1;
        while (bin > 0 && t.above + bins[bin] < static_cast<std::uint32_t>(job.keep)) t.above += bins[bin--];
        t.bits |= static_cast<std::uint32_t>(bin) << (24 - 8 * step);
    }
    return t;
}
/** @brief Zero the counters of a job; one block tile. */
__device__ __forceinline__ void clearSelection(std::uint32_t *words)
{
    for (int i = static_cast<int>(threadIdx.x); i < SelectionScratch::kWords; i += static_cast<int>(kThreads)) words[i] = 0;
}
/** @brief Run a selection; the whole grid takes part and joins between the steps. @p entry maps a score index to the stored value. */
template <class Entry> __device__ __forceinline__ void selectBest(const SelectionJob &job, SelectionScratchBlock &scratch, cooperative_groups::grid_group &grid, Entry entry)
{
    if (job.count <= job.keep)
    {
        for (unsigned i = blockIdx.x * kThreads + threadIdx.x; i < static_cast<unsigned>(job.keep); i += gridDim.x * kThreads)
            job.output[i] = static_cast<int>(i) < job.count ? entry(static_cast<int>(i)) : -1;
        return;
    }
    // Consecutive shares keep the output of a block consecutive.
    const int share = (job.count + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int first = min(job.count, static_cast<int>(blockIdx.x) * share), last = min(job.count, first + share);
#pragma unroll 1
    for (int step = 0; step < SelectionScratch::kDigits; ++step)
    {
        const std::uint32_t prefix = thresholdAfter(job, step).bits;
        const int shift = 24 - 8 * step;
        for (unsigned b = threadIdx.x; b < SelectionScratch::kBins; b += kThreads) scratch.bins[b] = 0;
        __syncthreads();
        for (int i = first + static_cast<int>(threadIdx.x); i < last; i += static_cast<int>(kThreads))
        {
            const std::uint32_t bits = orderedBits(job.scores[i]);
            if (step == 0 || (bits ^ prefix) >> (shift + 8) == 0) atomicAdd(&scratch.bins[bits >> shift & 255u], 1u);
        }
        __syncthreads();
        for (unsigned b = threadIdx.x; b < SelectionScratch::kBins; b += kThreads)
            if (scratch.bins[b]) atomicAdd(job.words + step * SelectionScratch::kBins + b, scratch.bins[b]);
        grid.sync();
    }
    const Threshold threshold = thresholdAfter(job, SelectionScratch::kDigits);
    const std::uint32_t ties = static_cast<std::uint32_t>(job.keep) - threshold.above;
    std::uint32_t *const greaterOf = job.words + SelectionScratch::kDigits * SelectionScratch::kBins, *const equalOf = greaterOf + SelectionScratch::kMaxGrid;
    // Walk the share in windows of 256 entries. Pass 0 counts, pass 1 knows what lies before the share and writes.
    std::uint32_t greaterBefore = 0, equalBefore = 0;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass)
    {
        for (int window = first; window < last; window += static_cast<int>(kThreads))
        {
            const int i = window + static_cast<int>(threadIdx.x);
            const std::uint32_t bits = i < last ? orderedBits(job.scores[i]) : 0u;
            const bool isGreater = i < last && bits > threshold.bits, isEqual = i < last && bits == threshold.bits;
            const unsigned greaterMask = __ballot_sync(kFullWarp, isGreater), equalMask = __ballot_sync(kFullWarp, isEqual);
            const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
            if (lane == 0)
            {
                scratch.greater[warp] = static_cast<std::uint32_t>(__popc(greaterMask));
                scratch.equal[warp] = static_cast<std::uint32_t>(__popc(equalMask));
            }
            __syncthreads();
            std::uint32_t greater = greaterBefore, equal = equalBefore;
#pragma unroll
            for (unsigned w = 0; w < kWarps; ++w)
            {
                if (w < warp) { greater += scratch.greater[w]; equal += scratch.equal[w]; }
                greaterBefore += scratch.greater[w];
                equalBefore += scratch.equal[w];
            }
            const unsigned before = (1u << lane) - 1u;
            greater += static_cast<std::uint32_t>(__popc(greaterMask & before));
            equal += static_cast<std::uint32_t>(__popc(equalMask & before));
            if (pass == 1 && (isGreater || (isEqual && equal < ties))) job.output[greater + min(equal, ties)] = entry(i);
            __syncthreads();
        }
        if (pass == 1) break;
        if (threadIdx.x == 0)
        {
            greaterOf[blockIdx.x] = greaterBefore;
            equalOf[blockIdx.x] = equalBefore;
        }
        grid.sync();
        std::uint32_t greater = 0, equal = 0;
        for (unsigned b = threadIdx.x & 31u; b < blockIdx.x; b += 32) { greater += greaterOf[b]; equal += equalOf[b]; }
        greaterBefore = foldWarpToAll(greater);
        equalBefore = foldWarpToAll(equal);
    }
}
/** @brief Best score of every block of entries, one per thread; the newest block always comes first. */
template <int BlockSize> __device__ __forceinline__ void blockScoresWave(const float *scores, int count, float *best)
{
    const int blocks = (count + BlockSize - 1) / BlockSize;
    for (int b = static_cast<int>(blockIdx.x * kThreads + threadIdx.x); b < blocks; b += static_cast<int>(gridDim.x * kThreads))
    {
        float top = scores[b * BlockSize];
#pragma unroll
        for (int i = 1; i < BlockSize; ++i)
            if (b * BlockSize + i < count) top = fmaxf(top, scores[b * BlockSize + i]);
        best[b] = b + 1 == blocks ? INFINITY : top;
    }
}
} // namespace llaminar2::deepseek41::cuda_grid
