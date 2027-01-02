/**
 * @file CUDADeepSeekV41Shortlist.cuh
 * @brief Index scores and the exact best-of selection inside a cooperative DeepSeek-V4.1 grid.
 *
 * Order: higher score, then lower entry. A radix descent over the ordered score bits finds the threshold with integer counters only,
 * then every block writes its share of the result in ascending order. The result does not depend on the grid.
 */
#pragma once

#include "CUDADeepSeekV41IntegerDot.cuh"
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
template <class G> __device__ __forceinline__ ScoredEntries scoredEntries(const PreGridArguments &a, int position, int row)
{
    const int visible = (position + 1) / a.ratio;
    if (visible > a.poolRows) __trap();
    if (a.candidateUse != CandidateUse::Restrict) return {nullptr, 1, visible};
    const std::int32_t *const kept = atRow(a.candidates, row, G::candidateBlocks);
    const int blocks = usedSlots(kept, G::candidateBlocks);
    if (blocks == 0) return {kept, G::candidateBlockSize, 0};
    const int newest = visible - kept[blocks - 1] * G::candidateBlockSize;
    return {kept, G::candidateBlockSize, (blocks - 1) * G::candidateBlockSize + min(G::candidateBlockSize, newest)};
}
/** @brief Most entries that a row up to @p position scores. */
template <class G> __device__ __forceinline__ int mostEntries(const PreGridArguments &a, int position)
{
    const int visible = (position + 1) / a.ratio;
    return a.candidateUse == CandidateUse::Restrict ? min(visible, G::candidateBlocks * G::candidateBlockSize) : visible;
}

/** @brief Queries and head weights of the row, shared by the 256 entries of a tile. */
template <class G> struct ScoreScratch
{
    float query[G::indexHeads][IndexKeyFormat::kBlock]; ///< One block of channels at a time.
    float weight[G::indexHeads];
    float dot[G::indexHeads][kThreads]; ///< One chain per head and entry.
    std::uint32_t codes[IndexKeyFormat::kBlock / 8][kThreads]; ///< Packed key block of every entry.
};
/** @brief Copy the head weights of one row; one block. */
template <class G> __device__ __forceinline__ void loadScoreWeights(const PreGridArguments &a, int row, ScoreScratch<G> &scratch)
{
    const float scale = divide(1.0f, __fsqrt_rn(static_cast<float>(G::indexHeads * G::indexDim))), *const weights = atRow(a.indexWeightRow, row, G::indexHeads);
    __syncthreads(); // The previous tile of this block has left the shared memory.
    for (int h = static_cast<int>(threadIdx.x); h < G::indexHeads; h += static_cast<int>(kThreads)) scratch.weight[h] = v4qat::mulRn(weights[h], scale);
    __syncthreads();
}
/** @brief Tiles of @p entries scores. */
__device__ __forceinline__ int scoreTiles(int entries) { return (entries + static_cast<int>(kThreads) - 1) / static_cast<int>(kThreads); }
/** @brief One entry per thread: `sum over heads of relu(q . k) * (w * scale)` with the serial chains of the CPU, so equal inputs give equal bits. */
template <class G> __device__ __forceinline__ void scoreTile(const PreGridArguments &a, const ScoredEntries &entries, int row, int tile, float *scores, ScoreScratch<G> &scratch)
{
    const unsigned thread = freshThread();
    constexpr int kBlock = IndexKeyFormat::kBlock, kBlocks = G::indexDim / kBlock;
    constexpr IndexKeyFormat format{G::indexDim};
    const float *const queries = atRow(a.indexQueryRow, row, G::indexHeads * G::indexDim);
    // Threads behind the last entry repeat it and store nothing; the block joins once per channel block.
    const int own = tile * static_cast<int>(kThreads) + static_cast<int>(thread), i = min(own, entries.count - 1);
    const std::uint8_t *record = a.indexPool + static_cast<std::size_t>(entries.entry(i)) * format.bytes();
#pragma unroll 1
    for (int h = 0; h < G::indexHeads; ++h) scratch.dot[h][thread] = 0;
#pragma unroll 1
    for (int b = 0; b < kBlocks; ++b)
    {
        for (int q = static_cast<int>(thread); q < G::indexHeads * kBlock; q += static_cast<int>(kThreads))
            scratch.query[q / kBlock][q % kBlock] = queries[q / kBlock * G::indexDim + b * kBlock + q % kBlock];
        __syncthreads();
        // The key stays packed; decoded, it would take half of the registers through the loop over the heads.
        const auto *words = reinterpret_cast<const std::uint32_t *>(record + b * kBlock / 2);
#pragma unroll
        for (int w = 0; w < kBlock / 8; ++w) scratch.codes[w][thread] = words[w];
        const float blockScale = v4qat::exp2i(static_cast<int>(record[format.scaleOffset() + b]) - 127);
#pragma unroll 1
        for (int h = 0; h < G::indexHeads; ++h)
        {
            const float *query = scratch.query[h];
            float partial = 0;
#pragma unroll
            for (int w = 0; w < kBlock / 8; ++w)
            {
                const std::uint32_t codes = scratch.codes[w][thread];
#pragma unroll
                for (int n = 0; n < 8; ++n) partial = v4qat::fmaRn(query[8 * w + n], v4qat::decodeE2M1(static_cast<std::uint8_t>(codes >> 4 * n & 15u)), partial);
            }
            scratch.dot[h][thread] = v4qat::fmaRn(partial, blockScale, scratch.dot[h][thread]);
        }
        __syncthreads();
    }
    float score = 0;
#pragma unroll 1
    for (int h = 0; h < G::indexHeads; ++h) score = v4qat::fmaRn(v4qat::reluBits(scratch.dot[h][thread]), scratch.weight[h], score);
    if (own == i) scores[i] = score;
}
/** @brief The queries of a decode step, and one dot product per head and entry. */
template <class G> struct ScoreRowScratch
{
    float query[G::indexDim][G::indexHeads];
    float weight[G::indexHeads];
    float dot[kWarps][G::indexHeads];
};
/**
 * @brief Score the entries of the single row of a decode step with the whole grid, in the order of scoreTile().
 * @details A warp computes one entry with a lane per head. The chains of a head and those of its channel blocks are independent, so a pool
 * of some thousand entries keeps every block busy, where a thread per entry leaves most of the grid without work.
 */
template <class G> __device__ __forceinline__ void scoreWave(const PreGridArguments &a, const ScoredEntries &entries, ScoreRowScratch<G> &scratch)
{
    static_assert(G::indexHeads <= 32);
    constexpr int kBlock = IndexKeyFormat::kBlock, kBlocks = G::indexDim / kBlock;
    constexpr IndexKeyFormat format{G::indexDim};
    if (static_cast<int>(blockIdx.x * kWarps) >= entries.count) return;
    const unsigned thread = freshThread();
    const int head = static_cast<int>(thread & 31u), warp = static_cast<int>(thread >> 5);
    const float scale = divide(1.0f, __fsqrt_rn(static_cast<float>(G::indexHeads * G::indexDim)));
    for (int q = static_cast<int>(thread); q < G::indexHeads * G::indexDim; q += static_cast<int>(kThreads)) scratch.query[q % G::indexDim][q / G::indexDim] = a.indexQueryRow[q];
    for (int h = static_cast<int>(thread); h < G::indexHeads; h += static_cast<int>(kThreads)) scratch.weight[h] = v4qat::mulRn(a.indexWeightRow[h], scale);
    __syncthreads();
#pragma unroll 1
    for (int i = static_cast<int>(blockIdx.x * kWarps) + warp; i < entries.count; i += static_cast<int>(gridDim.x * kWarps))
    {
        const std::uint8_t *const record = a.indexPool + static_cast<std::size_t>(entries.entry(i)) * format.bytes();
        std::uint32_t codes[kBlocks][kBlock / 8];
        float blockScale[kBlocks];
#pragma unroll
        for (int b = 0; b < kBlocks; ++b)
        {
#pragma unroll
            for (int w = 0; w < kBlock / 8; ++w) codes[b][w] = reinterpret_cast<const std::uint32_t *>(record + b * kBlock / 2)[w];
            blockScale[b] = v4qat::exp2i(static_cast<int>(record[format.scaleOffset() + b]) - 127);
        }
        if (head < G::indexHeads)
        {
            float dot = 0;
#pragma unroll
            for (int b = 0; b < kBlocks; ++b)
            {
                float partial = 0;
#pragma unroll
                for (int w = 0; w < kBlock / 8; ++w)
#pragma unroll
                    for (int n = 0; n < 8; ++n)
                        partial = v4qat::fmaRn(scratch.query[b * kBlock + 8 * w + n][head], v4qat::decodeE2M1(static_cast<std::uint8_t>(codes[b][w] >> 4 * n & 15u)), partial);
                dot = v4qat::fmaRn(partial, blockScale[b], dot);
            }
            scratch.dot[warp][head] = v4qat::reluBits(dot);
        }
        __syncwarp();
        if (head == 0)
        {
            float score = 0;
#pragma unroll 8
            for (int h = 0; h < G::indexHeads; ++h) score = v4qat::fmaRn(scratch.dot[warp][h], scratch.weight[h], score);
            a.scores[i] = score;
        }
        __syncwarp();
    }
}

/** @brief Shared memory of a tile of 16 rows and 128 entries. */
template <class G> struct alignas(16) ScoreBlockScratch
{
    static constexpr int kRows = 16, kEntries = 128, kBlocks = G::indexDim / IndexKeyFormat::kBlock, kHeads = 8; ///< Heads whose queries are held at once.
    std::uint32_t keys[kBlocks][kEntries * 8];
    float keyScales[kBlocks][kEntries];
    std::uint32_t queries[kHeads][kBlocks][kRows * 8];
    float queryScales[kHeads][kBlocks][kRows];
    float weights[kRows][kHeads];
};
/**
 * @brief Scores of sixteen rows for 128 adjacent entries that all rows score; one block.
 * @details The chains of scoreTile. A block of 32 products is a sum of at most 13 bits times a power of two, so the tensor cores give it
 * exactly; everything after it has the same operations in the same order.
 * @param rows At most sixteen rows. @param visible `visible(row)` is the number of entries of a row. @param scoresOf Address of a row's scores.
 */
template <class G, class Visible, class ScoresOf>
__device__ __forceinline__ void scoreBlockTile(const PreGridArguments &a, const RowRange &rows, int firstEntry, int entries, ScoreBlockScratch<G> &scratch, Visible visible, ScoresOf scoresOf)
{
    namespace team = ::llaminar2::cuda::moe::routed_imma_team;
    using Scratch = ScoreBlockScratch<G>;
    constexpr int kBlock = IndexKeyFormat::kBlock, kBlocks = Scratch::kBlocks, kColumns = Scratch::kEntries / static_cast<int>(kWarps) / 8;
    constexpr IndexKeyFormat format{G::indexDim};
    const int thread = static_cast<int>(freshThread()), lane = thread % 32, warp = thread / 32;
    __syncthreads();
    // Twice the E2M1 value as a byte: 0, 1, 2, 3, 4, 6, 8, 12 and their negatives.
#pragma unroll 1
    for (int item = thread; item < Scratch::kEntries * kBlocks * 4; item += static_cast<int>(kThreads))
    {
        const int entry = min(firstEntry + item / (kBlocks * 4), entries - 1), b = item / 4 % kBlocks, word = item % 4;
        const std::uint8_t *record = a.indexPool + static_cast<std::size_t>(entry) * format.bytes();
        const std::uint32_t codes = reinterpret_cast<const std::uint32_t *>(record)[(b * kBlock / 2) / 4 + word];
        std::uint32_t bytes[2] = {};
#pragma unroll
        for (int n = 0; n < 8; ++n)
        {
            const int code = static_cast<int>(codes >> 4 * n & 15u), m = code & 7, magnitude = m < 4 ? m : (4 + 2 * (m & 1)) << ((m >> 1) - 2);
            bytes[n / 4] |= static_cast<std::uint32_t>((code & 8 ? -magnitude : magnitude) & 255) << 8 * (n % 4);
        }
        const int column = item / (kBlocks * 4);
        scratch.keys[b][team::swizzled(column, 2 * word)] = bytes[0];
        scratch.keys[b][team::swizzled(column, 2 * word + 1)] = bytes[1];
        if (word == 0) scratch.keyScales[b][column] = v4qat::exp2i(static_cast<int>(record[format.scaleOffset() + b]) - 127);
    }
    __syncthreads();
    std::uint32_t key[kBlocks][kColumns][2];
#pragma unroll
    for (int b = 0; b < kBlocks; ++b)
#pragma unroll
        for (int j = 0; j < kColumns; ++j) team::readB(key[b][j], scratch.keys[b] + (warp * kColumns + j) * 64, lane);
    float score[kColumns][4] = {};
    const int row0 = lane / 4, column0 = warp * kColumns * 8 + 2 * (lane % 4);
    const float headScale = divide(1.0f, __fsqrt_rn(static_cast<float>(G::indexHeads * G::indexDim)));
#pragma unroll 1
    for (int base = 0; base < G::indexHeads; base += Scratch::kHeads)
    {
        const int heads = min(Scratch::kHeads, G::indexHeads - base);
        __syncthreads();
#pragma unroll 1
        for (int packet = warp; packet < rows.count * heads * kBlocks; packet += static_cast<int>(kWarps))
        {
            const int b = packet % kBlocks, h = packet / kBlocks % heads, r = packet / kBlocks / heads;
            const float q = atRow(a.indexQueryRow, rows.first + r, G::indexHeads * G::indexDim)[(base + h) * G::indexDim + b * kBlock + lane];
            float top = fabsf(q);
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) top = fmaxf(top, __shfl_xor_sync(kFullWarp, top, mask));
            // The values are rounded already, so this exponent represents them exactly, also when it is one below that of their record.
            const int k = v4qat::fp4ScaleExponent(top), code = static_cast<int>(v4qat::mulRn(2.0f, v4qat::mulRn(q, v4qat::exp2i(-k))));
            reinterpret_cast<std::int8_t *>(scratch.queries[h][b])[team::swizzled(r, lane / 4) * 4 + lane % 4] = static_cast<std::int8_t>(code);
            // Both operands are doubled.
            if (lane == 0) scratch.queryScales[h][b][r] = v4qat::mulRn(0.25f, v4qat::exp2i(k));
        }
        for (int i = thread; i < rows.count * heads; i += static_cast<int>(kThreads))
            scratch.weights[i / heads][i % heads] = v4qat::mulRn(atRow(a.indexWeightRow, rows.first + i / heads, G::indexHeads)[base + i % heads], headScale);
        __syncthreads();
#pragma unroll 1
        for (int h = 0; h < heads; ++h)
        {
            float dot[kColumns][4] = {};
#pragma unroll
            for (int b = 0; b < kBlocks; ++b)
            {
                std::uint32_t x[4];
                team::readA(x, scratch.queries[h][b], lane);
                const float scale0 = scratch.queryScales[h][b][row0], scale1 = scratch.queryScales[h][b][row0 + 8];
#pragma unroll
                for (int j = 0; j < kColumns; ++j)
                {
                    std::int32_t d[4];
                    multiplyBiased(d, x, key[b][j][0], key[b][j][1]);
                    const float key0 = scratch.keyScales[b][column0 + 8 * j], key1 = scratch.keyScales[b][column0 + 8 * j + 1];
#pragma unroll
                    for (int e = 0; e < 4; ++e) dot[j][e] = v4qat::fmaRn(v4qat::mulRn(unbiased(d[e]), e / 2 ? scale1 : scale0), e % 2 ? key1 : key0, dot[j][e]);
                }
            }
            const float weight0 = scratch.weights[row0][h], weight1 = scratch.weights[row0 + 8][h];
#pragma unroll
            for (int j = 0; j < kColumns; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) score[j][e] = v4qat::fmaRn(v4qat::reluBits(dot[j][e]), e / 2 ? weight1 : weight0, score[j][e]);
        }
    }
#pragma unroll
    for (int j = 0; j < kColumns; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            const int r = row0 + e / 2 * 8, entry = firstEntry + column0 + 8 * j + e % 2;
            if (r < rows.count && entry < visible(rows.first + r)) scoresOf(rows.first + r)[entry] = score[j][e];
        }
    __syncthreads();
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
/** @brief Digits fixed by the first histograms, and the number of scores above them. Every thread computes the same. */
struct Threshold
{
    std::uint32_t bits = 0, above = 0;
    /** @brief Fix digit @p step from the histogram of the scores that share the digits before it. */
    __device__ __forceinline__ void refine(const std::uint32_t *bins, int step, int keep)
    {
        int bin = SelectionScratch::kBins - 1;
        while (bin > 0 && above + bins[bin] < static_cast<std::uint32_t>(keep)) above += bins[bin--];
        bits |= static_cast<std::uint32_t>(bin) << (24 - 8 * step);
    }
};
/** @brief Zero the counters of a job; one block tile. */
__device__ __forceinline__ void clearSelection(std::uint32_t *words)
{
    for (int i = static_cast<int>(threadIdx.x); i < SelectionScratch::kWords; i += static_cast<int>(kThreads)) words[i] = 0;
}
/** @brief Count digit @p step of the scores [first, last) that share the digits before it, into the shared bins; one block. */
__device__ __forceinline__ void countDigits(const SelectionJob &job, int step, std::uint32_t prefix, int first, int last, SelectionScratchBlock &scratch)
{
    const int shift = 24 - 8 * step;
    for (unsigned b = threadIdx.x; b < SelectionScratch::kBins; b += kThreads) scratch.bins[b] = 0;
    __syncthreads();
#pragma unroll 1
    for (int i = first + static_cast<int>(freshThread()); i < last; i += static_cast<int>(kThreads))
    {
        const std::uint32_t bits = orderedBits(job.scores[i]);
        if (step == 0 || (bits ^ prefix) >> (shift + 8) == 0) atomicAdd(&scratch.bins[bits >> shift & 255u], 1u);
    }
    __syncthreads();
}
/** @brief How many scores passed: above the threshold and equal to it. */
struct Passed
{
    std::uint32_t greater = 0, equal = 0;
};
/**
 * @brief Walk the scores [first, last) in windows of 256; one block.
 * @param before What passed before the share. @param write Store the kept entries at their places, or count only.
 * @return What passed up to the end of the share.
 */
template <class Entry>
__device__ __forceinline__ Passed walkScores(const SelectionJob &job, const Threshold &threshold, int first, int last, Passed before, bool write, SelectionScratchBlock &scratch,
                                             Entry entry)
{
    const std::uint32_t ties = static_cast<std::uint32_t>(job.keep) - threshold.above;
    const unsigned thread = freshThread(), lane = thread & 31u, warp = thread >> 5, earlier = (1u << lane) - 1u;
#pragma unroll 1
    for (int window = first; window < last; window += static_cast<int>(kThreads))
    {
        const int i = window + static_cast<int>(thread);
        const std::uint32_t bits = i < last ? orderedBits(job.scores[i]) : 0u;
        const bool isGreater = i < last && bits > threshold.bits, isEqual = i < last && bits == threshold.bits;
        const unsigned greaterMask = __ballot_sync(kFullWarp, isGreater), equalMask = __ballot_sync(kFullWarp, isEqual);
        if (lane == 0)
        {
            scratch.greater[warp] = static_cast<std::uint32_t>(__popc(greaterMask));
            scratch.equal[warp] = static_cast<std::uint32_t>(__popc(equalMask));
        }
        __syncthreads();
        std::uint32_t greater = before.greater, equal = before.equal;
#pragma unroll
        for (unsigned w = 0; w < kWarps; ++w)
        {
            if (w < warp) { greater += scratch.greater[w]; equal += scratch.equal[w]; }
            before.greater += scratch.greater[w];
            before.equal += scratch.equal[w];
        }
        greater += static_cast<std::uint32_t>(__popc(greaterMask & earlier));
        equal += static_cast<std::uint32_t>(__popc(equalMask & earlier));
        if (write && (isGreater || (isEqual && equal < ties))) job.output[greater + min(equal, ties)] = entry(i);
        __syncthreads();
    }
    return before;
}
/** @brief Run a selection with one block; the counters of the job are not used. */
template <class Entry> __device__ __forceinline__ void selectBestTile(const SelectionJob &job, SelectionScratchBlock &scratch, Entry entry)
{
    if (job.count <= job.keep)
    {
#pragma unroll 1
        for (int i = static_cast<int>(freshThread()); i < job.keep; i += static_cast<int>(kThreads)) job.output[i] = i < job.count ? entry(i) : -1;
        return;
    }
    __syncthreads();
    Threshold threshold;
#pragma unroll 1
    for (int step = 0; step < SelectionScratch::kDigits; ++step)
    {
        countDigits(job, step, threshold.bits, 0, job.count, scratch);
        threshold.refine(scratch.bins, step, job.keep);
        __syncthreads();
    }
    (void)walkScores(job, threshold, 0, job.count, {}, true, scratch, entry);
}
/** @brief Run a selection; the whole grid takes part and joins between the steps. @p entry maps a score index to the stored value. */
template <class Entry> __device__ __forceinline__ void selectBest(const SelectionJob &job, SelectionScratchBlock &scratch, cooperative_groups::grid_group &grid, Entry entry)
{
    if (job.count <= job.keep)
    {
#pragma unroll 1
        for (unsigned i = blockIdx.x * kThreads + freshThread(); i < static_cast<unsigned>(job.keep); i += gridDim.x * kThreads)
            job.output[i] = static_cast<int>(i) < job.count ? entry(static_cast<int>(i)) : -1;
        return;
    }
    Threshold threshold;
    // Consecutive shares keep the output of a block consecutive.
    const int share = (job.count + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int first = min(job.count, static_cast<int>(blockIdx.x) * share), last = min(job.count, first + share);
#pragma unroll 1
    for (int step = 0; step < SelectionScratch::kDigits; ++step)
    {
        countDigits(job, step, threshold.bits, first, last, scratch);
        std::uint32_t *const sums = job.words + step * SelectionScratch::kBins;
#pragma unroll 1
        for (unsigned b = freshThread(); b < SelectionScratch::kBins; b += kThreads)
            if (scratch.bins[b]) atomicAdd(sums + b, scratch.bins[b]);
        grid.sync();
        // The search visits the counters one after the other, so they come into shared memory at once.
#pragma unroll 1
        for (unsigned b = freshThread(); b < SelectionScratch::kBins; b += kThreads) scratch.bins[b] = sums[b];
        __syncthreads();
        threshold.refine(scratch.bins, step, job.keep);
        __syncthreads();
    }
    std::uint32_t *const greaterOf = job.words + SelectionScratch::kDigits * SelectionScratch::kBins, *const equalOf = greaterOf + SelectionScratch::kMaxGrid;
    // The first walk counts; the second knows what lies before the share and writes.
    const Passed own = walkScores(job, threshold, first, last, {}, false, scratch, entry);
    if (threadIdx.x == 0)
    {
        greaterOf[blockIdx.x] = own.greater;
        equalOf[blockIdx.x] = own.equal;
    }
    grid.sync();
    Passed before;
#pragma unroll 1
    for (unsigned b = freshThread() & 31u; b < blockIdx.x; b += 32) { before.greater += greaterOf[b]; before.equal += equalOf[b]; }
    before.greater = foldWarpToAll(before.greater);
    before.equal = foldWarpToAll(before.equal);
    (void)walkScores(job, threshold, first, last, before, true, scratch, entry);
}
/** @brief Best score of block @p b of the entries; the newest block always comes first. */
template <int BlockSize> __device__ __forceinline__ float blockScore(const float *scores, int count, int b)
{
    if ((b + 1) * BlockSize >= count) return INFINITY;
    float top = scores[b * BlockSize];
#pragma unroll
    for (int i = 1; i < BlockSize; ++i) top = fmaxf(top, scores[b * BlockSize + i]);
    return top;
}
} // namespace llaminar2::deepseek41::cuda_grid
