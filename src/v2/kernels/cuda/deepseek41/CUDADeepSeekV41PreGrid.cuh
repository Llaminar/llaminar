/**
 * @file CUDADeepSeekV41PreGrid.cuh
 * @brief Program of the pre-attention grid: one source for four layer kinds, with and without the n-gram write, and for the head read.
 *
 * The program is a sequence of waves. In a wave every block computes its share of the wave's dense products, then its share of the
 * wave's own tiles; then the grid joins. Work of one wave never reads what the same wave writes. The dense products of all waves go
 * through one inlined loop body, which keeps the program small.
 */
#pragma once

#include "CUDADeepSeekV41Shortlist.cuh"
#include "CUDADeepSeekV41StreamPrologue.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
enum class PreWave : int
{
    Prologue,      ///< Previous FFN or embedding into the streams.
    EngramProject, ///< n-gram rows -> one key per stream and the value.
    EngramWrite,
    Read,          ///< Stream read; mixer products beside it.
    ProjectRead,   ///< Query rank, window KV, compressor and index weights; the mixer publishes.
    Normalize,     ///< Query rank row; window record; compressor latent and record.
    ProjectQuery,  ///< Query, index query, index key.
    Rotate,        ///< Query heads, index query, index record.
    Score,
    Select,        ///< Shortlist, then candidate blocks; joins between its own steps.
    Logits,
    Softmax,
    Values,
    FinishHeads,   ///< Rotate back and round.
    OutputDown,
    OutputUp,
    Count
};
inline constexpr int kPreWaves = static_cast<int>(PreWave::Count), kDensePerWave = 5;

/** @brief Launch image: the operands and the dense products by wave. */
struct PreGridImage
{
    PreGridArguments a;
    DenseTask dense[kPreWaves][kDensePerWave];
};

template <class G> struct PreScratch
{
    static constexpr int kDenseInputs = G::outputGroups * G::outputRank > G::hidden ? G::outputGroups * G::outputRank : G::hidden;
    union
    {
        DenseScratch<kDenseInputs> dense;
        ScoreScratch<G> scores;
        SelectionScratchBlock selection;
        double sums[kWarps];
        struct
        {
            float partial[kThreads];
            double sums[kWarps];
        } mix;
        double engram[3][kWarps];
        float values[kWarps][4][32];
    };
};

/** @brief Keys of one decode row: the raw window by position, then the shortlist by entry. */
template <class G> struct RowKeys
{
    int first = 0, raw = 0, count = 0;
    __device__ __forceinline__ RowKeys(const PreGridArguments &a, int position)
    {
        first = max(0, position - G::window + 1);
        raw = position + 1 - first;
        count = raw + (a.ratio ? usedSlots(a.shortlist, G::topK) : 0);
    }
};

/** @brief One latent per warp: pool the group that ends at this row, normalize it, and store its record. Keeps an open group instead. */
template <class G> __device__ __forceinline__ void compressWarp(const PreGridArguments &a, int position)
{
    const int slot = position % a.ratio, begin = position - slot, lane = static_cast<int>(threadIdx.x & 31u);
    HeadVector<G::headDim> x;
    if (slot + 1 < a.ratio)
    {
        x.load(a.compressorKVRow);
        x.store(a.carryKV + slot * G::headDim);
        x.load(a.compressorScoreRow);
        x.store(a.carryScore + slot * G::headDim);
        return;
    }
    if (a.ratio == 1) x.load(a.compressorKVRow);
    else
#pragma unroll
        for (int b = 0; b < HeadVector<G::headDim>::kBlocks; ++b)
        {
            const int c = 32 * b + lane;
            const float s0 = a.carryScore[c], s1 = a.compressorScoreRow[c], top = fmaxf(s0, s1);
            const float w0 = expRounded(__fsub_rn(s0, top)), w1 = expRounded(__fsub_rn(s1, top));
            x.v[b] = divide(__fmaf_rn(w1, a.compressorKVRow[c], __fmul_rn(w0, a.carryKV[c])), __fadd_rn(w0, w1));
        }
    x.normalize(a.normEps, a.latentGain);
    x.store(a.latent);
    x.template rotate<G::ropeDim>(a.frequencies, begin, false);
    const int entry = begin / a.ratio;
    if (entry >= a.poolRows) __trap();
    x.packCompressed(a.kvPool + static_cast<std::size_t>(entry) * CompressedKVFormat{G::headDim}.bytes());
}

/** @brief Decode the received table rows; the whole grid takes part. Rows hold whole encoded blocks, so the layer's rows form one array. */
template <class G> __device__ __forceinline__ void decodeEngramRowsWave(const PreGridArguments &a)
{
    for (unsigned i = blockIdx.x * kThreads + threadIdx.x; i < G::engramInputs; i += gridDim.x * kThreads)
        switch (a.engramTable)
        {
        case MatrixFormat::FP32: a.engramRows[i] = reinterpret_cast<const float *>(a.engramNative)[i]; break;
        case MatrixFormat::BF16: a.engramRows[i] = v4qat::decodeBF16(reinterpret_cast<const std::uint16_t *>(a.engramNative)[i]); break;
        default:
        {
            const std::byte *block = a.engramNative + i / 32 * 34;
            const float scale = __half2float(*reinterpret_cast<const __half *>(block));
            a.engramRows[i] = __fmul_rn(scale, static_cast<float>(static_cast<std::int8_t>(block[2 + i % 32])));
        }
        }
}
/** @brief `match = <h * w, key> / (|h| |key|)`, squashed to a gate for the value; one block per stream. */
template <class G> __device__ __forceinline__ void engramWriteTile(const PreGridArguments &a, unsigned stream, double (&bank)[3][kWarps])
{
    float *h = a.trunk + stream * G::hidden;
    const float *key = a.engramProjected + stream * G::hidden, *value = a.engramProjected + kStreams * G::hidden, *weight = a.engramWeight + stream * G::hidden;
    double dot = 0, own = 0, other = 0;
    for (int c = static_cast<int>(threadIdx.x); c < G::hidden; c += static_cast<int>(kThreads))
    {
        dot += static_cast<double>(__fmul_rn(h[c], weight[c])) * key[c];
        own += square(h[c]);
        other += square(key[c]);
    }
    dot = foldBlock(dot, bank[0]);
    own = foldBlock(own, bank[1]);
    other = foldBlock(other, bank[2]);
    const float scale = static_cast<float>(1.0 / sqrt(static_cast<double>(G::hidden)));
    const float match = __fmul_rn(__fmul_rn(static_cast<float>(dot), __fmul_rn(inverseRms(own, G::hidden, a.normEps), inverseRms(other, G::hidden, a.normEps))), scale);
    const float gate = sigmoid(copysignf(__fsqrt_rn(fmaxf(fabsf(match), 1e-6f)), match));
    for (int c = static_cast<int>(threadIdx.x); c < G::hidden; c += static_cast<int>(kThreads)) h[c] = __fmaf_rn(gate, value[c], h[c]);
}

/** @brief Eight keys, one per warp, against sixteen heads. */
template <class G> __device__ __forceinline__ void logitsTile(const PreGridArguments &a, const RowKeys<G> &keys, int firstKey, int firstHead)
{
    constexpr int kPerLane = G::headDim / 32;
    constexpr WindowKVFormat window{G::headDim};
    constexpr CompressedKVFormat compressed{G::headDim};
    const int key = firstKey + static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31u), base = lane * kPerLane;
    if (key >= keys.count) return;
    float k[kPerLane];
    if (key < keys.raw)
    {
        const std::uint8_t *record = a.ring + static_cast<std::size_t>((keys.first + key) % G::window) * window.bytes();
        const float scale = v4qat::exp2i(static_cast<int>(record[window.scaleOffset() + base / WindowKVFormat::kBlock]) - 127);
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) k[i] = v4qat::mulRn(v4qat::decodeE4M3(record[base + i]), scale);
    }
    else
    {
        const std::uint8_t *record = a.kvPool + static_cast<std::size_t>(a.shortlist[key - keys.raw]) * compressed.bytes();
        const float scale = v4qat::decodeE4M3(record[compressed.scaleOffset() + base / CompressedKVFormat::kBlock]);
#pragma unroll
        for (int i = 0; i < kPerLane; ++i)
            k[i] = v4qat::mulRn(v4qat::decodeE2M1(static_cast<std::uint8_t>(record[(base + i) / 2] >> (base + i) % 2 * 4 & 15)), scale);
    }
    const float scale = divide(1.0f, __fsqrt_rn(static_cast<float>(G::headDim)));
#pragma unroll 1
    for (int h = firstHead; h < min(firstHead + 16, G::heads); ++h)
    {
        const float *query = a.query + h * G::headDim + base;
        float sum = 0;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) sum = __fmaf_rn(query[i], k[i], sum);
        sum = foldWarp(sum);
        if (lane == 0) a.attentionWeights[h * (G::window + G::topK) + key] = __fmul_rn(sum, scale);
    }
}
/** @brief Softmax of one head over its keys and its zero-valued sink; one block. */
template <class G> __device__ __forceinline__ void softmaxTile(const PreGridArguments &a, int count, int head, double (&bank)[kWarps])
{
    float *weights = a.attentionWeights + head * (G::window + G::topK);
    const float sink = a.sinks[head];
    float top = sink;
    for (int k = static_cast<int>(threadIdx.x); k < count; k += static_cast<int>(kThreads)) top = fmaxf(top, weights[k]);
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) top = fmaxf(top, __shfl_down_sync(kFullWarp, top, stride));
    if ((threadIdx.x & 31u) == 0) bank[threadIdx.x >> 5] = top;
    __syncthreads();
    top = static_cast<float>(bank[0]);
#pragma unroll
    for (unsigned w = 1; w < kWarps; ++w) top = fmaxf(top, static_cast<float>(bank[w]));
    __syncthreads();
    double sum = 0;
    for (int k = static_cast<int>(threadIdx.x); k < count; k += static_cast<int>(kThreads))
    {
        weights[k] = expRounded(__fsub_rn(weights[k], top));
        sum += weights[k];
    }
    const double denominator = foldBlock(sum, bank) + static_cast<double>(expRounded(__fsub_rn(sink, top)));
    for (int k = static_cast<int>(threadIdx.x); k < count; k += static_cast<int>(kThreads)) weights[k] = static_cast<float>(weights[k] / denominator);
}
/** @brief Weighted values of 32 channels for four heads. Warp w sums the w-th eighth of the keys; warp 0 folds the eighths in order. */
template <class G> __device__ __forceinline__ void valuesTile(const PreGridArguments &a, const RowKeys<G> &keys, int channels, int firstHead, float (&partial)[kWarps][4][32])
{
    constexpr WindowKVFormat window{G::headDim};
    constexpr CompressedKVFormat compressed{G::headDim};
    const int warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31u), c = 32 * channels + lane;
    const int share = (keys.count + static_cast<int>(kWarps) - 1) / static_cast<int>(kWarps), last = min(keys.count, (warp + 1) * share);
    float sum[4] = {};
#pragma unroll 1
    for (int key = warp * share; key < last; ++key)
    {
        float value;
        if (key < keys.raw)
        {
            const std::uint8_t *record = a.ring + static_cast<std::size_t>((keys.first + key) % G::window) * window.bytes();
            value = v4qat::mulRn(v4qat::decodeE4M3(record[c]), v4qat::exp2i(static_cast<int>(record[window.scaleOffset() + channels]) - 127));
        }
        else
        {
            const std::uint8_t *record = a.kvPool + static_cast<std::size_t>(a.shortlist[key - keys.raw]) * compressed.bytes();
            value = v4qat::mulRn(v4qat::decodeE2M1(static_cast<std::uint8_t>(record[c / 2] >> c % 2 * 4 & 15)),
                                 v4qat::decodeE4M3(record[compressed.scaleOffset() + c / CompressedKVFormat::kBlock]));
        }
#pragma unroll
        for (int h = 0; h < 4; ++h)
            sum[h] = __fmaf_rn(a.attentionWeights[(firstHead + h) * (G::window + G::topK) + key], value, sum[h]);
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) partial[warp][h][lane] = sum[h];
    __syncthreads();
    if (warp == 0)
#pragma unroll
        for (int h = 0; h < 4; ++h)
        {
            float total = partial[0][h][lane];
#pragma unroll
            for (unsigned w = 1; w < kWarps; ++w) total = __fadd_rn(total, partial[w][h][lane]);
            a.attended[(firstHead + h) * G::headDim + c] = total;
        }
    __syncthreads();
}

template <class G, PreGridKind Kind, bool Engram>
__global__ __launch_bounds__(kThreads, 2) void deepSeekV41PreGrid(const __grid_constant__ PreGridImage image)
{
    constexpr bool kHead = Kind == PreGridKind::Head, kOwns = Kind == PreGridKind::Source, kSelects = kOwns || Kind == PreGridKind::Select;
    const PreGridArguments &a = image.a;
    __shared__ PreScratch<G> scratch;
    auto grid = cooperative_groups::this_grid();
    const int position = decodePosition(a.extents);
    const unsigned warp = threadIdx.x >> 5;
    const auto runs = [](PreWave wave) {
        if (wave == PreWave::EngramProject || wave == PreWave::EngramWrite) return Engram;
        if (wave == PreWave::Score || wave == PreWave::Select) return kSelects;
        return !kHead || wave <= PreWave::Read;
    };
#pragma unroll 1
    for (int index = 0; index < kPreWaves; ++index)
    {
        const auto wave = static_cast<PreWave>(index);
        if (!runs(wave)) continue;
        if constexpr (!kHead) denseWave(image.dense[index], scratch.dense);
        switch (wave)
        {
        case PreWave::Prologue:
            streamPrologueWave<G>(a.prologue, a.trunk, a.mixer.pre);
            if constexpr (Engram) decodeEngramRowsWave<G>(a);
            if constexpr (kSelects)
                if (blockIdx.x == 0) clearSelection(a.selection);
            break;
        case PreWave::EngramWrite:
            if constexpr (Engram)
                forBlockTiles(kStreams, [&](unsigned stream) { engramWriteTile<G>(a, stream, scratch.engram); });
            break;
        case PreWave::Read:
            forBlockTiles(kHead ? 1 : 1 + kMixTiles, [&](unsigned tile) {
                if (tile == 0) readStreamsTile<G::hidden>(a.trunk, a.mixer.pre, a.normGain, a.normEps, a.normalized, scratch.sums);
                else mixProductTile<G::hidden>(a.mixer, a.trunk, a.normEps, tile - 1, scratch.mix.partial, scratch.mix.sums);
            });
            break;
        case PreWave::ProjectRead:
            if constexpr (!kHead)
                if (blockIdx.x == 0 && warp == 0) mixPublishWarp(a.mixer, a.hcEps, a.sinkhornIters);
            break;
        case PreWave::Normalize:
            if constexpr (!kHead)
                if (blockIdx.x == 0)
                {
                    if (warp == 0)
                    {
                        // The row is too long for the registers of one warp, so it is read twice.
                        double sum = 0;
                        for (int c = static_cast<int>(threadIdx.x); c < G::queryRank; c += 32) sum += square(a.queryLow[c]);
                        const float inverse = inverseRms(foldWarpToAll(sum), G::queryRank, a.normEps);
                        for (int c = static_cast<int>(threadIdx.x); c < G::queryRank; c += 32)
                            a.queryLow[c] = __fmul_rn(__fmul_rn(a.queryLow[c], inverse), a.queryGain[c]);
                    }
                    if (warp == 1)
                    {
                        // The slot of this row held the row that just left the window.
                        HeadVector<G::headDim> kv;
                        kv.load(a.kv);
                        kv.normalize(a.normEps, a.kvGain);
                        kv.template rotate<G::ropeDim>(a.frequencies, position, false);
                        // As on the CPU the record is made from the rounded values. When a block's largest value was rounded down to a
                        // power-of-two step, its scale halves; the values are the same, the bytes only this way.
                        kv.roundWindow(nullptr);
                        kv.roundWindow(a.ring + static_cast<std::size_t>(position % G::window) * WindowKVFormat{G::headDim}.bytes());
                        kv.store(a.kv);
                    }
                    if constexpr (kOwns)
                        if (warp == 2) compressWarp<G>(a, position);
                }
            break;
        case PreWave::Rotate:
            if constexpr (!kHead)
            {
                constexpr int kIndexHeads = kSelects ? G::indexHeads : 0, kIndexKeys = kOwns ? 1 : 0, kWork = G::heads + kIndexHeads + kIndexKeys;
                for (int item = static_cast<int>(blockIdx.x * kWarps + warp); item < kWork; item += static_cast<int>(gridDim.x * kWarps))
                    if (item < G::heads)
                    {
                        // Only the rotary tail changes.
                        HeadVector<G::headDim> q;
                        q.load(a.query + item * G::headDim);
                        q.template rotate<G::ropeDim>(a.frequencies, position, false);
                        q.store(a.query + item * G::headDim);
                    }
                    else if constexpr (kSelects)
                    {
                        HeadVector<G::indexDim> x;
                        if (item < G::heads + kIndexHeads)
                        {
                            float *row = a.indexQueryRow + (item - G::heads) * G::indexDim;
                            x.load(row);
                            x.template rotate<G::ropeDim>(a.frequencies, position, false);
                            x.roundIndex(nullptr);
                            x.store(row);
                        }
                        else if constexpr (kOwns)
                            if ((position + 1) % a.ratio == 0)
                            {
                                const int begin = position + 1 - a.ratio;
                                x.load(a.indexKeyRow);
                                x.normalize(a.normEps, a.indexKeyGain);
                                x.template rotate<G::ropeDim>(a.frequencies, begin, false);
                                x.roundIndex(a.indexPool + static_cast<std::size_t>(begin / a.ratio) * IndexKeyFormat{G::indexDim}.bytes());
                            }
                    }
            }
            break;
        case PreWave::Score:
            if constexpr (kSelects) scoreWave<G>(a, scoredEntries<G>(a, position), scratch.scores);
            break;
        case PreWave::Select:
            if constexpr (kSelects)
            {
                const auto entries = scoredEntries<G>(a, position);
                const int jobs = a.candidateUse == CandidateUse::Publish ? 2 : 1;
                if (jobs == 2)
                {
                    blockScoresWave<G::candidateBlockSize>(a.scores, entries.count, a.blockScores);
                    grid.sync();
                }
#pragma unroll 1
                for (int j = 0; j < jobs; ++j)
                {
                    const SelectionJob job = j == 0 ? SelectionJob{a.scores, entries.count, G::topK, a.selection, a.shortlist}
                                                    : SelectionJob{a.blockScores, (entries.count + G::candidateBlockSize - 1) / G::candidateBlockSize, G::candidateBlocks,
                                                                   a.selection + SelectionScratch::kWordsPerJob, a.candidates};
                    selectBest(job, scratch.selection, grid, [&](int i) { return j == 0 ? entries.entry(i) : i; });
                }
            }
            break;
        case PreWave::Logits:
            if constexpr (!kHead)
            {
                const RowKeys<G> keys(a, position);
                constexpr int kHeadGroups = (G::heads + 15) / 16;
                const unsigned groups = static_cast<unsigned>(keys.count + static_cast<int>(kWarps) - 1) / kWarps;
                forBlockTiles(groups * kHeadGroups, [&](unsigned tile) { logitsTile<G>(a, keys, static_cast<int>(tile / kHeadGroups * kWarps), static_cast<int>(tile % kHeadGroups * 16)); });
            }
            break;
        case PreWave::Softmax:
            if constexpr (!kHead)
            {
                const RowKeys<G> keys(a, position);
                forBlockTiles(G::heads, [&](unsigned head) { softmaxTile<G>(a, keys.count, static_cast<int>(head), scratch.sums); });
            }
            break;
        case PreWave::Values:
            if constexpr (!kHead)
            {
                const RowKeys<G> keys(a, position);
                constexpr unsigned kChannelGroups = G::headDim / 32;
                static_assert(G::heads % 4 == 0);
                forBlockTiles(kChannelGroups * G::heads / 4, [&](unsigned tile) {
                    valuesTile<G>(a, keys, static_cast<int>(tile % kChannelGroups), static_cast<int>(tile / kChannelGroups * 4), scratch.values);
                });
            }
            break;
        case PreWave::FinishHeads:
            if constexpr (!kHead)
                for (int head = static_cast<int>(blockIdx.x * kWarps + warp); head < G::heads; head += static_cast<int>(gridDim.x * kWarps))
                {
                    HeadVector<G::headDim> x;
                    x.load(a.attended + head * G::headDim);
                    x.template rotate<G::ropeDim>(a.frequencies, position, true);
                    x.roundWindow(nullptr);
                    x.store(a.attended + head * G::headDim);
                }
            break;
        default: break;
        }
        grid.sync();
    }
}
} // namespace llaminar2::deepseek41::cuda_grid
