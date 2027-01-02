/**
 * @file CUDADeepSeekV41PreGrid.cuh
 * @brief Program of the pre-attention grid: one source for four layer kinds, with and without the n-gram write, and for the head read.
 *
 * The program is a sequence of waves. In a wave every block computes its share of the wave's dense products, then its share of the
 * wave's own tiles; then the grid joins. Work of one wave never reads what the same wave writes. The dense products of all waves go
 * through one inlined loop body, which keeps the program small.
 */
#pragma once

#include "CUDADeepSeekV41GridClock.cuh"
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
    Score,         ///< A chunk scores and selects here, some rows at a time.
    Select,        ///< Shortlist, then candidate blocks; joins between its own steps.
    Logits,        ///< A chunk attends here, some rows at a time.
    Softmax,
    Values,
    FinishHeads,   ///< Rotate back and round; a chunk stores its window records.
    OutputDown,
    OutputUp,
    Send,          ///< This card's part of the attention output goes to the other card.
    Count
};
inline constexpr int kPreWaves = static_cast<int>(PreWave::Count), kDensePerWave = 5;

/** @brief Launch image: the operands and the dense products by wave. */
struct PreGridImage
{
    PreGridArguments a;
    DenseTask dense[kPreWaves][kDensePerWave];
};

/** @brief Shared memory of queryRankTile(). */
template <int Count> struct RowNormScratch
{
    float values[Count], inverse;
};
template <class G, bool Chunk> struct PreScratch
{
    static constexpr int kDenseInputs = G::outputGroups * G::outputRank > G::hidden ? G::outputGroups * G::outputRank : G::hidden;
    union
    {
        DenseScratch<kDenseInputs, Chunk> dense;
        ScoreScratch<G> scores;
        ScoreBlockScratch<G> scoreBlock;
        SelectionScratchBlock selection;
        double sums[kWarps];
        struct
        {
            float partial[kThreads];
            double sums[kWarps];
        } mix;
        std::conditional_t<Chunk, char, MixRowScratch> mixRow;
        std::conditional_t<Chunk, char, RowNormScratch<G::queryRank>> rankNorm;
        std::conditional_t<Chunk, char, RowNormScratch<G::headDim>> kvNorm;
        std::conditional_t<Chunk, char, ScoreRowScratch<G>> scoreRow;
        double engram[3][kWarps];
        std::conditional_t<Chunk, WideScratch<(G::heads + 63) / 64 * 64>, DeepHeadScratch> heads;
    };
    // Values that outlive a wave lie here, because the largest tiles need all registers.
    LiveSpan span;
    int wave;
};

/** @brief Keys of one row: the raw window by position, then the shortlist by entry. */
template <class G, bool Chunk> struct RowKeys
{
    int first = 0, raw = 0, count = 0;
    const std::int32_t *shortlist = nullptr;
    const float *chunk = nullptr; ///< Rounded KV of row 0 of the chunk; positions before @c chunkFirst are in the ring.
    int chunkFirst = 0;
    __device__ __forceinline__ RowKeys(const PreGridArguments &a, const LiveSpan &span, int row)
        : shortlist(a.ratio ? atRow(a.shortlist, row, G::topK) : nullptr), chunk(a.kv), chunkFirst(span.first)
    {
        const int position = span.first + row;
        first = max(0, position - G::window + 1);
        raw = position + 1 - first;
        count = raw + (shortlist ? usedSlots(shortlist, G::topK) : 0);
    }
    /** @brief Stored values of @p Count adjacent channels of raw key @p key. They lie in one block of the record. */
    template <int Count> __device__ __forceinline__ void window(const PreGridArguments &a, int key, int base, float (&k)[Count]) const
    {
        constexpr WindowKVFormat format{G::headDim};
        const int position = first + key;
        if constexpr (Chunk)
            if (position >= chunkFirst)
            {
                const float *const values = atRow(chunk, position - chunkFirst, G::headDim) + base;
#pragma unroll
                for (int i = 0; i < Count; ++i) k[i] = values[i];
                return;
            }
        const std::uint8_t *record = a.ring + static_cast<std::size_t>(position % G::window) * format.bytes();
        const float scale = v4qat::exp2i(static_cast<int>(record[format.scaleOffset() + base / WindowKVFormat::kBlock]) - 127);
#pragma unroll
        for (int i = 0; i < Count; ++i) k[i] = v4qat::mulRn(v4qat::decodeE4M3(record[base + i]), scale);
    }
    /** @brief Store unit @p unit of the channels of key @p key as BF16, which holds every stored value exactly. */
    __device__ __forceinline__ void storeUnit(const PreGridArguments &a, int key, int unit, std::uint16_t *target) const
    {
        constexpr CompressedKVFormat compressed{G::headDim};
        float k[kUnit] = {};
        if (key < raw) window(a, key, unit * kUnit, k);
        else if (key < count)
        {
            const std::uint8_t *record = a.kvPool + static_cast<std::size_t>(shortlist[key - raw]) * compressed.bytes();
            const float scale = v4qat::decodeE4M3(record[compressed.scaleOffset() + unit * kUnit / CompressedKVFormat::kBlock]);
            const std::uint32_t codes = *reinterpret_cast<const std::uint32_t *>(record + unit * kUnit / 2);
#pragma unroll
            for (int i = 0; i < kUnit; ++i) k[i] = v4qat::mulRn(v4qat::decodeE2M1(static_cast<std::uint8_t>(codes >> 4 * i & 15u)), scale);
        }
        uint4 packed;
        packed.x = v4qat::encodeBF16(k[0]) | static_cast<unsigned>(v4qat::encodeBF16(k[1])) << 16;
        packed.y = v4qat::encodeBF16(k[2]) | static_cast<unsigned>(v4qat::encodeBF16(k[3])) << 16;
        packed.z = v4qat::encodeBF16(k[4]) | static_cast<unsigned>(v4qat::encodeBF16(k[5])) << 16;
        packed.w = v4qat::encodeBF16(k[6]) | static_cast<unsigned>(v4qat::encodeBF16(k[7])) << 16;
        *reinterpret_cast<uint4 *>(target) = packed;
    }
};
/** @brief Groups of the compressor that end in the chunk. */
struct GroupSpan
{
    int first = 0, count = 0;
    __device__ __forceinline__ GroupSpan(const PreGridArguments &a, const LiveSpan &span)
    {
        if (!a.ratio) return;
        first = span.first / a.ratio;
        count = span.end() / a.ratio - first;
    }
};

/** @brief Pool group @p g of the chunk, normalize it, keep the latent and store its record; one warp. */
template <class G> __device__ __forceinline__ void compressWarp(const PreGridArguments &a, const LiveSpan &span, const GroupSpan &groups, int g)
{
    const int begin = (groups.first + g) * a.ratio, lane = static_cast<int>(threadIdx.x & 31u), entry = groups.first + g;
    if (entry >= a.poolRows || span.inputs != span.rows) __trap();
    const auto rowOf = [&](const float *chunk, const float *carry, int position) {
        return position >= span.first ? atRow(chunk, position - span.first, G::headDim) : atRow(carry, position % a.ratio, G::headDim);
    };
    HeadVector<G::headDim> x;
    if (a.ratio == 1) x.load(rowOf(a.compressorKVRow, nullptr, begin));
    else
    {
        const float *const kv0 = rowOf(a.compressorKVRow, a.carryKV, begin), *const kv1 = rowOf(a.compressorKVRow, a.carryKV, begin + 1),
                    *const score0 = rowOf(a.compressorScoreRow, a.carryScore, begin), *const score1 = rowOf(a.compressorScoreRow, a.carryScore, begin + 1);
#pragma unroll
        for (int b = 0; b < HeadVector<G::headDim>::kBlocks; ++b)
        {
            const int c = 32 * b + lane;
            const float s0 = score0[c], s1 = score1[c], top = fmaxf(s0, s1);
            const float w0 = expRounded(__fsub_rn(s0, top)), w1 = expRounded(__fsub_rn(s1, top));
            x.v[b] = divide(__fmaf_rn(w1, kv1[c], __fmul_rn(w0, kv0[c])), __fadd_rn(w0, w1));
        }
    }
    x.normalize(a.normEps, a.latentGain);
    x.store(atRow(a.latent, g, G::headDim));
    x.template rotate<G::ropeDim>(a.frequencies, begin, false);
    x.packCompressed(a.kvPool + static_cast<std::size_t>(entry) * CompressedKVFormat{G::headDim}.bytes());
}
/** @brief Keep the projections of the open group for the next chunk, after the pools were filled; one warp. */
template <class G> __device__ __forceinline__ void carryWarp(const PreGridArguments &a, const LiveSpan &span)
{
    if (a.ratio == 1 || span.end() % a.ratio == 0) return;
    const int row = span.rows - 1, slot = (span.end() - 1) % a.ratio;
    HeadVector<G::headDim> x;
    x.load(atRow(a.compressorKVRow, row, G::headDim));
    x.store(a.carryKV + slot * G::headDim);
    x.load(atRow(a.compressorScoreRow, row, G::headDim));
    x.store(a.carryScore + slot * G::headDim);
}
/** @brief Rotate the index key of group @p g and store its record; one warp. */
template <class G> __device__ __forceinline__ void indexKeyWarp(const PreGridArguments &a, const GroupSpan &groups, int g)
{
    HeadVector<G::indexDim> x;
    x.load(atRow(a.indexKeyRow, g, G::indexDim));
    x.normalize(a.normEps, a.indexKeyGain);
    x.template rotate<G::ropeDim>(a.frequencies, (groups.first + g) * a.ratio, false);
    x.roundIndex(a.indexPool + static_cast<std::size_t>(groups.first + g) * IndexKeyFormat{G::indexDim}.bytes());
}
/**
 * @brief RMS norm of the query rank row, which is too long for the registers of one warp and is read twice.
 * @details Eight loads are under way at a time. One after the other, the 80 loads of a lane were the longest part of a decode step.
 */
template <class G> __device__ __forceinline__ void queryRankWarp(const PreGridArguments &a, float *low)
{
    constexpr int kFlight = 8;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    double sum = 0;
#pragma unroll 1
    for (int first = lane; first < G::queryRank; first += 32 * kFlight)
    {
        float x[kFlight];
#pragma unroll
        for (int i = 0; i < kFlight; ++i) x[i] = first + 32 * i < G::queryRank ? low[first + 32 * i] : 0.0f;
#pragma unroll
        for (int i = 0; i < kFlight; ++i) sum += square(x[i]);
    }
    const float inverse = inverseRms(foldWarpToAll(sum), G::queryRank, a.normEps);
#pragma unroll 1
    for (int first = lane; first < G::queryRank; first += 32 * kFlight)
    {
        float x[kFlight], gain[kFlight];
#pragma unroll
        for (int i = 0; i < kFlight; ++i)
            if (first + 32 * i < G::queryRank) x[i] = low[first + 32 * i], gain[i] = a.queryGain[first + 32 * i];
#pragma unroll
        for (int i = 0; i < kFlight; ++i)
            if (first + 32 * i < G::queryRank) low[first + 32 * i] = __fmul_rn(__fmul_rn(x[i], inverse), gain[i]);
    }
}
/** @brief queryRankWarp() for the single row of a decode step: a block loads the row at once, and its first warp adds the squares in the same order. */
template <class G> __device__ __forceinline__ void queryRankTile(const PreGridArguments &a, float *low, RowNormScratch<G::queryRank> &scratch)
{
    constexpr int kPerThread = (G::queryRank + static_cast<int>(kThreads) - 1) / static_cast<int>(kThreads);
    const int thread = static_cast<int>(threadIdx.x);
    float x[kPerThread], gain[kPerThread];
#pragma unroll
    for (int i = 0; i < kPerThread; ++i)
        if (const int c = thread + i * static_cast<int>(kThreads); c < G::queryRank) x[i] = low[c], gain[i] = a.queryGain[c];
#pragma unroll
    for (int i = 0; i < kPerThread; ++i)
        if (const int c = thread + i * static_cast<int>(kThreads); c < G::queryRank) scratch.values[c] = x[i];
    __syncthreads();
    if (thread < 32)
    {
        double sum = 0;
#pragma unroll 8
        for (int c = thread; c < G::queryRank; c += 32) sum += square(scratch.values[c]);
        sum = foldWarp(sum);
        if (thread == 0) scratch.inverse = inverseRms(sum, G::queryRank, a.normEps);
    }
    __syncthreads();
    const float inverse = scratch.inverse;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i)
        if (const int c = thread + i * static_cast<int>(kThreads); c < G::queryRank) low[c] = __fmul_rn(__fmul_rn(x[i], inverse), gain[i]);
    __syncthreads();
}
/**
 * @brief Normalize, rotate and round the window KV of one row of a chunk; one warp.
 * @details As on the CPU the record is made from the rounded values. When a block's largest value was rounded down to a power-of-two
 * step, its scale halves; the values are the same, the bytes only this way.
 */
template <class G> __device__ __forceinline__ void windowWarp(const PreGridArguments &a, int position, float *row)
{
    HeadVector<G::headDim> kv;
    kv.load(row);
    kv.normalize(a.normEps, a.kvGain);
    kv.template rotate<G::ropeDim>(a.frequencies, position, false);
    kv.roundWindow(nullptr);
    kv.store(row); // Its record follows in FinishHeads, because the chunk still reads the rows that the ring holds.
}

/** @brief windowWarp() for the single row of a decode step, with a warp for every 32 channels; one block. */
template <class G> __device__ __forceinline__ void windowTile(const PreGridArguments &a, RowNormScratch<G::headDim> &scratch)
{
    const int lane = static_cast<int>(freshThread() & 31u), warp = static_cast<int>(freshThread() >> 5), position = *a.extents.position;
#pragma unroll 1
    for (int c = static_cast<int>(freshThread()); c < G::headDim; c += static_cast<int>(kThreads)) scratch.values[c] = a.kv[c];
    __syncthreads();
    if (warp == 0)
    {
        double sum = 0;
#pragma unroll 8
        for (int c = lane; c < G::headDim; c += 32) sum += square(scratch.values[c]);
        sum = foldWarp(sum);
        if (lane == 0) scratch.inverse = inverseRms(sum, G::headDim, a.normEps);
    }
    __syncthreads();
#pragma unroll 1
    for (int b = warp; b < G::headDim / 32; b += static_cast<int>(kWarps))
    {
        HeadPiece<G::headDim> x{__fmul_rn(__fmul_rn(scratch.values[32 * b + lane], scratch.inverse), a.kvGain[32 * b + lane]), b};
        x.template rotate<G::ropeDim>(a.frequencies, position, false);
        x.roundWindow(nullptr);
        x.roundWindow(a.ring + static_cast<std::size_t>(position % G::window) * WindowKVFormat{G::headDim}.bytes());
        a.kv[32 * b + lane] = x.v;
    }
    __syncthreads();
}

/** @brief Decode the received table rows; the whole grid takes part. The table rows of one token are whole encoded blocks and form one array. */
template <class G> __device__ __forceinline__ void decodeEngramRowsWave(const RowRange &rows, const PreGridArguments &a)
{
    forRowTiles(rows, kElementTiles<G::engramInputs>, [&](int row, int tile) {
        const int i = tile * static_cast<int>(kThreads) + static_cast<int>(freshThread());
        if (i >= G::engramInputs) return;
        const std::byte *const native = a.engramNative + static_cast<std::size_t>(row) * a.engramNativeStride;
        float &value = atRow(a.engramRows, row, G::engramInputs)[i];
        switch (a.engramTable)
        {
        case MatrixFormat::FP32: value = reinterpret_cast<const float *>(native)[i]; break;
        case MatrixFormat::BF16: value = v4qat::decodeBF16(reinterpret_cast<const std::uint16_t *>(native)[i]); break;
        default:
        {
            const std::byte *block = native + i / 32 * 34;
            const float scale = __half2float(*reinterpret_cast<const __half *>(block));
            value = __fmul_rn(scale, static_cast<float>(static_cast<std::int8_t>(block[2 + i % 32])));
        }
        }
    });
}
/** @brief `match = <h * w, key> / (|h| |key|)`, squashed to a gate for the value; one block per stream of a row. */
template <class G> __device__ __forceinline__ void engramWriteTile(const PreGridArguments &a, int row, int stream, double (&bank)[3][kWarps])
{
    float *h = atRow(a.trunk, row, kStreams * G::hidden) + stream * G::hidden;
    const float *const projected = atRow(a.engramProjected, row, (kStreams + 1) * G::hidden), *const key = projected + stream * G::hidden,
                *const value = projected + kStreams * G::hidden, *const weight = a.engramWeight + stream * G::hidden;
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

/** @brief Rows of the head products: every head of the model in one tile. */
template <class G> inline constexpr int kHeadRows = (G::heads + 63) / 64 * 64;
/** @brief Every head against the keys [128 tile, 128 tile + 128) of one row; one block. @p slot is the row's place in the weight scratch. */
template <class G>
__device__ __forceinline__ void logitsTile(const PreGridArguments &a, const RowKeys<G, true> &keys, int row, int slot, int tile, WideScratch<kHeadRows<G>> &scratch)
{
    const float *const queries = atRow(a.query, row, freshArgument(a.heads) * G::headDim);
    float *const weights = a.attentionWeights + static_cast<std::size_t>(slot) * attentionWeightElements(freshArgument(a.heads), G::window, G::topK);
    const int first = tile * kWideOutputs;
    const float scale = divide(1.0f, __fsqrt_rn(static_cast<float>(G::headDim)));
    wideTensorTile<kHeadRows<G>, OperandOrder::ByOutput>(
        G::headDim, freshArgument(a.heads), keys.count - first, scratch, [&](int head) { return queries + head * G::headDim; },
        [&](int stage, std::uint16_t *target) {
#pragma unroll 1
            for (int item = static_cast<int>(freshThread()); item < kWideOutputs * kStageInputs / kUnit; item += static_cast<int>(kThreads))
            {
                const int key = item / (kStageInputs / kUnit), unit = item % (kStageInputs / kUnit);
                keys.storeUnit(a, first + key, stage * (kStageInputs / kUnit) + unit, target + key * kStageInputs + swizzledUnit(key, unit) * kUnit);
            }
        },
        [&](int head, int key, float value) { weights[head * attentionWeightStride(G::window, G::topK) + first + key] = __fmul_rn(value, scale); });
}
/** @brief Decode: heads [16 headGroup, + 16) against the keys [8 keyGroup, + 8), with the arithmetic of logitsTile. */
template <class G> __device__ __forceinline__ void deepLogitsTile(const PreGridArguments &a, const RowKeys<G, false> &keys, int keyGroup, int headGroup, DeepHeadScratch &scratch)
{
    const float scale = divide(1.0f, __fsqrt_rn(static_cast<float>(G::headDim)));
    const int firstKey = 8 * keyGroup, firstHead = 16 * headGroup;
    deepHeadTile<OperandOrder::ByOutput>(
        G::headDim, keys.count - firstKey, scratch, [&](int row) { return a.query + min(firstHead + row, freshArgument(a.heads) - 1) * G::headDim; },
        [&](int stage, int key, int unit, std::uint16_t *target) { keys.storeUnit(a, firstKey + key, stage * (kStageInputs / kUnit) + unit, target); },
        [&](int row, int key, float value) {
            if (firstHead + row < freshArgument(a.heads)) a.attentionWeights[(firstHead + row) * attentionWeightStride(G::window, G::topK) + firstKey + key] = __fmul_rn(value, scale);
        });
}
/** @brief Softmax of one head over its keys and its zero-valued sink; one block. */
template <class G> __device__ __forceinline__ void softmaxTile(const PreGridArguments &a, int slot, int count, int head, double (&bank)[kWarps])
{
    const int thread = static_cast<int>(freshThread());
    float *weights = a.attentionWeights + static_cast<std::size_t>(slot) * attentionWeightElements(freshArgument(a.heads), G::window, G::topK) + head * attentionWeightStride(G::window, G::topK);
    const float sink = a.sinks[head];
    float top = sink;
#pragma unroll 1
    for (int k = thread; k < count; k += static_cast<int>(kThreads)) top = fmaxf(top, weights[k]);
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) top = fmaxf(top, __shfl_down_sync(kFullWarp, top, stride));
    if (thread % 32 == 0) bank[thread / 32] = top;
    __syncthreads();
    top = static_cast<float>(bank[0]);
#pragma unroll
    for (unsigned w = 1; w < kWarps; ++w) top = fmaxf(top, static_cast<float>(bank[w]));
    __syncthreads();
    double sum = 0;
#pragma unroll 1
    for (int k = thread; k < count; k += static_cast<int>(kThreads))
    {
        weights[k] = expRounded(__fsub_rn(weights[k], top));
        sum += weights[k];
    }
    const double denominator = foldBlock(sum, bank) + static_cast<double>(expRounded(__fsub_rn(sink, top)));
#pragma unroll 1
    for (int k = thread; k < count; k += static_cast<int>(kThreads)) weights[k] = static_cast<float>(weights[k] / denominator);
}
/** @brief Weighted values of the channels [128 tile, 128 tile + 128) for every head of one row; one block. The keys are summed in their order. */
template <class G>
__device__ __forceinline__ void valuesTile(const PreGridArguments &a, const RowKeys<G, true> &keys, int row, int slot, int tile, WideScratch<kHeadRows<G>> &scratch)
{
    const float *const weights = a.attentionWeights + static_cast<std::size_t>(slot) * attentionWeightElements(freshArgument(a.heads), G::window, G::topK);
    float *const output = atRow(a.attended, row, freshArgument(a.heads) * G::headDim);
    const int first = tile * kWideOutputs;
    wideTensorTile<kHeadRows<G>, OperandOrder::ByInput>(
        keys.count, freshArgument(a.heads), G::headDim - first, scratch, [&](int head) { return weights + head * attentionWeightStride(G::window, G::topK); },
        [&](int stage, std::uint16_t *target) {
#pragma unroll 1
            for (int item = static_cast<int>(freshThread()); item < kStageInputs * kWideOutputs / kUnit; item += static_cast<int>(kThreads))
            {
                const int key = item / (kWideOutputs / kUnit), unit = item % (kWideOutputs / kUnit);
                // Channels behind the head vector are stored nowhere; they repeat the last ones.
                keys.storeUnit(a, stage * kStageInputs + key, min(first / kUnit + unit, G::headDim / kUnit - 1), target + key * kWideOutputs + swizzledUnit(key, unit) * kUnit);
            }
        },
        [&](int head, int channel, float value) { output[head * G::headDim + first + channel] = value; });
}

/** @brief Decode: channels [8 unit, + 8) of the heads [16 headGroup, + 16), with the arithmetic of valuesTile. */
template <class G> __device__ __forceinline__ void deepValuesTile(const PreGridArguments &a, const RowKeys<G, false> &keys, int unit, int headGroup, DeepHeadScratch &scratch)
{
    const int firstHead = 16 * headGroup;
    deepHeadTile<OperandOrder::ByInput>(
        keys.count, kUnit, scratch, [&](int row) { return a.attentionWeights + min(firstHead + row, freshArgument(a.heads) - 1) * attentionWeightStride(G::window, G::topK); },
        [&](int stage, int key, int, std::uint16_t *target) { keys.storeUnit(a, stage * kStageInputs + key, unit, target); },
        [&](int row, int channel, float value) {
            if (firstHead + row < freshArgument(a.heads)) a.attended[(firstHead + row) * G::headDim + unit * kUnit + channel] = value;
        });
}

/** @brief Score and select @p a.scoreRows rows at a time, one block per row for the selection; the whole grid takes part. */
template <class G> __device__ __forceinline__ void selectChunkWave(const PreGridArguments &a, const LiveSpan &span, PreScratch<G, true> &scratch, cooperative_groups::grid_group &grid)
{
#pragma unroll 1
    for (int from = span.firstQuery(); from < span.rows; from += a.scoreRows)
    {
        const RowRange rows{from, min(a.scoreRows, span.rows - from)};
        const int most = mostEntries<G>(a, span.first + rows.first + rows.count - 1);
        if (most > a.scoreStride) __trap();
        __syncthreads();
        const auto scoresOf = [&](int row) { return atRow(a.scores, row - from, a.scoreStride); };
        // A selection keeps every block while they fit, so up to there all rows score the same entries.
        if (a.candidateUse != CandidateUse::Restrict || (span.first + rows.first + rows.count) / a.ratio <= G::candidateBlocks * G::candidateBlockSize)
        {
            if (a.candidateUse == CandidateUse::Restrict)
                forRowWarps(rows, 1, [&](int row, int) {
                    const int newest = ((span.first + row + 1) / a.ratio - 1) / G::candidateBlockSize;
                    if ((threadIdx.x & 31u) == 0 && (span.first + row + 1) / a.ratio > 0 && atRow(a.candidates, row, G::candidateBlocks)[newest] != newest) __trap();
                });
            using Tile = ScoreBlockScratch<G>;
            const int columns = (most + Tile::kEntries - 1) / Tile::kEntries;
            forBlockTiles(static_cast<unsigned>((rows.count + Tile::kRows - 1) / Tile::kRows * columns), [&](unsigned tile) {
                const int group = static_cast<int>(tile) / columns * Tile::kRows, first = static_cast<int>(tile) % columns * Tile::kEntries;
                scoreBlockTile<G>(a, RowRange{rows.first + group, min(Tile::kRows, rows.count - group)}, first, most, scratch.scoreBlock,
                                  [&](int row) { return (span.first + row + 1) / a.ratio; }, scoresOf);
            });
        }
        else
            forRowTiles(rows, scoreTiles(most), [&](int row, int tile) {
                const auto entries = scoredEntries<G>(a, span.first + row, row);
                if (tile >= scoreTiles(entries.count)) return;
                loadScoreWeights<G>(a, row, scratch.scores);
                scoreTile<G>(a, entries, row, tile, scoresOf(row), scratch.scores);
            });
        grid.sync();
        forRowTiles(rows, 1, [&](int row, int) {
            const auto entries = scoredEntries<G>(a, span.first + row, row);
            const float *const scores = atRow(a.scores, row - from, a.scoreStride);
            selectBestTile(SelectionJob{scores, entries.count, G::topK, nullptr, atRow(a.shortlist, row, G::topK)}, scratch.selection, [&](int i) { return entries.entry(i); });
            if (a.candidateUse != CandidateUse::Publish) return;
            const int blocks = (entries.count + G::candidateBlockSize - 1) / G::candidateBlockSize;
            float *const best = atRow(a.blockScores, row - from, a.blockStride);
            if (blocks > a.blockStride) __trap();
#pragma unroll 1
            for (int b = static_cast<int>(freshThread()); b < blocks; b += static_cast<int>(kThreads)) best[b] = blockScore<G::candidateBlockSize>(scores, entries.count, b);
            __syncthreads();
            selectBestTile(SelectionJob{best, blocks, G::candidateBlocks, nullptr, atRow(a.candidates, row, G::candidateBlocks)}, scratch.selection, [](int i) { return i; });
        });
        grid.sync();
    }
}
/** @brief Attend with @p a.attentionRows rows at a time; the whole grid takes part. */
template <class G> __device__ __forceinline__ void attendChunkWave(const PreGridArguments &a, const LiveSpan &span, PreScratch<G, true> &scratch, cooperative_groups::grid_group &grid)
{
    using Keys = RowKeys<G, true>;
    constexpr int kChannelTiles = (G::headDim + kWideOutputs - 1) / kWideOutputs;
#pragma unroll 1
    for (int from = span.firstQuery(); from < span.rows; from += a.attentionRows)
    {
        const RowRange rows{from, min(a.attentionRows, span.rows - from)};
        const int last = span.first + rows.first + rows.count;
        const int keyTiles = (min(last, G::window) + (a.ratio ? min(last / a.ratio, G::topK) : 0) + kWideOutputs - 1) / kWideOutputs;
        forRowTiles(rows, keyTiles, [&](int row, int tile) {
            const Keys keys(a, span, row);
            if (tile * kWideOutputs < keys.count) logitsTile<G>(a, keys, row, row - from, tile, scratch.heads);
        });
        grid.sync();
        forRowTiles(rows, freshArgument(a.heads), [&](int row, int head) { softmaxTile<G>(a, row - from, Keys(a, span, row).count, head, scratch.sums); });
        grid.sync();
        forRowTiles(rows, kChannelTiles, [&](int row, int tile) { valuesTile<G>(a, Keys(a, span, row), row, row - from, tile, scratch.heads); });
        grid.sync();
    }
}

/** @brief Tiles that one row has for itself in the widest wave of a pre grid. */
template <class G, bool Head> __host__ int preRowTiles(const PreGridArguments &a) { return Head ? kElementTiles<G::hidden> : a.heads; }

template <class G, PreGridKind Kind, bool Engram, bool Chunk, bool Timed>
__global__ __launch_bounds__(kThreads, 2) void deepSeekV41PreGrid(const __grid_constant__ PreGridImage image)
{
    constexpr bool kHead = Kind == PreGridKind::Head, kOwns = Kind == PreGridKind::Source, kSelects = kOwns || Kind == PreGridKind::Select;
    const PreGridArguments &a = image.a;
    auto &scratch = gridScratch<PreScratch<G, Chunk>>();
    auto grid = cooperative_groups::this_grid();
    const GridClock<Timed> clock{a.times};
    clock.begin();
    {
        const LiveSpan live = liveSpan<Chunk>(a.extents);
        if (threadIdx.x == 0)
        {
            scratch.span = live;
            scratch.wave = -1;
        }
    }
    const auto runs = [&](PreWave wave) {
        if (wave == PreWave::EngramProject || wave == PreWave::EngramWrite) return Engram;
        if (wave == PreWave::Score) return kSelects;
        if (wave == PreWave::Select) return kSelects && !Chunk;
        if (wave == PreWave::Softmax || wave == PreWave::Values) return !kHead && !Chunk;
        if (wave == PreWave::Send) return !kHead && a.peer && scratch.span.queries > 0;
        return !kHead || wave <= PreWave::Read;
    };
    while (true)
    {
        __syncthreads();
        int next = scratch.wave;
        __syncthreads();
        do ++next;
        while (next < kPreWaves && !runs(static_cast<PreWave>(next)));
        if (next == kPreWaves) return;
        if (threadIdx.x == 0) scratch.wave = next;
        if constexpr (!kHead)
            denseWave<Chunk>(image.dense[next], scratch.dense, [&](RowSet set) {
                const LiveSpan &live = scratch.span;
                return set == RowSet::Inputs ? RowRange{live.firstInput(), live.inputs} : set == RowSet::Queries ? RowRange{live.firstQuery(), live.queries} : RowRange{0, GroupSpan(a, live).count};
            });
        __syncthreads();
        const LiveSpan span = scratch.span;
        const RowRange inputs{span.firstInput(), span.inputs}, queries{span.firstQuery(), span.queries};
        switch (static_cast<PreWave>(scratch.wave))
        {
        case PreWave::Prologue:
            if (a.peer && !a.prologue.embedding)
            {
                awaitPeer(a.peer);
                clock.lap(GridTimes::kPeer);
            }
            streamPrologueWave<G>(inputs, a.prologue, a.peer, a.trunk, a.mixer.pre);
            if (a.peer && !a.prologue.embedding) retirePeer(a.peer, grid);
            if constexpr (Engram) decodeEngramRowsWave<G>(inputs, a);
            if constexpr (kSelects && !Chunk)
                if (blockIdx.x == 0) clearSelection(a.selection);
            break;
        case PreWave::EngramWrite:
            if constexpr (Engram) forRowTiles(inputs, kStreams, [&](int row, int stream) { engramWriteTile<G>(a, row, stream, scratch.engram); });
            break;
        case PreWave::Read:
            forRowTiles(inputs, 1, [&](int row, int) {
                readStreamsTile<G::hidden>(atRow(a.trunk, row, kStreams * G::hidden), atRow(a.mixer.pre, row, kStreams), a.normGain, a.normEps, atRow(a.normalized, row, G::hidden),
                                           scratch.sums);
            });
            if constexpr (!kHead) mixProductsWave<G::hidden, Chunk>(queries, a.mixer, a.trunk, a.normEps, scratch, Chunk ? 0 : 1);
            break;
        case PreWave::ProjectRead:
            // The dense tiles of a decode step leave the last blocks free.
            if constexpr (!kHead) forRowWarps(queries, 1, [&](int row, int) { mixPublishWarp(mixerRow(a.mixer, row), a.hcEps, a.sinkhornIters); }, Chunk ? 0 : gridDim.x - 1);
            break;
        case PreWave::Normalize:
            if constexpr (!kHead)
            {
                if constexpr (Chunk) forRowWarps(queries, 1, [&](int row, int) { queryRankWarp<G>(a, atRow(a.queryLow, row, G::queryRank)); });
                else if (blockIdx.x == 0) queryRankTile<G>(a, a.queryLow, scratch.rankNorm);
                if constexpr (Chunk) forRowWarps(inputs, 1, [&](int row, int) { windowWarp<G>(a, span.first + row, atRow(a.kv, row, G::headDim)); });
                else if (blockFrom(1) == 0) windowTile<G>(a, scratch.kvNorm);
                if constexpr (kOwns)
                {
                    const GroupSpan groups(a, span);
                    forRowWarps(RowRange{0, groups.count}, 1, [&](int g, int) { compressWarp<G>(a, span, groups, g); }, Chunk ? 0 : 2);
                }
            }
            break;
        case PreWave::Rotate:
            if constexpr (!kHead)
            {
                // Only the rotary tail of a query changes.
                forRowWarps(queries, freshArgument(a.heads), [&](int row, int head) {
                    float *const values = atRow(a.query, row, freshArgument(a.heads) * G::headDim) + head * G::headDim;
                    HeadVector<G::headDim> q;
                    q.load(values);
                    q.template rotate<G::ropeDim>(a.frequencies, span.first + row, false);
                    q.store(values);
                });
                if constexpr (kSelects)
                    forRowWarps(queries, G::indexHeads, [&](int row, int head) {
                        float *const values = atRow(a.indexQueryRow, row, G::indexHeads * G::indexDim) + head * G::indexDim;
                        HeadVector<G::indexDim> q;
                        q.load(values);
                        q.template rotate<G::ropeDim>(a.frequencies, span.first + row, false);
                        q.roundIndex(nullptr);
                        q.store(values);
                    }, Chunk ? 0 : 8);
                if constexpr (kOwns)
                {
                    const GroupSpan groups(a, span);
                    forRowWarps(RowRange{0, groups.count}, 1, [&](int g, int) { indexKeyWarp<G>(a, groups, g); }, Chunk ? 0 : 12);
                    if (blockFrom(Chunk ? 0 : 13) == 0 && threadIdx.x < 32) carryWarp<G>(a, span);
                }
            }
            break;
        case PreWave::Score:
            if constexpr (kSelects)
            {
                if constexpr (Chunk) selectChunkWave<G>(a, span, scratch, grid);
                else scoreWave<G>(a, scoredEntries<G>(a, span.first, 0), scratch.scoreRow);
            }
            break;
        case PreWave::Select:
            if constexpr (kSelects && !Chunk)
            {
                const auto entries = scoredEntries<G>(a, span.first, 0);
                const int blocks = (entries.count + G::candidateBlockSize - 1) / G::candidateBlockSize, jobs = a.candidateUse == CandidateUse::Publish ? 2 : 1;
                if (jobs == 2)
                {
                    for (int b = static_cast<int>(blockIdx.x * kThreads + freshThread()); b < blocks; b += static_cast<int>(gridDim.x * kThreads))
                        a.blockScores[b] = blockScore<G::candidateBlockSize>(a.scores, entries.count, b);
                    grid.sync();
                }
#pragma unroll 1
                for (int j = 0; j < jobs; ++j)
                {
                    const SelectionJob job = j == 0 ? SelectionJob{a.scores, entries.count, G::topK, a.selection, a.shortlist}
                                                    : SelectionJob{a.blockScores, blocks, G::candidateBlocks, a.selection + SelectionScratch::kWordsPerJob, a.candidates};
                    selectBest(job, scratch.selection, grid, [&](int i) { return j == 0 ? entries.entry(i) : i; });
                }
            }
            break;
        case PreWave::Logits:
            if constexpr (!kHead && Chunk) attendChunkWave<G>(a, span, scratch, grid);
            else if constexpr (!kHead)
            {
                const RowKeys<G, false> keys(a, span, 0);
                const int headGroups = (freshArgument(a.heads) + 15) / 16;
                forBlockTiles(static_cast<unsigned>((keys.count + 7) / 8 * headGroups),
                              [&](unsigned tile) { deepLogitsTile<G>(a, keys, static_cast<int>(tile) / headGroups, static_cast<int>(tile) % headGroups, scratch.heads); });
            }
            break;
        case PreWave::Softmax:
            if constexpr (!kHead && !Chunk)
            {
                const RowKeys<G, false> keys(a, span, 0);
                forBlockTiles(freshArgument(a.heads), [&](unsigned head) { softmaxTile<G>(a, 0, keys.count, static_cast<int>(head), scratch.sums); });
            }
            break;
        case PreWave::Values:
            if constexpr (!kHead && !Chunk)
            {
                const RowKeys<G, false> keys(a, span, 0);
                const int headGroups = (freshArgument(a.heads) + 15) / 16;
                forBlockTiles(G::headDim / kUnit * headGroups,
                              [&](unsigned tile) { deepValuesTile<G>(a, keys, static_cast<int>(tile) / headGroups, static_cast<int>(tile) % headGroups, scratch.heads); });
            }
            break;
        case PreWave::FinishHeads:
            if constexpr (!kHead)
            {
                if constexpr (!Chunk)
                    forRowWarps(queries, freshArgument(a.heads) * (G::headDim / 32), [&](int, int item) {
                        float *const value = a.attended + 32 * item + static_cast<int>(freshThread() & 31u);
                        HeadPiece<G::headDim> x{*value, item % (G::headDim / 32)};
                        x.template rotate<G::ropeDim>(a.frequencies, *a.extents.position, true);
                        x.roundWindow(nullptr);
                        *value = x.v;
                    });
                else forRowWarps(queries, freshArgument(a.heads), [&](int row, int head) {
                    float *const values = atRow(a.attended, row, freshArgument(a.heads) * G::headDim) + head * G::headDim;
                    HeadVector<G::headDim> x;
                    x.load(values);
                    x.template rotate<G::ropeDim>(a.frequencies, span.first + row, true);
                    x.roundWindow(nullptr);
                    x.store(values);
                });
                if constexpr (Chunk)
                {
                    const int stored = min(G::window, span.inputs);
                    forRowWarps(RowRange{span.rows - stored, stored}, 1, [&](int row, int) {
                        HeadVector<G::headDim> kv;
                        kv.load(atRow(a.kv, row, G::headDim));
                        kv.roundWindow(a.ring + static_cast<std::size_t>((span.first + row) % G::window) * WindowKVFormat{G::headDim}.bytes());
                    });
                }
            }
            break;
        case PreWave::Send:
            if constexpr (!kHead)
            {
                const PeerMemory there = awaitPeerRetired(a.peer);
                clock.lap(GridTimes::kPeerRetired);
                forRowWarps(queries, kCopyPieces<G::hidden, Chunk>,
                            [&](int row, int piece) { copyRowPiece<G::hidden, Chunk>(atRow(a.output, row, G::hidden), atRow(there.of(a.peer.partial), row, G::hidden), piece); });
                releaseToPeer(a.peer, grid);
            }
            break;
        default: break;
        }
        grid.sync();
        clock.lapWave(scratch.wave);
    }
}
} // namespace llaminar2::deepseek41::cuda_grid
