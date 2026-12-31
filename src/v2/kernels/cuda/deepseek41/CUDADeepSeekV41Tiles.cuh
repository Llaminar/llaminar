/**
 * @file CUDADeepSeekV41Tiles.cuh
 * @brief Tiles shared by the DeepSeek-V4.1 grids: arithmetic, dense projections, head vectors, stream writes, reads and mixers.
 *
 * A tile is the work of one block or one warp. Every sum has one order that does not depend on the grid, so a captured grid, another
 * grid width and a repeated launch give the same bytes. This tree compiles with fast math, which would replace division, square root,
 * exp, sin and cos by approximations and flush subnormals; arithmetic that reaches a stored value is therefore spelled out.
 */
#pragma once

#include "kernels/common/DeviceMoEFloatingWarp.h"
#include "kernels/cuda/moe/CUDAExpertQ8Activation.cuh"
#include "kernels/cuda/moe/CUDAMoENativeQuantisedDecodeHelpers.cuh"
#include "kernels/deepseek41/DeepSeekV41Grids.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

namespace llaminar2::deepseek41::cuda_grid
{
inline constexpr unsigned kThreads = 256, kWarps = kThreads / 32, kFullWarp = 0xffffffffu;
inline constexpr int kStreams = 4;

/**
 * @brief Index of this thread, read again at every call.
 * @details The compiler moves address arithmetic of every wave in front of the wave loop, where it stays in registers through all
 * waves. It cannot move what depends on this value.
 */
__device__ __forceinline__ unsigned freshThread()
{
    unsigned thread;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(thread));
    return thread;
}
/** @brief Run `function(tile)` for this block's share of @p count block tiles. */
template <class F> __device__ __forceinline__ void forBlockTiles(unsigned count, F function)
{
    for (unsigned tile = blockIdx.x; tile < count; tile += gridDim.x) function(tile);
}

/** @name Arithmetic that fast math must not change
 * @{ */
__device__ __forceinline__ float divide(float a, float b) { return __fdiv_rn(a, b); }
/** @brief FP32 result of the FP64 function; the FP32 one is an approximation under fast math. */
__device__ __forceinline__ float expRounded(float x) { return static_cast<float>(exp(static_cast<double>(x))); }
__device__ __forceinline__ float sigmoid(float x) { return divide(1.0f, __fadd_rn(1.0f, expRounded(-x))); }
__device__ __forceinline__ float inverseRms(double sum, int count, float eps)
{
    return divide(1.0f, __fsqrt_rn(__fadd_rn(static_cast<float>(sum / count), eps)));
}
/**
 * @brief Cosine and sine of an FP32 angle, rounded once to FP32.
 * @details The library functions keep a table for huge angles in private memory, which a grid may not use. An angle is at most a
 * position times one. Two pieces of pi/2 leave an error far below FP32 for every position; the series are those of fdlibm.
 */
__device__ __forceinline__ float2 cosineSine(float angle)
{
    const double x = angle, turns = rint(x * 0x1.45f306dc9c883p-1);
    const double r = fma(-turns, 0x1.1a62633145c07p-54, fma(-turns, 0x1.921fb54442d18p+0, x)), z = r * r;
    double s = 1.58969099521155010221e-10, c = -1.13596475577881948265e-11;
    s = fma(s, z, -2.50507602534068634195e-08);
    s = fma(s, z, 2.75573137070700676789e-06);
    s = fma(s, z, -1.98412698298579493134e-04);
    s = fma(s, z, 8.33333333332248946124e-03);
    s = fma(s, z, -1.66666666666666324348e-01);
    s = fma(s * z, r, r);
    c = fma(c, z, 2.08757232129817482790e-09);
    c = fma(c, z, -2.75573143513906633035e-07);
    c = fma(c, z, 2.48015872894767294178e-05);
    c = fma(c, z, -1.38888888888741095749e-03);
    c = fma(c, z, 4.16666666666666019037e-02);
    c = fma(c * z, z, fma(z, -0.5, 1.0));
    const int quadrant = static_cast<int>(turns) & 3;
    const double cosine = quadrant & 1 ? s : c, sine = quadrant & 1 ? c : s;
    return {static_cast<float>(quadrant == 1 || quadrant == 2 ? -cosine : cosine), static_cast<float>(quadrant >= 2 ? -sine : sine)};
}
__device__ __forceinline__ double square(float x) { return static_cast<double>(x) * x; }
/** @} */

/** @brief Sum of the lanes, in lane 0 and by a fixed tree. */
template <class T> __device__ __forceinline__ T foldWarp(T value)
{
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) value += __shfl_down_sync(kFullWarp, value, stride);
    return value;
}
template <class T> __device__ __forceinline__ T foldWarpToAll(T value) { return __shfl_sync(kFullWarp, foldWarp(value), 0); }
/** @brief Sum of the threads of a block, known to all of them. */
__device__ __forceinline__ double foldBlock(double value, double (&bank)[kWarps])
{
    value = foldWarp(value);
    if ((threadIdx.x & 31u) == 0) bank[threadIdx.x >> 5] = value;
    __syncthreads();
    double sum = 0;
#pragma unroll
    for (unsigned w = 0; w < kWarps; ++w) sum += bank[w];
    __syncthreads();
    return sum;
}

/** @name Dense projections
 * @{ */
struct alignas(16) Eight
{
    float v[8];
};
template <MatrixFormat Format> __device__ __forceinline__ Eight loadEight(const void *row, int k)
{
    if constexpr (Format == MatrixFormat::FP32)
    {
        const auto *p = reinterpret_cast<const float4 *>(static_cast<const float *>(row) + k);
        const float4 a = p[0], b = p[1];
        return {{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}};
    }
    else
    {
        static_assert(Format == MatrixFormat::BF16);
        const uint4 w = *reinterpret_cast<const uint4 *>(static_cast<const std::uint16_t *>(row) + k);
        return {{__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u),
                 __uint_as_float(w.z << 16), __uint_as_float(w.z & 0xffff0000u), __uint_as_float(w.w << 16), __uint_as_float(w.w & 0xffff0000u)}};
    }
}
/**
 * @brief One output of a floating matrix for @p Rows inputs, computed by a whole warp; the results are in lane 0.
 * @details 256 interleaved FMA chains in ascending order, folded in halves: the tree of MoEProjectionNumericalContract. A lane holds
 * eight adjacent chains, so it reads sixteen bytes at a time. The rows share only the weights that are read, so a row has the same bytes
 * beside other rows and alone.
 * @param stride Elements from one input to the next. @param live Inputs that exist; the others repeat the last one.
 */
template <MatrixFormat Format, int Rows>
__device__ __forceinline__ void floatingOutput(const float *input, std::size_t stride, int live, const void *row, int inputs, float (&result)[Rows])
{
    constexpr int kChains = MoEProjectionNumericalContract::floating_ordered_k_partitions;
    static_assert(kChains == 256);
    float sum[Rows][8] = {};
    const int first = 8 * static_cast<int>(freshThread() & 31u);
    const auto add = [&](int k) {
        const Eight weight = loadEight<Format>(row, k);
#pragma unroll
        for (int r = 0; r < Rows; ++r)
        {
            const Eight value = loadEight<MatrixFormat::FP32>(Rows == 1 ? input : input + static_cast<std::size_t>(min(r, live - 1)) * stride, k);
#pragma unroll
            for (int i = 0; i < 8; ++i) sum[r][i] = __fmaf_rn(value.v[i], weight.v[i], sum[r][i]);
        }
    };
    // One step per iteration: more of them in flight do not fit the registers of the grids.
#pragma unroll 1
    for (int base = 0; base < inputs; base += kChains)
        if (base + first < inputs) add(base + first);
#pragma unroll
    for (int r = 0; r < Rows; ++r)
    {
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int lanes = 16; lanes > 0; lanes >>= 1) sum[r][i] = __fadd_rn(sum[r][i], __shfl_down_sync(kFullWarp, sum[r][i], lanes));
#pragma unroll
        for (int half = 4; half > 0; half >>= 1)
#pragma unroll
            for (int i = 0; i < half; ++i) sum[r][i] = __fadd_rn(sum[r][i], sum[r][i + half]);
        result[r] = sum[r][0];
    }
}
/** @brief One output of published Q8_0 blocks with FP32 activations, as in the grouped CPU projection. */
__device__ __forceinline__ float publishedQ8Output(const float *input, const void *row, int inputs)
{
    constexpr int kBytes = 34;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    float sum = 0;
    for (int block = 0; block < inputs / 32; ++block)
    {
        const auto *bytes = static_cast<const std::uint8_t *>(row) + block * kBytes;
        const float scale = __half2float(*reinterpret_cast<const __half *>(bytes)), code = static_cast<float>(reinterpret_cast<const std::int8_t *>(bytes)[2 + lane]);
        sum = __fmaf_rn(input[block * 32 + lane], __fmul_rn(code, scale), sum);
    }
    return foldWarp(sum);
}

/**
 * @brief Q8 activation block of a dense projection, as the CPU engines make it: `d = max / 127`, codes from `1 / d`, and only the
 * stored scale rounded to half precision. The shared expert is dense in this sense too; routed experts have another contract
 * (publishExpertK32). One warp.
 */
__device__ __forceinline__ void packDenseActivation(float value, std::int8_t *codes, float *scale, int lane)
{
    float top = fabsf(value);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) top = fmaxf(top, __shfl_xor_sync(kFullWarp, top, mask));
    const float step = divide(top, 127.0f);
    const bool empty = top < 1e-10f;
    codes[lane] = empty ? std::int8_t{0} : static_cast<std::int8_t>(fminf(127.0f, fmaxf(-128.0f, rintf(__fmul_rn(value, divide(1.0f, step))))));
    if (lane == 0) *scale = empty ? 0.0f : canonicalPreparedHalfValue(step);
}

/** @brief The rows that a product computes. */
enum class RowSet : std::uint8_t
{
    Inputs, Queries, ///< Trailing rows of the chunk.
    Groups,          ///< Compressed groups that end in the chunk, from the first.
};
/** @brief Rows [first, first + count) of a chunk operand. */
struct RowRange
{
    int first = 0, count = 1;
};
/** @brief Rows that one dense tile computes from one read of its weights. */
template <bool Chunk> inline constexpr int kDenseRows = Chunk ? 4 : 1;

/** @brief One dense matrix product of a wave. */
struct DenseTask
{
    const float *input = nullptr;
    float *output = nullptr;
    GridMatrix matrix;
    int inputs = 0, outputs = 0;
    int groupOutputs = 0; ///< Outputs that share one slice of the input; 0 for all of them.
    int inputStride = 0;  ///< Elements from one row of the input to the next.
    RowSet rows = RowSet::Queries;

    __host__ __device__ __forceinline__ unsigned columnTiles() const
    {
        if (matrix.format == MatrixFormat::None) return 0;
        const int width = matrix.format == MatrixFormat::Q8Planes ? static_cast<int>(kThreads) : static_cast<int>(kWarps);
        return static_cast<unsigned>((outputs + width - 1) / width);
    }
    /** @brief Rows of one tile: a quantized tile owns the activations of a single row. */
    template <bool Chunk> __host__ __device__ __forceinline__ int tileRows() const { return matrix.format == MatrixFormat::Q8Planes ? 1 : kDenseRows<Chunk>; }
    template <bool Chunk> __device__ __forceinline__ unsigned tiles(int liveRows) const
    {
        return columnTiles() * static_cast<unsigned>((liveRows + tileRows<Chunk>() - 1) / tileRows<Chunk>());
    }
};
/** @brief Q8 activations of one block's tile. */
template <int MaxInputs> struct DenseScratch
{
    alignas(16) std::int8_t codes[MaxInputs];
    float scales[MaxInputs / 32];
};

/** @brief Compute one tile: eight outputs of a floating matrix for a few rows, or 256 outputs of a quantized one for one row. */
template <bool Chunk, int MaxInputs>
__device__ __forceinline__ void denseTile(const DenseTask &task, const RowRange &rows, unsigned tile, DenseScratch<MaxInputs> &scratch)
{
    const unsigned thread = freshThread(), lane = thread & 31u, warp = thread >> 5;
    int row = 0, live = 1;
    unsigned columns = tile;
    if constexpr (Chunk)
    {
        const int own = static_cast<int>(tile / task.columnTiles()) * task.tileRows<Chunk>();
        columns = tile % task.columnTiles();
        row = rows.first + own;
        live = min(task.tileRows<Chunk>(), rows.count - own);
    }
    const float *const source = task.input + static_cast<std::size_t>(row) * static_cast<std::size_t>(task.inputStride);
    float *const target = task.output + static_cast<std::size_t>(row) * static_cast<std::size_t>(task.outputs);
    if (task.matrix.format == MatrixFormat::Q8Planes)
    {
        if (task.inputs > MaxInputs) __trap();
        for (int block = static_cast<int>(warp); block < task.inputs / 32; block += static_cast<int>(kWarps))
            packDenseActivation(source[block * 32 + lane], scratch.codes + block * 32, scratch.scales + block, static_cast<int>(lane));
        __syncthreads();
        const int column = static_cast<int>(columns * kThreads + thread);
        if (column < task.outputs)
        {
            const DeviceNativeQuantisedMatrixDesc weights{.payload = static_cast<const std::uint8_t *>(task.matrix.values), .scales = task.matrix.scales,
                                                          .n = task.outputs, .k = task.inputs, .blocks_per_row = static_cast<std::uint32_t>(task.inputs / 32),
                                                          .codebook_id = native_formats::Q8_0.codebook_id};
            target[column] = native_quantised_dot_admitted_range<native_formats::Q8_0.codebook_id, NativeMoEDotOrder::PartitionPartial>(
                weights, column, scratch.codes, scratch.scales, task.outputs, 0, task.inputs / 32);
        }
        __syncthreads();
        return;
    }
    const int output = static_cast<int>(columns * kWarps + warp);
    if (output >= task.outputs) return;
    const float *input = source + (task.groupOutputs ? output / task.groupOutputs * task.inputs : 0);
    const auto weights = [&](std::size_t bytes) { return static_cast<const std::uint8_t *>(task.matrix.values) + static_cast<std::size_t>(output) * bytes; };
    constexpr int kRows = kDenseRows<Chunk>;
    const auto stride = static_cast<std::size_t>(task.inputStride);
    float value[kRows];
    switch (task.matrix.format)
    {
    case MatrixFormat::FP32: floatingOutput<MatrixFormat::FP32>(input, stride, live, weights(4u * task.inputs), task.inputs, value); break;
    case MatrixFormat::BF16: floatingOutput<MatrixFormat::BF16>(input, stride, live, weights(2u * task.inputs), task.inputs, value); break;
    case MatrixFormat::Q8Blocks:
#pragma unroll 1
        for (int r = 0; r < live; ++r)
        {
            const float one = publishedQ8Output(input + r * stride, weights(34u * (task.inputs / 32)), task.inputs);
            if (lane == 0) target[static_cast<std::size_t>(r) * static_cast<std::size_t>(task.outputs) + output] = one;
        }
        return;
    default: __trap();
    }
    if (lane == 0)
#pragma unroll
        for (int r = 0; r < kRows; ++r)
            if (r < live) target[static_cast<std::size_t>(r) * static_cast<std::size_t>(task.outputs) + output] = value[r];
}
/** @brief This block's share of all tiles of a wave. @p rowsOf maps a RowSet to the live rows. */
template <bool Chunk, int Tasks, int MaxInputs, class Rows>
__device__ __forceinline__ void denseWave(const DenseTask (&tasks)[Tasks], DenseScratch<MaxInputs> &scratch, Rows rowsOf)
{
    const auto tiles = [&](int t) { return tasks[t].template tiles<Chunk>(Chunk ? rowsOf(tasks[t].rows).count : 1); };
    unsigned total = 0;
#pragma unroll 1
    for (int t = 0; t < Tasks; ++t) total += tiles(t);
    for (unsigned tile = blockIdx.x; tile < total; tile += gridDim.x)
    {
        unsigned local = tile;
        int t = 0;
        while (local >= tiles(t)) local -= tiles(t++);
        denseTile<Chunk>(tasks[t], Chunk ? rowsOf(tasks[t].rows) : RowRange{}, local, scratch);
    }
}
/** @brief Tiles of the widest dense wave for one group of rows. */
template <int Waves, int Tasks> __host__ int widestDenseWave(const DenseTask (&waves)[Waves][Tasks])
{
    unsigned widest = 0;
    for (const auto &wave : waves)
    {
        unsigned tiles = 0;
        for (const auto &task : wave) tiles += task.columnTiles();
        widest = tiles > widest ? tiles : widest;
    }
    return static_cast<int>(widest);
}
/** @} */

/** @name Head vectors held by one warp
 * Channel `32 * b + lane` lives in register b.
 * @{ */
template <int Dim> struct HeadVector
{
    static_assert(Dim % 32 == 0);
    static constexpr int kBlocks = Dim / 32;
    float v[kBlocks];

    __device__ __forceinline__ void load(const float *values)
    {
        const unsigned lane = freshThread() & 31u;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) v[b] = values[32 * b + lane];
    }
    __device__ __forceinline__ void store(float *values) const
    {
        const unsigned lane = freshThread() & 31u;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) values[32 * b + lane] = v[b];
    }
    /** @brief RMS norm with gain. */
    __device__ __forceinline__ void normalize(float eps, const float *gain)
    {
        const unsigned lane = freshThread() & 31u;
        double sum = 0;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) sum += square(v[b]);
        const float inverse = inverseRms(foldWarpToAll(sum), Dim, eps);
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) v[b] = __fmul_rn(__fmul_rn(v[b], inverse), gain[32 * b + lane]);
    }
    /** @brief Rotate the trailing channels with the host's frequencies. */
    template <int RopeDim> __device__ __forceinline__ void rotate(const float *frequencies, int position, bool inverse)
    {
        const int lane = static_cast<int>(freshThread() & 31u);
#pragma unroll
        for (int b = (Dim - RopeDim) / 32; b < kBlocks; ++b)
        {
            const float other = __shfl_xor_sync(kFullWarp, v[b], 1);
            const int channel = 32 * b + lane - (Dim - RopeDim);
            if (channel < 0) continue;
            const float2 turn = cosineSine(__fmul_rn(static_cast<float>(position), frequencies[channel / 2]));
            const float c = turn.x, s = inverse ? -turn.y : turn.y;
            v[b] = channel % 2 ? __fmaf_rn(other, s, __fmul_rn(v[b], c)) : __fmaf_rn(v[b], c, -__fmul_rn(other, s));
        }
    }
    /** @brief Largest magnitude of register @p b over groups of @p width adjacent lanes. */
    template <int Width> __device__ __forceinline__ float largest(int b) const
    {
        float top = fabsf(v[b]);
#pragma unroll
        for (int mask = Width / 2; mask > 0; mask >>= 1) top = fmaxf(top, __shfl_xor_sync(kFullWarp, top, mask));
        return top;
    }
    /** @brief Store the window record, if any, and keep what a reader of it sees. */
    __device__ __forceinline__ void roundWindow(std::uint8_t *record)
    {
        const int lane = static_cast<int>(freshThread() & 31u);
#pragma unroll
        for (int b = 0; b < kBlocks; ++b)
        {
            const int k = v4qat::fp8ScaleExponent(largest<WindowKVFormat::kBlock>(b));
            const std::uint8_t code = v4qat::encodeE4M3(v4qat::mulRn(v[b], v4qat::exp2i(-k)));
            v[b] = v4qat::mulRn(v4qat::decodeE4M3(code), v4qat::exp2i(k));
            if (!record) continue;
            record[32 * b + lane] = code;
            if (lane == 0) record[WindowKVFormat{Dim}.scaleOffset() + b] = static_cast<std::uint8_t>(k + 127);
        }
    }
    __device__ __forceinline__ void packCompressed(std::uint8_t *record) const
    {
        const int lane = static_cast<int>(freshThread() & 31u);
#pragma unroll
        for (int b = 0; b < kBlocks; ++b)
        {
            const std::uint8_t scale = CompressedKVFormat::scaleCode(largest<CompressedKVFormat::kBlock>(b));
            storeNibble(record + 16 * b, v4qat::encodeE2M1(divRn(v[b], v4qat::decodeE4M3(scale))));
            if (lane % CompressedKVFormat::kBlock == 0) record[CompressedKVFormat{Dim}.scaleOffset() + 2 * b + lane / CompressedKVFormat::kBlock] = scale;
        }
    }
    /** @brief Store the index record, if any, and keep what a reader of it sees. */
    __device__ __forceinline__ void roundIndex(std::uint8_t *record)
    {
        const int lane = static_cast<int>(freshThread() & 31u);
#pragma unroll
        for (int b = 0; b < kBlocks; ++b)
        {
            const int k = v4qat::fp4ScaleExponent(largest<IndexKeyFormat::kBlock>(b));
            const std::uint8_t code = v4qat::encodeE2M1(v4qat::mulRn(v[b], v4qat::exp2i(-k)));
            v[b] = v4qat::mulRn(v4qat::decodeE2M1(code), v4qat::exp2i(k));
            if (!record) continue;
            storeNibble(record + 16 * b, code);
            if (lane == 0) record[IndexKeyFormat{Dim}.scaleOffset() + b] = static_cast<std::uint8_t>(k + 127);
        }
    }

private:
    /** @brief Two adjacent lanes own one byte, the even one the low half. */
    __device__ __forceinline__ static void storeNibble(std::uint8_t *codes, unsigned code)
    {
        const unsigned next = __shfl_down_sync(kFullWarp, code, 1), lane = threadIdx.x & 31u;
        if (lane % 2 == 0) codes[lane / 2] = static_cast<std::uint8_t>(code | next << 4);
    }
};
/** @} */

/** @brief Order of an online write: `post * added + sum over j of comb[j][k] * streams[j]`, every product rounded. */
template <int Hidden>
__device__ __forceinline__ void writeStreams(float *trunk, int channel, float added, const float (&post)[kStreams], const float (&comb)[kStreams * kStreams])
{
    float in[kStreams];
#pragma unroll
    for (int j = 0; j < kStreams; ++j) in[j] = trunk[j * Hidden + channel];
#pragma unroll
    for (int k = 0; k < kStreams; ++k)
    {
        float sum = __fmul_rn(post[k], added);
#pragma unroll
        for (int j = 0; j < kStreams; ++j) sum = __fadd_rn(sum, __fmul_rn(comb[j * kStreams + k], in[j]));
        trunk[k * Hidden + channel] = sum;
    }
}
/** @brief Block tiles that cover @p Elements values of a row. */
template <int Elements> inline constexpr int kElementTiles = (Elements + static_cast<int>(kThreads) - 1) / static_cast<int>(kThreads);
/** @brief Run `function(row, tile)` for this block's share of @p tiles tiles of every row. */
template <class F> __device__ __forceinline__ void forRowTiles(const RowRange &rows, int tiles, F function)
{
    forBlockTiles(static_cast<unsigned>(rows.count) * static_cast<unsigned>(tiles), [&](unsigned tile) {
        function(rows.first + static_cast<int>(tile / static_cast<unsigned>(tiles)), static_cast<int>(tile % static_cast<unsigned>(tiles)));
    });
}
/** @brief Run `function(row, item)` for this warp's share of @p items items of every row. */
template <class F> __device__ __forceinline__ void forRowWarps(const RowRange &rows, int items, F function)
{
    const unsigned total = static_cast<unsigned>(rows.count) * static_cast<unsigned>(items);
    for (unsigned item = blockIdx.x * kWarps + (freshThread() >> 5); item < total; item += gridDim.x * kWarps)
        function(rows.first + static_cast<int>(item / static_cast<unsigned>(items)), static_cast<int>(item % static_cast<unsigned>(items)));
}
/** @brief Address of row @p row of an operand with @p width elements per row. */
template <class T> __device__ __forceinline__ T *atRow(T *values, int row, int width) { return values + static_cast<std::size_t>(row) * static_cast<std::size_t>(width); }

/** @brief Write one block output into all four streams of every row. @p added maps a row and a channel to its value. */
template <int Hidden, class Added>
__device__ __forceinline__ void writeStreamsWave(const RowRange &rows, float *trunk, const float *post, const float *comb, Added added)
{
    forRowTiles(rows, kElementTiles<Hidden>, [&](int row, int tile) {
        const int c = tile * static_cast<int>(kThreads) + static_cast<int>(freshThread());
        if (c >= Hidden) return;
        const float *const own = atRow(post, row, kStreams), *const mix = atRow(comb, row, kStreams * kStreams);
        float gates[kStreams], mixing[kStreams * kStreams];
#pragma unroll
        for (int k = 0; k < kStreams; ++k) gates[k] = own[k];
#pragma unroll
        for (int i = 0; i < kStreams * kStreams; ++i) mixing[i] = mix[i];
        writeStreams<Hidden>(atRow(trunk, row, kStreams * Hidden), c, added(row, c), gates, mixing);
    });
}

/** @brief `out = rms(sum pre[j] * trunk[j]) * gain`, one block. */
template <int Hidden>
__device__ __forceinline__ void readStreamsTile(const float *trunk, const float *pre, const float *gain, float eps, float *out, double (&bank)[kWarps])
{
    constexpr int kPerThread = (Hidden + static_cast<int>(kThreads) - 1) / static_cast<int>(kThreads);
    float weight[kStreams], mixed[kPerThread];
#pragma unroll
    for (int j = 0; j < kStreams; ++j) weight[j] = pre[j];
    double sum = 0;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i)
    {
        const int c = static_cast<int>(threadIdx.x) + i * static_cast<int>(kThreads);
        mixed[i] = 0;
        if (c >= Hidden) continue;
#pragma unroll
        for (int j = 0; j < kStreams; ++j) mixed[i] = __fadd_rn(mixed[i], __fmul_rn(weight[j], trunk[j * Hidden + c]));
        sum += square(mixed[i]);
    }
    const float inverse = inverseRms(foldBlock(sum, bank), Hidden, eps);
#pragma unroll
    for (int i = 0; i < kPerThread; ++i)
        if (const int c = static_cast<int>(threadIdx.x) + i * static_cast<int>(kThreads); c < Hidden)
            out[c] = __fmul_rn(__fmul_rn(mixed[i], inverse), gain[c]);
}

/** @name Single-pass mixer
 * @{ */
inline constexpr unsigned kMixOutputsPerBlock = kThreads / kMixLanes, kMixTiles = kMixOutputs / kMixOutputsPerBlock + 1;
/** @brief Four products with the CPU's 64 partial sums, or the inverse RMS of the flattened streams as the last tile. */
template <int Hidden> __device__ __forceinline__ void mixProductTile(const GridMixer &m, const float *trunk, float eps, unsigned tile, float (&partial)[kThreads], double (&bank)[kWarps])
{
    constexpr int kWidth = kStreams * Hidden;
    if (tile + 1 == kMixTiles)
    {
        double sum = 0;
#pragma unroll 4
        for (int k = static_cast<int>(threadIdx.x); k < kWidth; k += static_cast<int>(kThreads)) sum += square(trunk[k]);
        const float inverse = inverseRms(foldBlock(sum, bank), kWidth, eps);
        if (threadIdx.x == 0) m.products[kMixOutputs] = inverse;
        return;
    }
    const int output = static_cast<int>(tile * kMixOutputsPerBlock + threadIdx.x / kMixLanes);
    const float *weight = m.weight + static_cast<std::size_t>(output) * kWidth;
    float sum = 0;
#pragma unroll 8
    for (int k = static_cast<int>(threadIdx.x) % kMixLanes; k < kWidth; k += kMixLanes) sum = __fmaf_rn(trunk[k], weight[k], sum);
    partial[threadIdx.x] = sum;
    __syncthreads();
    // Warp w folds output w: lanes 32..63 onto 0..31 first, then in halves.
    static_assert(kMixLanes == 64);
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    if (warp < kMixOutputsPerBlock)
    {
        float value = __fadd_rn(partial[warp * kMixLanes + lane], partial[warp * kMixLanes + 32 + lane]);
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) value = __fadd_rn(value, __shfl_down_sync(kFullWarp, value, stride));
        if (lane == 0) m.products[tile * kMixOutputsPerBlock + warp] = value;
    }
    __syncthreads();
}
/** @brief Turn the products into the read weights of the next sublayer and the write weights of this one; one warp. */
__device__ __forceinline__ void mixPublishWarp(const GridMixer &m, float eps, int iterations)
{
    const unsigned lane = threadIdx.x & 31u;
    const int output = lane < 16 ? 8 + static_cast<int>(lane) : lane < kMixOutputs ? static_cast<int>(lane) - 16 : 0;
    const float value = __fmaf_rn(__fmul_rn(m.products[output], m.products[kMixOutputs]), m.scale[output < 4 ? 0 : output < 8 ? 1 : 2], m.base[output]);
    if (lane >= 16 && lane < 20) m.pre[lane - 16] = __fadd_rn(sigmoid(value), eps);
    if (lane >= 20 && lane < 24) m.post[lane - 20] = __fmul_rn(2.0f, sigmoid(value));
    // Lane 4 * source + destination. An exchange with mask 1 or 2 stays in a row, one with 4 or 8 in a column.
    const auto sum4 = [](float x, int low) {
        x = __fadd_rn(x, __shfl_xor_sync(kFullWarp, x, low));
        return __fadd_rn(x, __shfl_xor_sync(kFullWarp, x, 2 * low));
    };
    float top = fmaxf(value, __shfl_xor_sync(kFullWarp, value, 1));
    top = fmaxf(top, __shfl_xor_sync(kFullWarp, top, 2));
    float comb = expRounded(__fsub_rn(value, top));
    comb = __fadd_rn(divide(comb, sum4(comb, 1)), eps);
    comb = divide(comb, __fadd_rn(sum4(comb, 4), eps));
#pragma unroll 1
    for (int i = 1; i < iterations; ++i)
    {
        comb = divide(comb, __fadd_rn(sum4(comb, 1), eps));
        comb = divide(comb, __fadd_rn(sum4(comb, 4), eps));
    }
    if (lane < 16) m.comb[lane] = comb;
}
/** @} */

/** @brief Mixer operands of one row; the weights are shared. */
__device__ __forceinline__ GridMixer mixerRow(const GridMixer &m, int row)
{
    return {m.weight, m.scale, m.base, atRow(m.products, row, kMixStride), atRow(m.pre, row, kStreams), atRow(m.post, row, kStreams), atRow(m.comb, row, kStreams * kStreams)};
}

/** @brief The live rows of this launch. A decode grid has one row; its launch is not submitted without it. */
template <bool Chunk> __device__ __forceinline__ LiveSpan liveSpan(const LiveExtents &extents)
{
    LiveSpan s;
    s.first = *extents.position;
    if constexpr (Chunk)
    {
        const int after = extents.rowsAfter ? *extents.rowsAfter : 0;
        s.rows = extents.rows ? *extents.rows : extents.capacity;
        s.inputs = trailingRows(extents.inputLimit, s.rows, after);
        s.queries = trailingRows(extents.queryLimit, s.rows, after);
        // The control launch switches a grid without inputs off.
        if (s.rows <= 0 || s.rows > extents.capacity || after < 0 || s.inputs <= 0 || s.queries > s.inputs) __trap();
        if (extents.blocks && blockIdx.x == 0 && threadIdx.x == 0) *extents.blocks = static_cast<std::int32_t>(gridDim.x);
    }
    if (s.first < 0) __trap();
    return s;
}
} // namespace llaminar2::deepseek41::cuda_grid
