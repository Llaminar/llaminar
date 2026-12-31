/**
 * @file CUDADeepSeekV4DSparkCommittedSuffix.inc
 * @brief Lower actual device-counted FC and packed-KV suffix publication into the original CUDA primitive family.
 */
#include "CUDADeepSeekV4DSparkCommittedSuffix.h"
#include "kernels/cuda/gemm/CUDACanonicalKPartitionFold.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace llaminar2::deepseek4
{
namespace
{
/** @brief Keep the native device argument image independent of the host span validation. */
struct CountedKVWork
{
    DSparkCommittedSuffixSource source;
    PackedKVEntryFormat format;
    RopePolicy rope;
    float eps;
    const float *gain[kDSparkCommittedFamily];      ///< One per layer.
    const float *projected[kDSparkCommittedFamily];
    std::uint8_t *ring[kDSparkCommittedFamily];
    int layers;
    int planes;
    std::size_t planePitch;
};

/** @return One current suffix size derived directly from the original immutable count. */
__device__ __forceinline__ int liveSuffix(int full, const DSparkCommittedSuffixSource &source)
{
    if (full < 0 || full > source.capacity || full > source.contextLimit) __trap();
    return min(full, source.window);
}

/**
 * @brief Publish one exact packed KV row through the original normalization, RoPE and byte codec.
 * @details A split producer keeps its canonical order; the final sum lives only in this CTA's
 * shared row. Every row may write only its own unique modulo slot, including at a window wrap.
 */
template <bool FoldPartitions>
__global__ __launch_bounds__(cuda_detail::kThreads) void packCommittedDSparkKVKernel(CountedKVWork a)
{
    const int full = *a.source.liveRows;
    const int rows = liveSuffix(full, a.source);
    if (rows <= 0 || gridDim.x != static_cast<unsigned>(rows * a.layers)) __trap();
    const int row = static_cast<int>(blockIdx.x) % rows, layer = static_cast<int>(blockIdx.x) / rows;
    const float *const projected = a.projected[layer];
    const auto *positions = a.source.targetPositions + full - rows;
    const int first = a.source.targetPositions[0];
    const int position = positions[row];
    const auto &seats = a.source.seats;
    // Rows of several requests each have a place of their own. All others are one run of positions.
    if (seats.eachRow ? position < 0 || position >= a.source.contextLimit || full != rows
                      : first < 0 || first > a.source.contextLimit - full || position != first + (full - rows) + row) __trap();
    const std::uint32_t seat = seats.seat ? seats.seat[seats.eachRow ? row : 0] : 0u;
    if (seat >= static_cast<std::uint32_t>(seats.count)) __trap();
    const int dim = a.format.headDim;
    __shared__ float vec[kMaxHeadDim];
    __shared__ float scratch[cuda_detail::kThreads];
    __shared__ int exponents[kMaxHeadDim / kFP4BlockSize];
    const int rowBegin = row * dim;
    for (int d = threadIdx.x; d < dim; d += cuda_detail::kThreads)
    {
        if constexpr (FoldPartitions)
            vec[d] = ::llaminar2::cuda::canonicalKpartSum(projected, rowBegin + d, a.planePitch, a.planes);
        else
            vec[d] = projected[rowBegin + d];
    }
    __syncthreads();
    const HeadNormRopeArgs projection{.headDim = dim, .normalize = true, .eps = a.eps,
        .gain = a.gain[layer], .rope = a.rope, .positions = positions};
    cuda_detail::normalizeAndRotateHead(vec, scratch, projection, row);
    auto *entry = a.ring[layer] + (static_cast<std::size_t>(seat) * a.source.window + position % a.source.window) * a.format.entryBytes();
    cuda_detail::packKVShared(a.format, vec, exponents, entry);
}

/** @brief Work of counted BF16 projections of the same rows. */
struct CountedBF16Work
{
    static constexpr int kRows = 12, kWarpColumns = 2, kColumns = kWarpColumns * cuda_detail::kThreads / 32; ///< Rows and columns of a block.
    static constexpr int kChunk = 512, kSegment = 4 * kChunk; ///< Reduction elements requested together, and in shared memory at a time.
    static constexpr int kSharedBytes = kRows * kSegment * static_cast<int>(sizeof(float));
    DSparkCommittedRows rows;
    const float *input;
    const std::uint16_t *weights[kDSparkCommittedFamily];
    float *output[kDSparkCommittedFamily];
    int matrices, columns, reduction, common;
};

__device__ __forceinline__ int liveRows(const DSparkCommittedRows &rows)
{
    const int count = *rows.live;
    if (count < 0 || count > rows.capacity) __trap();
    return min(count, rows.pitch);
}

/**
 * @brief Warp w computes the columns 2w and 2w + 1 of the tile. Lane l adds the elements l, l + 32, ... of the reduction in this order, then the lanes are
 * joined pairwise at distances 16, 8, 4, 2, 1.
 * @details Every block reads its input rows once for all of its columns. With eight columns and a chunk of 512 elements at a time, reading the rows again and
 * again took most of the time. Isolated on an H100 NVL with a cold L2, 4,096 x 8,192, 4/8/12 rows: 50/65/84 us instead of 87/144/192 us, same bits.
 */
__global__ __launch_bounds__(cuda_detail::kThreads, 1) void projectCommittedBF16Kernel(const __grid_constant__ CountedBF16Work a)
{
    using W = CountedBF16Work;
    constexpr int kSteps = W::kChunk / 32;
    extern __shared__ __align__(16) float x[]; // [kRows][kSegment]
    const int live = liveRows(a.rows), tiles = (a.columns + W::kColumns - 1) / W::kColumns;
    const int matrix = static_cast<int>(blockIdx.x) / tiles % a.matrices;
    const std::uint16_t *const weights = a.weights[matrix];
    const int first = static_cast<int>(blockIdx.x) / (tiles * a.matrices) * W::kRows, rows = min(W::kRows, live - first);
    const int column = static_cast<int>(blockIdx.x) % tiles * W::kColumns + static_cast<int>(threadIdx.x >> 5) * W::kWarpColumns, lane = threadIdx.x & 31;
    if (rows <= 0) __trap();
    float sum[W::kWarpColumns][W::kRows] = {};
#pragma unroll 1
    for (int segment = 0; segment < a.reduction; segment += W::kSegment)
    {
        const int count = min(W::kSegment, a.reduction - segment);
        const bool shared = segment < a.common; // Only the first row of a group has work here. The others continue from its chains.
        if (a.common && segment == a.common)
#pragma unroll
            for (int n = 0; n < W::kWarpColumns; ++n)
#pragma unroll
                for (int r = 0; r < W::kRows; ++r) sum[n][r] = sum[n][r - r % kDSparkForkedRows];
        __syncthreads();
#pragma unroll 1
        for (int r = 0; r < rows; r += shared ? kDSparkForkedRows : 1)
#pragma unroll 8 // The reads of a row are requested together. One by one, waiting for them took as long as the whole projection.
            for (int k = threadIdx.x; k < count; k += cuda_detail::kThreads)
                x[r * W::kSegment + k] = a.input[static_cast<std::size_t>(first + r) * a.reduction + segment + k];
        __syncthreads();
#pragma unroll 1
        for (int k = 0; k < count; k += W::kChunk)
        {
            unsigned short w[W::kWarpColumns][kSteps];
#pragma unroll
            for (int j = 0; j < kSteps; ++j)
#pragma unroll
                for (int n = 0; n < W::kWarpColumns; ++n) // Behind the last column a warp reads that column again and does not publish it.
                    w[n][j] = weights[static_cast<std::size_t>(min(column + n, a.columns - 1)) * a.reduction + segment + k + 32 * j + lane];
#pragma unroll
            for (int r = 0; r < W::kRows; ++r)
                if (r < rows && (r % kDSparkForkedRows == 0 || !shared))
#pragma unroll
                    for (int j = 0; j < kSteps; ++j)
                    {
                        const float v = x[r * W::kSegment + k + 32 * j + lane];
#pragma unroll
                        for (int n = 0; n < W::kWarpColumns; ++n) sum[n][r] = __fmaf_rn(v, __uint_as_float(static_cast<unsigned>(w[n][j]) << 16), sum[n][r]);
                    }
        }
    }
#pragma unroll
    for (int n = 0; n < W::kWarpColumns; ++n)
#pragma unroll
        for (int r = 0; r < W::kRows; ++r)
            if (r < rows)
            {
                float total = sum[n][r];
#pragma unroll
                for (int distance = 16; distance; distance >>= 1) total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, distance));
                if (!lane && column + n < a.columns) a.output[matrix][static_cast<std::size_t>(first + r) * a.columns + column + n] = total;
            }
}

/** @return Exact overflow-checked native address interval for a cold span. */
std::pair<std::uintptr_t, std::uintptr_t> interval(const void *p, std::size_t bytes, std::size_t alignment)
{
    const auto begin = reinterpret_cast<std::uintptr_t>(p);
    if (!p || !bytes || begin % alignment || bytes > std::numeric_limits<std::uintptr_t>::max() - begin)
        throw std::invalid_argument("DeepSeek-V4 DSpark invalid native context interval");
    return {begin, begin + bytes};
}

/** @brief Require a unique write interval, disjoint from all input owners. */
void requireDisjoint(std::pair<std::uintptr_t, std::uintptr_t> write,
    std::initializer_list<std::pair<std::uintptr_t, std::uintptr_t>> reads)
{
    for (const auto &read : reads)
        if (read.first < write.second && write.first < read.second)
            throw std::invalid_argument("DeepSeek-V4 DSpark context output aliases a native source");
}

/** @return Whether two layers write one record format with one RoPE and norm epsilon. */
bool sameKVPolicy(const DSparkCommittedSuffixKVArgs &x, const DSparkCommittedSuffixKVArgs &y)
{
    return x.format.headDim == y.format.headDim && x.format.ropeDim == y.format.ropeDim && x.eps == y.eps && x.rope.ropeDim == y.rope.ropeDim && x.rope.base == y.rope.base &&
        x.rope.yarn == y.rope.yarn && x.rope.factor == y.rope.factor && x.rope.rampLow == y.rope.rampLow && x.rope.rampHigh == y.rope.rampHigh;
}

/** @return Original bounded retained pitch after authenticating the original count/position view. */
int requireSource(DSparkCommittedSuffixSource source)
{
    if (source.capacity <= 0 || source.window <= 0 || source.window > source.contextLimit)
        throw std::invalid_argument("DeepSeek-V4 DSpark requires a bounded original chunk and committed window");
    requireDisjoint(interval(source.liveRows, sizeof(std::int32_t), alignof(std::int32_t)),
        {interval(source.targetPositions, static_cast<std::size_t>(source.capacity) * sizeof(std::int32_t), alignof(std::int32_t))});
    if (source.seats.count <= 0 || (!source.seats.seat && (source.seats.count != 1 || source.seats.eachRow)) || (source.seats.eachRow && source.capacity > source.window))
        throw std::invalid_argument("DeepSeek-V4 DSpark context has rings of several requests without their seats, or more rows of them than it keeps");
    return std::min(source.capacity, source.window);
}

/** @brief Add a kernel with @p blocksPerRow blocks per live row to @p chain, or record it alone. */
template <class Args>
void recordContextPrimitive(DSparkCommittedSuffixSource source, const Args &args, void *operation, void *stream, CUDACountedLaunches *chain, unsigned blocksPerRow = 1)
{
    const auto native = cuda_detail::explicitStream(stream);
    CUDACountedLaunches alone;
    (chain ? *chain : alone).add(operation, {.count = source.liveRows, .capacity = std::min(source.capacity, source.contextLimit), .kept = source.window, .tiles = blocksPerRow},
        cuda_detail::kThreads, 0u, args);
    if (!chain) alone.record(native);
}
} // namespace

void recordCUDADeepSeekV4DSparkCommittedFCNorm(DSparkCommittedSuffixSource source, std::span<const float> gain,
    std::span<float> projected, float eps, void *stream, CUDACountedLaunches *chain)
{
    const auto pitch = requireSource(source);
    if (gain.empty() || gain.size() > static_cast<std::size_t>(INT_MAX / pitch) ||
        projected.size() != gain.size() * pitch || !std::isfinite(eps) || eps <= 0)
        throw std::invalid_argument("DeepSeek-V4 DSpark FC normalization requires the original FP32 row and gain spans");
    requireDisjoint(interval(projected.data(), projected.size_bytes(), alignof(float)),
        {interval(gain.data(), gain.size_bytes(), alignof(float)), interval(source.liveRows, sizeof(int), alignof(int)),
         interval(source.targetPositions, static_cast<std::size_t>(source.capacity) * sizeof(int), alignof(int))});
    // The ordinary norm uses its original kernel, but the native graph's live
    // grid—not this physical pitch—decides which rows execute.
    const HeadNormRopeArgs norm{.extent = {pitch, nullptr}, .heads = 1, .headDim = static_cast<int>(gain.size()),
        .normalize = true, .eps = eps, .gain = gain.data(), .rope = RopePolicy{.ropeDim = 0}, .data = projected.data()};
    recordContextPrimitive(source, norm, reinterpret_cast<void *>(cuda_detail::headNormRopeKernel), stream, chain); // packCommittedDSparkKVKernel() proves the positions.
}

void recordCUDADeepSeekV4DSparkCommittedSuffixKV(const DSparkCommittedSuffixKVArgs &a, void *stream)
{
    recordCUDADeepSeekV4DSparkCommittedSuffixKV(std::span{&a, 1u}, stream);
}

void recordCUDADeepSeekV4DSparkCommittedSuffixKV(std::span<const DSparkCommittedSuffixKVArgs> layers, void *stream, CUDACountedLaunches *chain)
{
    if (layers.empty() || layers.size() > kDSparkCommittedFamily)
        throw std::invalid_argument("DeepSeek-V4 DSpark KV epilogue takes one to four draft layers");
    const auto &a = layers.front();
    const auto pitch = requireSource(a.source);
    if (!a.format.valid() || a.format.headDim > kMaxHeadDim || a.rope.ropeDim != a.format.ropeDim ||
        a.projectionPlanes <= 0 || pitch > INT_MAX / a.format.headDim || !std::isfinite(a.eps) || a.eps <= 0)
        throw std::invalid_argument("DeepSeek-V4 DSpark requires the original KV projection, norm and packed format");
    const auto plane = static_cast<std::size_t>(pitch) * a.format.headDim;
    if (plane > std::numeric_limits<std::size_t>::max() / sizeof(float) / a.projectionPlanes)
        throw std::invalid_argument("DeepSeek-V4 DSpark KV epilogue planes overflow");
    CountedKVWork work{a.source, a.format, a.rope, a.eps, {}, {}, {}, static_cast<int>(layers.size()), a.projectionPlanes, plane};
    for (std::size_t l = 0; l < layers.size(); ++l)
    {
        const auto &b = layers[l];
        if (b.source.liveRows != a.source.liveRows || b.source.targetPositions != a.source.targetPositions || b.source.capacity != a.source.capacity ||
            b.source.window != a.source.window || b.source.contextLimit != a.source.contextLimit || b.source.seats.seat != a.source.seats.seat ||
            b.source.seats.count != a.source.seats.count || b.source.seats.eachRow != a.source.seats.eachRow || !sameKVPolicy(b, a) ||
            b.projectionPlanes != a.projectionPlanes)
            throw std::invalid_argument("DeepSeek-V4 DSpark KV epilogue joins only layers with one source and one format");
        if (b.gain.size() != static_cast<std::size_t>(a.format.headDim) || b.projected.size() != plane * a.projectionPlanes ||
            b.ring.size() != static_cast<std::size_t>(a.source.seats.count) * a.source.window * a.format.entryBytes())
            throw std::invalid_argument("DeepSeek-V4 DSpark KV epilogue received incomplete planes, gain or packed ring");
        const auto ring = interval(b.ring.data(), b.ring.size_bytes(), alignof(std::uint32_t));
        requireDisjoint(ring, {interval(a.source.liveRows, sizeof(int), alignof(int)),
            interval(a.source.targetPositions, static_cast<std::size_t>(a.source.capacity) * sizeof(int), alignof(int))});
        for (std::size_t o = 0; o < layers.size(); ++o)
        {
            requireDisjoint(ring, {interval(layers[o].projected.data(), layers[o].projected.size_bytes(), alignof(float)),
                interval(layers[o].gain.data(), layers[o].gain.size_bytes(), alignof(float))});
            if (o != l) requireDisjoint(ring, {interval(layers[o].ring.data(), layers[o].ring.size_bytes(), alignof(std::uint32_t))});
        }
        work.gain[l] = b.gain.data();
        work.projected[l] = b.projected.data();
        work.ring[l] = b.ring.data();
    }
    auto *kernel = a.projectionPlanes == 1 ? reinterpret_cast<void *>(packCommittedDSparkKVKernel<false>) :
        reinterpret_cast<void *>(packCommittedDSparkKVKernel<true>);
    recordContextPrimitive(a.source, work, kernel, stream, chain, static_cast<unsigned>(layers.size()));
}

void recordCUDADeepSeekV4DSparkCommittedBF16(DSparkCommittedRows rows, const DSparkCommittedBF16Projection &p, void *stream)
{
    recordCUDADeepSeekV4DSparkCommittedBF16(rows, std::span{&p, 1u}, stream);
}

void recordCUDADeepSeekV4DSparkCommittedBF16(DSparkCommittedRows rows, std::span<const DSparkCommittedBF16Projection> family, void *stream, CUDACountedLaunches *chain)
{
    using W = CountedBF16Work;
    if (family.empty() || family.size() > kDSparkCommittedFamily) throw std::invalid_argument("DeepSeek-V4 DSpark committed BF16 projection takes one to four matrices");
    const auto &p = family.front();
    if (rows.capacity <= 0 || rows.pitch <= 0) throw std::invalid_argument("DeepSeek-V4 DSpark committed BF16 projection needs bounded rows");
    const auto pitch = static_cast<std::size_t>(rows.pitch);
    CountedBF16Work args{rows, p.input.data(), {}, {}, static_cast<int>(family.size()), p.columns, p.reduction, p.common};
    static_assert(W::kRows % kDSparkForkedRows == 0);
    if (p.common < 0 || p.common >= p.reduction || p.common % W::kSegment)
        throw std::invalid_argument("DeepSeek-V4 DSpark committed BF16 projection: the common elements do not end between two segments");
    for (std::size_t m = 0; m < family.size(); ++m)
    {
        const auto &q = family[m];
        if (q.columns != p.columns || q.reduction != p.reduction || q.common != p.common || q.input.data() != p.input.data())
            throw std::invalid_argument("DeepSeek-V4 DSpark committed BF16 projection joins only matrices of one shape and input");
        if (q.columns <= 0 || q.reduction <= 0 || q.reduction % W::kChunk || q.weights.size() != static_cast<std::size_t>(q.columns) * q.reduction ||
            q.input.size() != pitch * q.reduction || q.output.size() != pitch * q.columns)
            throw std::invalid_argument("DeepSeek-V4 DSpark committed BF16 projection has another shape or incomplete operands");
        const auto output = interval(q.output.data(), q.output.size_bytes(), alignof(float));
        requireDisjoint(output, {interval(q.input.data(), q.input.size_bytes(), alignof(float)), interval(rows.live, sizeof(int), alignof(int))});
        for (std::size_t o = 0; o < family.size(); ++o)
        {
            requireDisjoint(output, {interval(family[o].weights.data(), family[o].weights.size_bytes(), alignof(std::uint16_t))});
            if (o != m) requireDisjoint(output, {interval(family[o].output.data(), family[o].output.size_bytes(), alignof(float))});
        }
        args.weights[m] = q.weights.data();
        args.output[m] = q.output.data();
    }
    const auto native = cuda_detail::explicitStream(stream);
    if (cudaFuncSetAttribute(projectCommittedBF16Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, W::kSharedBytes) != cudaSuccess)
        throw std::runtime_error("DeepSeek-V4 DSpark committed BF16 projection cannot have its shared memory");
    CUDACountedLaunches alone;
    (chain ? *chain : alone).add(reinterpret_cast<const void *>(projectCommittedBF16Kernel), {.count = rows.live, .capacity = rows.capacity, .kept = rows.pitch,
        .tasksPerBlock = static_cast<unsigned>(W::kRows), .tiles = static_cast<unsigned>((p.columns + W::kColumns - 1) / W::kColumns) * static_cast<unsigned>(family.size())},
        cuda_detail::kThreads, static_cast<std::size_t>(W::kSharedBytes), args);
    if (!chain) alone.record(native);
}
} // namespace llaminar2::deepseek4
