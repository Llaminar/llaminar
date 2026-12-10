/**
 * @file GPUDeepSeekV4Kernels.cuh
 * @brief Shared CUDA (and future HIP) DeepSeek-V4 primitive kernels.
 *
 * Capture-safe: every launch uses the caller's exact non-default stream, no
 * allocation, synchronization, transfer or host read of device state. Live row
 * counts and positions are read on device only. Per-row arithmetic uses fixed
 * 256-thread trees so results do not depend on row count.
 *
 * Kernel shapes:
 *  - hcRead: one CTA per row (sum of squares over hc*H, Sinkhorn in lane 0).
 *  - headNormRope / compressorPool / rawStore: one CTA per (row, head) / row,
 *    staging the head vector in shared memory for RMS, RoPE, the QAT
 *    rounding (Hadamard butterflies, per-block scale exponents) and packing.
 *  - QAT, Hadamard, record packing/decoding and indexer scoring use the
 *    explicit non-FTZ qat:: operations, so they keep IEEE subnormals and match
 *    the CPU bundle bit-for-bit despite the TU's fast-math policy.
 *  - indexer: bounded passes of scoreRows rows; each pass scores (row, block
 *    tile) into the admitted scratch with exact int8 tensor-core block dots
 *    (m16n8k32 IMMA on FP4-QAT integers, bit-identical to qat::indexerDot),
 *    then runs a per-row 4-pass radix selection of the top-k float keys (ties
 *    by lower id) and an ordered emission split over contiguous per-thread id
 *    ranges.
 *  - sparseAttention: one CTA per (row, 16-head group); every key record is
 *    decoded once per CTA into exact BF16 and shared by the 16 heads through
 *    m16n8k16 BF16 tensor-core MMAs (queries and probabilities as exact
 *    three-term BF16 splits), with a per-tile online softmax.
 *  - The tensor-core paths use sm_80+ mma.sync PTX; a HIP translation unit
 *    needs MFMA equivalents (ROCm is unimplemented for DeepSeek-V4).
 *  - groupedProjection: tiles of 16 rows x 32 outputs; each warp keeps the
 *    single-row per-lane order for 4 outputs, so tiling never changes bits.
 */
#pragma once
#include "DeepSeekV4Kernels.h"
#include "DeepSeekV4DSparkKernels.h"
#include "DeepSeekV4Math.h"
#include "DeepSeekV4VerifierSparseSplits.h"
#include "kernels/common/WindowAttentionSplitWork.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

#if defined(DSV4_CUDA)
#include <cuda_runtime.h>
#define DSV4_NATIVE_STREAM cudaStream_t
#define DSV4_NATIVE_ERROR cudaError_t
#define DSV4_GET_ERROR cudaGetLastError
#define DSV4_ERROR_STRING cudaGetErrorString
#define DSV4_SUCCESS cudaSuccess
#define DSV4_DEFAULT_STREAM cudaStreamLegacy
#define DSV4_THREAD_STREAM cudaStreamPerThread
#define DSV4_FACTORY createCUDADeepSeekV4Kernels
#define DSV4_IMPLEMENTATION CUDADeepSeekV4Kernels
#define DSV4_BACKEND_NAMESPACE cuda_detail
#define DSV4_SHFL_DOWN(v, s) __shfl_down_sync(0xffffffffu, v, s)
#define DSV4_SHFL_XOR(v, s) __shfl_xor_sync(0xffffffffu, v, s)
#else
#error "Compile DeepSeek-V4 GPU primitives through a native backend translation unit"
#endif

namespace llaminar2::deepseek4
{
namespace DSV4_BACKEND_NAMESPACE
{
inline constexpr unsigned kThreads = 256;
inline constexpr unsigned kWarps = kThreads / 32;

__device__ inline void invalidDeviceState() { __trap(); }

__device__ inline int liveRows(RowExtent extent)
{
    const int count = extent.liveRows ? *extent.liveRows : extent.rows;
    if (count < 0 || count > extent.rows) invalidDeviceState();
    return count;
}

/** @brief Fixed-tree CTA sum; every thread receives the total. */
__device__ inline float blockSum(float value, float *scratch)
{
    const unsigned lane = threadIdx.x;
    scratch[lane] = value;
    __syncthreads();
    for (unsigned stride = kThreads / 2; stride > 0; stride /= 2)
    {
        if (lane < stride) scratch[lane] = __fadd_rn(scratch[lane], scratch[lane + stride]);
        __syncthreads();
    }
    const float total = scratch[0];
    __syncthreads();
    return total;
}

__device__ inline float warpSum(float value)
{
    for (int stride = 16; stride > 0; stride /= 2) value += DSV4_SHFL_XOR(value, stride);
    return value;
}

/**
 * @brief Preserve the standalone CUDA RMS inverse when the same body is inlined into a resident wave.
 * @param sum Fixed-tree sum of squares already reduced for this row or head.
 * @param width Original positive number of elements in that reduction.
 * @param epsilon Original model norm epsilon.
 * @return The original FTZ approximate inverse RMS, with division and addition as separate operations.
 *
 * The standalone CUDA bodies used RSQ, while nvcc lowered the same C++
 * expression to SQRT followed by RCP in the cooperative entries. The two
 * sequences produce different rounded values; pin the original instruction
 * sequence so the enclosing grid cannot change visible HC/head bytes.
 */
__device__ __forceinline__ float originalRMSInverse(float sum, int width, float epsilon)
{
    float inverse;
    asm("{\n\t"
        ".reg .f32 ms;\n\t"
        "div.approx.ftz.f32 ms, %1, %2;\n\t"
        "add.ftz.f32 ms, ms, %3;\n\t"
        "rsqrt.approx.ftz.f32 %0, ms;\n\t"
        "}" : "=f"(inverse) : "f"(sum), "f"(static_cast<float>(width)), "f"(epsilon));
    return inverse;
}

// --------------------------------------------------------------------------- hyper-connections
/** @brief Exclusive CTA scratch for one original HC read and RMS publication. */
struct HCReadScratch
{
    float sum[kThreads];
    float pre[4];
    // Lane 0 solves Sinkhorn in the original order; keep the indexed matrix
    // in the CTA's scratch, not a per-thread local frame in cooperative grids.
    float comb[16];
};

/**
 * @brief Execute the original HC read for one live row independently of grid shape.
 * @param a Original mix, gains, trunk and publication views.
 * @param r Live request row owned by this CTA.
 * @param scratch Shared CTA storage; the caller must join before recycling it.
 */
__device__ __forceinline__ void executeHCReadRow(const HCReadArgs &a, int r, HCReadScratch &scratch)
{
    float *const pre = scratch.pre;
    const int hc = a.hc;
    const int width = hc * a.hidden;
    const int mixWidth = a.head ? hc : (2 + hc) * hc;
    const float *x = a.trunk + static_cast<std::size_t>(r) * width;
    float partial = 0.0f;
    for (int i = threadIdx.x; i < width; i += kThreads) partial = fmaf(x[i], x[i], partial);
    const float ss = blockSum(partial, scratch.sum);
    if (threadIdx.x == 0)
    {
        const float rs = originalRMSInverse(ss, width, a.normEps);
        const float *m = a.mixes + static_cast<std::size_t>(r) * mixWidth;
        for (int j = 0; j < hc; ++j) pre[j] = math::sigmoid(m[j] * rs * a.scale[0] + a.base[j]) + a.hcEps;
        if (!a.head)
        {
            float *post = a.post + static_cast<std::size_t>(r) * hc;
            for (int j = 0; j < hc; ++j) post[j] = 2.0f * math::sigmoid(m[hc + j] * rs * a.scale[1] + a.base[hc + j]);
            for (int i = 0; i < hc * hc; ++i) scratch.comb[i] = m[2 * hc + i] * rs * a.scale[2] + a.base[2 * hc + i];
            math::sinkhorn(scratch.comb, hc, a.sinkhornIters, a.hcEps);
            float *dst = a.comb + static_cast<std::size_t>(r) * hc * hc;
            for (int i = 0; i < hc * hc; ++i) dst[i] = scratch.comb[i];
        }
    }
    __syncthreads();
    float *out = a.output + static_cast<std::size_t>(r) * a.hidden;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < a.hidden; d += kThreads)
    {
        float y = 0.0f;
        for (int j = 0; j < hc; ++j) y = fmaf(pre[j], x[static_cast<std::size_t>(j) * a.hidden + d], y);
        out[d] = y;
        if (a.mixed) a.mixed[static_cast<std::size_t>(r) * a.hidden + d] = y;
        sq = fmaf(y, y, sq);
    }
    if (!a.gain) return;
    const float total = blockSum(sq, scratch.sum);
    const float inv = originalRMSInverse(total, a.hidden, a.outputEps);
    for (int d = threadIdx.x; d < a.hidden; d += kThreads) out[d] = out[d] * inv * a.gain[d];
}

/** @brief Original one-CTA-per-row HC adapter; counted launches prove their actual submitted geometry. */
template<bool Counted = false>
__global__ __launch_bounds__(kThreads) void hcReadKernel(HCReadArgs a)
{
    const int row = static_cast<int>(blockIdx.x);
    const int live = liveRows(a.extent);
    if constexpr (Counted)
        if (live == 0 || gridDim.x != static_cast<unsigned>(live)) invalidDeviceState();
    if (row >= live) return;
    __shared__ HCReadScratch scratch;
    executeHCReadRow(a, row, scratch);
}

/** @brief Compile away the optional ordered HC lane observation in ordinary execution. */
struct IgnoreHCOutputLane
{
    /** @brief Discard a published lane without generating extra code. */
    __device__ __forceinline__ void operator()(int, float) const {}
};

/**
 * @brief Apply the original ordered HC write to one complete projection column.
 * @param a Original trunk and coefficient views, also admitting exact in-place publication.
 * @param r Live request row owned by this output task.
 * @param d Physical hidden column owned by the task.
 * @param block Fully reduced, rounded FP32 output column before any HC arithmetic.
 * @param observe Inline observer of each original published lane in arithmetic order.
 */
template<class ObserveLane = IgnoreHCOutputLane>
__device__ __forceinline__ void publishHCColumn(const HCWriteArgs &a, std::size_t r, int d, float block, ObserveLane &&observe = {})
{
    const int hc = a.hc;
    const auto stride = static_cast<std::size_t>(a.hidden);
    const auto base = r * hc * stride;
    const auto *const input = a.trunk + base + d;
    // Read every original lane before publishing any output: trunk/output
    // may alias exactly. Named scalars avoid an address-taken four-float
    // stack array when this leaf appears twice in one cooperative body.
    const float x0 = input[0];
    const float x1 = hc > 1 ? input[stride] : 0.0f;
    const float x2 = hc > 2 ? input[2u * stride] : 0.0f;
    const float x3 = hc > 3 ? input[3u * stride] : 0.0f;
    const float *post = a.post + r * hc;
    const float *comb = a.comb + r * hc * hc;
    for (int k = 0; k < hc; ++k)
    {
        float y = post[k] * block;
        y = fmaf(comb[k], x0, y);
        if (hc > 1) y = fmaf(comb[hc + k], x1, y);
        if (hc > 2) y = fmaf(comb[2 * hc + k], x2, y);
        if (hc > 3) y = fmaf(comb[3 * hc + k], x3, y);
        a.output[base + static_cast<std::size_t>(k) * stride + d] = y;
        observe(k, y);
    }
}

/** @brief Exact live HC column coverage, allowing rounding only in the final partial CTA. */
template<bool Counted>
__device__ __forceinline__ std::size_t hcLiveColumns(RowExtent extent, int hidden)
{
    const auto cells = static_cast<std::size_t>(liveRows(extent)) * hidden;
    if constexpr (Counted)
        if (!cells || gridDim.x != cells / kThreads + (cells % kThreads != 0u)) invalidDeviceState();
    return cells;
}

/** @brief Original one-thread-per-output-column HC publication adapter. */
template<bool Counted = false>
__global__ __launch_bounds__(kThreads) void hcWriteKernel(HCWriteArgs a)
{
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const std::size_t r = index / a.hidden;
    const int d = static_cast<int>(index % a.hidden);
    if (index >= hcLiveColumns<Counted>(a.extent, a.hidden)) return;
    publishHCColumn(a, r, d, a.block[index]);
}

/** @brief Publish the selected live embedding column into every HC copy, without an intermediate write. */
template<bool Counted = false, bool WithImages = false>
__global__ __launch_bounds__(kThreads) void hcExpandKernel(HCExpandArgs a)
{
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const std::size_t r = index / a.hidden;
    const int d = static_cast<int>(index % a.hidden);
    if (index >= hcLiveColumns<Counted>(a.extent, a.hidden)) return;
    const float *source = a.input + index;
    if constexpr (WithImages)
    {
        const int mapped = a.image.sourceRow(static_cast<int>(r));
        if (mapped < 0) invalidDeviceState();
        if (mapped) source = a.image.bank + static_cast<std::size_t>(mapped - 1) * a.hidden + d;
    }
    const float v = *source;
    for (int j = 0; j < a.hc; ++j) a.output[(r * a.hc + j) * a.hidden + d] = v;
}

// --------------------------------------------------------------------------- QAT / packing helpers
/** @brief First chunk position; traps unless live row r carries position start + r. */
__device__ inline int contiguousStart(const std::int32_t *positions, int r)
{
    const int start = positions[0];
    if (start < 0 || positions[r] != start + r) invalidDeviceState();
    return start;
}

/**
 * @brief In-place Hadamard (Sylvester order, scaled by n^-0.5) of a shared vector.
 * @details Every butterfly stage updates disjoint pairs, so the parallel
 * stage order reproduces qat::hadamard bit-for-bit. All threads must call.
 */
__device__ inline void hadamardShared(float *vec, int n)
{
    for (int h = 1; h < n; h *= 2)
    {
        for (int t = threadIdx.x; t < n / 2; t += kThreads)
        {
            const int i = (t / h) * 2 * h + t % h;
            const float x = vec[i], y = vec[i + h];
            vec[i] = qat::addRn(x, y);
            vec[i + h] = qat::subRn(x, y);
        }
        __syncthreads();
    }
    const float scale = qat::hadamardScale(n);
    for (int c = threadIdx.x; c < n; c += kThreads) vec[c] = qat::mulRn(vec[c], scale);
    __syncthreads();
}

/** @brief Per-block scale exponents of a shared vector; all threads must call. */
__device__ inline void blockExponents(const float *vec, int blocks, int blockSize, bool fp4, int *exponents)
{
    for (int b = threadIdx.x; b < blocks; b += kThreads)
    {
        const float amax = qat::absMax(vec + b * blockSize, blockSize);
        exponents[b] = fp4 ? qat::fp4ScaleExponent(amax) : qat::fp8ScaleExponent(amax);
    }
    __syncthreads();
}

/** @brief Apply an ActivationQuant to a shared head vector (qat::apply); all threads must call. */
__device__ inline void quantizeShared(ActivationQuant quant, float *vec, int dim, int ropeDim, int *exponents)
{
    if (quant == ActivationQuant::FP8NopeBF16Rope)
    {
        const int nope = dim - ropeDim;
        blockExponents(vec, nope / kFP8BlockSize, kFP8BlockSize, false, exponents);
        for (int c = threadIdx.x; c < dim; c += kThreads)
        {
            if (c < nope)
            {
                const int k = exponents[c / kFP8BlockSize];
                vec[c] = qat::mulRn(qat::decodeE4M3(qat::encodeE4M3(qat::mulRn(vec[c], qat::exp2i(-k)))), qat::exp2i(k));
            }
            else
                vec[c] = qat::decodeBF16(qat::encodeBF16(vec[c]));
        }
        __syncthreads();
    }
    else if (quant == ActivationQuant::HadamardFP4)
    {
        hadamardShared(vec, dim);
        blockExponents(vec, dim / kFP4BlockSize, kFP4BlockSize, true, exponents);
        for (int c = threadIdx.x; c < dim; c += kThreads)
        {
            const int k = exponents[c / kFP4BlockSize];
            vec[c] = qat::mulRn(qat::decodeE2M1(qat::encodeE2M1(qat::mulRn(vec[c], qat::exp2i(-k)))), qat::exp2i(k));
        }
        __syncthreads();
    }
}

/** @brief qat::packKVEntry of a shared vector; all threads must call. */
__device__ inline void packKVShared(const PackedKVEntryFormat &format, const float *vec, int *exponents,
                                    std::uint8_t *entry)
{
    const int nope = format.nopeDim();
    blockExponents(vec, format.scaleCount(), kFP8BlockSize, false, exponents);
    for (int c = threadIdx.x; c < nope; c += kThreads)
        entry[c] = qat::encodeE4M3(qat::mulRn(vec[c], qat::exp2i(-exponents[c / kFP8BlockSize])));
    for (int c = threadIdx.x; c < format.ropeDim; c += kThreads)
    {
        const std::uint16_t payload = qat::encodeBF16(vec[nope + c]);
        entry[format.ropeOffset() + 2 * c] = static_cast<std::uint8_t>(payload & 0xFFu);
        entry[format.ropeOffset() + 2 * c + 1] = static_cast<std::uint8_t>(payload >> 8);
    }
    for (int b = threadIdx.x; b < format.entryBytes() - format.scaleOffset(); b += kThreads)
        entry[format.scaleOffset() + b] =
            b < format.scaleCount() ? static_cast<std::uint8_t>(exponents[b] + 127) : std::uint8_t{0};
    __syncthreads();
}

/** @brief qat::packIndexerKey of a shared (already rotated) vector; all threads must call. */
__device__ inline void packIndexerShared(const PackedIndexerKeyFormat &format, const float *vec, int *exponents,
                                         std::uint8_t *entry)
{
    blockExponents(vec, format.scaleCount(), kFP4BlockSize, true, exponents);
    for (int t = threadIdx.x; t < format.headDim / 2; t += kThreads)
    {
        const float inverse = qat::exp2i(-exponents[(2 * t) / kFP4BlockSize]);
        entry[t] = static_cast<std::uint8_t>(qat::encodeE2M1(qat::mulRn(vec[2 * t], inverse)) |
                                             (qat::encodeE2M1(qat::mulRn(vec[2 * t + 1], inverse)) << 4));
    }
    for (int b = threadIdx.x; b < format.entryBytes() - format.scaleOffset(); b += kThreads)
        entry[format.scaleOffset() + b] =
            b < format.scaleCount() ? static_cast<std::uint8_t>(exponents[b] + 127) : std::uint8_t{0};
    __syncthreads();
}

// --------------------------------------------------------------------------- norm + rope
/**
 * @brief Apply original RMS, gain and RoPE to a CTA-owned FP32 row in place.
 * @param vec FP32 row in shared or original global storage.
 * @param scratch Shared CTA slots for the original reduction tree.
 * @param a Original normalization and rotary arithmetic policy.
 * @param row Logical row indexing the original position view.
 */
__device__ __forceinline__ void normalizeAndRotateHead(float *vec, float *scratch, const HeadNormRopeArgs &a, int row)
{
    if (a.normalize)
    {
        float partial = 0.0f;
        for (int d = threadIdx.x; d < a.headDim; d += kThreads) partial = fmaf(vec[d], vec[d], partial);
        const float ss = blockSum(partial, scratch);
        const float inv = originalRMSInverse(ss, a.headDim, a.eps);
        for (int d = threadIdx.x; d < a.headDim; d += kThreads) vec[d] = vec[d] * inv * (a.gain ? a.gain[d] : 1.0f);
        __syncthreads();
    }
    if (a.rope.ropeDim > 0)
    {
        const int position = a.positions[row];
        float *tail = vec + (a.headDim - a.rope.ropeDim);
        for (int pair = threadIdx.x; pair < a.rope.ropeDim / 2; pair += kThreads)
        {
            const float angle = static_cast<float>(position) * math::ropeFrequency(a.rope, pair);
            const float c = cosf(angle);
            const float s = a.inverse ? -sinf(angle) : sinf(angle);
            const float x0 = tail[2 * pair], x1 = tail[2 * pair + 1];
            tail[2 * pair] = x0 * c - x1 * s;
            tail[2 * pair + 1] = x0 * s + x1 * c;
        }
        __syncthreads();
    }
}

/** @brief Scratch for one original query, raw-KV or index head transformation. */
struct HeadNormRopeTileScratch
{
    float sum[kThreads];
    float head[kMaxHeadDim];
    int exponents[kMaxHeadDim / kFP4BlockSize];
};

/**
 * @brief Transform exactly one live head with the standalone block's arithmetic.
 * @param a Original norm, RoPE and QAT operands and policy.
 * @param task Index in the live row-major head domain (not a launch-grid coordinate).
 * @param scratch Shared CTA storage exclusively owned through the final stores;
 *        a resident caller must join all threads before reusing this storage.
 */
__device__ __forceinline__ void executeHeadNormRopeTile(const HeadNormRopeArgs &a, int task,
    HeadNormRopeTileScratch &scratch)
{
    const int r = task / a.heads;
    float *v = a.data + static_cast<std::size_t>(task) * a.headDim;
    // RoPE and QAT need the whole head staged. A plain RMS norm wider than
    // the staging buffer (q_a_norm over q_lora_rank) normalizes in place:
    // each thread reads and writes only its own strided channels and the
    // block reduction is unchanged, so the arithmetic is identical.
    const bool in_place = a.headDim > kMaxHeadDim;
    float *vec = in_place ? v : scratch.head;
    if (!in_place)
    {
        for (int d = threadIdx.x; d < a.headDim; d += kThreads) vec[d] = v[d];
        __syncthreads();
    }
    normalizeAndRotateHead(vec, scratch.sum, a, r);
    if (in_place) return;
    quantizeShared(a.quant, vec, a.headDim, a.rope.ropeDim, scratch.exponents);
    for (int d = threadIdx.x; d < a.headDim; d += kThreads) v[d] = vec[d];
}

/** @brief Original one-CTA-per-head launch adapter. */
__global__ __launch_bounds__(kThreads) void headNormRopeKernel(HeadNormRopeArgs a)
{
    const int task = static_cast<int>(blockIdx.x);
    if (task / a.heads >= liveRows(a.extent)) return;
    __shared__ HeadNormRopeTileScratch scratch;
    executeHeadNormRopeTile(a, task, scratch);
}

// --------------------------------------------------------------------------- compressor
__global__ __launch_bounds__(kThreads) void compressorStoreKernel(CompressorStoreArgs a)
{
    const int width = a.geometry.projectionWidth();
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const std::size_t r = index / width;
    const int c = static_cast<int>(index % width);
    const int live = liveRows(a.extent);
    if (r >= static_cast<std::size_t>(live)) return;
    const int start = contiguousStart(a.positions, static_cast<int>(r));
    const int pos = start + static_cast<int>(r);
    const int states = a.geometry.stateRows();
    // Only the final stateRows() positions survive; each slot has one writer.
    if (pos <= start + live - 1 - states) return;
    const std::size_t slot = static_cast<std::size_t>(pos % states) * width + c;
    a.stateKV[slot] = a.kv[index];
    a.stateScore[slot] = a.score[index] + a.ape[static_cast<std::size_t>(pos % a.geometry.ratio) * width + c];
}

/** @brief One CTA's compressor scratch; resident ingress overlays it with projection and head work. */
struct CompressorIntervalScratch
{
    float reduction[kThreads];
    float vec[kMaxHeadDim];
    int exponents[kMaxHeadDim / kFP4BlockSize];
};

/**
 * @brief Publish the original ordered pool value using one CTA's immutable old carry view.
 * @param a Original projections, banks and numerical policy.
 * @param start First absolute position owned by this invocation's fresh projections.
 * @param block Absolute interval known to have completed.
 * @param bank Exclusive CTA storage, already joined after its preceding use.
 */
template <class PoolArgs>
__device__ __forceinline__ void publishCompletedCompressorInterval(const PoolArgs &a, int start, int block,
    CompressorIntervalScratch &bank, int destination = -1)
{
    const auto &g = a.geometry;
    if (block >= g.poolRows) invalidDeviceState();
    auto &scratch = bank.reduction;
    auto &vec = bank.vec;
    auto &exponents = bank.exponents;
    const int width = g.projectionWidth();
    const int states = g.stateRows();
    const int d = g.headDim;
    const int first = block * g.ratio;
    const int entries = g.overlap() ? 2 * g.ratio : g.ratio;
    // Projection of position p: the chunk scratch, else the carried state.
    const auto kvAt = [&](int p, int ch) {
        return p >= start ? a.kv[static_cast<std::size_t>(p - start) * width + ch]
                          : a.stateKV[static_cast<std::size_t>(p % states) * width + ch];
    };
    const auto scoreAt = [&](int p, int ch) {
        if (p < start) return a.stateScore[static_cast<std::size_t>(p % states) * width + ch];
        const float local = a.score[static_cast<std::size_t>(p - start) * width + ch];
        if constexpr (std::is_same_v<PoolArgs, CompressorPoolArgs>)
            return local + a.ape[static_cast<std::size_t>(p % g.ratio) * width + ch];
        else return local; // The tentative score producer already applied APE.
    };
    float sq = 0.0f;
    for (int c = threadIdx.x; c < d; c += kThreads)
    {
        float m = -FLT_MAX;
        for (int e = 0; e < entries; ++e)
        {
            const bool prev = g.overlap() && e < g.ratio;
            const int p = prev ? first - g.ratio + e : first + (g.overlap() ? e - g.ratio : e);
            if (p < 0) continue;
            m = fmaxf(m, scoreAt(p, prev ? c : (g.overlap() ? d + c : c)));
        }
        float sum = 0.0f, acc = 0.0f;
        for (int e = 0; e < entries; ++e)
        {
            const bool prev = g.overlap() && e < g.ratio;
            const int p = prev ? first - g.ratio + e : first + (g.overlap() ? e - g.ratio : e);
            if (p < 0) continue;
            const int ch = prev ? c : (g.overlap() ? d + c : c);
            const float w = expf(scoreAt(p, ch) - m);
            sum += w;
            acc = fmaf(w, kvAt(p, ch), acc);
        }
        const float value = acc / sum;
        vec[c] = value;
        sq = fmaf(value, value, sq);
    }
    const float ss = blockSum(sq, scratch);
    const float inv = 1.0f / sqrtf(ss / static_cast<float>(d) + a.eps);
    for (int c = threadIdx.x; c < d; c += kThreads) vec[c] = vec[c] * inv * a.gain[c];
    __syncthreads();
    float *tail = vec + (d - a.rope.ropeDim);
    for (int pair = threadIdx.x; pair < a.rope.ropeDim / 2; pair += kThreads)
    {
        const float angle = static_cast<float>(block * g.ratio) * math::ropeFrequency(a.rope, pair);
        const float c = cosf(angle), s = sinf(angle);
        const float x0 = tail[2 * pair], x1 = tail[2 * pair + 1];
        tail[2 * pair] = x0 * c - x1 * s;
        tail[2 * pair + 1] = x0 * s + x1 * c;
    }
    __syncthreads();
    const int outputBlock = std::is_same_v<PoolArgs, CompressorPoolArgs> ? block : destination;
    std::uint8_t *entry = a.pool + static_cast<std::size_t>(outputBlock) * g.entryBytes();
    if (g.stream == CompressedStream::Attention)
        packKVShared({d, g.ropeDim}, vec, exponents, entry);
    else
    {
        hadamardShared(vec, d);
        packIndexerShared({d}, vec, exponents, entry);
    }
}

/** @brief Fixed prefill writers still use one CTA's exclusive compact-pool scratch. */
__device__ __forceinline__ void publishCompletedCompressorInterval(const CompressorPoolArgs &a, int start, int block)
{
    __shared__ CompressorIntervalScratch bank;
    publishCompletedCompressorInterval(a, start, block, bank);
}

/** @brief Preserve the original separate prefill pooling and carry lifetimes. */
__global__ __launch_bounds__(kThreads) void compressorPoolKernel(CompressorPoolArgs a)
{
    const int r = static_cast<int>(blockIdx.x);
    if (r >= liveRows(a.extent)) return;
    const int start = contiguousStart(a.positions, r);
    const int pos = start + r;
    if ((pos + 1) % a.geometry.ratio == 0)
        publishCompletedCompressorInterval(a, start, pos / a.geometry.ratio);
}

#if defined(DSV4_CUDA)
/**
 * @brief Commit the original CUDA M1 carry, including its compact pool entry only when due.
 * @param a Original fixed one-row input and carried read roots.
 * @param stateKV Writable alias of the original KV carry.
 * @param stateScore Writable alias of the original score carry.
 * @details A completed interval reads the entire old carry. The inter-phase
 * barrier must precede every store, even though only one slot is overwritten.
 * Prefill continues to join separate pool CTAs before replacing carried rows.
 */
__device__ __forceinline__ void commitCompressorSingleRow(const CompressorPoolArgs &a,
    float *stateKV, float *stateScore, CompressorIntervalScratch &scratch)
{
    const auto &g = a.geometry;
    const int pos = contiguousStart(a.positions, 0);
    if (pos < 0 || pos / g.ratio >= g.poolRows) invalidDeviceState();
    if (pos % g.ratio == g.ratio - 1)
    {
        publishCompletedCompressorInterval(a, pos, pos / g.ratio, scratch);
        __syncthreads();
    }
    const int width = g.projectionWidth();
    const auto slot = static_cast<std::size_t>(pos % g.stateRows()) * width;
    const auto bias = static_cast<std::size_t>(pos % g.ratio) * width;
    for (int c = threadIdx.x; c < width; c += kThreads)
    {
        stateKV[slot + c] = a.kv[c];
        stateScore[slot + c] = a.score[c] + a.ape[bias + c];
    }
}

/** @brief Original standalone arithmetic oracle for the same fixed-row commit. */
__global__ __launch_bounds__(kThreads) void compressorCommitSingleRowKernel(CompressorPoolArgs a,
    float *stateKV, float *stateScore)
{
    __shared__ CompressorIntervalScratch scratch;
    commitCompressorSingleRow(a, stateKV, stateScore, scratch);
}
#endif

/** @brief Exact CTA scratch, overlaid with projection scratch by the fused caller. */
struct RawRingPackScratch
{
    float vec[kMaxHeadDim];
    int exponents[kMaxHeadDim / kFP4BlockSize];
};

/** @brief Pack one surviving row into its exact original raw-ring slot. */
__device__ __forceinline__ void packRawRingRow(const RawStoreArgs &a, int r, int pos, RawRingPackScratch &scratch)
{
    const float *src = a.kv + static_cast<std::size_t>(r) * a.format.headDim;
    for (int c = threadIdx.x; c < a.format.headDim; c += kThreads) scratch.vec[c] = src[c];
    __syncthreads();
    packKVShared(a.format, scratch.vec, scratch.exponents,
                 a.ring + static_cast<std::size_t>(pos % a.window) * a.format.entryBytes());
}

__device__ __forceinline__ void packRawRingRow(const RawStoreArgs &a, int r, int pos)
{
    __shared__ RawRingPackScratch scratch;
    packRawRingRow(a, r, pos, scratch);
}

/** @brief Standalone adapter for declared raw publications outside a native live program. */
__global__ __launch_bounds__(kThreads) void rawStoreKernel(RawStoreArgs a)
{
    const int r = static_cast<int>(blockIdx.x);
    const int live = liveRows(a.extent);
    if (r >= live) return;
    const int start = contiguousStart(a.positions, r);
    const int pos = start + r;
    if (pos > start + live - 1 - a.window) packRawRingRow(a, r, pos);
}

// --------------------------------------------------------------------------- indexer
static_assert(kDeepSeekV4IndexerScoreThreads == static_cast<int>(kThreads),
              "the indexer score grid helper assumes the shared CTA width");

inline constexpr int kIndexerHeadTile = 16;                       ///< Heads per integer MMA (M).
inline constexpr int kIndexerQueryPad = 16;                       ///< Bytes past headDim per staged query row.
inline constexpr int kIndexerDotStride = static_cast<int>(kThreads) + 8; ///< FP32 row stride of the head-tile dots.
static_assert(kFP4BlockSize == 32, "one FP4 block is one warp-wide query staging step and one m16n8k32 reduction");

/** @brief Dynamic shared bytes of the integer indexer query: int8 rows plus one basis per (head, block). */
inline std::size_t indexerScoreSharedBytes(int heads, int headDim)
{
    const std::size_t rows = static_cast<std::size_t>((heads + kIndexerHeadTile - 1) / kIndexerHeadTile) * kIndexerHeadTile;
    return rows * static_cast<std::size_t>(headDim + kIndexerQueryPad) +
           rows * static_cast<std::size_t>(headDim / kFP4BlockSize) * sizeof(int);
}

/**
 * @brief Tensor-core D += A * B for one m16n8k32 signed int8 tile with int32 accumulation.
 * @details CUDA-only (sm_80+) PTX. Fragment ownership (g = lane / 4,
 * t = lane % 4): A rows g and g + 8, bytes 4t..4t + 3 (+ 16); B column g,
 * rows 4t..4t + 3 (+ 16); C rows g and g + 8, columns 2t and 2t + 1.
 */
__device__ inline void mmaS8(int (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/**
 * @brief Four packed E2M1 nibbles (element j in bits 4j..4j + 3) as int8 qat::e2m1Twice values.
 * @details A byte permutation looks up the magnitudes {0, 1, 2, 3, 4, 6, 8, 12};
 * a second one spreads the sign bits into byte masks and (m ^ s) - s negates.
 */
__device__ inline std::uint32_t e2m1TwiceX4(std::uint32_t nibbles)
{
    const std::uint32_t magnitude = __byte_perm(0x03020100u, 0x0C080604u, nibbles & 0x7777u);
    const std::uint32_t sign = __byte_perm(0x0000FF00u, 0u, (nibbles >> 3) & 0x1111u);
    return __vsub4(magnitude ^ sign, sign);
}

/** @brief Stage the original exact FP4 query integers and exponent bases.
 * The owning CTA publishes all requested rows with its own barrier. */
__device__ __forceinline__ void stageIndexerIntegerQuery(const float *query, int heads,
    int dim, int blocks, int paddedHeads, int stride, std::int8_t *integers, int *basis)
{
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    for (int hb = warp; hb < paddedHeads * blocks; hb += static_cast<int>(kWarps))
    {
        const int h = hb / blocks, blk = hb % blocks;
        const float v = h < heads ? query[static_cast<std::size_t>(h) * dim + blk * kFP4BlockSize + lane] : 0.0f;
        const int maxClass = static_cast<int>(__reduce_max_sync(0xffffffffu,
            static_cast<unsigned>(qat::indexerExponentClass(v))));
        const int b = qat::indexerQueryBasis(maxClass);
        int integer = 0;
        if (!qat::indexerQueryInteger(v, b, integer)) invalidDeviceState();
        integers[h * stride + blk * kFP4BlockSize + lane] = static_cast<std::int8_t>(integer);
        if (lane == 0) basis[hb] = b;
    }
}

/** @brief CTA-owned IMMA dot publication, separate from the variable query bank. */
struct alignas(16) IndexerDotScratch { float dots[kIndexerHeadTile][kIndexerDotStride]; };

/**
 * @brief Score kernel for one bounded pass: grid (row sweep CTA, pass row).
 * @details gridDim.x is deepSeekV4IndexerScoreGridX(poolRows); the CTAs of a
 * row grid-stride over its visible pool blocks, 256 blocks per sweep. The
 * visibility test precedes the query staging, so a CTA without a visible
 * block reads nothing else.
 *
 * Integer formulation (bit-identical to qat::indexerDot / the CPU bundle):
 * each warp stages one 32-value FP4-QAT query block as exact int8 integers
 * and its basis exponent (qat::indexerQueryInteger; a value that is not an
 * FP4-QAT multiple traps). Per sweep, warp w scores pool blocks
 * [32w, 32w + 32): for every 16-head tile and FP4 block, one m16n8k32 int8
 * MMA per 8 pool blocks yields the exact integer block sums S, which become
 * the identical binary32 block (qat::indexerBlockValue) and enter
 * fmaRn(block, 2^kk, dot) in ascending block order. The tile's dots are
 * published to shared memory and the thread owning a pool block folds the
 * 16 heads into its score in ascending head order (qat::indexerAccumulate),
 * so the score keeps the CPU's operation sequence exactly.
 */
template <class IndexerArgs>
__device__ __forceinline__ void scoreVisibleIndexerTile(const IndexerArgs &a, int r, int passRow,
    int visible, int first, int stride, std::uint8_t *indexerShared, IndexerDotScratch &bank,
    int poolStride = 0, int pendingBase = 0)
{
    const int dim = a.format.headDim;
    const int blocks = a.format.scaleCount();
    const int heads16 = (a.heads + kIndexerHeadTile - 1) / kIndexerHeadTile * kIndexerHeadTile;
    const int qStride = dim + kIndexerQueryPad;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int g = lane / 4, t = lane % 4;
    auto *qInt = reinterpret_cast<std::int8_t *>(indexerShared);                    // [heads16][qStride]
    auto *basis = reinterpret_cast<int *>(indexerShared + static_cast<std::size_t>(heads16) * qStride); // [heads16][blocks]
    auto &dots = bank.dots;

    // Stage the row's query: one warp per (head, FP4 block), one value per lane.
    const float *q = a.query + static_cast<std::size_t>(r) * a.heads * dim;
    stageIndexerIntegerQuery(q, a.heads, dim, blocks, heads16, qStride, qInt, basis);
    __syncthreads();

    const float *w = a.weights + static_cast<std::size_t>(r) * a.heads;
    if constexpr (std::is_same_v<IndexerArgs, IndexerTopKArgs>) poolStride = a.poolRows;
    float *rowScores = a.scores + static_cast<std::size_t>(passRow) * poolStride;
    const std::size_t entryBytes = static_cast<std::size_t>(a.format.entryBytes());
    const int scaleOffset = a.format.scaleOffset();
    // The ordinary specialization resolves to a single direct bank. The
    // tentative view substitutes only keys at or above the committed cursor.
    const auto keyAt = [&](int id) {
        if constexpr (!std::is_same_v<IndexerArgs, IndexerTopKArgs>)
            if (id >= pendingBase) return a.pendingPool + static_cast<std::size_t>(id - pendingBase) * entryBytes;
        return a.pool + static_cast<std::size_t>(id) * entryBytes;
    };
    for (int tile = first; tile < visible; tile += stride) // CTA-uniform
    {
        float score = 0.0f;
        for (int h0 = 0; h0 < a.heads; h0 += kIndexerHeadTile)
        {
            float dot[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) dot[n][i] = 0.0f;
            const std::int8_t *rowLo = qInt + (h0 + g) * qStride;
            const std::int8_t *rowHi = rowLo + 8 * qStride;
            for (int blk = 0; blk < blocks; ++blk)
            {
                const int off = blk * kFP4BlockSize + 4 * t;
                const std::uint32_t af[4] = {*reinterpret_cast<const std::uint32_t *>(rowLo + off),
                                             *reinterpret_cast<const std::uint32_t *>(rowHi + off),
                                             *reinterpret_cast<const std::uint32_t *>(rowLo + off + 16),
                                             *reinterpret_cast<const std::uint32_t *>(rowHi + off + 16)};
                const int basisLo = basis[(h0 + g) * blocks + blk];
                const int basisHi = basis[(h0 + g + 8) * blocks + blk];
#pragma unroll
                for (int n = 0; n < 4; ++n)
                {
                    const int col0 = tile + warp * 32 + n * 8;
                    std::uint32_t b0 = 0u, b1 = 0u;
                    if (col0 + g < visible)
                    {
                        // Elements 4t..4t + 3 (+ 16) of the block: bytes 2t, 2t + 1 (+ 8).
                        const std::uint8_t *nib = keyAt(col0 + g) + blk * (kFP4BlockSize / 2) + 2 * t;
                        b0 = e2m1TwiceX4(*reinterpret_cast<const std::uint16_t *>(nib));
                        b1 = e2m1TwiceX4(*reinterpret_cast<const std::uint16_t *>(nib + 8));
                    }
                    int c[4] = {0, 0, 0, 0};
                    mmaS8(c, af, b0, b1);
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                    {
                        const int b = col0 + 2 * t + j;
                        const float keyScale =
                            b < visible ? qat::exp2i(static_cast<int>(
                                              keyAt(b)[scaleOffset + blk]) - 127)
                                        : 0.0f;
                        dot[n][j] = qat::fmaRn(qat::indexerBlockValue(c[j], basisLo), keyScale, dot[n][j]);
                        dot[n][2 + j] = qat::fmaRn(qat::indexerBlockValue(c[2 + j], basisHi), keyScale, dot[n][2 + j]);
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < 4; ++n)
            {
                const int col = warp * 32 + n * 8 + 2 * t;
                *reinterpret_cast<float2 *>(&dots[g][col]) = make_float2(dot[n][0], dot[n][1]);
                *reinterpret_cast<float2 *>(&dots[g + 8][col]) = make_float2(dot[n][2], dot[n][3]);
            }
            __syncthreads();
            const int tileHeads = min(kIndexerHeadTile, a.heads - h0);
            for (int j = 0; j < tileHeads; ++j)
                score = qat::indexerAccumulate(score, dots[j][threadIdx.x], w[h0 + j], a.weightScale);
            __syncthreads();
        }
        if (tile + static_cast<int>(threadIdx.x) < visible) rowScores[tile + threadIdx.x] = score;
    }
}

/** @brief Original fixed-launch score scratch for uncombined score lanes. */
__device__ __forceinline__ void scoreVisibleIndexerTile(const IndexerTopKArgs &a, int r, int passRow,
    int visible, int first, int stride)
{
    extern __shared__ __align__(16) std::uint8_t indexerShared[];
    __shared__ IndexerDotScratch bank;
    scoreVisibleIndexerTile(a, r, passRow, visible, first, stride, indexerShared, bank);
}

/** @brief Standalone score publication keeps the original fixed-shape diagnostic operator. */
__global__ __launch_bounds__(kThreads) void indexerScoreKernel(IndexerTopKArgs a, int rowBase)
{
    const int passRow = static_cast<int>(blockIdx.y);
    const int row = rowBase + passRow;
    if (row >= liveRows(a.extent)) return;
    const int visible = min((a.positions[row] + 1) / a.ratio, a.poolRows);
    const int first = static_cast<int>(blockIdx.x) * kThreads;
    if (first < visible)
        scoreVisibleIndexerTile(a, row, passRow, visible, first, static_cast<int>(gridDim.x) * kThreads);
}

/** @brief Order-preserving map of a float to an unsigned key (larger float -> larger key). */
__device__ inline unsigned orderedKey(float value)
{
    // Bit-level zero test (an FTZ compare would also map subnormals to zero);
    // -0 ties +0, as in the CPU comparator.
    const unsigned raw = __float_as_uint(value);
    const unsigned bits = (raw & 0x7FFFFFFFu) == 0 ? 0u : raw;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

/** @brief One CTA's radix and stable rank work at the selected-row frontier. */
struct IndexerShortlistScratch
{
    unsigned histogram[256], prefix, prefixMask, remaining;
    int aboveBefore[kThreads], tiesBefore[kThreads];
};

/** @brief Publish the original ascending shortlist for one row, with no score reads when all keys fit. */
template <class IndexerArgs>
__device__ __forceinline__ void publishIndexerShortlistRow(const IndexerArgs &a, int r, int passRow,
    int visible, bool skipAllFitScores, IndexerShortlistScratch &bank, int poolStride = 0)
{
    const int keep = min(a.topK, visible);
    std::int32_t *out = a.selected + static_cast<std::size_t>(r) * a.topK;
    if (skipAllFitScores && visible <= a.topK)
    {
        for (auto k = static_cast<int>(threadIdx.x); k < a.topK; k += kThreads) out[k] = k < keep ? k : -1;
        return;
    }
    if constexpr (std::is_same_v<IndexerArgs, IndexerTopKArgs>) poolStride = a.poolRows;
    const float *scores = a.scores + static_cast<std::size_t>(passRow) * poolStride;
    auto &histogram = bank.histogram;
    auto &prefix = bank.prefix;
    auto &prefixMask = bank.prefixMask;
    auto &remaining = bank.remaining;
    if (threadIdx.x == 0) { prefix = 0; prefixMask = 0; remaining = static_cast<unsigned>(keep); }
    __syncthreads();
    // Four 8-bit passes from the most significant digit locate the keep-th
    // largest key T and how many ties at T must be admitted (`remaining`).
    for (int shift = 24; shift >= 0 && keep > 0; shift -= 8)
    {
        histogram[threadIdx.x] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < visible; b += kThreads)
        {
            const unsigned key = orderedKey(scores[b]);
            if ((key & prefixMask) == prefix) atomicAdd(&histogram[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            unsigned need = remaining;
            int digit = 255;
            for (; digit > 0; --digit)
            {
                if (histogram[digit] >= need) break;
                need -= histogram[digit];
            }
            prefix |= static_cast<unsigned>(digit) << shift;
            prefixMask |= 0xFFu << shift;
            remaining = need;
        }
        __syncthreads();
    }
    // Emit keys > T, then the lowest-id `remaining` keys equal to T, in id
    // order. Each thread owns one contiguous id range; a fixed serial scan of
    // the per-thread counts gives every range its output offset and the number
    // of threshold ties before it, so the output equals one in-order scan.
    auto &aboveBefore = bank.aboveBefore;
    auto &tiesBefore = bank.tiesBefore;
    if (keep > 0)
    {
        const int span = (visible + static_cast<int>(kThreads) - 1) / static_cast<int>(kThreads);
        const int begin = min(visible, static_cast<int>(threadIdx.x) * span);
        const int end = min(visible, begin + span);
        int above = 0, ties = 0;
        for (int b = begin; b < end; ++b)
        {
            const unsigned key = orderedKey(scores[b]);
            above += key > prefix;
            ties += key == prefix;
        }
        aboveBefore[threadIdx.x] = above;
        tiesBefore[threadIdx.x] = ties;
        __syncthreads();
        if (threadIdx.x == 0)
        {
            int aboveSum = 0, tieSum = 0;
            for (unsigned t = 0; t < kThreads; ++t)
            {
                const int nextAbove = aboveSum + aboveBefore[t], nextTies = tieSum + tiesBefore[t];
                aboveBefore[t] = aboveSum;
                tiesBefore[t] = tieSum;
                aboveSum = nextAbove;
                tieSum = nextTies;
            }
        }
        __syncthreads();
        int tie = tiesBefore[threadIdx.x];
        int at = aboveBefore[threadIdx.x] + min(tie, static_cast<int>(remaining));
        for (int b = begin; b < end; ++b)
        {
            const unsigned key = orderedKey(scores[b]);
            if (key > prefix)
                out[at++] = b;
            else if (key == prefix && tie++ < static_cast<int>(remaining))
                out[at++] = b;
        }
    }
    if constexpr (std::is_same_v<IndexerArgs, IndexerTopKArgs>)
    {
        __syncthreads();
        for (int i = threadIdx.x; i < a.topK; i += kThreads)
            if (i >= keep) out[i] = -1;
    }
}

/** @brief Fixed-launch shortlist entry uses the same radix bank. */
__device__ __forceinline__ void publishIndexerShortlistRow(const IndexerTopKArgs &a, int r, int passRow,
    int visible, bool skipAllFitScores)
{
    __shared__ IndexerShortlistScratch bank;
    publishIndexerShortlistRow(a, r, passRow, visible, skipAllFitScores, bank);
}

/** @brief Preserve the standalone score/selection boundary for explicit diagnostic callers. */
__global__ __launch_bounds__(kThreads) void indexerSelectKernel(IndexerTopKArgs a, int rowBase)
{
    const int passRow = static_cast<int>(blockIdx.x);
    const int row = rowBase + passRow;
    if (row < liveRows(a.extent))
        publishIndexerShortlistRow(a, row, passRow, min((a.positions[row] + 1) / a.ratio, a.poolRows), false);
}

// --------------------------------------------------------------------------- sparse attention
inline constexpr int kAttentionHeadTile = kDeepSeekV4SparseAttentionHeadTile;    ///< Query heads per CTA (MMA M).
inline constexpr int kAttentionKeyTile = 16;                                    ///< Keys per online-softmax step.
inline constexpr int kAttentionSliceDims = kMaxHeadDim / static_cast<int>(kWarps); ///< Head dims owned by one warp.
inline constexpr int kAttentionKeyStride = kAttentionSliceDims + 8;             ///< BF16 row stride (conflict-free B loads).
inline constexpr int kAttentionScoreStride = kAttentionKeyTile + 8;             ///< FP32 row stride of the score tiles.
inline constexpr int kAttentionSplitTerms = 3;                                  ///< BF16 terms of an exact FP32 split.
static_assert(kAttentionHeadTile * kAttentionKeyTile == static_cast<int>(kThreads),
              "the softmax step assigns one (head, key) score to every thread");
static_assert(kAttentionSliceDims % 16 == 0, "a warp slice is whole m16n8k16 reduction steps");
static_assert(kAttentionKeyStride * sizeof(std::uint16_t) % 16 == 0, "each shared V row starts at an ldmatrix boundary");

// Hopper's measured two-CTA quote keeps three K16 steps of the low Q term
// in shared storage. Forcing that register cap on sm80/86/89 spills; other
// images use the same arithmetic with compiler-managed Q registers.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
inline constexpr int kCountedSparseMinBlocksPerSM = 2;
#else
inline constexpr int kCountedSparseMinBlocksPerSM = 1;
#endif

/**
 * @brief Tensor-core D += A * B for one m16n8k16 BF16 tile with FP32 accumulation.
 * @details CUDA-only (sm_80+) PTX; a HIP port needs the MFMA equivalent.
 * Fragment ownership (g = lane / 4, t = lane % 4): A rows g and g + 8,
 * columns 2t, 2t + 1 (+ 8); B column g, rows 2t, 2t + 1 (+ 8); C rows g and
 * g + 8, columns 2t and 2t + 1.
 */
__device__ inline void mmaBF16(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/**
 * @brief Split an FP32 pair into kAttentionSplitTerms packed BF16 pairs whose sum is exact.
 * @details hi = RN_bf16(x) and x - hi is exact (Sterbenz); a binary32
 * significand has 24 bits and each round-to-nearest BF16 term absorbs at
 * least 8 of them, so three terms reproduce x exactly (barring underflow of
 * the last term). Products of a term with an exactly representable BF16
 * operand are exact in the tensor core, so a three-term product keeps FP32
 * accuracy. The integer encoder and explicit .rn subtraction keep the split
 * independent of the TU's FTZ policy. Element 0 occupies the low half.
 */
__device__ inline void splitBF16(float x0, float x1, std::uint32_t (&terms)[kAttentionSplitTerms])
{
#pragma unroll
    for (int k = 0; k < kAttentionSplitTerms; ++k)
    {
        const std::uint16_t h0 = qat::encodeBF16(x0), h1 = qat::encodeBF16(x1);
        terms[k] = static_cast<std::uint32_t>(h0) | (static_cast<std::uint32_t>(h1) << 16);
        x0 = qat::subRn(x0, qat::decodeBF16(h0));
        x1 = qat::subRn(x1, qat::decodeBF16(h1));
    }
}

/**
 * @brief Exact BF16 payload of one QAT kv channel.
 * @details Packed records decode exactly into BF16: FP8 E4M3 times a normal
 * power-of-two scale has at most 4 significant bits and BF16 rope channels
 * are stored as such. Chunk kv is the same QAT value in FP32 (headNormRope
 * FP8NopeBF16Rope), so its low 16 bits are zero; any other value violates
 * the SparseAttentionArgs::chunkKV contract and traps rather than being
 * silently rounded.
 */
__device__ inline std::uint16_t exactKeyBF16(float value, bool chunk)
{
    const std::uint32_t bits = __float_as_uint(value);
    if (chunk && (bits & 0xFFFFu) != 0u) invalidDeviceState();
    return static_cast<std::uint16_t>(bits >> 16);
}

/**
 * @brief Compressed sparse MQA on tensor cores: one CTA per (row, 16-head group).
 * @details All heads of a row share one MQA key set, so each key record is
 * decoded once per CTA into shared memory (exact BF16) and reused by 16 heads
 * through m16n8k16 BF16 MMAs. Warp w owns head dims
 * [64w, 64w + 64): it computes partial QK^T scores over its slice and later
 * accumulates P V for the same slice (K = V in MLA), so every warp only
 * decodes its own slice of each key.
 *
 * Per 16-key tile: (1) each warp decodes its slice; (2) partial scores
 * S_w = Q_slice K_slice^T with Q held as three exact BF16 terms; (3) every
 * thread owns one (head, key) score, sums the warp partials in ascending warp
 * order, and the 16 threads of a head update its online softmax (fixed XOR
 * trees); (4) each warp rescales its output accumulators and adds P V with P
 * as three exact BF16 terms. The softmax is seeded with the sink (m = sink,
 * l = 1), exactly as the CPU bundle.
 *
 * Numerical contract: the CPU tolerance of the previous per-head kernel
 * (products are exact, sums are FP32 tensor-core accumulations). The
 * arithmetic of a (row, head) depends only on its query, key order and key
 * values, never on the chunk's row count or which bank holds a key, so
 * chunked and whole prefills are bit-identical.
 *
 * Launch geometry: rows x ceil(heads / 16) CTAs. NativeLive requires the
 * already-updated native extent exactly; only the standalone adapter accepts
 * an externally padded grid. Each row consumes only its visible key span.
 * Counted prefill publishes P once as three exact BF16 planes and loads V
 * pairs from the same key tile with a warp matrix transpose. Neither changes
 * MMA order, visibility, shared lifetimes, or the two joins in each step.
 */
template<bool NativeLive = false, class AttentionArgs = SparseAttentionArgs>
__global__ __launch_bounds__(kThreads, NativeLive ? kCountedSparseMinBlocksPerSM : 1)
void sparseAttentionKernel(AttentionArgs a)
{
    constexpr bool draftBlock = std::is_same_v<AttentionArgs, DSparkBlockAttentionArgs>;
    constexpr bool countedQTail = NativeLive && kCountedSparseMinBlocksPerSM == 2;
    constexpr bool sharedQTail = draftBlock || countedQTail;
    const int groups = (a.heads + kAttentionHeadTile - 1) / kAttentionHeadTile;
    const int r = static_cast<int>(blockIdx.x) / groups;
    const int h0 = (static_cast<int>(blockIdx.x) % groups) * kAttentionHeadTile;
    int live;
    if constexpr (draftBlock)
        live = a.blockRows;
    else
    {
        live = liveRows(a.extent);
        if constexpr (NativeLive)
        {
            if (gridDim.x != static_cast<unsigned>(live) * groups || r >= live) invalidDeviceState();
        }
        else if (r >= live) return;
    }
    const int dim = a.format.headDim;
    const int nope = dim - a.rope.ropeDim;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int g = lane / 4, t = lane % 4;
    int start;
    if constexpr (draftBlock)
    {
        start = a.positions[0];
        if (start < 0 || start > INT_MAX - (live - 1) || a.positions[r] != start + r) invalidDeviceState();
    }
    else start = contiguousStart(a.positions, r);
    const int pos = start + r;
    const std::size_t entryBytes = static_cast<std::size_t>(a.format.entryBytes());
    const int slice0 = warp * kAttentionSliceDims;
    const bool sliceActive = slice0 < dim; // warp-uniform
    const int activeWarps = (dim + kAttentionSliceDims - 1) / kAttentionSliceDims;

    __shared__ __align__(16) std::uint16_t keys[kWarps][kAttentionKeyTile][kAttentionKeyStride];
    __shared__ __align__(16) float partial[kWarps][kAttentionHeadTile][kAttentionScoreStride];
    struct SplitProbabilityTile { std::uint16_t term[kAttentionSplitTerms][kAttentionHeadTile][kAttentionScoreStride]; };
    struct FloatProbabilityTile { float value[kAttentionHeadTile][kAttentionScoreStride]; };
    __shared__ __align__(16) std::conditional_t<NativeLive, SplitProbabilityTile, FloatProbabilityTile> probs;
    __shared__ float rowScale[kAttentionHeadTile];

    // Query A fragments of this warp's slice, split once into exact BF16 terms.
    constexpr int kSteps = kAttentionSliceDims / 16;
    std::uint32_t qf[kSteps][kAttentionSplitTerms][4];
    // The original draft tail and the measured Hopper prefill tail are
    // bank-striped by lane. Each thread reads only what it stored, at its
    // original K-step/term position, so moving Q needs no additional join.
    constexpr int firstTailStep = countedQTail ? 1 : kSteps / 2;
    std::uint32_t *tail = nullptr;
    if constexpr (sharedQTail)
    {
        __shared__ std::uint32_t tailFragments[(kSteps - firstTailStep) * 4 * kThreads];
        tail = tailFragments;
    }
#pragma unroll
    for (int ks = 0; ks < kSteps; ++ks)
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int h = h0 + g + 8 * (i & 1);
            const int d = slice0 + ks * 16 + 2 * t + 8 * (i >> 1);
            float x0 = 0.0f, x1 = 0.0f;
            if (h < a.heads && d < dim) // dim is even, so d + 1 < dim as well
            {
                const float *q = a.query + (static_cast<std::size_t>(r) * a.heads + h) * dim + d;
                x0 = q[0];
                x1 = q[1];
            }
            std::uint32_t terms[kAttentionSplitTerms];
            splitBF16(x0, x1, terms);
#pragma unroll
            for (int k = 0; k < kAttentionSplitTerms; ++k)
            {
                if constexpr (sharedQTail)
                    if (k == kAttentionSplitTerms - 1 && ks >= firstTailStep)
                    {
                        tail[((ks - firstTailStep) * 4 + i) * kThreads + threadIdx.x] = terms[k];
                        continue;
                    }
                qf[ks][k][i] = terms[k];
            }
        }

    int rawFirst = 0, rawCount, total;
    if constexpr (draftBlock)
    {
        // Every query sees the same physical context followed by all block
        // rows; the query's absolute position only affects RoPE.
        rawCount = min(start, a.window);
        total = rawCount + live;
    }
    else
    {
        // Image spans widen the target raw window to the whole span.
        const auto span = imageSpanExtent(a.tokens, live, r, a.imageIds);
        rawFirst = max(0, pos - max(a.window - 1, span.left));
        rawCount = pos + span.right - rawFirst + 1;
        int compCount = 0;
        if (a.access == CompressedAccess::All) compCount = (pos + 1) / a.ratio;
        else if (a.access == CompressedAccess::Selected) compCount = NativeLive ? min(a.topK, (pos + 1) / a.ratio) : a.topK;
        total = rawCount + compCount;
    }

    // Softmax ownership: thread (head i, key j) of the 16 x 16 score tile.
    const int si = static_cast<int>(threadIdx.x) / kAttentionKeyTile;
    const int sj = static_cast<int>(threadIdx.x) % kAttentionKeyTile;
    float m = h0 + si < a.heads ? a.sinks[h0 + si] : 0.0f;
    float l = 1.0f;
    float o[kAttentionSliceDims / 8][4];
#pragma unroll
    for (int nt = 0; nt < kAttentionSliceDims / 8; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[nt][i] = 0.0f;

    for (int k0 = 0; k0 < total; k0 += kAttentionKeyTile)
    {
        // Key source of tile key (lane % 16): 0 none, 1 chunk FP32, 2 packed record.
        int kind = 0;
        const void *source = nullptr;
        const int kt = k0 + (lane & (kAttentionKeyTile - 1));
        if constexpr (draftBlock)
            kind = kt < total ? 1 : 0; // softmax validity; key addresses are warp-uniform
        else if (kt < rawCount)
        {
            const int p = rawFirst + kt;
            kind = p >= start ? 1 : 2;
            source = p >= start ? static_cast<const void *>(a.chunkKV + static_cast<std::size_t>(p - start) * dim)
                                : static_cast<const void *>(a.rawRing + static_cast<std::size_t>(p % a.window) * entryBytes);
        }
        else if (kt < total)
        {
            int block = kt - rawCount;
            if (a.access == CompressedAccess::Selected) block = a.selected[static_cast<std::size_t>(r) * a.topK + block];
            if (block >= 0)
            {
                kind = 2;
                source = a.pool + static_cast<std::size_t>(block) * entryBytes;
            }
        }
        // (1) Decode this warp's slice of the 16 keys; absent keys are zero so
        // P V never multiplies a stale value by a zero probability.
        __syncwarp();
        if (sliceActive)
        {
            for (int jj = 0; jj < kAttentionKeyTile; ++jj)
            {
                const int d = slice0 + 2 * lane;
                std::uint32_t pair = 0u;
                if constexpr (draftBlock)
                {
                    // A fixed physical-order draft tile has no gather map. Each
                    // warp can address the same key directly, avoiding target's
                    // per-lane source pointers and their shuffle/live ranges.
                    const int index = k0 + jj;
                    if (index < total && d < dim)
                    {
                        const bool pending = index >= rawCount;
                        float x, y;
                        if (pending)
                        {
                            const auto *v = a.blockKV + static_cast<std::size_t>(index - rawCount) * dim + d;
                            x = v[0];
                            y = v[1];
                        }
                        else
                        {
                            const auto *entry = a.ring + static_cast<std::size_t>(index) * entryBytes;
                            x = qat::decodeKVChannel(a.format, entry, d);
                            y = qat::decodeKVChannel(a.format, entry, d + 1);
                        }
                        pair = static_cast<std::uint32_t>(exactKeyBF16(x, pending)) |
                               (static_cast<std::uint32_t>(exactKeyBF16(y, pending)) << 16);
                    }
                }
                else
                {
                    const int keyKind = __shfl_sync(0xffffffffu, kind, jj);
                    const auto keySource = reinterpret_cast<const void *>(static_cast<std::uintptr_t>(
                        __shfl_sync(0xffffffffu, static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(source)), jj)));
                    if (keyKind != 0 && d < dim)
                    {
                        if constexpr (NativeLive)
                        {
                            if (keyKind == 2)
                            {
                                const auto *entry = static_cast<const std::uint8_t *>(keySource);
                                // Counted capture admits word-aligned compact
                                // bases. Eight-byte record strides preserve that
                                // alignment; each FP8 pair shares a 64-D scale.
                                if (d >= nope)
                                {
                                    // RoPE is already the original BF16 pair.
                                    const int offset = nope + 2 * (d - nope);
                                    pair = *reinterpret_cast<const std::uint32_t *>(entry + offset);
                                }
                                else
                                {
                                    const auto codes = *reinterpret_cast<const std::uint16_t *>(entry + d);
                                    const auto scale = qat::exp2i(static_cast<int>(
                                        entry[a.format.scaleOffset() + d / kFP8BlockSize]) - 127);
                                    const auto x = qat::mulRn(qat::decodeE4M3(static_cast<std::uint8_t>(codes)), scale);
                                    const auto y = qat::mulRn(qat::decodeE4M3(static_cast<std::uint8_t>(codes >> 8)), scale);
                                    pair = static_cast<std::uint32_t>(exactKeyBF16(x, false)) |
                                           (static_cast<std::uint32_t>(exactKeyBF16(y, false)) << 16);
                                }
                                reinterpret_cast<std::uint32_t *>(keys[warp][jj])[lane] = pair;
                                continue;
                            }
                        }
                        float v0, v1;
                        if (keyKind == 1)
                        {
                            const float *chunkKey = static_cast<const float *>(keySource);
                            v0 = chunkKey[d];
                            v1 = chunkKey[d + 1];
                        }
                        else
                        {
                            const auto *entry = static_cast<const std::uint8_t *>(keySource);
                            v0 = qat::decodeKVChannel(a.format, entry, d);
                            v1 = qat::decodeKVChannel(a.format, entry, d + 1);
                        }
                        pair = static_cast<std::uint32_t>(exactKeyBF16(v0, keyKind == 1)) |
                               (static_cast<std::uint32_t>(exactKeyBF16(v1, keyKind == 1)) << 16);
                    }
                }
                reinterpret_cast<std::uint32_t *>(keys[warp][jj])[lane] = pair;
            }
        }
        __syncwarp();
        // (2) Partial scores of this warp's slice: S_w[16 heads][16 keys].
        float s[kAttentionKeyTile / 8][4];
#pragma unroll
        for (int nt = 0; nt < kAttentionKeyTile / 8; ++nt)
        {
#pragma unroll
            for (int i = 0; i < 4; ++i) s[nt][i] = 0.0f;
            if (sliceActive)
            {
                const auto *row = reinterpret_cast<const std::uint32_t *>(keys[warp][nt * 8 + g]);
#pragma unroll
                for (int ks = 0; ks < kSteps; ++ks)
                {
                    const std::uint32_t b0 = row[ks * 8 + t], b1 = row[ks * 8 + 4 + t];
#pragma unroll
                    for (int k = 0; k < kAttentionSplitTerms; ++k)
                    {
                        if constexpr (sharedQTail)
                            if (k == kAttentionSplitTerms - 1 && ks >= firstTailStep)
                            {
                                std::uint32_t fragment[4];
#pragma unroll
                                for (int i = 0; i < 4; ++i)
                                    fragment[i] = tail[((ks - firstTailStep) * 4 + i) * kThreads + threadIdx.x];
                                mmaBF16(s[nt], fragment, b0, b1);
                                continue;
                            }
                        mmaBF16(s[nt], qf[ks][k], b0, b1);
                    }
                }
            }
            *reinterpret_cast<float2 *>(&partial[warp][g][nt * 8 + 2 * t]) = make_float2(s[nt][0], s[nt][1]);
            *reinterpret_cast<float2 *>(&partial[warp][g + 8][nt * 8 + 2 * t]) = make_float2(s[nt][2], s[nt][3]);
        }
        __syncthreads();
        // (3) Online softmax: one (head, key) score per thread; the 16 threads
        // of a head are one half-warp, so XOR trees over 8, 4, 2, 1 stay inside it.
        {
            float sum = 0.0f;
            for (int w = 0; w < activeWarps; ++w) sum += partial[w][si][sj];
            const float logit = sum * a.scale;
            const bool valid = kind != 0; // this lane's (lane % 16) is sj
            float tileMax = valid ? logit : -FLT_MAX;
#pragma unroll
            for (int stride = kAttentionKeyTile / 2; stride > 0; stride /= 2)
                tileMax = fmaxf(tileMax, DSV4_SHFL_XOR(tileMax, stride));
            const float mNew = fmaxf(m, tileMax);
            const float p = valid ? expf(logit - mNew) : 0.0f;
            float rowSum = p;
#pragma unroll
            for (int stride = kAttentionKeyTile / 2; stride > 0; stride /= 2) rowSum += DSV4_SHFL_XOR(rowSum, stride);
            const float correction = expf(m - mNew);
            l = l * correction + rowSum;
            m = mNew;
            if constexpr (NativeLive)
            {
                // The scalar half of splitBF16: identical RN terms before
                // publication, once per probability rather than per warp.
                float residual = p;
#pragma unroll
                for (int term = 0; term < kAttentionSplitTerms; ++term)
                {
                    const auto h = qat::encodeBF16(residual);
                    probs.term[term][si][sj] = h;
                    residual = qat::subRn(residual, qat::decodeBF16(h));
                }
            }
            else probs.value[si][sj] = p;
            if (sj == 0) rowScale[si] = correction;
        }
        __syncthreads();
        // (4) O = O * correction + P V over this warp's slice.
        if (sliceActive)
        {
            const float c0 = rowScale[g], c1 = rowScale[g + 8];
#pragma unroll
            for (int nt = 0; nt < kAttentionSliceDims / 8; ++nt)
            {
                o[nt][0] *= c0;
                o[nt][1] *= c0;
                o[nt][2] *= c1;
                o[nt][3] *= c1;
            }
            std::uint32_t pf[kAttentionSplitTerms][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int h = g + 8 * (i & 1), key = 2 * t + 8 * (i >> 1);
                if constexpr (NativeLive)
                {
#pragma unroll
                    for (int term = 0; term < kAttentionSplitTerms; ++term)
                        pf[term][i] = *reinterpret_cast<const std::uint32_t *>(&probs.term[term][h][key]);
                }
                else
                {
                    const float2 pv = *reinterpret_cast<const float2 *>(&probs.value[h][key]);
                    std::uint32_t terms[kAttentionSplitTerms];
                    splitBF16(pv.x, pv.y, terms);
#pragma unroll
                    for (int term = 0; term < kAttentionSplitTerms; ++term) pf[term][i] = terms[term];
                }
            }
#pragma unroll
            for (int nt = 0; nt < kAttentionSliceDims / 8; ++nt)
            {
                std::uint32_t b0, b1;
                if constexpr (NativeLive)
                {
                    // Two adjacent 8-key matrices supply V's low/high K8.
                    // The transpose gives column g and adjacent keys 2t and
                    // 2t+1 in precisely the original packed B registers.
                    const auto address = static_cast<std::uint32_t>(
                        __cvta_generic_to_shared(&keys[warp][lane & 15][nt * 8]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
                        : "=r"(b0), "=r"(b1) : "r"(address));
                }
                else
                {
                    const int c = nt * 8 + g;
                    b0 = static_cast<std::uint32_t>(keys[warp][2 * t][c]) |
                         (static_cast<std::uint32_t>(keys[warp][2 * t + 1][c]) << 16);
                    b1 = static_cast<std::uint32_t>(keys[warp][2 * t + 8][c]) |
                         (static_cast<std::uint32_t>(keys[warp][2 * t + 9][c]) << 16);
                }
#pragma unroll
                for (int k = 0; k < kAttentionSplitTerms; ++k) mmaBF16(o[nt], pf[k], b0, b1);
            }
        }
    }
    __syncthreads();
    if (sj == 0) rowScale[si] = l;
    __syncthreads();
    if (!sliceActive) return;
    // Normalize, de-rotate the rope pairs (each thread holds both channels of
    // a pair: columns 2t and 2t + 1 of a fragment) and store.
#pragma unroll
    for (int half = 0; half < 2; ++half)
    {
        const int h = h0 + g + 8 * half;
        if (h >= a.heads) continue;
        const float denom = rowScale[g + 8 * half];
        float *out = a.output + (static_cast<std::size_t>(r) * a.heads + h) * dim;
#pragma unroll
        for (int nt = 0; nt < kAttentionSliceDims / 8; ++nt)
        {
            const int d = slice0 + nt * 8 + 2 * t;
            if (d >= dim) continue;
            const float x0 = o[nt][2 * half] / denom, x1 = o[nt][2 * half + 1] / denom;
            float2 y = make_float2(x0, x1);
            if (d >= nope)
            {
                const float angle = static_cast<float>(pos) * math::ropeFrequency(a.rope, (d - nope) / 2);
                const float c = cosf(angle), s = -sinf(angle);
                y = make_float2(x0 * c - x1 * s, x0 * s + x1 * c);
            }
            *reinterpret_cast<float2 *>(out + d) = y;
        }
    }
}


/** @return The original fixed partition geometry, independent of how many partitions issue. */
__host__ __device__ inline WindowAttentionSplitWork sparseDecodeSplitWork(const SparseAttentionArgs &a)
{
    return {static_cast<unsigned>(a.window), a.access == CompressedAccess::None ? 0u : static_cast<unsigned>(a.ratio),
        a.access == CompressedAccess::Selected ? static_cast<unsigned>(a.topK) : 0u, static_cast<unsigned>(a.keyChunks)};
}

/** @brief CTA-exclusive tile bank, overlaid with the CSA score/shortlist waves in resident decode. */
struct alignas(16) SparsePartitionScratch
{
    alignas(16) std::uint16_t keys[kWarps][kAttentionKeyTile][kAttentionKeyStride];
    alignas(16) float partial[kWarps][kAttentionHeadTile][kAttentionScoreStride];
    alignas(16) float probs[kAttentionHeadTile][kAttentionScoreStride];
    float rowScale[kAttentionHeadTile];
};

/** @brief Checked tentative row and original frontier, resolved by the owning CTA. */
struct VerifierSparseRow { int row, frontier, activeChunks; };
inline constexpr int kSparseSplitTailStep = kAttentionSliceDims / 32;
inline constexpr int kSparseSplitTailWords = (kAttentionSliceDims / 16 - kSparseSplitTailStep) * 4 * kThreads;

/** @brief Fixed row and issued split count from the admitted resident decode invocation. */
struct ResidentSparseDecodeRow
{
    int position; ///< Original device-owned absolute position, already checked.
    int activeChunks; ///< Exactly the published ascending prefix of split partials.
};

/**
 * @brief Keep the original partition plan; graph geometry chooses the live (head group, split) owners.
 * @tparam Compact When true, prune only the known empty suffix of original splits.
 * @tparam ResidentSelected The admitted fixed-row CSA shortlist owner.
 * @tparam Row The ordinary row index or the checked resident singleton decode authority.
 * @param a Original query, key, sink and partial views.
 * @param row Row index or fixed decode position, never a body-local replacement position.
 * @param group Original contiguous head tile.
 * @param chunkIndex Original split destination, even when later splits are absent.
 * @param scratch CTA-exclusive temporary storage.
 */
template<bool Compact, bool ResidentSelected = false, class Row, class Args>
__device__ __forceinline__ void publishSparseAttentionPartition(const Args &a, Row row, int group,
    int chunkIndex, SparsePartitionScratch &scratch, std::uint32_t *tail = nullptr)
{
    constexpr bool fixed = std::is_same_v<Row, ResidentSparseDecodeRow>;
    constexpr bool verifier = std::is_same_v<Row, VerifierSparseRow>;
    static_assert(fixed || verifier ? Compact : std::is_same_v<Row, int>);
    int r = 0;
    int start;
    int live;
    if constexpr (fixed)
    {
        start = row.position;
        live = 1;
    }
    else if constexpr (verifier)
    {
        r = row.row; start = row.frontier; live = a.rows;
    }
    else
    {
        r = row;
        live = liveRows(a.extent);
        if (r >= live) return;
        start = contiguousStart(a.positions, r);
    }
    const int groups = (a.heads + kAttentionHeadTile - 1) / kAttentionHeadTile;
    const int chunks = [&] {
        if constexpr (fixed || verifier) return kDeepSeekV4SparseAttentionChunks;
        else return a.keyChunks > 0 ? a.keyChunks : 1;
    }();
    const int h0 = group * kAttentionHeadTile;
    const int dim = a.format.headDim;
    const int nope = dim - a.rope.ropeDim;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int g = lane / 4, t = lane % 4;
    const int pos = start + r;
    const std::size_t entryBytes = static_cast<std::size_t>(a.format.entryBytes());
    const int slice0 = warp * kAttentionSliceDims;
    const bool sliceActive = slice0 < dim; // warp-uniform
    const int activeWarps = (dim + kAttentionSliceDims - 1) / kAttentionSliceDims;

    auto &keys = scratch.keys;
    auto &partial = scratch.partial;
    auto &probs = scratch.probs;
    auto &rowScale = scratch.rowScale;

    // Query A fragments of this warp's slice, split once into exact BF16 terms.
    constexpr int kSteps = kAttentionSliceDims / 16;
    std::uint32_t qf[kSteps][kAttentionSplitTerms][4];
#pragma unroll
    for (int ks = 0; ks < kSteps; ++ks)
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int h = h0 + g + 8 * (i & 1);
            const int d = slice0 + ks * 16 + 2 * t + 8 * (i >> 1);
            float x0 = 0.0f, x1 = 0.0f;
            if (h < a.heads && d < dim) // dim is even, so d + 1 < dim as well
            {
                const float *q = a.query + (static_cast<std::size_t>(r) * a.heads + h) * dim + d;
                x0 = q[0];
                x1 = q[1];
            }
            std::uint32_t terms[kAttentionSplitTerms];
            splitBF16(x0, x1, terms);
#pragma unroll
            for (int k = 0; k < kAttentionSplitTerms; ++k)
            {
                if constexpr (verifier)
                    if (k == kAttentionSplitTerms - 1 && ks >= kSparseSplitTailStep)
                    {
                        tail[((ks - kSparseSplitTailStep) * 4 + i) * kThreads + threadIdx.x] = terms[k];
                        continue;
                    }
                qf[ks][k][i] = terms[k];
            }
        }

    // An admitted singleton has no adjacent row to extend an image span.
    // Leave the original bidirectional prefill scan on the general entry.
    int rawFirst, rawCount, total;
    bool usesShortlist;
    if constexpr (verifier)
    {
        const auto shape = verifierSparseRowSplits(pos, a.window, a.ratio, a.topK);
        rawFirst = shape.rawFirst; rawCount = shape.rawCount; total = shape.logicalSlots;
        usesShortlist = a.ratio == 4;
        if (chunkIndex >= shape.liveSplits) invalidDeviceState();
    }
    else
    {
    const auto span = fixed ? ImageSpanExtent{} : imageSpanExtent(a.tokens, live, r, a.imageIds);
    rawFirst = max(0, pos - max(a.window - 1, span.left));
    rawCount = pos + span.right - rawFirst + 1;
    // Native admission selects a distinct shortlist owner. Avoid carrying an
    // alternate HCA count or key-source address through its fixed MMA body.
    static_assert(!ResidentSelected || fixed);
    usesShortlist = fixed ? ResidentSelected : a.access == CompressedAccess::Selected;
    const int compCount = usesShortlist ? a.topK :
        a.access == CompressedAccess::All ? (pos + 1) / a.ratio : 0;
    total = rawCount + compCount;

    }

    // Softmax ownership: thread (head i, key j) of the 16 x 16 score tile.
    const int si = static_cast<int>(threadIdx.x) / kAttentionKeyTile;
    const int sj = static_cast<int>(threadIdx.x) % kAttentionKeyTile;
    // Only the first chunk seeds the sink max (m = sinks, l = 1); later
    // chunks start from the empty state so the merged denominator counts the
    // sink exactly once. The monolithic path is chunk 0 only and unchanged.
    const bool seedSink = chunkIndex == 0;
    float m = h0 + si < a.heads ? (seedSink ? a.sinks[h0 + si] : -FLT_MAX) : 0.0f;
    float l = seedSink ? 1.0f : 0.0f;
    float o[kAttentionSliceDims / 8][4];
#pragma unroll
    for (int nt = 0; nt < kAttentionSliceDims / 8; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[nt][i] = 0.0f;

    // Preserve the original boundaries and merge order even when the tail of
    // the shortlist consists entirely of absent keys. Only empty *suffix*
    // partitions can disappear; any last partial tile keeps its arithmetic.
    const int nominalTiles = (total + kAttentionKeyTile - 1) / kAttentionKeyTile;
    const int perChunk = (nominalTiles + chunks - 1) / chunks;
    const int firstTile = chunkIndex * perChunk;
    const int liveKeys = Compact && usesShortlist
        ? rawCount + min(a.topK, (pos + 1) / a.ratio) : total;
    const auto compactBlock = [&](int block) {
        if (!usesShortlist) return block;
        if constexpr (verifier)
            if (block >= (pos + 1) / a.ratio) return -1;
        const int chosen = a.selected[static_cast<std::size_t>(r) * a.topK + block];
        if constexpr (verifier)
            if (chosen < 0 || chosen >= (pos + 1) / a.ratio) invalidDeviceState();
        return chosen;
    };
    const int liveTiles = (liveKeys + kAttentionKeyTile - 1) / kAttentionKeyTile;
    const int lastTile = min(firstTile + perChunk, liveTiles);
    for (int tile = firstTile; tile < lastTile; ++tile)
    {
        const int k0 = tile * kAttentionKeyTile;
        // Key source of tile key (lane % 16): 0 none, 1 chunk FP32, 2 packed record.
        int kind = 0;
        const void *source = nullptr;
        const int kt = k0 + (lane & (kAttentionKeyTile - 1));
        int slot = INT_MIN;
        if constexpr (fixed)
        {
            // Fixed M1 has exactly one FP32 key. Broadcast one signed slot
            // instead of a source tag and 64-bit address across the MMA tile.
            // Raw slots are [0, window); the pool extent or shortlist owner
            // bounds compact slots. Neither uses the reserved endpoints.
            if (kt < rawCount)
            {
                const int p = rawFirst + kt;
                slot = p == start ? INT_MAX : ~(p % a.window);
            }
            else if (kt < total)
            {
                const int block = compactBlock(kt - rawCount);
                if (block >= 0) slot = block;
            }
            kind = slot != INT_MIN; // The softmax only needs the original valid-key bit.
        }
        else
        {
            if (kt < rawCount)
            {
                const int p = rawFirst + kt;
                if constexpr (verifier)
                {
                    kind = p == pos ? 1 : 2;
                    source = p == pos ? static_cast<const void *>(a.chunkKV + static_cast<std::size_t>(r) * dim)
                        : p < start ? a.rawRing + static_cast<std::size_t>(p % a.window) * entryBytes
                                    : a.pendingRaw + static_cast<std::size_t>(p - start) * entryBytes;
                }
                else
                {
                kind = p >= start ? 1 : 2;
                source = p >= start ? static_cast<const void *>(a.chunkKV + static_cast<std::size_t>(p - start) * dim)
                                    : static_cast<const void *>(a.rawRing + static_cast<std::size_t>(p % a.window) * entryBytes);
                }
            }
            else if (kt < total)
            {
                const int block = compactBlock(kt - rawCount);
                if (block >= 0)
                {
                    kind = 2;
                    if constexpr (verifier)
                    {
                        const int base = start / a.ratio;
                        source = block < base ? a.pool + static_cast<std::size_t>(block) * entryBytes
                                              : a.pendingPool + static_cast<std::size_t>(block - base) * entryBytes;
                    }
                    else source = a.pool + static_cast<std::size_t>(block) * entryBytes;
                }
            }
        }
        // (1) Decode this warp's slice of the 16 keys; absent keys are zero so
        // P V never multiplies a stale value by a zero probability.
        __syncwarp();
        if (sliceActive)
        {
            for (int jj = 0; jj < kAttentionKeyTile; ++jj)
            {
                int keyKind;
                const void *keySource;
                if constexpr (fixed)
                {
                    const int keySlot = __shfl_sync(0xffffffffu, slot, jj);
                    keyKind = keySlot == INT_MIN ? 0 : keySlot == INT_MAX ? 1 : 2;
                    keySource = keyKind != 2 ? static_cast<const void *>(a.chunkKV) : keySlot < 0
                        ? a.rawRing + static_cast<std::size_t>(~keySlot) * entryBytes
                        : a.pool + static_cast<std::size_t>(keySlot) * entryBytes;
                }
                else
                {
                    keyKind = __shfl_sync(0xffffffffu, kind, jj);
                    keySource = reinterpret_cast<const void *>(static_cast<std::uintptr_t>(
                        __shfl_sync(0xffffffffu, static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(source)), jj)));
                }
                const int d = slice0 + 2 * lane;
                std::uint32_t pair = 0u;
                if (keyKind != 0 && d < dim)
                {
                    float v0, v1;
                    if (keyKind == 1)
                    {
                        const float *chunkKey = static_cast<const float *>(keySource);
                        v0 = chunkKey[d];
                        v1 = chunkKey[d + 1];
                    }
                    else
                    {
                        const auto *entry = static_cast<const std::uint8_t *>(keySource);
                        v0 = qat::decodeKVChannel(a.format, entry, d);
                        v1 = qat::decodeKVChannel(a.format, entry, d + 1);
                    }
                    pair = static_cast<std::uint32_t>(exactKeyBF16(v0, keyKind == 1)) |
                           (static_cast<std::uint32_t>(exactKeyBF16(v1, keyKind == 1)) << 16);
                }
                reinterpret_cast<std::uint32_t *>(keys[warp][jj])[lane] = pair;
            }
        }
        __syncwarp();
        // (2) Partial scores of this warp's slice: S_w[16 heads][16 keys].
        float s[kAttentionKeyTile / 8][4];
#pragma unroll
        for (int nt = 0; nt < kAttentionKeyTile / 8; ++nt)
        {
#pragma unroll
            for (int i = 0; i < 4; ++i) s[nt][i] = 0.0f;
            if (sliceActive)
            {
                const auto *row = reinterpret_cast<const std::uint32_t *>(keys[warp][nt * 8 + g]);
#pragma unroll
                for (int ks = 0; ks < kSteps; ++ks)
                {
                    const std::uint32_t b0 = row[ks * 8 + t], b1 = row[ks * 8 + 4 + t];
#pragma unroll
                    for (int k = 0; k < kAttentionSplitTerms; ++k)
                    {
                        if constexpr (verifier)
                            if (k == kAttentionSplitTerms - 1 && ks >= kSparseSplitTailStep)
                            {
                                std::uint32_t fragment[4];
#pragma unroll
                                for (int i = 0; i < 4; ++i)
                                    fragment[i] = tail[((ks - kSparseSplitTailStep) * 4 + i) * kThreads + threadIdx.x];
                                mmaBF16(s[nt], fragment, b0, b1);
                                continue;
                            }
                        mmaBF16(s[nt], qf[ks][k], b0, b1);
                    }
                }
            }
            *reinterpret_cast<float2 *>(&partial[warp][g][nt * 8 + 2 * t]) = make_float2(s[nt][0], s[nt][1]);
            *reinterpret_cast<float2 *>(&partial[warp][g + 8][nt * 8 + 2 * t]) = make_float2(s[nt][2], s[nt][3]);
        }
        __syncthreads();
        // (3) Online softmax: one (head, key) score per thread; the 16 threads
        // of a head are one half-warp, so XOR trees over 8, 4, 2, 1 stay inside it.
        {
            float sum = 0.0f;
            for (int w = 0; w < activeWarps; ++w) sum += partial[w][si][sj];
            const float logit = sum * a.scale;
            const bool valid = kind != 0; // this lane's (lane % 16) is sj
            float tileMax = valid ? logit : -FLT_MAX;
#pragma unroll
            for (int stride = kAttentionKeyTile / 2; stride > 0; stride /= 2)
                tileMax = fmaxf(tileMax, DSV4_SHFL_XOR(tileMax, stride));
            const float mNew = fmaxf(m, tileMax);
            const float p = valid ? expf(logit - mNew) : 0.0f;
            float rowSum = p;
#pragma unroll
            for (int stride = kAttentionKeyTile / 2; stride > 0; stride /= 2) rowSum += DSV4_SHFL_XOR(rowSum, stride);
            const float correction = expf(m - mNew);
            l = l * correction + rowSum;
            m = mNew;
            probs[si][sj] = p;
            if (sj == 0) rowScale[si] = correction;
        }
        __syncthreads();
        // (4) O = O * correction + P V over this warp's slice.
        if (sliceActive)
        {
            const float c0 = rowScale[g], c1 = rowScale[g + 8];
#pragma unroll
            for (int nt = 0; nt < kAttentionSliceDims / 8; ++nt)
            {
                o[nt][0] *= c0;
                o[nt][1] *= c0;
                o[nt][2] *= c1;
                o[nt][3] *= c1;
            }
            std::uint32_t pf[kAttentionSplitTerms][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const float2 pv =
                    *reinterpret_cast<const float2 *>(&probs[g + 8 * (i & 1)][2 * t + 8 * (i >> 1)]);
                std::uint32_t terms[kAttentionSplitTerms];
                splitBF16(pv.x, pv.y, terms);
#pragma unroll
                for (int k = 0; k < kAttentionSplitTerms; ++k) pf[k][i] = terms[k];
            }
#pragma unroll
            for (int nt = 0; nt < kAttentionSliceDims / 8; ++nt)
            {
                const int c = nt * 8 + g;
                const std::uint32_t b0 = static_cast<std::uint32_t>(keys[warp][2 * t][c]) |
                                         (static_cast<std::uint32_t>(keys[warp][2 * t + 1][c]) << 16);
                const std::uint32_t b1 = static_cast<std::uint32_t>(keys[warp][2 * t + 8][c]) |
                                         (static_cast<std::uint32_t>(keys[warp][2 * t + 9][c]) << 16);
#pragma unroll
                for (int k = 0; k < kAttentionSplitTerms; ++k) mmaBF16(o[nt], pf[k], b0, b1);
            }
        }
    }
    __syncthreads();
    if (sj == 0) rowScale[si] = l;
    __syncthreads();
    if (fixed || verifier || chunks > 1)
    {
        // Split decode: publish this chunk's online-softmax partials. The 16
        // threads of a head agree on (m, l); one writes them and every slice
        // thread stores its two head rows of the o accumulator. Region =
        // [m:16][l:16][o: 16 heads x headDim] of chunk c in ascending order.
        if (fixed || verifier || a.partial)
        {
            const int regionSize = kAttentionHeadTile * (2 + dim);
            float *chunkBase = a.partial +
                (static_cast<std::size_t>((r * groups + group) * chunks + chunkIndex)) * regionSize;
            if (sj == 0)
            {
                chunkBase[si] = m;
                chunkBase[kAttentionHeadTile + si] = l;
            }
            if (sliceActive)
            {
                for (int half = 0; half < 2; ++half)
                {
                    const int local = g + 8 * half;
                    if (h0 + local >= a.heads) continue;
                    float *headPartial = chunkBase + 2 * kAttentionHeadTile + local * dim;
#pragma unroll
                    for (int nt = 0; nt < kAttentionSliceDims / 8; ++nt)
                    {
                        const int d = slice0 + nt * 8 + 2 * t;
                        if (d >= dim) continue;
                        headPartial[d] = o[nt][2 * half];
                        headPartial[d + 1] = o[nt][2 * half + 1];
                    }
                }
            }
        }
        return;
    }
    if (!sliceActive) return;
    // Normalize, de-rotate the rope pairs (each thread holds both channels of
    // a pair: columns 2t and 2t + 1 of a fragment) and store.
#pragma unroll
    for (int half = 0; half < 2; ++half)
    {
        const int h = h0 + g + 8 * half;
        if (h >= a.heads) continue;
        const float denom = rowScale[g + 8 * half];
        float *out = a.output + (static_cast<std::size_t>(r) * a.heads + h) * dim;
#pragma unroll
        for (int nt = 0; nt < kAttentionSliceDims / 8; ++nt)
        {
            const int d = slice0 + nt * 8 + 2 * t;
            if (d >= dim) continue;
            const float x0 = o[nt][2 * half] / denom, x1 = o[nt][2 * half + 1] / denom;
            float2 y = make_float2(x0, x1);
            if (d >= nope)
            {
                const float angle = static_cast<float>(pos) * math::ropeFrequency(a.rope, (d - nope) / 2);
                const float c = cosf(angle), s = -sinf(angle);
                y = make_float2(x0 * c - x1 * s, x0 * s + x1 * c);
            }
            *reinterpret_cast<float2 *>(out + d) = y;
        }
    }
}

/** @brief Standalone original split arithmetic for the kernel API and bytewise oracle. */
template<bool Compact = false>
__global__ __launch_bounds__(kThreads) void sparseAttentionChunkedKernel(SparseAttentionArgs a)
{
    const int groups = (a.heads + kAttentionHeadTile - 1) / kAttentionHeadTile;
    const int chunks = a.keyChunks > 0 ? a.keyChunks : 1;
    const int cg = Compact ? 0 : static_cast<int>(blockIdx.x) / chunks;
    if constexpr (Compact)
        if (gridDim.x != static_cast<unsigned>(groups) || gridDim.y > static_cast<unsigned>(chunks) || gridDim.z != 1u)
            invalidDeviceState();
    __shared__ SparsePartitionScratch scratch;
    publishSparseAttentionPartition<Compact>(a, Compact ? 0 : cg / groups,
        Compact ? static_cast<int>(blockIdx.x) : cg % groups,
        Compact ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x) % chunks, scratch);
}

/**
 * @brief Merge split-decode online-softmax partials and finish attention.
 * @details One CTA per (row, 16-head group). Threads cover (head, dim) via
 * head = tid / 16 and a contiguous 16-aligned dim tile. The chunk max is
 * folded in ascending chunk order, each chunk's o accumulator is rescaled by
 * exp(m_c - mMax) and summed in the same order, the denominator is the
 * identical sum of the chunk l values, and the normalized, de-rotated output
 * is written exactly as the monolithic epilogue. The arithmetic differs only
 * by the two-phase max/merge, within the documented CPU tolerance; replays
 * are deterministic because the chunk order is fixed.
 */
template<bool Compact, class Row, class Args>
__device__ __forceinline__ void combineSparseAttentionGroup(const Args &a, Row row, int group)
{
    constexpr bool fixed = std::is_same_v<Row, ResidentSparseDecodeRow>;
    constexpr bool verifier = std::is_same_v<Row, VerifierSparseRow>;
    static_assert(fixed || verifier ? Compact : std::is_same_v<Row, int>);
    int r = 0;
    int produced;
    if constexpr (fixed)
        produced = row.activeChunks;
    else if constexpr (verifier) { r = row.row; produced = row.activeChunks; }
    else
    {
        r = row;
        if (r >= liveRows(a.extent) || !a.partial || a.keyChunks < 1) return;
        // Untouched suffix scratch belongs to no producer in this replay.
        produced = Compact ? static_cast<int>(sparseDecodeSplitWork(a).activeChunks(
            static_cast<unsigned>(a.positions[0]), kAttentionKeyTile)) : a.keyChunks;
    }
    const int groups = (a.heads + kAttentionHeadTile - 1) / kAttentionHeadTile;
    const int dim = a.format.headDim;
    const int nope = dim - a.rope.ropeDim;
    const int chunks = [&] {
        if constexpr (fixed || verifier) return kDeepSeekV4SparseAttentionChunks;
        else return a.keyChunks;
    }();
    const int regionSize = kAttentionHeadTile * (2 + dim);
    const float *base = a.partial + static_cast<std::size_t>((r * groups + group) * chunks) * regionSize;
    const int si = static_cast<int>(threadIdx.x) / kAttentionHeadTile;
    const int dg = static_cast<int>(threadIdx.x) % kAttentionHeadTile;
    if (si >= kAttentionHeadTile) return; // 16 * 16 threads exactly
    const int cols = (dim + kAttentionHeadTile - 1) / kAttentionHeadTile;
    const int first = dg * cols;
    const int last = first + cols < dim ? first + cols : dim;
    // A compact M1 uses the four admitted native slots as scalar register
    // values. Predicate each read, not the array index; indexing by a mutable
    // bound otherwise materializes a private per-thread array in local memory.
    const int loops = Compact ? kDeepSeekV4SparseAttentionChunks : produced;
    float mMax = -FLT_MAX;
#pragma unroll
    for (int c = 0; c < loops; ++c)
        if (!Compact || c < produced) mMax = fmaxf(mMax, base[static_cast<std::size_t>(c) * regionSize + si]);
    float e[Compact ? kDeepSeekV4SparseAttentionChunks : kAttentionHeadTile];
#pragma unroll
    for (int c = 0; c < loops; ++c)
        if (!Compact || c < produced) e[c] = expf(base[static_cast<std::size_t>(c) * regionSize + si] - mMax);
    float denom = 0.0f;
#pragma unroll
    for (int c = 0; c < loops; ++c)
        if (!Compact || c < produced) denom += base[static_cast<std::size_t>(c) * regionSize + kAttentionHeadTile + si] * e[c];
    const int h = group * kAttentionHeadTile + si;
    if (h >= a.heads) return;
    const int pos = [&] {
        if constexpr (fixed) return row.position;
        else if constexpr (verifier) return row.frontier + r;
        else return contiguousStart(a.positions, r) + r;
    }();
    float *out = a.output + (static_cast<std::size_t>(r) * a.heads + h) * dim;
    int d = first;
    for (; d + 1 < last; d += 2)
    {
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
        for (int c = 0; c < loops; ++c)
            if (!Compact || c < produced)
            {
                const float *oc = base + static_cast<std::size_t>(c) * regionSize + 2 * kAttentionHeadTile + si * dim;
                acc0 += oc[d] * e[c];
                acc1 += oc[d + 1] * e[c];
            }
        float x0 = acc0 / denom, x1 = acc1 / denom;
        if (d >= nope)
        {
            const float angle = static_cast<float>(pos) * math::ropeFrequency(a.rope, (d - nope) / 2);
            const float c = cosf(angle), s = -sinf(angle);
            const float y0 = x0 * c - x1 * s;
            const float y1 = x0 * s + x1 * c;
            x0 = y0;
            x1 = y1;
        }
        reinterpret_cast<float2 *>(out + d)[0] = make_float2(x0, x1);
    }
    if (d < last)
    {
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < loops; ++c)
            if (!Compact || c < produced)
                acc += base[static_cast<std::size_t>(c) * regionSize + 2 * kAttentionHeadTile + si * dim + d] * e[c];
        out[d] = acc / denom;
    }
}


/** @brief Standalone ordered epilogue keeps the public kernel/oracle path. */
template<bool Compact = false>
__global__ __launch_bounds__(kThreads) void sparseAttentionCombineKernel(SparseAttentionArgs a)
{
    const int groups = (a.heads + kAttentionHeadTile - 1) / kAttentionHeadTile;
    combineSparseAttentionGroup<Compact>(a, static_cast<int>(blockIdx.x) / groups, static_cast<int>(blockIdx.x) % groups);
}

// --------------------------------------------------------------------------- grouped projection
inline constexpr int kProjectionRowTile = 16;        ///< Token rows sharing one weight read.
inline constexpr int kProjectionOutputsPerWarp = 4;  ///< Outputs one warp accumulates.
inline constexpr int kProjectionColumns = 256;       ///< Input columns staged per pass (multiple of 32).
inline constexpr int kProjectionOutputsPerCTA = kWarps * kProjectionOutputsPerWarp;

/**
 * @brief Execute an original grouped low-rank (output, row) tile without deriving ownership from the grid.
 * @param a Original native weight density and row-major input/output operands.
 * @param outputTile One live output tile across the disjoint output groups.
 * @param r0 First live row of this tile.
 * @tparam RowTile Rows sharing the same weight tile. One-row retained decode
 *         does not allocate or carry a 16-row accumulator bank.
 * @param rows Exact count of live rows in this tile, in [1, RowTile].
 * @param x CTA-owned input tile scratch; the caller must join any previous users.
 * @details Each weight element is read once per kProjectionRowTile rows
 * instead of once per row; the group's input rows are staged in shared memory
 * kProjectionColumns at a time. Every (row, output) keeps the single-row
 * arithmetic exactly: lane l accumulates columns l, l + 32, ... in ascending
 * order with the same multiply and fused multiply-add per element (Q8_0:
 * fmaf(d, float(q) * x, acc); BF16/FP32: fmaf(w, x, acc)), then warpSum folds
 * the 32 lane partials with the same XOR tree. Outputs are therefore
 * bit-identical for any row tiling, and decode (one live row) reads each
 * weight once as before.
 */
template <int RowTile>
__device__ __forceinline__ void executeGroupedProjectionTile(const GroupedProjectionArgs &a, int outputTile,
    int r0, int rows, float (&x)[RowTile][kProjectionColumns])
{
    const int tiles = (a.rank + kProjectionOutputsPerCTA - 1) / kProjectionOutputsPerCTA;
    const int g = outputTile / tiles;
    const int firstOutput = (outputTile % tiles) * kProjectionOutputsPerCTA;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int outputs = a.groups * a.rank;
    float acc[kProjectionOutputsPerWarp][RowTile];
#pragma unroll
    for (int j = 0; j < kProjectionOutputsPerWarp; ++j)
#pragma unroll
        for (int t = 0; t < RowTile; ++t) acc[j][t] = 0.0f;
    for (int k0 = 0; k0 < a.groupWidth; k0 += kProjectionColumns)
    {
        const int width = min(kProjectionColumns, a.groupWidth - k0);
        __syncthreads();
        for (int i = static_cast<int>(threadIdx.x); i < RowTile * kProjectionColumns;
             i += static_cast<int>(kThreads))
        {
            const int t = i / kProjectionColumns, c = i % kProjectionColumns;
            x[t][c] = t < rows && c < width
                          ? a.input[(static_cast<std::size_t>(r0 + t) * a.groups + g) * a.groupWidth + k0 + c]
                          : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kProjectionOutputsPerWarp; ++j)
        {
            const int o = firstOutput + warp * kProjectionOutputsPerWarp + j;
            if (o >= a.rank) break;
            const std::size_t out = static_cast<std::size_t>(g) * a.rank + o;
            for (int c0 = 0; c0 < width; c0 += 32)
            {
                const int c = k0 + c0 + lane;
                if (a.format == WeightFormat::Q8_0)
                {
                    const std::uint8_t *b = static_cast<const std::uint8_t *>(a.weight) +
                                            (out * (a.groupWidth / 32) + (k0 + c0) / 32) * math::kQ8BlockBytes;
                    const float d = math::halfToFloat(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
                    const float q = static_cast<float>(static_cast<std::int8_t>(b[2 + lane]));
#pragma unroll
                    for (int t = 0; t < RowTile; ++t)
                        if (t < rows) acc[j][t] = fmaf(d, q * x[t][c0 + lane], acc[j][t]);
                }
                else if (c < a.groupWidth)
                {
                    const float w = a.format == WeightFormat::BF16
                        ? math::bf16ToFloat(static_cast<const std::uint16_t *>(a.weight)[out * a.groupWidth + c])
                        : static_cast<const float *>(a.weight)[out * a.groupWidth + c];
#pragma unroll
                    for (int t = 0; t < RowTile; ++t)
                        if (t < rows) acc[j][t] = fmaf(w, x[t][c0 + lane], acc[j][t]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kProjectionOutputsPerWarp; ++j)
    {
        const int o = firstOutput + warp * kProjectionOutputsPerWarp + j;
#pragma unroll
        for (int t = 0; t < RowTile; ++t)
        {
            const float sum = warpSum(acc[j][t]);
            if (lane == 0 && o < a.rank && t < rows)
                a.output[static_cast<std::size_t>(r0 + t) * outputs + static_cast<std::size_t>(g) * a.rank + o] = sum;
        }
    }
}

/** @brief Original `(output tile, row tile)` adapter shares the resident projection body. */
__global__ __launch_bounds__(kThreads) void groupedProjectionKernel(GroupedProjectionArgs a)
{
    const int live = liveRows(a.extent);
    const int r0 = static_cast<int>(blockIdx.y) * kProjectionRowTile;
    if (r0 >= live) return;
    __shared__ float inputTile[kProjectionRowTile][kProjectionColumns];
    executeGroupedProjectionTile(a, static_cast<int>(blockIdx.x), r0, min(kProjectionRowTile, live - r0), inputTile);
}

// --------------------------------------------------------------------------- routing
__global__ __launch_bounds__(kThreads) void routeKernel(SqrtSoftplusRouteArgs a)
{
    const int r = static_cast<int>(blockIdx.x);
    if (r >= liveRows(a.extent)) return;
    if (threadIdx.x != 0) return;
    // Lane-0 per row: experts (<= 256) x topK (<= 16) comparisons are tiny.
    const float *logit = a.logits + static_cast<std::size_t>(r) * a.experts;
    std::int32_t *ids = a.ids + static_cast<std::size_t>(r) * a.topK;
    float *w = a.weights + static_cast<std::size_t>(r) * a.topK;
    if (a.hashTable)
    {
        const int token = a.tokens[r];
        if (token < 0 || token >= a.vocab) invalidDeviceState();
        for (int i = 0; i < a.topK; ++i)
        {
            ids[i] = a.hashTable[static_cast<std::size_t>(token) * a.topK + i];
            if (ids[i] < 0 || ids[i] >= a.experts) invalidDeviceState();
        }
    }
    else
    {
        for (int i = 0; i < a.topK; ++i)
        {
            int best = -1;
            float bestScore = -FLT_MAX;
            for (int e = 0; e < a.experts; ++e)
            {
                bool taken = false;
                for (int j = 0; j < i; ++j) taken |= ids[j] == e;
                if (taken) continue;
                const float s = math::sqrtSoftplus(logit[e]) + a.bias[e];
                if (best < 0 || s > bestScore) { best = e; bestScore = s; }
            }
            ids[i] = best;
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < a.topK; ++i) { w[i] = math::sqrtSoftplus(logit[ids[i]]); sum += w[i]; }
    for (int i = 0; i < a.topK; ++i) w[i] = w[i] / sum * a.routeScale;
}

/** @brief Grid-stride zero fill of 32-bit words. */
__global__ __launch_bounds__(kThreads) void zeroWordsKernel(std::uint32_t *words, std::size_t count)
{
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x; i < count;
         i += static_cast<std::size_t>(gridDim.x) * kThreads)
        words[i] = 0u;
}

// --------------------------------------------------------------------------- host bundle
DSV4_NATIVE_STREAM explicitStream(void *stream)
{
    const auto native = static_cast<DSV4_NATIVE_STREAM>(stream);
    if (!native || native == DSV4_DEFAULT_STREAM || native == DSV4_THREAD_STREAM)
        throw std::invalid_argument("DeepSeekV4 GPU launch requires an exact non-default producer stream");
    return native;
}

void checkLaunch(const char *name)
{
    const DSV4_NATIVE_ERROR status = DSV4_GET_ERROR();
    if (status != DSV4_SUCCESS)
        throw std::runtime_error(std::string("DeepSeekV4 GPU kernel ") + name + " launch failed: " + DSV4_ERROR_STRING(status));
}

unsigned grid(std::size_t count, std::size_t perBlock = kThreads)
{
    const auto value = (count + perBlock - 1) / perBlock;
    if (value == 0 || value > static_cast<std::size_t>(INT_MAX))
        throw std::invalid_argument("DeepSeekV4 launch grid is empty or exceeds backend capacity");
    return static_cast<unsigned>(value);
}

void require(bool condition, const char *message)
{
    if (!condition) throw std::invalid_argument(std::string("DeepSeekV4 GPU: ") + message);
}

class DSV4_IMPLEMENTATION final : public IDeepSeekV4Kernels
{
public:
    void hcRead(const HCReadArgs &a, void *stream) const override
    {
        require(a.trunk && a.mixes && a.scale && a.base && a.output && a.hc > 0 && a.hc <= 4,
                "hcRead operands (GPU supports hc <= 4)");
        require(a.head || (a.post && a.comb), "hcRead block site requires post/comb");
        hcReadKernel<false><<<grid(a.extent.rows, 1), kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch("hcRead");
    }
    void hcWrite(const HCWriteArgs &a, void *stream) const override
    {
        require(a.block && a.post && a.comb && a.trunk && a.output && a.hc <= 4, "hcWrite operands (GPU supports hc <= 4)");
        hcWriteKernel<false><<<grid(static_cast<std::size_t>(a.extent.rows) * a.hidden), kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch("hcWrite");
    }
    void hcExpand(const HCExpandArgs &a, void *stream) const override
    {
        require(a.input && a.output && a.input != a.output && a.image.valid(), "hcExpand operands");
        const auto blocks = grid(static_cast<std::size_t>(a.extent.rows) * a.hidden);
        if (a.image.enabled())
            hcExpandKernel<false, true><<<blocks, kThreads, 0, explicitStream(stream)>>>(a);
        else
            hcExpandKernel<false, false><<<blocks, kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch("hcExpand");
    }
    void headNormRope(const HeadNormRopeArgs &a, void *stream) const override
    {
        // Heads wider than the staging buffer are admitted only as a plain
        // RMS norm (no RoPE, no QAT), which the kernel applies in place.
        require(a.data && (a.positions || a.rope.ropeDim == 0) && a.headDim >= a.rope.ropeDim && a.headDim > 0 &&
                    (a.headDim <= kMaxHeadDim || (a.rope.ropeDim == 0 && a.quant == ActivationQuant::None)),
                "headNormRope operands");
        require(a.quant == ActivationQuant::None ||
                    (a.quant == ActivationQuant::FP8NopeBF16Rope ? PackedKVEntryFormat{a.headDim, a.rope.ropeDim}.valid()
                                                                 : PackedIndexerKeyFormat{a.headDim}.valid()),
                "headNormRope QAT geometry is not representable");
        headNormRopeKernel<<<grid(static_cast<std::size_t>(a.extent.rows) * a.heads, 1), kThreads, 0,
                             explicitStream(stream)>>>(a);
        checkLaunch("headNormRope");
    }
    void compressorStore(const CompressorStoreArgs &a, void *stream) const override
    {
        require(a.positions && a.kv && a.score && a.ape && a.stateKV && a.stateScore, "compressorStore operands");
        compressorStoreKernel<<<grid(static_cast<std::size_t>(a.extent.rows) * a.geometry.projectionWidth()), kThreads, 0,
                                explicitStream(stream)>>>(a);
        checkLaunch("compressorStore");
    }
    void compressorPool(const CompressorPoolArgs &a, void *stream) const override
    {
        const auto &g = a.geometry;
        require(a.positions && a.kv && a.score && a.ape && a.stateKV && a.stateScore && a.gain && a.pool &&
                    g.headDim <= kMaxHeadDim,
                "compressorPool operands");
        require(g.stream == CompressedStream::Indexer ? PackedIndexerKeyFormat{g.headDim}.valid()
                    : PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() && g.ropeDim == a.rope.ropeDim,
                "compressorPool record geometry is not representable");
        compressorPoolKernel<<<grid(a.extent.rows, 1), kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch("compressorPool");
    }
#if defined(DSV4_CUDA)
    /** @copydoc IDeepSeekV4Kernels::compressorCommitSingleRow */
    void compressorCommitSingleRow(const CompressorPoolArgs &a, float *stateKV, float *stateScore,
        void *stream) const override
    {
        const auto &g = a.geometry;
        require(a.extent.rows == 1 && !a.extent.liveRows && a.positions && a.kv && a.score && a.ape && a.gain &&
                    a.pool && g.poolRows > 0 && stateKV && stateScore && stateKV == a.stateKV &&
                    stateScore == a.stateScore && stateKV != stateScore && g.headDim > 0 &&
                    g.headDim <= kMaxHeadDim && (g.ratio == 4 || g.ratio == 128),
                "single-row compressor commit requires the original FP32 carry aliases and position");
        require(g.stream == CompressedStream::Indexer ? g.ratio == 4 && PackedIndexerKeyFormat{g.headDim}.valid()
                    : PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() && g.ropeDim == a.rope.ropeDim,
                "single-row compressor commit geometry is not representable");
        compressorCommitSingleRowKernel<<<1u, kThreads, 0, explicitStream(stream)>>>(a, stateKV, stateScore);
        checkLaunch("compressorCommitSingleRow");
    }
#endif
    void rawStore(const RawStoreArgs &a, void *stream) const override
    {
        require(a.positions && a.kv && a.ring && a.window > 0 && a.format.valid() && a.format.headDim <= kMaxHeadDim,
                "rawStore operands");
        rawStoreKernel<<<grid(a.extent.rows, 1), kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch("rawStore");
    }
    void indexerTopK(const IndexerTopKArgs &a, void *stream) const override
    {
        require(a.positions && a.query && a.weights && a.pool && a.selected && a.scores && a.topK > 0 &&
                    a.scoreRows > 0 && a.poolRows > 0 && a.format.valid(),
                "indexerTopK operands (GPU requires bounded score scratch)");
        // The int8 query, its bases and the static head-tile dots share the
        // default (non-opt-in) shared-memory budget.
        const std::size_t shared = indexerScoreSharedBytes(a.heads, a.format.headDim);
        require(shared + sizeof(float) * kIndexerHeadTile * kIndexerDotStride <= 48 * 1024,
                "indexer query exceeds the default shared-memory budget");
        const auto native = explicitStream(stream);
        // Fixed pass count from the admitted row bound: the scratch holds
        // scoreRows rows, reused in stream order by consecutive passes.
        for (int base = 0; base < a.extent.rows; base += a.scoreRows)
        {
            const int passRows = std::min(a.scoreRows, a.extent.rows - base);
            const dim3 scoreGrid(static_cast<unsigned>(deepSeekV4IndexerScoreGridX(a.poolRows)),
                                 static_cast<unsigned>(passRows));
            indexerScoreKernel<<<scoreGrid, kThreads, shared, native>>>(a, base);
            checkLaunch("indexerScore");
            indexerSelectKernel<<<grid(passRows, 1), kThreads, 0, native>>>(a, base);
            checkLaunch("indexerSelect");
        }
    }
    void sparseAttention(const SparseAttentionArgs &a, void *stream) const override
    {
        require(a.positions && a.query && a.chunkKV && a.rawRing && a.sinks && a.output && a.window > 0 &&
                    a.format.valid() && a.format.headDim <= kMaxHeadDim && a.format.ropeDim == a.rope.ropeDim,
                "sparseAttention operands");
        require(a.access == CompressedAccess::None || (a.pool && a.ratio > 0), "compressed access requires a pool");
        require(a.heads > 0 && a.format.headDim % 2 == 0, "sparseAttention head geometry");
        const std::size_t headGroups = static_cast<std::size_t>((a.heads + kAttentionHeadTile - 1) / kAttentionHeadTile);
        if (a.keyChunks > 1)
        {
            require(a.partial, "sparseAttention split decode requires the admitted partial buffer");
            SparseAttentionArgs args = a;
            args.keyChunks = kDeepSeekV4SparseAttentionChunks;
            sparseAttentionChunkedKernel<false><<<grid(a.extent.rows * headGroups * args.keyChunks, 1), kThreads, 0,
                                            explicitStream(stream)>>>(args);
            checkLaunch("sparseAttention");
            sparseAttentionCombineKernel<false><<<grid(a.extent.rows * headGroups, 1), kThreads, 0,
                                          explicitStream(stream)>>>(args);
            checkLaunch("sparseAttentionCombine");
            return;
        }
        sparseAttentionKernel<false><<<grid(static_cast<std::size_t>(a.extent.rows) * headGroups, 1), kThreads, 0,
                                explicitStream(stream)>>>(a);
        checkLaunch("sparseAttention");
    }
    void groupedProjection(const GroupedProjectionArgs &a, void *stream) const override
    {
        require(a.weight && a.input && a.output && (a.format != WeightFormat::Q8_0 || a.groupWidth % 32 == 0),
                "groupedProjection operands");
        require(a.groups > 0 && a.rank > 0 && a.groupWidth > 0 && a.extent.rows > 0, "groupedProjection geometry");
        const dim3 tiles(grid(static_cast<std::size_t>(a.groups) *
                                  ((a.rank + kProjectionOutputsPerCTA - 1) / kProjectionOutputsPerCTA), 1),
                         grid(static_cast<std::size_t>(a.extent.rows), kProjectionRowTile));
        groupedProjectionKernel<<<tiles, kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch("groupedProjection");
    }
    void route(const SqrtSoftplusRouteArgs &a, void *stream) const override
    {
        require(a.logits && a.ids && a.weights && a.topK > 0 && a.topK <= a.experts, "route operands");
        require(a.hashTable ? (a.tokens != nullptr) : (a.bias != nullptr), "route policy operands");
        routeKernel<<<grid(a.extent.rows, 1), 32, 0, explicitStream(stream)>>>(a);
        checkLaunch("route");
    }
    void zeroBank(void *destination, std::size_t bytes, void *stream) const override
    {
        require(destination && bytes % 4 == 0, "zeroBank requires 4-byte aligned device storage");
        const std::size_t words = bytes / 4;
        zeroWordsKernel<<<std::min<unsigned>(grid(words), 4096u), kThreads, 0, explicitStream(stream)>>>(
            static_cast<std::uint32_t *>(destination), words);
        checkLaunch("zeroBank");
    }
};
} // namespace DSV4_BACKEND_NAMESPACE

std::unique_ptr<IDeepSeekV4Kernels> DSV4_FACTORY()
{
    return std::make_unique<DSV4_BACKEND_NAMESPACE::DSV4_IMPLEMENTATION>();
}
#if defined(DSV4_CUDA)
void runCUDADeepSeekV4DSparkBlockAttention(const DSparkBlockAttentionArgs &a, void *stream)
{
    using namespace DSV4_BACKEND_NAMESPACE;
    const auto native = explicitStream(stream);
    require(a.positions && a.query && a.blockKV && a.ring && a.sinks && a.output &&
            a.output != a.query && a.output != a.blockKV && std::isfinite(a.scale) && a.scale > 0.0f &&
            a.format.valid() && a.format.headDim <= kMaxHeadDim && a.format.headDim % 2 == 0 &&
            a.format.ropeDim == a.rope.ropeDim && a.blockRows > 0 && a.heads > 0 && a.window > 0 &&
            a.heads <= INT_MAX - (kAttentionHeadTile - 1) &&
            a.window <= INT_MAX - (kAttentionKeyTile - 1) - a.blockRows, "DSpark block attention operands or geometry");
    const std::size_t groups = (static_cast<std::size_t>(a.heads) + kAttentionHeadTile - 1) / kAttentionHeadTile;
    require(groups <= static_cast<std::size_t>(INT_MAX / a.blockRows), "DSpark block attention grid exceeds device indexing");
    sparseAttentionKernel<false, DSparkBlockAttentionArgs>
        <<<grid(groups * a.blockRows, 1), kThreads, 0, native>>>(a);
    checkLaunch("DSparkBlockAttention");
}
#endif
} // namespace llaminar2::deepseek4
