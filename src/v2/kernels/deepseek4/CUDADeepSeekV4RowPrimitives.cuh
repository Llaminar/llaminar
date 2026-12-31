/**
 * @file CUDADeepSeekV4RowPrimitives.cuh
 * @brief Participant-local CUDA operands shared by the baseline and Hopper ingress programs.
 *
 * These are phase helpers, not new launches. They preserve original trees, FP32
 * publication points, and packed interval arithmetic in either code object.
 */
#pragma once
#include "DeepSeekV4Kernels.h"
#include "DeepSeekV4Math.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4RawRingPack.cuh"
#include <cuda_runtime.h>
#include <cfloat>
#include <type_traits>
#include <utility>

namespace llaminar2::deepseek4::cuda_detail
{
inline constexpr unsigned kThreads = kRawPackThreads;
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
    for (int stride = 16; stride > 0; stride /= 2) value += __shfl_xor_sync(0xffffffffu, value, stride);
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
    // One lane owns each Sinkhorn row or column. Owners exchange the
    // indexed matrix through CTA scratch, not per-thread local frames.
    float comb[16];
};

enum class HCCoefficientOwnership { RowColumn, Cell };

/**
 * @brief Select the measured instruction schedule without changing ownership.
 * @details Retire Standard per caller after its byte/economy gates qualify
 * the grouped schedule; unrelated callers do not change with decode ingress.
 */
enum class HCReadSchedule { Standard, DecodeIngress, GroupedCellSum };

/**
 * @brief Execute the original HC read for one live row independently of grid shape.
 * @details Threads 0 through hc-1 of the first warp own the coefficients
 * and exchange rows and columns through CTA scratch between warp joins.
 * @param a Original mix, gains, trunk and publication views.
 * @param r Live request row owned by this CTA.
 * @param scratch Shared CTA storage; the caller must join before recycling it.
 */
template<bool StageHidden = false, HCCoefficientOwnership Ownership = HCCoefficientOwnership::RowColumn,
         HCReadSchedule Schedule = HCReadSchedule::Standard>
__device__ __forceinline__ void executeHCReadRow(const HCReadArgs &a, int r, HCReadScratch &scratch,
                                               float *hiddenStage = nullptr)
{
    float *const pre = scratch.pre;
    const int hc = a.hc;
    if (hc < 1 || hc > 4) __trap();
    const int width = hc * a.hidden;
    const int mixWidth = a.head ? hc : (2 + hc) * hc;
    const float *x = a.trunk + static_cast<std::size_t>(r) * width;
    float partial = 0.0f;
    for (int i = threadIdx.x; i < width; i += kThreads) partial = fmaf(x[i], x[i], partial);
    const float ss = blockSum(partial, scratch.sum);
    // One lane owns one coefficient and, for block reads, one whole row
    // then one whole column. Keep each FP32 reduction in the original
    // left-to-right order; only independent rows/columns run concurrently.
    const int lane = static_cast<int>(threadIdx.x);
    if (lane < hc)
    {
        const float rs = originalRMSInverse(ss, width, a.normEps);
        const float *m = a.mixes + static_cast<std::size_t>(r) * mixWidth;
        pre[lane] = math::sigmoid(m[lane] * rs * a.scale[0] + a.base[lane]) + a.hcEps;
        if (!a.head)
        {
            float *post = a.post + static_cast<std::size_t>(r) * hc;
            post[lane] = 2.0f * math::sigmoid(m[hc + lane] * rs * a.scale[1] + a.base[hc + lane]);
            if constexpr (Ownership == HCCoefficientOwnership::RowColumn)
            {
                constexpr unsigned firstLane = 1u;
                const unsigned owners = (firstLane << hc) - firstLane;
                float *const row = scratch.comb + lane * hc;
                for (int k = 0; k < hc; ++k)
                {
                    const int i = lane * hc + k;
                    row[k] = m[2 * hc + i] * rs * a.scale[2] + a.base[2 * hc + i];
                }
                float maximum = row[0];
                for (int k = 1; k < hc; ++k) maximum = fmaxf(maximum, row[k]);
                float sum = 0.0f;
                for (int k = 0; k < hc; ++k)
                {
                    row[k] = expf(row[k] - maximum);
                    sum += row[k];
                }
                for (int k = 0; k < hc; ++k) row[k] = row[k] / sum + a.hcEps;
                __syncwarp(owners); // row softmax → column owners
                const auto normalizeColumn = [&]
                {
                    float total = 0.0f;
                    for (int j = 0; j < hc; ++j) total += scratch.comb[j * hc + lane];
                    const float d = total + a.hcEps;
                    for (int j = 0; j < hc; ++j) scratch.comb[j * hc + lane] /= d;
                };
                normalizeColumn();
                __syncwarp(owners); // all column writes before their row consumers
                for (int it = 1; it < a.sinkhornIters; ++it)
                {
                    float total = 0.0f;
                    for (int k = 0; k < hc; ++k) total += row[k];
                    const float d = total + a.hcEps;
                    for (int k = 0; k < hc; ++k) row[k] /= d;
                    __syncwarp(owners);
                    normalizeColumn();
                    __syncwarp(owners);
                }
                float *dst = a.comb + static_cast<std::size_t>(r) * hc * hc + lane * hc;
                for (int k = 0; k < hc; ++k) dst[k] = row[k];
            }
        }
    }
    if constexpr (Ownership == HCCoefficientOwnership::Cell)
    {
        // Every cell owns its value in registers; preserve the leading zero,
        // peer order, and epsilon placement of the row/column recurrence.
        if (!a.head && lane < hc * hc)
        {
            const unsigned mask = (1u << (hc * hc)) - 1u;
            const int row = (lane / hc) * hc, col = lane % hc;
            const float rs = originalRMSInverse(ss, width, a.normEps);
            const float *m = a.mixes + static_cast<std::size_t>(r) * mixWidth;
            const int index = 2 * hc + lane;
            float v = m[index] * rs * a.scale[2] + a.base[index];
            float maximum = __shfl_sync(mask, v, row);
            for (int k = 1; k < hc; ++k) maximum = fmaxf(maximum, __shfl_sync(mask, v, row+k));
            v = expf(v - maximum);
            const auto sum = [&](float x, int start, int step) {
                if constexpr (Schedule == HCReadSchedule::DecodeIngress || Schedule == HCReadSchedule::GroupedCellSum)
                {
                    if (hc == 4)
                    {
                        // Issue the independent peers before folding them. Keep
                        // the leading zero and every original ordered FP32 add.
                        const float x0 = __shfl_sync(mask, x, start);
                        const float x1 = __shfl_sync(mask, x, start + step);
                        const float x2 = __shfl_sync(mask, x, start + 2 * step);
                        const float x3 = __shfl_sync(mask, x, start + 3 * step);
                        float total = __fadd_rn(0.0f, x0);
                        total = __fadd_rn(total, x1);
                        total = __fadd_rn(total, x2);
                        return __fadd_rn(total, x3);
                    }
                }
                float total = 0.0f;
                for (int k = 0; k < hc; ++k) total = __fadd_rn(total, __shfl_sync(mask,x,start+k*step));
                return total;
            };
            v = v / sum(v,row,1) + a.hcEps;
            v /= sum(v,col,hc) + a.hcEps;
            for (int it = 1; it < a.sinkhornIters; ++it) {
                v /= sum(v,row,1) + a.hcEps;
                v /= sum(v,col,hc) + a.hcEps;
            }
            a.comb[static_cast<std::size_t>(r)*hc*hc + lane] = v;
        }
    }
    __syncthreads();
    float *out = a.output + static_cast<std::size_t>(r) * a.hidden;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < a.hidden; d += kThreads)
    {
        float y = 0.0f;
        const auto orderedCollapse = [&]
        {
            for (int j = 0; j < hc; ++j)
                y = fmaf(pre[j], x[static_cast<std::size_t>(j) * a.hidden + d], y);
        };
        if constexpr (Schedule == HCReadSchedule::DecodeIngress)
        {
            if (hc == 4)
            {
                // The four banks are already visible after the ingress grid
                // join. Issue independent loads, then replay the same FMA chain.
                const auto pitch = static_cast<std::size_t>(a.hidden);
                float x0, x1, x2, x3;
                asm volatile("ld.global.f32 %0, [%4];\n\t"
                             "ld.global.f32 %1, [%5];\n\t"
                             "ld.global.f32 %2, [%6];\n\t"
                             "ld.global.f32 %3, [%7];"
                    : "=f"(x0), "=f"(x1), "=f"(x2), "=f"(x3)
                    : "l"(x + d), "l"(x + pitch + d), "l"(x + 2 * pitch + d), "l"(x + 3 * pitch + d));
                y = fmaf(pre[0], x0, y);
                y = fmaf(pre[1], x1, y);
                y = fmaf(pre[2], x2, y);
                y = fmaf(pre[3], x3, y);
            }
            else orderedCollapse();
        }
        else orderedCollapse();
        if constexpr (StageHidden)
        {
            if (a.gain) hiddenStage[d] = y;
            else out[d] = y;
        }
        else out[d] = y;
        if (a.mixed) a.mixed[static_cast<std::size_t>(r) * a.hidden + d] = y;
        sq = fmaf(y, y, sq);
    }
    if (!a.gain) return;
    const float total = blockSum(sq, scratch.sum);
    const float inv = originalRMSInverse(total, a.hidden, a.outputEps);
    for (int d = threadIdx.x; d < a.hidden; d += kThreads)
    {
        const float y = StageHidden ? hiddenStage[d] : out[d];
        out[d] = y * inv * a.gain[d];
    }
}

/** @brief CTA-local prefill scratch; the caller retires the overlay at its grid join. */
struct HCPrefillReadScratch
{
    static constexpr int hiddenCapacity = 4096;
    HCReadScratch row;
    float hidden[hiddenCapacity];
};

/** @brief Publish whole CTA-owned rows without changing either ordered RMS tree. */
__device__ __forceinline__ void publishHCPrefillRows(const HCReadArgs &a, unsigned rows,
                                                    HCPrefillReadScratch &scratch)
{
    if (a.hidden <= 0 || a.hidden > HCPrefillReadScratch::hiddenCapacity) __trap();
    for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
    {
        executeHCReadRow<true, HCCoefficientOwnership::Cell>(
            a, static_cast<int>(row), scratch.row, scratch.hidden);
        __syncthreads();
    }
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

// --------------------------------------------------------------------------- QAT / packing helpers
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
    else if (quant == ActivationQuant::HadamardE4M3)
    {
        // Decode and counted prefill both defer BF16 rounding to the scorer.
        hadamardShared(vec, dim);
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

/** @brief One warp owns the four K32 stripes of a Hadamard head. Round before
 * absmax, then publish one scale across all stripes for both Q and K. The
 * caller joins the warp's stores before reusing either shared bank. */
__device__ __forceinline__ void packHopperIndexerHead(const float *head, std::uint8_t *bytes, float *scaleOut)
{
    const unsigned lane = threadIdx.x & 31u;
    float x[4], peak = 0.f;
#pragma unroll
    for (unsigned p = 0; p < 4; ++p)
    {
        x[p] = qat::decodeBF16(qat::encodeBF16(head[lane + 32 * p]));
        peak = fmaxf(peak, fabsf(x[p]));
    }
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const float scale = qat::exp2i(qat::fp8ScaleExponent(peak));
    if (!lane) *scaleOut = scale;
#pragma unroll
    for (unsigned p = 0; p < 4; ++p) bytes[lane + 32 * p] = qat::encodeE4M3(x[p] / scale);
}

/** @brief Pack a shared (already rotated) vector; all threads must call. */
__device__ inline void packIndexerShared(const PackedIndexerKeyFormat &format, const float *vec, int *exponents,
                                         std::uint8_t *entry)
{
    if (format.fp8())
    {
        if (threadIdx.x < 32)
            packHopperIndexerHead(vec, entry, reinterpret_cast<float *>(entry + kHopperIndexerFormat.scaleOffset()));
        __syncthreads();
        return;
    }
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
/** @brief Finalize the original ordered channel vector, irrespective of how its live tiles were produced. @tparam Piece Whether @p a may name the seat of a prompt piece. */
template <bool Piece = false, class PoolArgs>
__device__ __forceinline__ void finishCompletedCompressorInterval(const PoolArgs &a, int block,
    float sq, CompressorIntervalScratch &bank, int destination = -1)
{
    const auto &g = a.geometry;
    const int d = g.headDim;
    auto &scratch = bank.reduction;
    auto &vec = bank.vec;
    auto &exponents = bank.exponents;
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
    std::uint8_t *entry;
    if constexpr (Piece) entry = a.paged.entry(a.pool, static_cast<std::uint32_t>(outputBlock), g.entryBytes());
    else entry = a.pool + static_cast<std::size_t>(outputBlock) * g.entryBytes();
    if (g.stream == CompressedStream::Attention)
        packKVShared({d, g.ropeDim}, vec, exponents, entry);
    else
    {
        hadamardShared(vec, d);
        packIndexerShared({d, g.indexerStorage}, vec, exponents, entry);
    }
}

template <bool Piece = false, class PoolArgs>
__device__ __forceinline__ void publishCompletedCompressorInterval(const PoolArgs &a, int start, int block,
    CompressorIntervalScratch &bank, int destination = -1)
{
    const auto &g = a.geometry;
    if (block >= g.poolRows) invalidDeviceState();
    auto &vec = bank.vec;
    const int width = g.projectionWidth();
    const int states = g.stateRows();
    const int d = g.headDim;
    const int first = block * g.ratio;
    const int entries = g.overlap() ? 2 * g.ratio : g.ratio;
    // The seat is read anew at every use: the fold has no register free for its offset.
    const auto carried = [&](int p, int ch) {
        const auto cell = static_cast<unsigned>(p % states) * static_cast<unsigned>(width) + static_cast<unsigned>(ch);
        if constexpr (Piece) return static_cast<unsigned>(a.paged.skip(static_cast<std::size_t>(states) * width)) + cell;
        else return cell;
    };
    // Projection of position p: the chunk scratch, else the carried state.
    const auto kvAt = [&](int p, int ch) {
        return p >= start ? a.kv[static_cast<std::size_t>(p - start) * width + ch]
                          : a.stateKV[carried(p, ch)];
    };
    const auto scoreAt = [&](int p, int ch) {
        if (p < start) return a.stateScore[carried(p, ch)];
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
    finishCompletedCompressorInterval<Piece>(a, block, sq, bank, destination);
}

/** @brief Fixed prefill writers still use one CTA's exclusive compact-pool scratch. */
template <bool Piece = false>
__device__ __forceinline__ void publishCompletedCompressorInterval(const CompressorPoolArgs &a, int start, int block)
{
    __shared__ CompressorIntervalScratch bank;
    publishCompletedCompressorInterval<Piece>(a, start, block, bank);
}

} // namespace llaminar2::deepseek4::cuda_detail
