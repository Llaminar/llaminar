/**
 * @file GPUQwen4ExpKernels.cuh
 * @brief Shared CUDA/HIP GR/PLE kernels with capture-safe immutable state.
 *
 * Both native backends compile the same fixed 256-thread arithmetic tree.
 * Pointwise work uses all lanes across channels; each PLE similarity branch
 * gets one block, retaining identical per-row arithmetic at every batch size.
 * CPU-owned immutable bindings are checked before launch, while live counts
 * and acceptance decisions are validated exclusively on device. No allocation,
 * synchronization, transfer or callback appears in this execution boundary.
 * Branch normalization retains the original 256-lane arithmetic tree and
 * uses warp or wave shuffles for the final edges. CUDA's M1 Q8 publication
 * consumes each normalized block directly from its producing warp.
 */
#pragma once
#include "Qwen4ExpKernels.h"
#include "Qwen4ExpValidation.h"
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#if defined(QFN_CUDA)
#include <cuda_runtime.h>
#define QFN_NATIVE_STREAM cudaStream_t
#define QFN_NATIVE_ERROR cudaError_t
#define QFN_GET_ERROR cudaGetLastError
#define QFN_ERROR_STRING cudaGetErrorString
#define QFN_SUCCESS cudaSuccess
#define QFN_DEFAULT_STREAM cudaStreamLegacy
#define QFN_THREAD_STREAM cudaStreamPerThread
#define QFN_FACTORY createCUDAQwen4ExpKernels
#define QFN_IMPLEMENTATION CUDAQwen4ExpKernels
#define QFN_BACKEND_NAMESPACE cuda_detail
#elif defined(QFN_ROCM)
#include <hip/hip_runtime.h>
#define QFN_NATIVE_STREAM hipStream_t
#define QFN_NATIVE_ERROR hipError_t
#define QFN_GET_ERROR hipGetLastError
#define QFN_ERROR_STRING hipGetErrorString
#define QFN_SUCCESS hipSuccess
#define QFN_DEFAULT_STREAM hipStreamLegacy
#define QFN_THREAD_STREAM hipStreamPerThread
#define QFN_FACTORY createROCmQwen4ExpKernels
#define QFN_IMPLEMENTATION ROCmQwen4ExpKernels
#define QFN_BACKEND_NAMESPACE rocm_detail
#else
#error "Compile Qwen4Exp GPU primitives through a native backend translation unit"
#endif

#include "kernels/common/OriginalSingleQ8Block32.cuh"

#include "GPUBranchRMSNormBody.cuh"
namespace llaminar2::qwen4exp
{
namespace QFN_BACKEND_NAMESPACE
{
/** @brief Canonical arithmetic lanes, independent of hardware warp/wave width. */
inline constexpr unsigned kThreads = 256;
/** @brief Terminate malformed live execution state on its owning backend. */
__device__ inline void invalidDeviceState()
{
#if defined(QFN_CUDA)
    __trap();
#else
    __builtin_trap();
#endif
}
/** @brief Read live execution state in its owning GPU address space. */
__device__ inline int liveRows(RowExtent extent)
{
    const int count = extent.liveRows ? *extent.liveRows : extent.rows;
    if (count < 0 || count > extent.rows) invalidDeviceState();
    return count;
}
/** @brief Read and validate device prefix acceptance without a host mirror. */
__device__ inline int acceptedRows(const AcceptedPrefix &prefix)
{
    const int count = prefix.acceptedRows ? *prefix.acceptedRows : prefix.hostAcceptedRows;
    if (count < 0 || count > liveRows(prefix.candidates)) invalidDeviceState();
    return count;
}
/** @brief Deterministic per-row FP32 sigmoid; no batch-dependent vector route. */
__device__ inline float sigmoid(float value) { return 1.0f / (1.0f + expf(-value)); }
/**
 * @brief One fixed-order branch RMSNorm with branch-specific actual gain.
 * @param a Immutable row extent, original input/gain and admitted output storage.
 * @details Every row/branch owns one 256-thread CTA. HIP's wave64 tail changes
 * storage of the original reduction edges, never their operands or RN order.
 * All output lanes consume the final shared sum after a collective barrier.
 */
/** @brief Original256-lane norm arithmetic, inlined unchanged into both wrappers. */
__device__ __forceinline__ void branchNormBody(BranchRMSNormArgs a)
{
 const auto task=static_cast<std::size_t>(blockIdx.x);
 if(task/4>=static_cast<std::size_t>(liveRows(a.extent)))return;
 __shared__ float sums[kThreads];
 branch_norm_native::task(a.input,a.gain,a.output,a.hidden,a.epsilon,task,sums);
}
#if defined(QFN_ROCM)
__global__ __launch_bounds__(kThreads, 4) void normKernel(BranchRMSNormArgs a)
{
    const auto task = static_cast<std::size_t>(blockIdx.x);
    if (task / 4 >= static_cast<std::size_t>(liveRows(a.extent))) return;
    __shared__ float sums[kThreads];
    constexpr unsigned kMaxRegStrides = 10u;
    const unsigned hidden = static_cast<unsigned>(a.hidden);
    if (__builtin_expect(hidden <= kMaxRegStrides * kThreads, 1))
    {
        const unsigned lane = threadIdx.x;
        const auto base = task * hidden;
        const float *in_row = a.input + base;
        const float *gain_row = a.gain + (task % 4) * hidden;
        float *out_row = a.output + base;
        float vals[kMaxRegStrides];
        float partial = 0.0f;
#pragma unroll
        for (unsigned k = 0; k < kMaxRegStrides; ++k)
        {
            const unsigned ch = lane + k * kThreads;
            if (ch < hidden)
            {
                const float v = in_row[ch];
                vals[k] = v;
                partial = fmaf(v, v, partial);
            }
        }
        const float sum = branch_norm_native::squareSum<
            branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(partial, sums, lane, true);
        const float inverse = branch_norm_native::normalizationInverse(sum, a.hidden, a.epsilon);
#pragma unroll
        for (unsigned k = 0; k < kMaxRegStrides; ++k)
        {
            const unsigned ch = lane + k * kThreads;
            if (ch < hidden)
                out_row[ch] = branch_norm_native::normalizedElement(vals[k], inverse, gain_row[ch]);
        }
        return;
    }
    branch_norm_native::task(a.input, a.gain, a.output, a.hidden, a.epsilon, task, sums);
}
#else
__global__ __launch_bounds__(kThreads, 2) void normKernel(BranchRMSNormArgs a)
{
    branchNormBody(a);

}
#endif
/** @brief Retain original norm producer grid and publish each branch's exact K32 blocks. */
#if defined(QFN_ROCM)
__global__ __launch_bounds__(kThreads,4) void normSingleQ8Kernel(BranchRMSNormSingleQ8Args args) {
#else
__global__ __launch_bounds__(kThreads,2) void normSingleQ8Kernel(BranchRMSNormSingleQ8Args args) {
#endif
 const auto a=args.norm;
 const auto task=static_cast<std::size_t>(blockIdx.x);
 if(task/4>=static_cast<std::size_t>(liveRows(a.extent)))return;
#if defined(QFN_CUDA)
 // The prepared entry admits complete K32 blocks. Every warp
 // owns complete packets in the normalization output loop.
 __shared__ float sums[kThreads];
 branch_norm_native::taskFromInput(branch_norm_native::RetainedBranchInput{a.input + task * a.hidden},
     a.gain, branch_norm_native::CUDAQuantizedPublication{a.output, args.codes, args.scales},
     a.hidden, a.epsilon, task, sums, threadIdx.x, true);
#else
 constexpr unsigned kMaxStagedHidden = 2560u;
 if (__builtin_expect(static_cast<unsigned>(a.hidden) <= kMaxStagedHidden, 1))
 {
     __shared__ float sums[kThreads];
     __shared__ __align__(16) float post_lds[kMaxStagedHidden];
     const unsigned lane = threadIdx.x;
     const unsigned hidden = static_cast<unsigned>(a.hidden);
     const auto base = task * hidden;
     const float *in_row = a.input + base;
     const float *gain_row = a.gain + (task % 4) * hidden;
     float *out_row = a.output + base;
     const bool vec4_q8 = ((hidden & 31u) == 0u) &&
         (((reinterpret_cast<std::uintptr_t>(in_row) |
            reinterpret_cast<std::uintptr_t>(gain_row) |
            reinterpret_cast<std::uintptr_t>(out_row)) & 15u) == 0u) &&
         ((reinterpret_cast<std::uintptr_t>(args.codes + base) & 3u) == 0u);
     if (__builtin_expect(vec4_q8, 1))
     {
         const unsigned vh = hidden >> 2;
         const auto *in4 = reinterpret_cast<const float4 *>(in_row);
         auto *lds4 = reinterpret_cast<float4 *>(post_lds);
         float4 cache[3];
#pragma unroll
         for (unsigned k = 0; k < 3; ++k)
         {
             const unsigned i = lane + k * kThreads;
             if (i < vh)
             {
                 const float4 v = in4[i];
                 lds4[i] = v;
                 cache[k] = v;
             }
         }
         asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
         float partial = 0.0f;
         for (unsigned ch = lane; ch < hidden; ch += kThreads)
         {
             const float v = post_lds[ch];
             partial = fmaf(v, v, partial);
         }
         const float sum = branch_norm_native::squareSum<
             branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(partial, sums, lane, true);
         const float inverse = branch_norm_native::normalizationInverse(sum, a.hidden, a.epsilon);
         const auto *gain4 = reinterpret_cast<const float4 *>(gain_row);
         auto *out4 = reinterpret_cast<float4 *>(out_row);
         auto *code4 = reinterpret_cast<std::uint32_t *>(args.codes + base);
         float *sc_out = args.scales + base / 32u;
         const unsigned lane8 = lane & 7u;
#pragma unroll
         for (unsigned k = 0; k < 3; ++k)
         {
             const unsigned i = lane + k * kThreads;
             if (i < vh)
             {
                 const float4 p = cache[k];
                 const float4 g = gain4[i];
                 const float4 nv = make_float4(
                     branch_norm_native::normalizedElement(p.x, inverse, g.x),
                     branch_norm_native::normalizedElement(p.y, inverse, g.y),
                     branch_norm_native::normalizedElement(p.z, inverse, g.z),
                     branch_norm_native::normalizedElement(p.w, inverse, g.w));
                 out4[i] = nv;
                 float maximum = fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w)));
                 maximum = fmaxf(maximum, __shfl_xor(maximum, 4, 8));
                 maximum = fmaxf(maximum, __shfl_xor(maximum, 2, 8));
                 maximum = fmaxf(maximum, __shfl_xor(maximum, 1, 8));
                 const float scale = rocm::decode_equivalent::q8Scale(maximum);
                 const float inv_s = 1.0f / scale;
                 if (lane8 == 0u) sc_out[i >> 3] = scale;
                 const std::uint32_t q0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                     rocm::decode_equivalent::quantizeQ8(nv.x, inv_s)));
                 const std::uint32_t q1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                     rocm::decode_equivalent::quantizeQ8(nv.y, inv_s)));
                 const std::uint32_t q2 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                     rocm::decode_equivalent::quantizeQ8(nv.z, inv_s)));
                 const std::uint32_t q3 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                     rocm::decode_equivalent::quantizeQ8(nv.w, inv_s)));
                 code4[i] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
             }
         }
         return;
     }
     float partial = 0.0f;
     for (unsigned ch = lane; ch < hidden; ch += kThreads)
     {
         const float v = in_row[ch];
         post_lds[ch] = v;
         partial = fmaf(v, v, partial);
     }
     const float sum = branch_norm_native::squareSum<
         branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(partial, sums, lane, true);
     const float inverse = branch_norm_native::normalizationInverse(sum, a.hidden, a.epsilon);
     for (unsigned ch = lane; ch < hidden; ch += kThreads)
     {
         const float nv = branch_norm_native::normalizedElement(post_lds[ch], inverse, gain_row[ch]);
         out_row[ch] = nv;
         post_lds[ch] = nv;
     }
     __syncthreads();
     const unsigned q_lane = lane & 31u, q_warp = lane >> 5;
     for (unsigned block = q_warp; block < hidden / 32u; block += kThreads / 32u)
     {
         const auto offset = base + static_cast<std::size_t>(block) * 32u;
         original_single_q8::publish(post_lds[block * 32u + q_lane], true,
             args.codes + offset, args.scales + offset / 32u, nullptr, q_lane);
     }
     return;
 }
 branchNormBody(a);
 // All original normalized stores must precede the borrowed producer's reads.
 // This is one CTA-local edge; every branch is K32-aligned and independent.
 __syncthreads();
 const unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
 const auto base=static_cast<std::size_t>(blockIdx.x)*a.hidden;
 for(unsigned block=warp;block<static_cast<unsigned>(a.hidden/32);block+=kThreads/32) {
  const auto offset=base+block*32;
  original_single_q8::publish(a.output[offset+lane],true,args.codes+offset,
      args.scales+offset/32,nullptr,lane);
 }
#endif
}
/** @brief Expand ordinary embedding channels into four branch-major streams. */
__global__ __launch_bounds__(kThreads, 2) void expandKernel(ResidualExpandArgs a)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const auto hidden = static_cast<std::size_t>(a.hidden);
    if (i < static_cast<std::size_t>(liveRows(a.extent)) * 4 * hidden)
        a.output[i] = a.input[(i / (4 * hidden)) * hidden + i % hidden];
}
/** @brief Vectorized 2D float4 expansion into four branch-major streams with zero 64-bit divisions. */
__global__ __launch_bounds__(kThreads, 4) void expandKernel2DVec4(ResidualExpandArgs a)
{
    const auto row = static_cast<std::size_t>(blockIdx.y);
    if (row >= static_cast<std::size_t>(liveRows(a.extent))) return;
    const auto vh = static_cast<std::size_t>(a.hidden >> 2);
    const auto c = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (c >= vh) return;
    const float4 v = reinterpret_cast<const float4 *>(a.input + row * static_cast<std::size_t>(a.hidden))[c];
    auto *out4 = reinterpret_cast<float4 *>(a.output + row * 4u * static_cast<std::size_t>(a.hidden));
    out4[0u * vh + c] = v;
    out4[1u * vh + c] = v;
    out4[2u * vh + c] = v;
    out4[3u * vh + c] = v;
}
/** @brief Apply the checkpoint's divide-by-four bottleneck SiLU. */
__global__ __launch_bounds__(kThreads, 2) void downKernel(ResidualDownArgs a)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < static_cast<std::size_t>(liveRows(a.extent)) * a.lowRank)
    {
        const float scaled = a.input[i] * 0.25f;
        a.output[i] = scaled * sigmoid(scaled);
    }
}
/** @brief Collapse branches with four sigmoid-gated terms in checkpoint order. */
__global__ __launch_bounds__(kThreads, 2) void readKernel(ResidualReadArgs a)
{
    const auto live = static_cast<std::size_t>(liveRows(a.extent));
    const auto hidden = static_cast<std::size_t>(a.hidden);
    const auto total = live * hidden;
    const auto idx = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if ((a.hidden & 3) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(a.gateLogits) |
          reinterpret_cast<std::uintptr_t>(a.normalized) |
          reinterpret_cast<std::uintptr_t>(a.output)) & 15u) == 0u)
    {
        // Vectorized 128-bit float4 path preserves identical per-channel FP32 arithmetic
        // while coalescing 4x wider HBM2 reads/writes across both ROCm and CUDA.
        const auto vecHidden = hidden >> 2;
        const auto totalVec = live * vecHidden;
        for (std::size_t v = idx; v < totalVec; v += static_cast<std::size_t>(gridDim.x) * kThreads)
        {
            const auto base = (v / vecHidden) * 4 * vecHidden + (v % vecHidden);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            const auto *g4 = reinterpret_cast<const float4 *>(a.gateLogits);
            const auto *n4 = reinterpret_cast<const float4 *>(a.normalized);
#pragma unroll
            for (int branch = 0; branch < 4; ++branch)
            {
                const auto off = base + static_cast<std::size_t>(branch) * vecHidden;
                const float4 g = g4[off];
                const float4 n = n4[off];
                s0 = branch_norm_native::appendReadBranch(s0, g.x, n.x);
                s1 = branch_norm_native::appendReadBranch(s1, g.y, n.y);
                s2 = branch_norm_native::appendReadBranch(s2, g.z, n.z);
                s3 = branch_norm_native::appendReadBranch(s3, g.w, n.w);
            }
            reinterpret_cast<float4 *>(a.output)[v] =
                make_float4(s0 * 0.25f, s1 * 0.25f, s2 * 0.25f, s3 * 0.25f);
        }
        return;
    }
    if (idx >= total) return;
    const auto base = (idx / hidden) * 4 * hidden + idx % hidden;
    float sum = 0.0f;
#pragma unroll
    for (int branch = 0; branch < 4; ++branch)
    {
        const auto offset = base + branch * hidden;
        sum = branch_norm_native::appendReadBranch(sum, a.gateLogits[offset], a.normalized[offset]);
    }
    a.output[idx] = sum * 0.25f;
}
/**
 * @brief High-occupancy 2D vectorized branch collapse (`MB=4`) for 16B-aligned rows.
 * @param a Validated residual read descriptor with `hidden % 4 == 0`.
 * @details Issues all four branch `float4` loads upfront per 4-channel vector to overlap
 * HBM latency, removes 64-bit integer div/mod per element, and accumulates branches 0..3
 * via `branch_norm_native::appendReadBranch` in exact checkpoint order (0-ULP identical).
 */
__global__ __launch_bounds__(kThreads, 4) void readKernel2D(ResidualReadArgs a)
{
    const unsigned row = blockIdx.y;
    if (row >= static_cast<unsigned>(liveRows(a.extent))) return;
    const unsigned vh = static_cast<unsigned>(a.hidden) >> 2;
    const unsigned col = blockIdx.x * kThreads + threadIdx.x;
    if (col >= vh) return;
    const auto base = static_cast<std::size_t>(row) * 4u * vh + col;
    const auto *g4 = reinterpret_cast<const float4 *>(a.gateLogits) + base;
    const auto *n4 = reinterpret_cast<const float4 *>(a.normalized) + base;
    const float4 g0 = g4[0], n0 = n4[0];
    const float4 g1 = g4[vh], n1 = n4[vh];
    const float4 g2 = g4[static_cast<std::size_t>(2) * vh], n2 = n4[static_cast<std::size_t>(2) * vh];
    const float4 g3 = g4[static_cast<std::size_t>(3) * vh], n3 = n4[static_cast<std::size_t>(3) * vh];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    s0 = branch_norm_native::appendReadBranch(s0, g0.x, n0.x);
    s0 = branch_norm_native::appendReadBranch(s0, g1.x, n1.x);
    s0 = branch_norm_native::appendReadBranch(s0, g2.x, n2.x);
    s0 = branch_norm_native::appendReadBranch(s0, g3.x, n3.x);
    s1 = branch_norm_native::appendReadBranch(s1, g0.y, n0.y);
    s1 = branch_norm_native::appendReadBranch(s1, g1.y, n1.y);
    s1 = branch_norm_native::appendReadBranch(s1, g2.y, n2.y);
    s1 = branch_norm_native::appendReadBranch(s1, g3.y, n3.y);
    s2 = branch_norm_native::appendReadBranch(s2, g0.z, n0.z);
    s2 = branch_norm_native::appendReadBranch(s2, g1.z, n1.z);
    s2 = branch_norm_native::appendReadBranch(s2, g2.z, n2.z);
    s2 = branch_norm_native::appendReadBranch(s2, g3.z, n3.z);
    s3 = branch_norm_native::appendReadBranch(s3, g0.w, n0.w);
    s3 = branch_norm_native::appendReadBranch(s3, g1.w, n1.w);
    s3 = branch_norm_native::appendReadBranch(s3, g2.w, n2.w);
    s3 = branch_norm_native::appendReadBranch(s3, g3.w, n3.w);
    reinterpret_cast<float4 *>(a.output)[static_cast<std::size_t>(row) * vh + col] =
        make_float4(s0 * 0.25f, s1 * 0.25f, s2 * 0.25f, s3 * 0.25f);
}
/** @brief Inject one scalar branch gate across a coalesced 256-channel block. */
__global__ __launch_bounds__(kThreads, 2) void writeKernel(ResidualWriteArgs a)
{
    const auto blocks = (static_cast<unsigned>(a.hidden) + kThreads - 1) / kThreads;
    const auto rowBranch = static_cast<std::size_t>(blockIdx.x) / blocks;
    if (rowBranch / 4 >= static_cast<std::size_t>(liveRows(a.extent))) return;
    const auto channel = (blockIdx.x % blocks) * kThreads + threadIdx.x;
    if (channel >= static_cast<unsigned>(a.hidden)) return;
    const float gate = branch_norm_native::residualGate(a.gateLogits[rowBranch]);
    const auto offset = rowBranch * a.hidden + channel;
    a.output[offset] = branch_norm_native::residualValue(
        a.residual[offset],gate,a.block[(rowBranch / 4) * a.hidden + channel]);
}
/** @brief High-occupancy 2D float4 residual write (`MB=4`) with identical per-channel arithmetic. */
__global__ __launch_bounds__(kThreads, 4) void writeKernel2DVec4(ResidualWriteArgs a)
{
    const unsigned rowBranch = blockIdx.y;
    const unsigned row = rowBranch >> 2;
    if (row >= static_cast<unsigned>(liveRows(a.extent))) return;
    const unsigned vh = static_cast<unsigned>(a.hidden) >> 2;
    const unsigned col = blockIdx.x * kThreads + threadIdx.x;
    if (col >= vh) return;
    const float gate = branch_norm_native::residualGate(a.gateLogits[rowBranch]);
    const auto off = static_cast<std::size_t>(rowBranch) * vh + col;
    const float4 r = reinterpret_cast<const float4 *>(a.residual)[off];
    const float4 b = reinterpret_cast<const float4 *>(a.block)[static_cast<std::size_t>(row) * vh + col];
    reinterpret_cast<float4 *>(a.output)[off] = make_float4(
        branch_norm_native::residualValue(r.x, gate, b.x),
        branch_norm_native::residualValue(r.y, gate, b.y),
        branch_norm_native::residualValue(r.z, gate, b.z),
        branch_norm_native::residualValue(r.w, gate, b.w));
}
/**
 * @brief Fuse one rounded residual write with its next fixed-order branch normalization.
 * @param a Complete immutable geometry and two distinct persistent output banks.
 * @details One CTA owns each row/branch, retaining the same 256 arithmetic lanes.
 * Each lane stores its rounded write before the norm FMA; after reduction it
 * reloads only its own published channels. The broadcast block input is never
 * overwritten. Exact residual alias is safe because each channel has one writer.
 */
__global__ __launch_bounds__(kThreads, 4) void writeBranchNormKernel(ResidualWriteBranchRMSNormArgs a)
{
    const auto task = static_cast<std::size_t>(blockIdx.x);
    if (task / 4 >= static_cast<std::size_t>(liveRows(a.extent))) return;
    __shared__ float sums[kThreads];
    constexpr unsigned kMaxStagedHidden = 2560u;
    if (__builtin_expect(static_cast<unsigned>(a.hidden) <= kMaxStagedHidden, 1))
    {
        // Stage rounded residual writes in 10 KB LDS for exact stride-256 norm reduction
        // while keeping each lane's float4 chunks in registers (eliminating Pass-2 LDS
        // re-reads at MB=4 = 16 waves/CU, 0B spills, 0-ULP bit-exact on CUDA & ROCm).
        __shared__ __align__(16) float post_lds[kMaxStagedHidden];
        const unsigned lane = threadIdx.x;
        const unsigned hidden = static_cast<unsigned>(a.hidden);
        const auto base = task * hidden;
        const auto block_base = (task / 4) * hidden;
        const float gate = branch_norm_native::residualGate(a.gateLogits[task]);
        const float* res_row = a.residual + base;
        const float* blk_row = a.block + block_base;
        float* out_row = a.output + base;
        const float* gain_row = a.gain + (task % 4) * hidden;
        float* norm_row = a.normalized + base;
        const bool vec4 = ((hidden & 3u) == 0u) &&
            (((reinterpret_cast<std::uintptr_t>(res_row) |
               reinterpret_cast<std::uintptr_t>(blk_row) |
               reinterpret_cast<std::uintptr_t>(out_row) |
               reinterpret_cast<std::uintptr_t>(gain_row) |
               reinterpret_cast<std::uintptr_t>(norm_row)) & 15u) == 0u);
        float partial = 0.0f;
        float4 cache[3];
        if (__builtin_expect(vec4, 1))
        {
            const unsigned vh = hidden >> 2; // <= 640 -> at most 3 float4 per thread
            const auto* res4 = reinterpret_cast<const float4*>(res_row);
            const auto* blk4 = reinterpret_cast<const float4*>(blk_row);
            auto* out4 = reinterpret_cast<float4*>(out_row);
            auto* lds4 = reinterpret_cast<float4*>(post_lds);
            #pragma unroll
            for (unsigned k = 0; k < 3; ++k)
            {
                const unsigned i = lane + k * kThreads;
                if (i < vh)
                {
                    const float4 r = res4[i];
                    const float4 b = blk4[i];
                    const float4 v = make_float4(
                        branch_norm_native::residualValue(r.x, gate, b.x),
                        branch_norm_native::residualValue(r.y, gate, b.y),
                        branch_norm_native::residualValue(r.z, gate, b.z),
                        branch_norm_native::residualValue(r.w, gate, b.w));
                    out4[i] = v;
                    lds4[i] = v;
                    cache[k] = v;
                }
            }
            __syncthreads();
            for (unsigned ch = lane; ch < hidden; ch += kThreads)
            {
                const float value = post_lds[ch];
                partial = fmaf(value, value, partial);
            }
        }
        else
        {
            for (unsigned ch = lane; ch < hidden; ch += kThreads)
            {
                const float value = branch_norm_native::residualValue(res_row[ch], gate, blk_row[ch]);
                out_row[ch] = value;
                post_lds[ch] = value;
                partial = fmaf(value, value, partial);
            }
        }
#if defined(__HIPCC__)
        const float sum = branch_norm_native::squareSum<
            branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(partial, sums, lane, true);
#else
        const float sum = branch_norm_native::squareSum(partial, sums, lane, true);
#endif
        const float inverse = branch_norm_native::normalizationInverse(sum, a.hidden, a.epsilon);
        if (__builtin_expect(vec4, 1))
        {
            const unsigned vh = hidden >> 2;
            const auto* gain4 = reinterpret_cast<const float4*>(gain_row);
            auto* norm4 = reinterpret_cast<float4*>(norm_row);
            #pragma unroll
            for (unsigned k = 0; k < 3; ++k)
            {
                const unsigned i = lane + k * kThreads;
                if (i < vh)
                {
                    const float4 p = cache[k];
                    const float4 g = gain4[i];
                    norm4[i] = make_float4(
                        branch_norm_native::normalizedElement(p.x, inverse, g.x),
                        branch_norm_native::normalizedElement(p.y, inverse, g.y),
                        branch_norm_native::normalizedElement(p.z, inverse, g.z),
                        branch_norm_native::normalizedElement(p.w, inverse, g.w));
                }
            }
        }
        else
        {
            for (unsigned ch = lane; ch < hidden; ch += kThreads)
                norm_row[ch] = branch_norm_native::normalizedElement(post_lds[ch], inverse, gain_row[ch]);
        }
        return;
    }
    branch_norm_native::writeTask(a.residual,a.block,a.gateLogits,a.output,a.gain,
        a.normalized,a.hidden,a.epsilon,task,sums,threadIdx.x,true);
}
/**
 * @brief Fuse residual write + next-branch RMSNorm + SingleQ8 blockwise publication.
 *
 * Uses a compact 4 KB rolling LDS chunk (`chunk_lds[1024]`) with `__launch_bounds__(kThreads, 4)`
 * so 40 waves/CU stay resident on MI50 while caching each lane's written trunk values in registers
 * (eliminating intermediate HBM2 re-reads), preserving exact 256-lane FP32 RMS reduction, exact
 * V4 SingleQ8 quantization, and coalesced 32-bit packed Q8 code stores on HIP.
 */
__global__ __launch_bounds__(kThreads, 4) void writeBranchNormSingleQ8Kernel(ResidualWriteBranchRMSNormSingleQ8Args args)
{
    const auto a = args.writeNorm;
    const auto task = static_cast<std::size_t>(blockIdx.x);
    if (task / 4 >= static_cast<std::size_t>(liveRows(a.extent))) return;
    const unsigned lane = threadIdx.x;
    const unsigned hidden = static_cast<unsigned>(a.hidden);
    const auto base = task * hidden;
    const auto block_base = (task / 4) * hidden;
    const float *res_row = a.residual + base;
    const float *blk_row = a.block + block_base;
    float *out_row = a.output + base;
    const float *gain_row = a.gain + (task % 4) * hidden;
    float *norm_row = a.normalized + base;
#if defined(__HIPCC__)
    constexpr unsigned kMaxFastHidden = 2560u;
    const bool fast_hip_vec4 = (hidden <= kMaxFastHidden) && ((hidden & 31u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(res_row) |
           reinterpret_cast<std::uintptr_t>(blk_row) |
           reinterpret_cast<std::uintptr_t>(out_row) |
           reinterpret_cast<std::uintptr_t>(gain_row) |
           reinterpret_cast<std::uintptr_t>(norm_row)) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(args.codes + base) & 3u) == 0u);
    if (__builtin_expect(fast_hip_vec4, 1))
    {
        // Stage written trunk in 10 KB LDS (up to 6 CTAs/CU on MI50) -> 2 barriers total
        // instead of 14, keep lane float4 chunks in registers (eliminating Pass-2 LDS reads),
        // use 128-bit vector non-temporal stores on out4/norm4 (global_store_dwordx4 slc) so
        // blk4 and code4 stay hot in MI50 L2 for the immediately following hc_read_down GEMM, and
        // compute SingleQ8 directly via 8-lane shfl_xor + packed uint32_t 4xINT8 stores.
        using f32x4 = float __attribute__((ext_vector_type(4)));
        __shared__ __align__(16) float post_lds[kMaxFastHidden];
        __shared__ float sums[kThreads];
        const unsigned vh = hidden >> 2;
        const float gate = branch_norm_native::residualGate(a.gateLogits[task]);
        const auto *res4 = reinterpret_cast<const float4 *>(res_row);
        const auto *blk4 = reinterpret_cast<const float4 *>(blk_row);
        auto *out4 = reinterpret_cast<float4 *>(out_row);
        auto *lds4 = reinterpret_cast<float4 *>(post_lds);
        float4 cache[3];
        #pragma unroll
        for (unsigned k = 0; k < 3; ++k)
        {
            const unsigned i = lane + k * kThreads;
            if (i < vh)
            {
                const float4 r = res4[i], b = blk4[i];
                const float4 v = make_float4(
                    branch_norm_native::residualValue(r.x, gate, b.x),
                    branch_norm_native::residualValue(r.y, gate, b.y),
                    branch_norm_native::residualValue(r.z, gate, b.z),
                    branch_norm_native::residualValue(r.w, gate, b.w));
                const f32x4 fv = {v.x, v.y, v.z, v.w};
                __builtin_nontemporal_store(fv, reinterpret_cast<f32x4 *>(&out4[i]));
                lds4[i] = v;
                cache[k] = v;
            }
        }
        __syncthreads();
        float partial = 0.0f;
        for (unsigned ch = lane; ch < hidden; ch += kThreads)
        {
            const float v = post_lds[ch];
            partial = fmaf(v, v, partial);
        }
        const float sum = branch_norm_native::squareSum<
            branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(partial, sums, lane, true);
        const float inverse = branch_norm_native::normalizationInverse(sum, a.hidden, a.epsilon);
        const auto *gain4 = reinterpret_cast<const float4 *>(gain_row);
        auto *norm4 = reinterpret_cast<float4 *>(norm_row);
        auto *code4 = reinterpret_cast<std::uint32_t *>(args.codes + base);
        float *sc_out = args.scales + base / 32u;
        const unsigned lane8 = lane & 7u;
        #pragma unroll
        for (unsigned k = 0; k < 3; ++k)
        {
            const unsigned i = lane + k * kThreads;
            if (i < vh)
            {
                const float4 p = cache[k];
                const float4 g = gain4[i];
                const float4 nv = make_float4(
                    branch_norm_native::normalizedElement(p.x, inverse, g.x),
                    branch_norm_native::normalizedElement(p.y, inverse, g.y),
                    branch_norm_native::normalizedElement(p.z, inverse, g.z),
                    branch_norm_native::normalizedElement(p.w, inverse, g.w));
                const f32x4 fnv = {nv.x, nv.y, nv.z, nv.w};
                __builtin_nontemporal_store(fnv, reinterpret_cast<f32x4 *>(&norm4[i]));
                float maximum = fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w)));
                maximum = fmaxf(maximum, __shfl_xor(maximum, 4, 8));
                maximum = fmaxf(maximum, __shfl_xor(maximum, 2, 8));
                maximum = fmaxf(maximum, __shfl_xor(maximum, 1, 8));
                const float scale = rocm::decode_equivalent::q8Scale(maximum);
                const float inv_s = 1.0f / scale;
                if (lane8 == 0u) sc_out[i >> 3] = scale;
                const std::uint32_t q0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                    rocm::decode_equivalent::quantizeQ8(nv.x, inv_s)));
                const std::uint32_t q1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                    rocm::decode_equivalent::quantizeQ8(nv.y, inv_s)));
                const std::uint32_t q2 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                    rocm::decode_equivalent::quantizeQ8(nv.z, inv_s)));
                const std::uint32_t q3 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                    rocm::decode_equivalent::quantizeQ8(nv.w, inv_s)));
                code4[i] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
        }
        return;
    }
    __shared__ float fallback_sums[kThreads];
    branch_norm_native::writeTask(a.residual, a.block, a.gateLogits, a.output, a.gain,
        a.normalized, a.hidden, a.epsilon, task, fallback_sums, threadIdx.x, true);
    __syncthreads();
    const unsigned q_lane = threadIdx.x & 31u, q_warp = threadIdx.x >> 5;
    for (unsigned block = q_warp; block < static_cast<unsigned>(a.hidden / 32); block += kThreads / 32u)
    {
        const auto offset = base + static_cast<std::size_t>(block) * 32u;
        original_single_q8::publish(a.normalized[offset + q_lane], true,
            args.codes + offset, args.scales + offset / 32u, nullptr, q_lane);
    }
#else
    __shared__ __align__(16) float chunk_lds[1024];
    const bool fast_2560 = (hidden == 2560u) &&
        (((reinterpret_cast<std::uintptr_t>(res_row) |
           reinterpret_cast<std::uintptr_t>(blk_row) |
           reinterpret_cast<std::uintptr_t>(out_row) |
           reinterpret_cast<std::uintptr_t>(gain_row) |
           reinterpret_cast<std::uintptr_t>(norm_row)) & 15u) == 0u);
    if (__builtin_expect(fast_2560, 1))
    {
        const float gate = branch_norm_native::residualGate(a.gateLogits[task]);
        const auto *res4 = reinterpret_cast<const float4 *>(res_row);
        const auto *blk4 = reinterpret_cast<const float4 *>(blk_row);
        auto *out4 = reinterpret_cast<float4 *>(out_row);
        const auto *gain4 = reinterpret_cast<const float4 *>(gain_row);
        auto *norm4 = reinterpret_cast<float4 *>(norm_row);
        auto *lds4 = reinterpret_cast<float4 *>(chunk_lds);
        const auto lds_barrier = []() __attribute__((always_inline)) { __syncthreads(); };

        // Compile-time unrolled 3 rolling 4 KB chunks (keeps rv[0..9] strictly in VGPRs, 0 dynamic indexing!).
        float rv0, rv1, rv2, rv3, rv4, rv5, rv6, rv7, rv8, rv9;
        float partial = 0.0f;
        {
            const float4 r = res4[lane], b = blk4[lane];
            const float4 v = make_float4(
                branch_norm_native::residualValue(r.x, gate, b.x),
                branch_norm_native::residualValue(r.y, gate, b.y),
                branch_norm_native::residualValue(r.z, gate, b.z),
                branch_norm_native::residualValue(r.w, gate, b.w));
            out4[lane] = v; lds4[lane] = v;
            lds_barrier();
            rv0 = chunk_lds[0u * 256u + lane]; partial = fmaf(rv0, rv0, partial);
            rv1 = chunk_lds[1u * 256u + lane]; partial = fmaf(rv1, rv1, partial);
            rv2 = chunk_lds[2u * 256u + lane]; partial = fmaf(rv2, rv2, partial);
            rv3 = chunk_lds[3u * 256u + lane]; partial = fmaf(rv3, rv3, partial);
            lds_barrier();
        }
        {
            const float4 r = res4[256u + lane], b = blk4[256u + lane];
            const float4 v = make_float4(
                branch_norm_native::residualValue(r.x, gate, b.x),
                branch_norm_native::residualValue(r.y, gate, b.y),
                branch_norm_native::residualValue(r.z, gate, b.z),
                branch_norm_native::residualValue(r.w, gate, b.w));
            out4[256u + lane] = v; lds4[lane] = v;
            lds_barrier();
            rv4 = chunk_lds[0u * 256u + lane]; partial = fmaf(rv4, rv4, partial);
            rv5 = chunk_lds[1u * 256u + lane]; partial = fmaf(rv5, rv5, partial);
            rv6 = chunk_lds[2u * 256u + lane]; partial = fmaf(rv6, rv6, partial);
            rv7 = chunk_lds[3u * 256u + lane]; partial = fmaf(rv7, rv7, partial);
            lds_barrier();
        }
        {
            if (lane < 128u)
            {
                const float4 r = res4[512u + lane], b = blk4[512u + lane];
                const float4 v = make_float4(
                    branch_norm_native::residualValue(r.x, gate, b.x),
                    branch_norm_native::residualValue(r.y, gate, b.y),
                    branch_norm_native::residualValue(r.z, gate, b.z),
                    branch_norm_native::residualValue(r.w, gate, b.w));
                out4[512u + lane] = v; lds4[lane] = v;
            }
            lds_barrier();
            rv8 = chunk_lds[0u * 256u + lane]; partial = fmaf(rv8, rv8, partial);
            rv9 = chunk_lds[1u * 256u + lane]; partial = fmaf(rv9, rv9, partial);
            lds_barrier();
        }
        const float sum = branch_norm_native::squareSum(partial, chunk_lds, lane, true);
        const float inverse = branch_norm_native::normalizationInverse(sum, a.hidden, a.epsilon);
        lds_barrier();

        const unsigned q_lane = lane & 31u, q_warp = lane >> 5;
        auto emit_chunk = [&](unsigned c_off, unsigned n_vecs, unsigned k_blks, bool trailing_sync) __attribute__((always_inline)) {
            lds_barrier();
            if (lane < n_vecs)
            {
                const float4 p = lds4[lane];
                const float4 g = gain4[c_off + lane];
                const float4 nv = make_float4(
                    branch_norm_native::normalizedElement(p.x, inverse, g.x),
                    branch_norm_native::normalizedElement(p.y, inverse, g.y),
                    branch_norm_native::normalizedElement(p.z, inverse, g.z),
                    branch_norm_native::normalizedElement(p.w, inverse, g.w));
                norm4[c_off + lane] = nv;
                lds4[lane] = nv;
            }
            lds_barrier();
            for (unsigned blk_i = q_warp; blk_i < k_blks; blk_i += kThreads / 32u)
            {
                const unsigned gblk = (c_off >> 3) + blk_i;
                const auto offset = base + static_cast<std::size_t>(gblk) * 32u;
                const float qv = chunk_lds[blk_i * 32u + q_lane];
                original_single_q8::publish(qv, true,
                    args.codes + offset, args.scales + offset / 32u, nullptr, q_lane);
            }
            if (trailing_sync) lds_barrier();
        };
        chunk_lds[0u * 256u + lane] = rv0; chunk_lds[1u * 256u + lane] = rv1;
        chunk_lds[2u * 256u + lane] = rv2; chunk_lds[3u * 256u + lane] = rv3;
        emit_chunk(0u, 256u, 32u, true);
        chunk_lds[0u * 256u + lane] = rv4; chunk_lds[1u * 256u + lane] = rv5;
        chunk_lds[2u * 256u + lane] = rv6; chunk_lds[3u * 256u + lane] = rv7;
        emit_chunk(256u, 256u, 32u, true);
        chunk_lds[0u * 256u + lane] = rv8; chunk_lds[1u * 256u + lane] = rv9;
        emit_chunk(512u, 128u, 16u, false);
        return;
    }
    branch_norm_native::writeTask(a.residual, a.block, a.gateLogits, a.output, a.gain,
        a.normalized, a.hidden, a.epsilon, task, chunk_lds, threadIdx.x, true);
    __syncthreads();
    const unsigned q_lane = threadIdx.x & 31u, q_warp = threadIdx.x >> 5;
    for (unsigned block = q_warp; block < static_cast<unsigned>(a.hidden / 32); block += kThreads / 32u)
    {
        const auto offset = base + static_cast<std::size_t>(block) * 32u;
        original_single_q8::publish(a.normalized[offset + q_lane], true,
            args.codes + offset, args.scales + offset / 32u, nullptr, q_lane);
    }
#endif
}
#if defined(__HIPCC__)
/**
 * @brief High-occupancy 4-CTAs-per-row fused residual write + branch RMSNorm + SingleQ8 + W_inject partials.
 *
 * Each 256-thread CTA owns one `(row, branch)` task (`4 * rows` CTAs total -> 2,048 CTAs at M=512,
 * saturating all 60 MI50 CUs at 52 VGPRs / 0B spills / 4 waves per SIMD). Computes write + RMSNorm
 * + V4 SingleQ8, retains `nv` in LDS to accumulate the 4 branch-local `[4, H]` dot products against
 * `injectWeight` with zero HBM2 re-read of `normalized`, and publishes `[rows, 4, 4]` partials into
 * `injectPartials` without touching `injectOutput` (making `injectOutput == gateLogits` race-free).
 */
__global__ __launch_bounds__(kThreads, 4) void writeBranchNormSingleQ8InjectPartialsKernel(
    ResidualWriteBranchRMSNormSingleQ8Args args)
{
    const auto a = args.writeNorm;
    const auto task = static_cast<std::size_t>(blockIdx.x);
    const std::size_t row = task >> 2;
    const unsigned b = static_cast<unsigned>(task & 3u);
    if (row >= static_cast<std::size_t>(liveRows(a.extent))) return;
    constexpr unsigned kMaxFastHidden = 2560u;
    using f32x4 = float __attribute__((ext_vector_type(4)));
    __shared__ __align__(16) float post_lds[kMaxFastHidden];
    __shared__ float sums[kThreads];
    const unsigned lane = threadIdx.x;
    const unsigned hidden = static_cast<unsigned>(a.hidden);
    const unsigned vh = hidden >> 2;
    const unsigned lane8 = lane & 7u;
    const std::size_t base = task * hidden;
    const auto *res4 = reinterpret_cast<const float4 *>(a.residual + base);
    const auto *blk4 = reinterpret_cast<const float4 *>(a.block + row * hidden);
    auto *out4 = reinterpret_cast<float4 *>(a.output + base);
    auto *lds4 = reinterpret_cast<float4 *>(post_lds);
    const float gate = branch_norm_native::residualGate(a.gateLogits[task]);

    float4 cache[3];
    #pragma unroll
    for (unsigned k = 0u; k < 3u; ++k)
    {
        const unsigned i = lane + k * kThreads;
        if (i < vh)
        {
            const float4 r = res4[i], bv = blk4[i];
            const float4 v = make_float4(
                branch_norm_native::residualValue(r.x, gate, bv.x),
                branch_norm_native::residualValue(r.y, gate, bv.y),
                branch_norm_native::residualValue(r.z, gate, bv.z),
                branch_norm_native::residualValue(r.w, gate, bv.w));
            __builtin_nontemporal_store(f32x4{v.x, v.y, v.z, v.w}, reinterpret_cast<f32x4 *>(&out4[i]));
            lds4[i] = v;
            cache[k] = v;
        }
    }
    __syncthreads();
    float partial = 0.0f;
    for (unsigned ch = lane; ch < hidden; ch += kThreads)
    {
        const float v = post_lds[ch];
        partial = fmaf(v, v, partial);
    }
    const float sum = branch_norm_native::squareSum<
        branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(partial, sums, lane, true);
    const float inverse = branch_norm_native::normalizationInverse(sum, a.hidden, a.epsilon);

    const auto *gain4 = reinterpret_cast<const float4 *>(a.gain + static_cast<std::size_t>(b) * hidden);
    auto *norm4 = reinterpret_cast<float4 *>(a.normalized + base);
    auto *code4 = reinterpret_cast<std::uint32_t *>(args.codes + base);
    float *sc_out = args.scales + base / 32u;
    #pragma unroll
    for (unsigned k = 0u; k < 3u; ++k)
    {
        const unsigned i = lane + k * kThreads;
        if (i < vh)
        {
            const float4 p = cache[k], g = gain4[i];
            const float4 nv = make_float4(
                branch_norm_native::normalizedElement(p.x, inverse, g.x),
                branch_norm_native::normalizedElement(p.y, inverse, g.y),
                branch_norm_native::normalizedElement(p.z, inverse, g.z),
                branch_norm_native::normalizedElement(p.w, inverse, g.w));
            __builtin_nontemporal_store(f32x4{nv.x, nv.y, nv.z, nv.w}, reinterpret_cast<f32x4 *>(&norm4[i]));
            lds4[i] = nv;
            float maximum = fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w)));
            maximum = fmaxf(maximum, __shfl_xor(maximum, 4, 8));
            maximum = fmaxf(maximum, __shfl_xor(maximum, 2, 8));
            maximum = fmaxf(maximum, __shfl_xor(maximum, 1, 8));
            const float scale = rocm::decode_equivalent::q8Scale(maximum);
            const float inv_s = 1.0f / scale;
            if (lane8 == 0u) sc_out[i >> 3] = scale;
            const std::uint32_t q0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                rocm::decode_equivalent::quantizeQ8(nv.x, inv_s)));
            const std::uint32_t q1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                rocm::decode_equivalent::quantizeQ8(nv.y, inv_s)));
            const std::uint32_t q2 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                rocm::decode_equivalent::quantizeQ8(nv.z, inv_s)));
            const std::uint32_t q3 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                rocm::decode_equivalent::quantizeQ8(nv.w, inv_s)));
            code4[i] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    }
    __syncthreads();

    const std::size_t k4 = static_cast<std::size_t>(4u) * hidden;
    const std::size_t w_off = static_cast<std::size_t>(b) * hidden;
    const float *w0 = args.injectWeight + w_off;
    const float *w1 = args.injectWeight + k4 + w_off;
    const float *w2 = args.injectWeight + 2u * k4 + w_off;
    const float *w3 = args.injectWeight + 3u * k4 + w_off;
    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
    if (lane < hidden)
    {
        float p0 = w0[lane], p1 = w1[lane], p2 = w2[lane], p3 = w3[lane];
        float pn = post_lds[lane];
        for (unsigned ch = lane + kThreads; ch < hidden; ch += kThreads)
        {
            const float n0 = w0[ch], n1 = w1[ch], n2 = w2[ch], n3 = w3[ch];
            const float nn = post_lds[ch];
            inj0 = fmaf(pn, p0, inj0);
            inj1 = fmaf(pn, p1, inj1);
            inj2 = fmaf(pn, p2, inj2);
            inj3 = fmaf(pn, p3, inj3);
            p0 = n0; p1 = n1; p2 = n2; p3 = n3; pn = nn;
        }
        inj0 = fmaf(pn, p0, inj0);
        inj1 = fmaf(pn, p1, inj1);
        inj2 = fmaf(pn, p2, inj2);
        inj3 = fmaf(pn, p3, inj3);
    }
    __syncthreads();
    post_lds[0u * kThreads + lane] = inj0;
    post_lds[1u * kThreads + lane] = inj1;
    post_lds[2u * kThreads + lane] = inj2;
    post_lds[3u * kThreads + lane] = inj3;
    __syncthreads();
#if defined(__GFX9__)
    const unsigned wave = lane >> 6, wlane = lane & 63u;
    const float left = post_lds[wave * kThreads + wlane] + post_lds[wave * kThreads + wlane + 128u];
    const float right = post_lds[wave * kThreads + wlane + 64u] + post_lds[wave * kThreads + wlane + 192u];
    float v = left + right;
#pragma unroll
    for (unsigned s = 32u; s > 0u; s >>= 1)
    {
        const float p = __shfl_down(v, s, 64);
        if (wlane < s) v += p;
    }
    if (wlane == 0u) args.injectPartials[row * 16u + b * 4u + wave] = v;
#else
    const unsigned wave32 = lane >> 5, wlane32 = lane & 31u;
    if (wave32 < 4u)
    {
        const float v0 = (post_lds[wave32 * kThreads + wlane32] +
                          post_lds[wave32 * kThreads + wlane32 + 128u]) +
                         (post_lds[wave32 * kThreads + wlane32 + 64u] +
                          post_lds[wave32 * kThreads + wlane32 + 192u]);
        const float v1 = (post_lds[wave32 * kThreads + wlane32 + 32u] +
                          post_lds[wave32 * kThreads + wlane32 + 160u]) +
                         (post_lds[wave32 * kThreads + wlane32 + 96u] +
                          post_lds[wave32 * kThreads + wlane32 + 224u]);
        float v = v0 + v1;
#pragma unroll
        for (unsigned s = 16u; s > 0u; s >>= 1)
        {
            const float p = __shfl_down(v, s, 32);
            if (wlane32 < s) v += p;
        }
        if (wlane32 == 0u) args.injectPartials[row * 16u + b * 4u + wave32] = v;
    }
#endif
}

/** @brief Reduce 4 branch-local injection partials in ascending branch order into [rows, 4] logits. */
__global__ __launch_bounds__(kThreads, 4) void reduceInjectPartialsKernel(
    RowExtent extent, const float *__restrict__ partials, float *__restrict__ output)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const std::size_t row = idx >> 2;
    const unsigned j = static_cast<unsigned>(idx & 3u);
    if (row >= static_cast<std::size_t>(liveRows(extent))) return;
    const float *p = partials + row * 16u + j;
    output[idx] = __fadd_rn(__fadd_rn(__fadd_rn(p[0], p[4]), p[8]), p[12]);
}
#endif
/** @brief Device-friendly hash constants with no host-only std::array methods. */
struct DeviceHashPolicy
{
    std::uint64_t multipliers[3]; ///< Exact unsigned multiplier bit patterns.
    std::uint64_t moduli[kNgramHeads]; ///< Positive divisors per checkpoint head.
    std::uint64_t offsets[kNgramHeads]; ///< Absolute row starts.
    std::int64_t eos; ///< Hash segment boundary token.
};
/** @brief Hash all sixteen suffix heads per live token using uint64 arithmetic. */
__global__ __launch_bounds__(kThreads, 2) void hashKernel(
    RowExtent extent, const std::int32_t *tokens, const std::int32_t *prior,
    std::int64_t *output, DeviceHashPolicy policy)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= static_cast<std::size_t>(liveRows(extent)) * kNgramHeads) return;
    const auto row = i / kNgramHeads;
    const auto head = i % kNgramHeads;
    const auto previous = row > 0 ? tokens[row - 1] : prior[1];
    auto secondPrevious = row > 1 ? tokens[row - 2] : prior[row];
    if (previous == policy.eos) secondPrevious = policy.eos;
    auto hash = (static_cast<std::uint64_t>(tokens[row]) * policy.multipliers[0]) ^
                (static_cast<std::uint64_t>(previous) * policy.multipliers[1]);
    if (head >= 8) hash ^= static_cast<std::uint64_t>(secondPrevious) * policy.multipliers[2];
    output[i] = static_cast<std::int64_t>(hash % policy.moduli[head] + policy.offsets[head]);
}
/** @brief Explicit next-window specialization; the original contiguous kernel ABI is unchanged. */
__global__ __launch_bounds__(kThreads, 2) void nextWindowHashKernel(
    Qwen4ExpPrefillNextTokenWindow source,const std::int32_t* prior,std::int64_t* output,DeviceHashPolicy policy)
{
    const auto window=source.resolve();
    if(!window.valid){invalidDeviceState();return;}
    const auto i=static_cast<std::size_t>(blockIdx.x)*kThreads+threadIdx.x;
    if(i>=static_cast<std::size_t>(window.rows)*kNgramHeads)return;
    const auto* tokens=source.request_tokens+window.first;
    const auto row=i/kNgramHeads,head=i%kNgramHeads;
    const auto previous=row>0?tokens[row-1]:prior[1];
    auto secondPrevious=row>1?tokens[row-2]:prior[row];
    if(previous==policy.eos)secondPrevious=policy.eos;
    auto hash=(static_cast<std::uint64_t>(tokens[row])*policy.multipliers[0])^
        (static_cast<std::uint64_t>(previous)*policy.multipliers[1]);
    if(head>=8)hash^=static_cast<std::uint64_t>(secondPrevious)*policy.multipliers[2];
    output[i]=static_cast<std::int64_t>(hash%policy.moduli[head]+policy.offsets[head]);
}
/** @brief Fixed-lane similarity reduction followed by coalesced gated-value stores. */
#if defined(QFN_ROCM)
__global__ __launch_bounds__(kThreads, 4) void gateKernel(PLEGateArgs a)
#else
__global__ __launch_bounds__(kThreads, 2) void gateKernel(PLEGateArgs a)
#endif
{
    const auto task = static_cast<std::size_t>(blockIdx.x);
    if (task / 4 >= static_cast<std::size_t>(liveRows(a.extent))) return;
    const unsigned hidden = static_cast<unsigned>(a.hidden);
    const auto base = task * hidden;
    const unsigned lane = threadIdx.x;
    float partial = 0.0f;
    for (unsigned channel = lane; channel < hidden; channel += kThreads)
        partial = fmaf(a.normalizedKey[base + channel], a.normalizedQuery[base + channel], partial);
    __shared__ float sums[kThreads];
#if defined(QFN_ROCM)
    // WaveOwnsBothRoots preserves the exact 256-lane __fadd_rn tree order in 2 LDS-only barriers (down from 8).
    const float total = branch_norm_native::squareSum<
        branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(partial, sums, lane, true);
#else
    sums[lane] = partial;
    __syncthreads();
#pragma unroll
    for (unsigned stride = kThreads / 2; stride > 0; stride /= 2)
    {
        if (lane < stride) sums[lane] = __fadd_rn(sums[lane], sums[lane + stride]);
        __syncthreads();
    }
    const float total = sums[0];
#endif
    const float similarity = total / sqrtf(static_cast<float>(a.hidden));
    const float sign = similarity > 0 ? 1.0f : (similarity < 0 ? -1.0f : 0.0f);
    const float gate = sigmoid(sign * sqrtf(fmaxf(fabsf(similarity), 1e-6f)));
    const auto valueBase = (task / 4) * hidden;
    const float *val_row = a.value + valueBase;
    float *out_row = a.gated + base;
    if (__builtin_expect(((hidden & 3u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(val_row) | reinterpret_cast<std::uintptr_t>(out_row)) & 15u) == 0u), 1))
    {
        const unsigned vh = hidden >> 2;
        const auto *val4 = reinterpret_cast<const float4 *>(val_row);
        auto *out4 = reinterpret_cast<float4 *>(out_row);
        for (unsigned i = lane; i < vh; i += kThreads)
        {
            const float4 v = val4[i];
            out4[i] = make_float4(gate * v.x, gate * v.y, gate * v.z, gate * v.w);
        }
        return;
    }
    for (unsigned channel = lane; channel < hidden; channel += kThreads)
        out_row[channel] = gate * val_row[channel];
}
/** @brief Evaluate four chronological dilated taps without candidate-row dependence. */
__global__ __launch_bounds__(kThreads, 2) void convKernel(PLEConvArgs a)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const auto channels = static_cast<std::size_t>(a.channels);
    if (i >= static_cast<std::size_t>(liveRows(a.extent)) * channels) return;
    const auto channel = i % channels;
    const auto row = static_cast<std::ptrdiff_t>(i / channels);
    float sum = 0.0f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap)
    {
        const auto source = row - 9 + 3 * tap;
        const float value = source < 0 ? a.priorHistory[(source + 9) * channels + channel]
                                      : a.normalized[source * channels + channel];
        sum = fmaf(value, a.weights[channel * 4 + tap], sum);
    }
    const float ple = __fadd_rn(a.gated[i], sum * sigmoid(sum));
    a.output[i] = __fadd_rn(a.residual[i], ple);
}
/** @brief Publish only the normalized tail of the explicitly accepted prefix. */
__global__ __launch_bounds__(kThreads, 2) void commitConvKernel(ConvHistoryCommitArgs a)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const auto channels = static_cast<std::size_t>(a.channels);
    if (i >= 9 * channels) return;
    const auto accepted = static_cast<std::ptrdiff_t>(acceptedRows(a.prefix));
    const auto source = accepted - 9 + static_cast<std::ptrdiff_t>(i / channels);
    const auto channel = i % channels;
    a.outputHistory[i] = source < 0 ? a.priorHistory[(source + 9) * channels + channel]
                                  : a.candidates[source * channels + channel];
}
/** @brief Coalesced 2D float4 history-tail commit with zero 64-bit divisions. */
__global__ __launch_bounds__(kThreads, 4) void commitConvKernel2DVec4(ConvHistoryCommitArgs a)
{
    const unsigned vc = static_cast<unsigned>(a.channels >> 2);
    const unsigned col = blockIdx.x * kThreads + threadIdx.x;
    if (col >= vc) return;
    const unsigned dst_slot = blockIdx.y;
    const auto accepted = static_cast<std::ptrdiff_t>(acceptedRows(a.prefix));
    const auto source = accepted - 9 + static_cast<std::ptrdiff_t>(dst_slot);
    const float4 v = source < 0
        ? reinterpret_cast<const float4 *>(a.priorHistory)[static_cast<std::size_t>(source + 9) * vc + col]
        : reinterpret_cast<const float4 *>(a.candidates)[static_cast<std::size_t>(source) * vc + col];
    reinterpret_cast<float4 *>(a.outputHistory)[static_cast<std::size_t>(dst_slot) * vc + col] = v;
}
/** @brief Publish two raw token IDs; all other GPU lanes remain inactive. */
__global__ __launch_bounds__(kThreads, 2) void commitTokenKernel(TokenHistoryCommitArgs a)
{
    const int index = static_cast<int>(threadIdx.x);
    const int accepted = acceptedRows(a.prefix);
    if (index < 2)
    {
        const int source = accepted - 2 + index;
        a.outputTokens[index] = source < 0 ? a.priorTokens[source + 2] : a.candidates[source];
    }
}
/** @brief Reject null, legacy-default and per-thread-default stream handles. */
QFN_NATIVE_STREAM explicitStream(void *stream)
{
    const auto native = static_cast<QFN_NATIVE_STREAM>(stream);
    detail::require(native && native != QFN_DEFAULT_STREAM && native != QFN_THREAD_STREAM,
                    "Qwen4Exp GPU launch requires an exact non-default producer stream");
    return native;
}
/** @brief Check launch submission without introducing blocking synchronization. */
void checkLaunch()
{
    const QFN_NATIVE_ERROR status = QFN_GET_ERROR();
    if (status != QFN_SUCCESS)
        throw std::runtime_error(std::string("Qwen4Exp GPU kernel launch failed: ") + QFN_ERROR_STRING(status));
}
/** @brief Compute an exact storage-bound launch grid; live rows are checked on device. */
unsigned blocks(std::size_t count)
{
    const auto value = (count + kThreads - 1) / kThreads;
    detail::require(value <= static_cast<std::size_t>(INT_MAX), "Qwen4Exp launch grid exceeds backend capacity");
    return static_cast<unsigned>(value);
}
/** @brief Native stateless bundle whose pointers and stream remain graph-owned. */
class QFN_IMPLEMENTATION final : public IQwen4ExpKernels
{
public:
    /** @copydoc IQwen4ExpKernels::branchRMSNorm */
    void branchRMSNorm(const BranchRMSNormArgs &a, void *stream) const override
    {
        detail::validate(a);
        detail::require(a.extent.rows <= INT_MAX / 4, "Qwen4Exp branch norm grid exceeds backend capacity");
        normKernel<<<static_cast<unsigned>(a.extent.rows) * 4, kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch();
    }
    /** @brief Explicit original norm/publication (rows >= 1); validates before either output is authored. */
    void branchRMSNormSingleQ8(const BranchRMSNormSingleQ8Args& a,void* stream) const override {
        detail::validate(a);
        detail::require(a.norm.extent.rows <= INT_MAX / 4, "Qwen4Exp branch norm SingleQ8 grid exceeds backend capacity");
        const auto native=explicitStream(stream);
        normSingleQ8Kernel<<<static_cast<unsigned>(a.norm.extent.rows) * 4,kThreads,0,native>>>(a);checkLaunch();
    }

    /** @copydoc IQwen4ExpKernels::residualExpand */
    void residualExpand(const ResidualExpandArgs &a, void *stream) const override
    {
        detail::validate(a);
        const bool vec4 = ((a.hidden & 3) == 0) &&
            (((reinterpret_cast<std::uintptr_t>(a.input) |
               reinterpret_cast<std::uintptr_t>(a.output)) & 15u) == 0u);
        if (vec4 && a.extent.rows <= 65535)
        {
            const unsigned vh = static_cast<unsigned>(a.hidden >> 2);
            const dim3 grid((vh + kThreads - 1) / kThreads, static_cast<unsigned>(a.extent.rows));
            expandKernel2DVec4<<<grid, kThreads, 0, explicitStream(stream)>>>(a);
            checkLaunch();
            return;
        }
        expandKernel<<<blocks(static_cast<std::size_t>(a.extent.rows) * 4 * a.hidden), kThreads, 0,
                       explicitStream(stream)>>>(a);
        checkLaunch();
    }
    /** @copydoc IQwen4ExpKernels::residualDown */
    void residualDown(const ResidualDownArgs &a, void *stream) const override
    {
        detail::validate(a);
        downKernel<<<blocks(static_cast<std::size_t>(a.extent.rows) * a.lowRank), kThreads, 0,
                     explicitStream(stream)>>>(a);
        checkLaunch();
    }
    /** @copydoc IQwen4ExpKernels::residualRead */
    void residualRead(const ResidualReadArgs &a, void *stream) const override
    {
        detail::validate(a);
        const bool vec4 = ((a.hidden & 3) == 0) &&
            (((reinterpret_cast<std::uintptr_t>(a.gateLogits) |
               reinterpret_cast<std::uintptr_t>(a.normalized) |
               reinterpret_cast<std::uintptr_t>(a.output)) & 15u) == 0u);
        if (vec4 && a.extent.rows <= 65535)
        {
            const unsigned vh = static_cast<unsigned>(a.hidden >> 2);
            const dim3 grid((vh + kThreads - 1) / kThreads, static_cast<unsigned>(a.extent.rows));
            readKernel2D<<<grid, kThreads, 0, explicitStream(stream)>>>(a);
            checkLaunch();
            return;
        }
        const std::size_t work = vec4
            ? (static_cast<std::size_t>(a.extent.rows) * static_cast<std::size_t>(a.hidden >> 2))
            : (static_cast<std::size_t>(a.extent.rows) * static_cast<std::size_t>(a.hidden));
        readKernel<<<blocks(work), kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch();
    }
    /** @copydoc IQwen4ExpKernels::residualWrite */
    void residualWrite(const ResidualWriteArgs &a, void *stream) const override
    {
        detail::validate(a);
        const bool vec4 = ((a.hidden & 3) == 0) &&
            (((reinterpret_cast<std::uintptr_t>(a.residual) |
               reinterpret_cast<std::uintptr_t>(a.block) |
               reinterpret_cast<std::uintptr_t>(a.output)) & 15u) == 0u);
        if (vec4 && static_cast<std::size_t>(a.extent.rows) * 4u <= 65535u)
        {
            const unsigned vh = static_cast<unsigned>(a.hidden >> 2);
            const dim3 grid((vh + kThreads - 1) / kThreads, static_cast<unsigned>(a.extent.rows) * 4u);
            writeKernel2DVec4<<<grid, kThreads, 0, explicitStream(stream)>>>(a);
            checkLaunch();
            return;
        }
        const auto grid = static_cast<std::size_t>(a.extent.rows) * 4 * blocks(a.hidden);
        detail::require(grid <= INT_MAX, "Qwen4Exp residual write grid exceeds backend capacity");
        writeKernel<<<static_cast<unsigned>(grid), kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch();
    }
    /** @copydoc IQwen4ExpKernels::residualWriteBranchRMSNorm */
    void residualWriteBranchRMSNorm(const ResidualWriteBranchRMSNormArgs &a, void *stream) const override
    {
        detail::validate(a);
        const auto grid = static_cast<std::size_t>(a.extent.rows) * 4;
        detail::require(grid <= INT_MAX,"Qwen4Exp fused write/branch norm grid exceeds backend capacity");
        writeBranchNormKernel<<<static_cast<unsigned>(grid),kThreads,0,explicitStream(stream)>>>(a);
        checkLaunch();
    }
    /** @copydoc IQwen4ExpKernels::residualWriteBranchRMSNormSingleQ8 */
    void residualWriteBranchRMSNormSingleQ8(const ResidualWriteBranchRMSNormSingleQ8Args &a, void *stream) const override
    {
        detail::validate(a);
        if (a.injectWeight || a.injectOutput || a.injectPartials)
        {
#if defined(__HIPCC__)
            detail::require(
                a.writeNorm.hidden <= 2560 && (a.writeNorm.hidden % 256) == 0 &&
                (((reinterpret_cast<std::uintptr_t>(a.writeNorm.residual) |
                   reinterpret_cast<std::uintptr_t>(a.writeNorm.block) |
                   reinterpret_cast<std::uintptr_t>(a.writeNorm.output) |
                   reinterpret_cast<std::uintptr_t>(a.writeNorm.gain) |
                   reinterpret_cast<std::uintptr_t>(a.writeNorm.normalized)) & 15u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(a.codes) & 3u) == 0u),
                "HC fused write+branch norm+SingleQ8+inject requires aligned HIP 256-aligned hidden <= 2560");
            const auto native = explicitStream(stream);
            const auto grid = static_cast<std::size_t>(a.writeNorm.extent.rows) * 4u;
            detail::require(grid <= INT_MAX, "Qwen4Exp fused write/branch norm inject grid exceeds backend capacity");
            writeBranchNormSingleQ8InjectPartialsKernel<<<static_cast<unsigned>(grid), kThreads, 0, native>>>(a);
            checkLaunch();
            reduceInjectPartialsKernel<<<blocks(grid), kThreads, 0, native>>>(
                a.writeNorm.extent, a.injectPartials, a.injectOutput);
            checkLaunch();
            return;
#else
            throw std::logic_error("HC fused write+branch norm+SingleQ8+inject requires HIP backend");
#endif
        }
        const auto grid = static_cast<std::size_t>(a.writeNorm.extent.rows) * 4;
        detail::require(grid <= INT_MAX, "Qwen4Exp fused write/branch norm SingleQ8 grid exceeds backend capacity");
        writeBranchNormSingleQ8Kernel<<<static_cast<unsigned>(grid), kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch();
    }
    /** @copydoc IQwen4ExpKernels::ngramHash */
    void ngramHash(const NgramHashArgs &a, void *stream) const override
    {
        detail::validate(a);
        DeviceHashPolicy policy{};
        for (int index = 0; index < 3; ++index) policy.multipliers[index] = a.policy.multipliers[index];
        for (int head = 0; head < kNgramHeads; ++head)
        {
            policy.moduli[head] = a.policy.moduli[head];
            policy.offsets[head] = a.policy.offsets[head];
        }
        policy.eos = a.policy.eosToken;
        hashKernel<<<blocks(static_cast<std::size_t>(a.extent.rows) * kNgramHeads), kThreads, 0,
                     explicitStream(stream)>>>(a.extent, a.tokens, a.priorTokens, a.output, policy);
        checkLaunch();
    }
    /** @copydoc IQwen4ExpKernels::ngramHashNextWindow */
    void ngramHashNextWindow(const NgramNextWindowHashArgs& a,void* stream)const override
    {
        detail::validate(a);DeviceHashPolicy policy{};
        for(int index=0;index<3;++index)policy.multipliers[index]=a.policy.multipliers[index];
        for(int head=0;head<kNgramHeads;++head){policy.moduli[head]=a.policy.moduli[head];policy.offsets[head]=a.policy.offsets[head];}
        policy.eos=a.policy.eosToken;
        nextWindowHashKernel<<<blocks(static_cast<std::size_t>(a.extent.rows)*kNgramHeads),kThreads,0,
            explicitStream(stream)>>>(a.nextWindow,a.priorTokens,a.output,policy);checkLaunch();
    }
    /** @copydoc IQwen4ExpKernels::pleGate */
    void pleGate(const PLEGateArgs &a, void *stream) const override
    {
        detail::validate(a);
        detail::require(a.extent.rows <= INT_MAX / 4, "Qwen4Exp similarity grid exceeds backend capacity");
        gateKernel<<<static_cast<unsigned>(a.extent.rows) * 4, kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch();
    }
    /** @copydoc IQwen4ExpKernels::pleConv */
    void pleConv(const PLEConvArgs &a, void *stream) const override
    {
        detail::validate(a);
        convKernel<<<blocks(static_cast<std::size_t>(a.extent.rows) * a.channels), kThreads, 0,
                     explicitStream(stream)>>>(a);
        checkLaunch();
    }
    /** @copydoc IQwen4ExpKernels::commitConvHistory */
    void commitConvHistory(const ConvHistoryCommitArgs &a, void *stream) const override
    {
        detail::validate(a);
        const bool vec4 = ((a.channels & 3) == 0) &&
            (((reinterpret_cast<std::uintptr_t>(a.priorHistory) |
               reinterpret_cast<std::uintptr_t>(a.candidates) |
               reinterpret_cast<std::uintptr_t>(a.outputHistory)) & 15u) == 0u);
        if (vec4)
        {
            const unsigned vc = static_cast<unsigned>(a.channels >> 2);
            const dim3 grid((vc + kThreads - 1u) / kThreads, 9u);
            commitConvKernel2DVec4<<<grid, kThreads, 0, explicitStream(stream)>>>(a);
            checkLaunch();
            return;
        }
        commitConvKernel<<<blocks(static_cast<std::size_t>(9) * a.channels), kThreads, 0,
                           explicitStream(stream)>>>(a);
        checkLaunch();
    }
    /** @copydoc IQwen4ExpKernels::commitTokenHistory */
    void commitTokenHistory(const TokenHistoryCommitArgs &a, void *stream) const override
    {
        detail::validate(a);
        commitTokenKernel<<<1, kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch();
    }
};
} // namespace QFN_BACKEND_NAMESPACE

std::unique_ptr<IQwen4ExpKernels> QFN_FACTORY()
{
    return std::make_unique<QFN_BACKEND_NAMESPACE::QFN_IMPLEMENTATION>();
}
} // namespace llaminar2::qwen4exp

#undef QFN_NATIVE_STREAM
#undef QFN_NATIVE_ERROR
#undef QFN_GET_ERROR
#undef QFN_ERROR_STRING
#undef QFN_SUCCESS
#undef QFN_DEFAULT_STREAM
#undef QFN_THREAD_STREAM
#undef QFN_FACTORY
#undef QFN_IMPLEMENTATION
#undef QFN_BACKEND_NAMESPACE
