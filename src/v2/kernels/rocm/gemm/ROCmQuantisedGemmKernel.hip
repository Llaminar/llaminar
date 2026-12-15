/**
 * @file ROCmQuantisedGemmKernel.hip
 * @brief Common HIP kernels and utilities for INT8 quantized GEMM on AMD ROCm GPUs
 *
 * This file contains shared infrastructure used by all quantized GEMM backends:
 *
 *   GPU Kernels:
 *     - applyScales_kernel             : INT32 → FP32 with per-row/col scales
 *     - applyScaling_full_kernel       : Full epilogue (alpha, beta, bias)
 *     - applyScaling_m1_vec4_kernel    : M=1 decode-optimized scaling
 *     - fillConstantFloat_kernel       : Fill buffer with constant value
 *     - biasAdd_kernel                 : In-place bias addition
 *
 *   Dispatch Functions (extern "C"):
 *     - rocmQuantGemm_setDevice()              : HIP device selection
 *     - rocmQuantGemm_applyScaling()           : INT32 → FP32 scaling epilogue
 *     - rocmQuantGemm_biasAdd()                : In-place bias addition
 *     - rocmQuantGemm_alloc*(), free* : Setup-owned packed-weight storage
 *
 * Backend-specific GEMM implementations live in separate files:
 *   - ROCmQuantisedGemmKernel_INT8_VNNI.hip : INT8 VNNI prefill kernels (gfx906)
 *
 * Prefill's canonical 32-value activation blocks use a register-only producer:
 * eight lanes retain four values each through reduction and byte publication.
 * No shared-memory atomic loop, input reread, or extra workspace is required.
 * Scale words and INT8 rounding remain the serial decode contract. Tiny rows
 * retain their independently measured decode geometry; this is not a change
 * to a weight format, activation precision, or consuming GEMM arithmetic.
 *
 * @author David Sanftenberg
 * @date February 2026
 * Counted producers retain immutable DeviceRowRange metadata by value. Their
 * compile-time specialization rejects inactive rows before source/scratch access;
 * ordinary kernels compile out every live-count read and predicate.
 *
 * Projection work admission is copied independently of arithmetic dispatch.
 * Borrowed original request intervals guard native operand/partial/output
 * accesses; physical matrix strides and each row's reduction order stay fixed.
 */

#include "kernels/common/ProjectionWorkLaunch.h"
#include <hip/hip_runtime.h>
#include "kernels/rocm/gemm/ROCmQuantisedActivationProducers.h"
#include "kernels/rocm/gemm/ROCmQuantisedEpilogues.h"
#include <limits>
#include <stdexcept>
#include <cstdint>
#include <cstdio>
#include <cfloat>
#include <cmath>
#include <chrono>
#include <stdexcept>

#include "../../../backends/rocm/HipDeviceGuard.h"
#include "../../../backends/BackendManager.h"
#include "../../../utils/DebugEnv.h"
#include "../ops/ROCmSwiGLUDecodeEquivalentMath.h"

// ============================================================================
// Apply Scales Kernel (for two-kernel approach)
// ============================================================================
//
// Applies per-row and per-column scales to INT32 GEMM output:
//   E_fp32[m,n] = C_int32[m,n] * scale_A[m] * scale_B[n]
//
// This is the second kernel in the two-kernel approach, which is more reliable
// than CK's fused D-tensor handling on gfx906.
//
// Grid: ((M*N + 255) / 256, 1, 1) blocks
// Block: (256, 1, 1) threads
//
__global__ void applyScales_kernel(
    const int32_t* __restrict__ d_C_int32,  // [M×N] INT32 GEMM output
    float* __restrict__ d_E_fp32,           // [M×N] FP32 scaled output
    const float* __restrict__ d_scale_A,    // [M] per-row scales
    const float* __restrict__ d_scale_B,    // [N] per-column scales
    int M, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    
    if (idx >= total) return;
    
    const int m = idx / N;
    const int n = idx % N;
    
    d_E_fp32[idx] = static_cast<float>(d_C_int32[idx]) * d_scale_A[m] * d_scale_B[n];
}

// ============================================================================
// Apply Scaling Kernel with Full Epilogue (alpha, beta, bias)
// ============================================================================
//
// Full-featured scaling epilogue matching CUDA's apply_scaling_kernel:
//   result = alpha * C_int32 * scale_A[m] * scale_B[n]
//   if (beta != 0) result += beta * C_existing[idx]
//   if (bias)      result += bias[n]
//
// Grid: ((N + 15) / 16, (M + 15) / 16, 1) blocks
// Block: (16, 16, 1) threads
//
__global__ void applyScaling_full_kernel(
    const int32_t* __restrict__ d_C_int32,  // [M×N] INT32 GEMM output
    float* __restrict__ d_C_fp32,           // [M×N] FP32 output
    const float* __restrict__ d_scale_A,    // [M] per-row scales
    const float* __restrict__ d_scale_B,    // [N] per-column scales
    int M, int N,
    float alpha, float beta,
    const float* __restrict__ d_C_existing, // [M×N] existing output (for beta != 0)
    const float* __restrict__ d_bias)       // [N] optional bias, broadcasted across rows
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N)
    {
        const int idx = row * N + col;
        const int32_t val_int32 = d_C_int32[idx];
        const float scale_combined = d_scale_A[row] * d_scale_B[col];
        float result = alpha * static_cast<float>(val_int32) * scale_combined;

        if (beta != 0.0f && d_C_existing != nullptr)
        {
            result += beta * d_C_existing[idx];
        }

        if (d_bias != nullptr)
        {
            result += d_bias[col];
        }

        d_C_fp32[idx] = result;
    }
}

/**
 * @brief Preserve the original FP32 epilogue with compile-time row admission.
 * @tparam CountedRows Whether a device-owned prefix is consumed before all memory access.
 * @param d_output Persistent row-major output [M,N], unchanged for inactive rows.
 * @param d_bias Optional original FP32 bias [N].
 * @param M Captured physical row count.
 * @param N Captured output width.
 * @param alpha Original multiplier, evaluated before optional bias.
 * @param rows Immutable launch descriptor borrowing the count on this stream.
 */
template<bool CountedRows, class Rows>
__global__ void applyFp32Epilogue_kernel(
    float* __restrict__ d_output,
    const float* __restrict__ d_bias,
    int M, int N,
    float alpha, Rows rows)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (idx >= total) return;

    if constexpr (CountedRows)
    {
        // No barriers follow this per-element guard. A wave can cover several
        // physical rows; all lanes borrow the same device count authority.
        if (!llaminar2::projectionRowIsActive(rows,idx / N)) return;
    }
    const int col = idx % N;
    float result = alpha * d_output[idx];
    if (d_bias != nullptr)
    {
        result += d_bias[col];
    }
    d_output[idx] = result;
}

/**
 * @brief Fold alpha/beta/bias or copy only rows admitted by the original owner.
 * @tparam Rows Original prefix or request-work descriptor, with physical strides.
 * @tparam Counted Whether row admission is required; ordinary full work compiles it out.
 * @param d_computed Persistent producer output [M,N].
 * @param d_output Final row-major destination, possibly mapped memory.
 * @param d_existing Original output values when beta is nonzero.
 * @param d_bias Optional original column bias [N].
 * @param M Physical row capacity.
 * @param N Physical column count.
 * @param alpha Original computed-result multiplier.
 * @param beta Original existing-output multiplier.
 * @param work Borrowed original row authority; never another live-count publication.
 */
template<class Rows, bool Counted>
__global__ void applyFp32CombineEpilogue_kernel(
    const float* d_computed,
    float* d_output,
    const float* d_existing,
    const float* __restrict__ d_bias,
    int M, int N,
    float alpha, float beta,Rows work)
{
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned total = static_cast<unsigned>(M) * N;
    if (idx >= total) return;
    if constexpr (Counted)
        if (!llaminar2::projectionRowIsActive(work,idx/N)) return;

    // Identity copies preserve signed zeros and subnormals on mapped output.
    const llaminar2::rocm::ROCmFP32DestinationFold fold{d_bias, alpha, beta};
    d_output[idx] = fold.apply(d_computed[idx], d_existing, idx, idx % N);
}
// ============================================================================
// Vectorized Scaling Kernel with 1D Flat Grid (M > 1 fast path)
// ============================================================================
//
// Replaces the 16×16 applyScaling_full_kernel which creates catastrophic
// block counts for large N (LM_Head N=151936: 360K blocks, 254ms).
//
// Uses a 1D flat grid-stride loop over the entire M×N output:
//   - Sequential memory access across the full buffer (HBM-friendly)
//   - Vec4 loads/stores for 128-bit transactions
//   - Fixed ~480 blocks regardless of shape (vs 360K for LM_Head)
//
// N must be divisible by 4 for vec4 correctness (all Llaminar shapes are).
// When N % 4 != 0, falls back to the legacy applyScaling_full_kernel.
//
// Grid:  (min((M*N/4 + BLOCK_X-1)/BLOCK_X, MAX_BLOCKS))
// Block: (BLOCK_X) where BLOCK_X = 256
//
__global__ void applyScaling_vec4_flat_kernel(
    const int32_t* __restrict__ d_C_int32,  // [M×N] INT32 GEMM output
    float* __restrict__ d_C_fp32,           // [M×N] FP32 output
    const float* __restrict__ d_scale_A,    // [M] per-row scales
    const float* __restrict__ d_scale_B,    // [N] per-column scales
    int M, int N, int total_vec4,           // total_vec4 = M * N / 4
    float alpha, float beta,
    const float* __restrict__ d_C_existing, // [M×N] existing output (for beta != 0)
    const float* __restrict__ d_bias)       // [N] optional bias, broadcasted across rows
{
    const int N4 = N / 4;  // number of vec4 chunks per row

    for (int vi = blockIdx.x * blockDim.x + threadIdx.x;
         vi < total_vec4;
         vi += gridDim.x * blockDim.x)
    {
        const int row = vi / N4;
        const int col4 = (vi - row * N4) * 4;  // vi % N4 * 4
        const int idx = row * N + col4;

        const float row_scale = alpha * d_scale_A[row];
        const int4 vals = *reinterpret_cast<const int4*>(d_C_int32 + idx);
        const float4 sb = *reinterpret_cast<const float4*>(d_scale_B + col4);

        float4 out;
        out.x = static_cast<float>(vals.x) * row_scale * sb.x;
        out.y = static_cast<float>(vals.y) * row_scale * sb.y;
        out.z = static_cast<float>(vals.z) * row_scale * sb.z;
        out.w = static_cast<float>(vals.w) * row_scale * sb.w;

        if (beta != 0.0f && d_C_existing != nullptr)
        {
            const float4 ex = *reinterpret_cast<const float4*>(d_C_existing + idx);
            out.x += beta * ex.x;
            out.y += beta * ex.y;
            out.z += beta * ex.z;
            out.w += beta * ex.w;
        }

        if (d_bias != nullptr)
        {
            const float4 b = *reinterpret_cast<const float4*>(d_bias + col4);
            out.x += b.x;
            out.y += b.y;
            out.z += b.z;
            out.w += b.w;
        }

        *reinterpret_cast<float4*>(d_C_fp32 + idx) = out;
    }
}

// Decode-specialized scaling path (M=1, beta=0, no bias):
//   C_fp32[n] = alpha * C_int32[n] * scale_A[0] * scale_B[n]
// Uses 1D grid and vectorized x4 lanes to avoid the 16x16 underutilization
// of applyScaling_full_kernel when only a single row is active.
__global__ void applyScaling_m1_vec4_kernel(
    const int32_t* __restrict__ d_C_int32,
    float* __restrict__ d_C_fp32,
    const float* __restrict__ d_scale_A,
    const float* __restrict__ d_scale_B,
    int N,
    float alpha)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = tid * 4;

    const float row_scale = alpha * d_scale_A[0];

    if (n4 + 3 < N)
    {
        const int4 v = *reinterpret_cast<const int4*>(d_C_int32 + n4);
        const float4 sb = *reinterpret_cast<const float4*>(d_scale_B + n4);

        float4 out;
        out.x = static_cast<float>(v.x) * row_scale * sb.x;
        out.y = static_cast<float>(v.y) * row_scale * sb.y;
        out.z = static_cast<float>(v.z) * row_scale * sb.z;
        out.w = static_cast<float>(v.w) * row_scale * sb.w;

        *reinterpret_cast<float4*>(d_C_fp32 + n4) = out;
        return;
    }

    for (int n = n4; n < N && n < n4 + 4; ++n)
    {
        d_C_fp32[n] = static_cast<float>(d_C_int32[n]) * row_scale * d_scale_B[n];
    }
}

__global__ void fillConstantFloat_kernel(float* __restrict__ dst, int count, float value)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count)
    {
        dst[idx] = value;
    }
}

// ============================================================================
// BLOCKWISE ACTIVATION QUANTIZATION KERNEL (C++ linkage — template)
// ============================================================================

/**
 * @brief Per-block symmetric quantization: FP32 → INT8 with per-block scale
 *
 * Each row is divided into fixed-size blocks of BLOCK_SIZE elements.
 * Each block gets its own independent scale, providing finer quantization
 * granularity than whole-row quantization.
 *
 * Algorithm (per block):
 *   1. Find max_abs = max(|x_i|) within block
 *   2. scale = max_abs / 127.0 (or 1.0 if max_abs == 0)
 *   3. int8_i = round(x_i / scale) clamped to [-127, 127]
 *
 * Grid: (M × blocks_per_row, 1, 1)
 * Block: 64 threads (wave64 on gfx906, 32 do useful work)
 *
 * Scale output layout: d_scales[row * blocks_per_row + block_idx]
  * @tparam BLOCK_SIZE Original quantization block width.
 * @tparam Counted Read the device row authority only in the counted specialization.
 * @param d_A_fp32 Original producer operand or immutable physical geometry.
 * @param d_A_int8 Original producer operand or immutable physical geometry.
 * @param d_scales Original row-major per-block FP32 scale destination.
 * @param M Positive retained physical row extent and sum pitch.
 * @param K Original input width with unchanged tail admission.
 * @param blocks_per_row Original producer operand or immutable physical geometry.
 * @param activeRows Immutable physical/live descriptor copied into this launch.
*/
template <int BLOCK_SIZE, bool Counted, class Rows>
__global__ void quantizeActivationsQ8_blockwise_kernel(
    const float *__restrict__ d_A_fp32,
    int8_t *__restrict__ d_A_int8,
    float *__restrict__ d_scales,
    int M, int K, int blocks_per_row, Rows activeRows)
{
    const int linear_block = blockIdx.x;
    const int row = linear_block / blocks_per_row;
    const int block_idx = linear_block % blocks_per_row;

    if (row >= M)
        return;
    // Whole row/quantization subgroup agrees before any load, store or barrier.
    // Invalid interval publications trap before authored native row accesses.
    if constexpr (Counted)
    {
        if (!llaminar2::projectionRowIsActive(activeRows,row))
            return;
    }

    const int tid = threadIdx.x;
    const int k_start = block_idx * BLOCK_SIZE;
    const int k_end = min(k_start + BLOCK_SIZE, K);
    const int block_len = k_end - k_start;

    const float *src = d_A_fp32 + static_cast<size_t>(row) * K + k_start;
    int8_t *dst = d_A_int8 + static_cast<size_t>(row) * K + k_start;

    __shared__ float s_absmax;

    // Step 1: Find max absolute value in this block
    float local_max = 0.0f;
    if (tid < block_len)
    {
        local_max = fabsf(src[tid]);
    }

    // Wavefront reduction (wave64 on gfx906)
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1)
    {
        local_max = fmaxf(local_max, __shfl_down(local_max, offset));
    }

    if (tid == 0)
    {
        s_absmax = local_max;
    }
    __syncthreads();

    const float max_abs = s_absmax;
    const float scale =
        llaminar2::rocm::decode_equivalent::q8Scale(max_abs);
    const float inv_scale = 1.0f / scale;

    // Step 2: Write scale for this block
    if (tid == 0)
    {
        d_scales[static_cast<size_t>(row) * blocks_per_row + block_idx] = scale;
    }

    // Step 3: Quantize elements in this block
    if (tid < block_len)
    {
        const int q = llaminar2::rocm::decode_equivalent::quantizeQ8(
            src[tid], inv_scale);
        dst[tid] = static_cast<int8_t>(q);
    }
}

// ============================================================================
// BLOCKWISE ACTIVATION QUANTIZATION — OPTIMIZED VARIANTS
// ============================================================================

/**
 * Variant V2: Multi-block per workgroup, vectorized.
 *
 * Each workgroup processes BLOCKS_PER_WG consecutive 32-element blocks.
 * Uses 256 threads / wave64 = 4 waves for good occupancy.
 * Within each 32-element block, 32 threads each handle 1 element.
 * The remaining threads in the 256-thread WG handle other blocks in parallel.
 *
 * Advantages over V1 (original):
 *   - 8× fewer workgroup launches (BLOCKS_PER_WG=8)
 *   - Full thread utilization (256 threads, 8 blocks × 32 threads each)
 *   - No shared memory needed (pure wave shuffle within sub-groups)
 *
 * Grid:  (ceil(total_blocks / BLOCKS_PER_WG), 1, 1)
 * Block: (256, 1, 1) = 4 wave64s
  * @tparam BLOCKS_PER_WG Original independent32-lane groups per workgroup.
 * @tparam Counted Read the device row authority only in the counted specialization.
 * @param d_A_fp32 Original producer operand or immutable physical geometry.
 * @param d_A_int8 Original producer operand or immutable physical geometry.
 * @param d_scales Original row-major per-block FP32 scale destination.
 * @param M Positive retained physical row extent and sum pitch.
 * @param K Original input width with unchanged tail admission.
 * @param blocks_per_row Original producer operand or immutable physical geometry.
 * @param total_blocks Original producer operand or immutable physical geometry.
 * @param activeRows Immutable physical/live descriptor copied into this launch.
*/
template <int BLOCKS_PER_WG, bool Counted, class Rows>
__global__ __launch_bounds__(256, 4)
void quantizeActivationsQ8_blockwise_v2_kernel(
    const float *__restrict__ d_A_fp32,
    int8_t *__restrict__ d_A_int8,
    float *__restrict__ d_scales,
    int M, int K, int blocks_per_row, int total_blocks, Rows activeRows)
{
    constexpr int QUANT_BLOCK = 32;  // elements per quantization block
    constexpr int WG_SIZE = 256;

    const int tid = threadIdx.x;
    // Each thread is assigned to one of BLOCKS_PER_WG sub-groups of 32 threads
    const int sub_group = tid / QUANT_BLOCK;      // which block within this WG (0..7)
    const int sub_tid = tid & (QUANT_BLOCK - 1);  // thread within the 32-element block

    const int global_block = blockIdx.x * BLOCKS_PER_WG + sub_group;
    if (global_block >= total_blocks)
        return;

    const int row = global_block / blocks_per_row;
    const int block_idx = global_block % blocks_per_row;
    if (row >= M)
        return;
    // Whole row/quantization subgroup agrees before any load, store or barrier.
    // Invalid interval publications trap before authored native row accesses.
    if constexpr (Counted)
    {
        if (!llaminar2::projectionRowIsActive(activeRows,row))
            return;
    }

    const int k_start = block_idx * QUANT_BLOCK;
    const int k_end = min(k_start + QUANT_BLOCK, K);
    const int block_len = k_end - k_start;

    const float *src = d_A_fp32 + static_cast<size_t>(row) * K + k_start;
    int8_t *dst = d_A_int8 + static_cast<size_t>(row) * K + k_start;

    // Step 1: Load and find max abs (each thread loads 1 element)
    float val = 0.0f;
    float local_max = 0.0f;
    if (sub_tid < block_len)
    {
        val = src[sub_tid];
        local_max = fabsf(val);
    }

    // Warp shuffle reduction within 32-thread sub-group
    // On wave64 hardware, threads 0-31 and 32-63 each form natural sub-groups
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        local_max = fmaxf(local_max, __shfl_down(local_max, offset));
    }
    // Broadcast from the lane-0 thread inside this 32-thread logical block.
    // HIP shuffles address lanes within the current wavefront, not within the
    // full 256-thread workgroup. BLOCKS_PER_WG=8 spans four wave64 wavefronts,
    // so groups 2..7 must wrap their source lane back to 0 or 32 in their own
    // wave. Using the block-global source lane corrupts scales for later groups.
    const int source_lane_in_wave = (sub_group & 1) * QUANT_BLOCK;
    local_max = __shfl(local_max, source_lane_in_wave);

    const float scale =
        llaminar2::rocm::decode_equivalent::q8Scale(local_max);
    const float inv_scale = 1.0f / scale;

    // Step 2: Write scale
    if (sub_tid == 0)
    {
        d_scales[static_cast<size_t>(row) * blocks_per_row + block_idx] = scale;
    }

    // Step 3: Quantize
    if (sub_tid < block_len)
    {
        const int q = llaminar2::rocm::decode_equivalent::quantizeQ8(
            val, inv_scale);
        dst[sub_tid] = static_cast<int8_t>(q);
    }
}

template <int BLOCKS_PER_WG, bool Counted, class Rows>
__global__ __launch_bounds__(256, 4)
void quantizeActivationsQ8_blockwise_v2_with_sums_kernel(
    const float *__restrict__ d_A_fp32,
    int8_t *__restrict__ d_A_int8,
    float *__restrict__ d_scales,
    int32_t *__restrict__ d_sums,
    int M, int K, int blocks_per_row, int total_blocks, Rows activeRows)
{
    constexpr int QUANT_BLOCK = 32;
    const int tid = threadIdx.x;
    const int sub_group = tid / QUANT_BLOCK;
    const int sub_tid = tid & (QUANT_BLOCK - 1);

    const int global_block = blockIdx.x * BLOCKS_PER_WG + sub_group;
    if (global_block >= total_blocks)
        return;

    const int row = global_block / blocks_per_row;
    const int block_idx = global_block % blocks_per_row;
    if (row >= M)
        return;
    // Whole row/quantization subgroup agrees before any load, store or barrier.
    // Invalid interval publications trap before authored native row accesses.
    if constexpr (Counted)
    {
        if (!llaminar2::projectionRowIsActive(activeRows,row))
            return;
    }

    const int k_start = block_idx * QUANT_BLOCK;
    const int k_end = min(k_start + QUANT_BLOCK, K);
    const int block_len = k_end - k_start;

    const float *src = d_A_fp32 + static_cast<size_t>(row) * K + k_start;
    int8_t *dst = d_A_int8 + static_cast<size_t>(row) * K + k_start;

    float val = 0.0f;
    float local_max = 0.0f;
    if (sub_tid < block_len)
    {
        val = src[sub_tid];
        local_max = fabsf(val);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        local_max = fmaxf(local_max, __shfl_down(local_max, offset));
    }
    // See quantizeActivationsQ8_blockwise_v2_kernel: source lanes are
    // wave-local, while sub_group is workgroup-local.
    const int source_lane_in_wave = (sub_group & 1) * QUANT_BLOCK;
    local_max = __shfl(local_max, source_lane_in_wave);

    const float scale =
        llaminar2::rocm::decode_equivalent::q8Scale(local_max);
    const float inv_scale = 1.0f / scale;

    int q = 0;
    if (sub_tid < block_len)
    {
        q = llaminar2::rocm::decode_equivalent::quantizeQ8(
            val, inv_scale);
        dst[sub_tid] = static_cast<int8_t>(q);
    }

    int q_sum = q;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        q_sum += __shfl_down(q_sum, offset);
    }

    if (sub_tid == 0)
    {
        const size_t out_idx = static_cast<size_t>(row) * blocks_per_row + block_idx;
        d_scales[out_idx] = scale;
        d_sums[out_idx] = q_sum;
    }
}

/**
 * Variant V3: Coarsened — each workgroup processes an entire row (or chunk of rows).
 *
 * Per-block symmetric quantization producing per-block scales.
 * Uses vectorized float4 loads and packed int8x4 stores.
 *
 * Key insight: We still quantize in 32-element blocks, but the max-finding and
 * quantization are fused into a single pass per block, and multiple blocks are
 * handled by the same workgroup using a grid-stride pattern.
 *
 * Grid:  (M, 1, 1) — one workgroup per row
 * Block: (256, 1, 1) = 4 wave64s
 *
 * Each thread processes K/256 elements across multiple blocks, computing
 * the per-block max and quantizing in a single pass.
  * @tparam Counted Read the device row authority only in the counted specialization.
 * @param d_A_fp32 Original producer operand or immutable physical geometry.
 * @param d_A_int8 Original producer operand or immutable physical geometry.
 * @param d_scales Original row-major per-block FP32 scale destination.
 * @param M Positive retained physical row extent and sum pitch.
 * @param K Original input width with unchanged tail admission.
 * @param blocks_per_row Original producer operand or immutable physical geometry.
 * @param activeRows Immutable physical/live descriptor copied into this launch.
*/
template<bool Counted, class Rows>
__global__ __launch_bounds__(256, 4)
void quantizeActivationsQ8_blockwise_v3_kernel(
    const float *__restrict__ d_A_fp32,
    int8_t *__restrict__ d_A_int8,
    float *__restrict__ d_scales,
    int M, int K, int blocks_per_row, Rows activeRows)
{
    constexpr int QUANT_BLOCK = 32;
    constexpr int WG_SIZE = 256;

    const int row = blockIdx.x;
    if (row >= M)
        return;
    // Whole row/quantization subgroup agrees before any load, store or barrier.
    // Invalid interval publications trap before authored native row accesses.
    if constexpr (Counted)
    {
        if (!llaminar2::projectionRowIsActive(activeRows,row))
            return;
    }

    const int tid = threadIdx.x;
    const float *row_in = d_A_fp32 + static_cast<size_t>(row) * K;
    int8_t *row_out = d_A_int8 + static_cast<size_t>(row) * K;
    float *row_scales = d_scales + static_cast<size_t>(row) * blocks_per_row;

    // Shared memory for per-block absmax values
    // blocks_per_row can be up to K/32. For K=18944, that's 592 blocks.
    // We process in chunks that fit in LDS.
    extern __shared__ float s_block_max[];

    // Phase 1: Find per-block max abs values (cooperative across all threads)
    for (int b = tid; b < blocks_per_row; b += WG_SIZE)
    {
        const int k_start = b * QUANT_BLOCK;
        const int k_end = min(k_start + QUANT_BLOCK, K);
        float bmax = 0.0f;
        for (int k = k_start; k < k_end; ++k)
        {
            bmax = fmaxf(bmax, fabsf(row_in[k]));
        }
        s_block_max[b] = bmax;
    }
    __syncthreads();

    // Phase 2: Write scales and quantize (cooperative)
    for (int b = tid; b < blocks_per_row; b += WG_SIZE)
    {
        const float max_abs = s_block_max[b];
        const float scale =
            llaminar2::rocm::decode_equivalent::q8Scale(max_abs);
        const float inv_scale = 1.0f / scale;

        row_scales[b] = scale;

        const int k_start = b * QUANT_BLOCK;
        const int k_end = min(k_start + QUANT_BLOCK, K);

        // Vectorized: 8 iterations of float4 for a full 32-element block
        const int vec_end = k_start + ((k_end - k_start) / 4) * 4;
        const bool aligned = ((reinterpret_cast<uintptr_t>(row_in + k_start) & 0x0F) == 0) &&
                             ((reinterpret_cast<uintptr_t>(row_out + k_start) & 0x03) == 0);

        if (aligned && (k_end - k_start) == QUANT_BLOCK)
        {
            // Fast path: full aligned block
            for (int k4 = k_start; k4 < vec_end; k4 += 4)
            {
                const float4 v = *reinterpret_cast<const float4 *>(row_in + k4);
                const int q0 = llaminar2::rocm::decode_equivalent::quantizeQ8(v.x, inv_scale);
                const int q1 = llaminar2::rocm::decode_equivalent::quantizeQ8(v.y, inv_scale);
                const int q2 = llaminar2::rocm::decode_equivalent::quantizeQ8(v.z, inv_scale);
                const int q3 = llaminar2::rocm::decode_equivalent::quantizeQ8(v.w, inv_scale);
                const uint32_t packed =
                    static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
                *reinterpret_cast<uint32_t *>(row_out + k4) = packed;
            }
        }
        else
        {
            for (int k = k_start; k < k_end; ++k)
            {
                const int q = llaminar2::rocm::decode_equivalent::quantizeQ8(
                    row_in[k], inv_scale);
                row_out[k] = static_cast<int8_t>(q);
            }
        }
    }
}

/**
 * Variant V4: Wave-parallel — exactly 32 threads per 32-element block.
 *
 * The minimal workgroup size that matches the data. No wasted threads.
 * Uses __shfl for reduction — no shared memory at all.
 *
 * Grid:  (total_blocks, 1, 1)
 * Block: (32, 1, 1) — half a wave64 on gfx906
 *
 * Note: On gfx906 (wave64), a 32-thread workgroup still schedules a full
 * wave64 — 32 threads are masked off. This variant measures whether the
 * reduced register pressure from smaller WG size helps.
  * @tparam Counted Read the device row authority only in the counted specialization.
 * @param d_A_fp32 Original producer operand or immutable physical geometry.
 * @param d_A_int8 Original producer operand or immutable physical geometry.
 * @param d_scales Original row-major per-block FP32 scale destination.
 * @param M Positive retained physical row extent and sum pitch.
 * @param K Original input width with unchanged tail admission.
 * @param blocks_per_row Original producer operand or immutable physical geometry.
 * @param activeRows Immutable physical/live descriptor copied into this launch.
*/
template<bool Counted, class Rows>
__global__ __launch_bounds__(32, 8)
void quantizeActivationsQ8_blockwise_v4_kernel(
    const float *__restrict__ d_A_fp32,
    int8_t *__restrict__ d_A_int8,
    float *__restrict__ d_scales,
    int M, int K, int blocks_per_row, Rows activeRows)
{
    constexpr int QUANT_BLOCK = 32;
    const int global_block = blockIdx.x;
    const int row = global_block / blocks_per_row;
    const int block_idx = global_block % blocks_per_row;

    if (row >= M)
        return;
    // Whole row/quantization subgroup agrees before any load, store or barrier.
    // Invalid interval publications trap before authored native row accesses.
    if constexpr (Counted)
    {
        if (!llaminar2::projectionRowIsActive(activeRows,row))
            return;
    }

    const int tid = threadIdx.x;
    const int k_start = block_idx * QUANT_BLOCK;
    const int k_end = min(k_start + QUANT_BLOCK, K);
    const int block_len = k_end - k_start;

    const float *src = d_A_fp32 + static_cast<size_t>(row) * K + k_start;
    int8_t *dst = d_A_int8 + static_cast<size_t>(row) * K + k_start;

    float val = 0.0f;
    float local_max = 0.0f;
    if (tid < block_len)
    {
        val = src[tid];
        local_max = fabsf(val);
    }

    // Wave shuffle reduction (32 threads)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        local_max = fmaxf(local_max, __shfl_down(local_max, offset));
    }
    local_max = __shfl(local_max, 0);

    const float scale =
        llaminar2::rocm::decode_equivalent::q8Scale(local_max);
    const float inv_scale = 1.0f / scale;

    if (tid == 0)
    {
        d_scales[static_cast<size_t>(row) * blocks_per_row + block_idx] = scale;
    }

    if (tid < block_len)
    {
        const int q =
            llaminar2::rocm::decode_equivalent::quantizeQ8(
                val, inv_scale);
        dst[tid] = static_cast<int8_t>(q);
    }
}

/**
 * Variant V4 with activation sums.
 *
 * This is the decode-equivalent grouped-verifier quantizer.  Serial ROCm
 * decode (`M=1`) uses `quantizeActivationsQ8_blockwise_v4_kernel`, then the
 * native-quantised GEMV recomputes the activation sum from the quantized int8
 * block when an asymmetric codebook needs it.  Grouped verifier rows need the
 * same sum, but precomputing it is cheaper than recomputing it for every
 * projection.  Keeping the max/scale/rounding sequence byte-for-byte aligned
 * with V4 prevents tiny activation-scale differences from growing through the
 * recurrent verifier graph.
  * @tparam Counted Read the device row authority only in the counted specialization.
 * @param d_A_fp32 Original producer operand or immutable physical geometry.
 * @param d_A_int8 Original producer operand or immutable physical geometry.
 * @param d_scales Original row-major per-block FP32 scale destination.
 * @param d_sums Optional original integer block-sum destination.
 * @param M Positive retained physical row extent and sum pitch.
 * @param K Original input width with unchanged tail admission.
 * @param blocks_per_row Original producer operand or immutable physical geometry.
 * @param activeRows Immutable physical/live descriptor copied into this launch.
*/
template<bool Counted, class Rows>
__global__ __launch_bounds__(32, 8)
void quantizeActivationsQ8_blockwise_v4_with_sums_kernel(
    const float *__restrict__ d_A_fp32,
    int8_t *__restrict__ d_A_int8,
    float *__restrict__ d_scales,
    int32_t *__restrict__ d_sums,
    int M, int K, int blocks_per_row, Rows activeRows)
{
    constexpr int QUANT_BLOCK = 32;
    const int global_block = blockIdx.x;
    const int row = global_block / blocks_per_row;
    const int block_idx = global_block % blocks_per_row;

    if (row >= M)
        return;
    // Whole row/quantization subgroup agrees before any load, store or barrier.
    // Invalid interval publications trap before authored native row accesses.
    if constexpr (Counted)
    {
        if (!llaminar2::projectionRowIsActive(activeRows,row))
            return;
    }

    const int tid = threadIdx.x;
    const int k_start = block_idx * QUANT_BLOCK;
    const int k_end = min(k_start + QUANT_BLOCK, K);
    const int block_len = k_end - k_start;

    const float *src = d_A_fp32 + static_cast<size_t>(row) * K + k_start;
    int8_t *dst = d_A_int8 + static_cast<size_t>(row) * K + k_start;

    float val = 0.0f;
    float local_max = 0.0f;
    if (tid < block_len)
    {
        val = src[tid];
        local_max = fabsf(val);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        local_max = fmaxf(local_max, __shfl_down(local_max, offset));
    }
    local_max = __shfl(local_max, 0);

    const float scale =
        llaminar2::rocm::decode_equivalent::q8Scale(local_max);
    const float inv_scale = 1.0f / scale;

    int q = 0;
    if (tid < block_len)
    {
        q = llaminar2::rocm::decode_equivalent::quantizeQ8(
            val, inv_scale);
        dst[tid] = static_cast<int8_t>(q);
    }

    int q_sum = q;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        q_sum += __shfl_down(q_sum, offset);
    }

    if (tid == 0)
    {
        const size_t out_idx =
            static_cast<size_t>(row) * static_cast<size_t>(blocks_per_row) +
            static_cast<size_t>(block_idx);
        d_scales[out_idx] = scale;
        d_sums[out_idx] = q_sum;
    }
}

/**
 * @brief Full-wave64 paired-block M=1 activation quantizer (2 x 32-element blocks per wave64).
 *
 * Eliminates the 2-round half-wave tail on 60-CU MI50 for `K = 2,560` (`40` full-wave CTAs instead
 * of `80` half-wave CTAs) while preserving 0-ULP bit identity with `quantizeActivationsQ8_blockwise_v4_kernel`.
 */
template<bool Counted, class Rows>
__global__ __launch_bounds__(64, 8)
void quantizeActivationsQ8_blockwise_v4_wave64_kernel(
    const float *__restrict__ d_A_fp32,
    int8_t *__restrict__ d_A_int8,
    float *__restrict__ d_scales,
    int M, int K, int blocks_per_row, int total_blocks, Rows activeRows)
{
    const int global_block = static_cast<int>(blockIdx.x) * 2 + static_cast<int>(threadIdx.x >> 5);
    if (global_block >= total_blocks)
        return;
    const int row = global_block / blocks_per_row;
    const int block_idx = global_block % blocks_per_row;
    if (row >= M)
        return;
    if constexpr (Counted)
    {
        if (!llaminar2::projectionRowIsActive(activeRows, row))
            return;
    }

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int k_start = block_idx * 32;
    const float *src = d_A_fp32 + static_cast<size_t>(row) * static_cast<size_t>(K) + k_start;
    int8_t *dst = d_A_int8 + static_cast<size_t>(row) * static_cast<size_t>(K) + k_start;

    const float val = src[lane];
    float local_max = fabsf(val);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        local_max = fmaxf(local_max, __shfl_down(local_max, offset, 32));
    local_max = __shfl(local_max, 0, 32);

    const float scale = llaminar2::rocm::decode_equivalent::q8Scale(local_max);
    const float inv_scale = 1.0f / scale;
    if (lane == 0)
        d_scales[static_cast<size_t>(row) * static_cast<size_t>(blocks_per_row) + block_idx] = scale;
    dst[lane] = static_cast<int8_t>(llaminar2::rocm::decode_equivalent::quantizeQ8(val, inv_scale));
}

/**
 * @brief Coalesced `float4` 8-lane/block grouped verifier Q8 quantizer with exact block sums (`M = 2..16`).
 *
 * Packs 32 blocks per 256-thread CTA (`20` CTAs for `M=8, K=2560`, `40` CTAs for `M=16, K=2560`
 * vs `640` / `1,280` half-wave CTAs), emitting coalesced `float4` loads and packed `uint32_t` stores
 * with 0-ULP bit identity against `quantizeActivationsQ8_blockwise_v4_with_sums_kernel`.
 */
template<bool Counted, class Rows>
__global__ __launch_bounds__(256)
void quantizeActivationsQ8_blockwise_f4_with_sums_kernel(
    const float *__restrict__ d_A_fp32,
    int8_t *__restrict__ d_A_int8,
    float *__restrict__ d_scales,
    int32_t *__restrict__ d_sums,
    int M, int K, int blocks_per_row, int total_blocks, Rows activeRows)
{
    const unsigned gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned sub = gtid & 7u;
    const int global_block = static_cast<int>(gtid >> 3);
    if (global_block >= total_blocks)
        return;
    const int row = global_block / blocks_per_row;
    const int block_idx = global_block % blocks_per_row;
    if (row >= M)
        return;
    // All 8 lanes in this subgroup share the identical `row`, so row admission is subgroup-uniform.
    if constexpr (Counted)
    {
        if (!llaminar2::projectionRowIsActive(activeRows, row))
            return;
    }

    const size_t elem_base = static_cast<size_t>(row) * static_cast<size_t>(K) +
                             static_cast<size_t>(block_idx) * 32u;
    const float4 f = reinterpret_cast<const float4 *>(d_A_fp32 + elem_base)[sub];
    float local_max = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 2));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 4));

    const float scale = llaminar2::rocm::decode_equivalent::q8Scale(local_max);
    const float inv_scale = 1.0f / scale;
    const int q0 = llaminar2::rocm::decode_equivalent::quantizeQ8(f.x, inv_scale);
    const int q1 = llaminar2::rocm::decode_equivalent::quantizeQ8(f.y, inv_scale);
    const int q2 = llaminar2::rocm::decode_equivalent::quantizeQ8(f.z, inv_scale);
    const int q3 = llaminar2::rocm::decode_equivalent::quantizeQ8(f.w, inv_scale);

    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    reinterpret_cast<uint32_t *>(d_A_int8 + elem_base)[sub] = packed;

    int q_sum = q0 + q1 + q2 + q3;
    q_sum += __shfl_xor(q_sum, 1);
    q_sum += __shfl_xor(q_sum, 2);
    q_sum += __shfl_xor(q_sum, 4);
    if (sub == 0u)
    {
        const size_t out_idx =
            static_cast<size_t>(row) * static_cast<size_t>(blocks_per_row) +
            static_cast<size_t>(block_idx);
        d_scales[out_idx] = scale;
        d_sums[out_idx] = q_sum;
    }
}

/**
 * Generic blockwise quantization kernel for arbitrary block sizes (32, 64, 128).
 *
 * Uses a single wavefront (64 threads) per block. Each thread handles
 * BLOCK_SIZE/64 elements (rounded up), enabling block sizes larger than 64.
 * For BLOCK_SIZE=32: 1 element/thread (32 active, 32 masked).
 * For BLOCK_SIZE=64: 1 element/thread (all 64 active).
 * For BLOCK_SIZE=128: 2 elements/thread (all 64 active).
 *
 * Grid:  (total_blocks, 1, 1)
 * Block: (64, 1, 1) — one wave64 on gfx906
  * @tparam BLOCK_SIZE Original quantization block width.
 * @tparam Counted Read the device row authority only in the counted specialization.
 * @param d_A_fp32 Original producer operand or immutable physical geometry.
 * @param d_A_int8 Original producer operand or immutable physical geometry.
 * @param d_scales Original row-major per-block FP32 scale destination.
 * @param M Positive retained physical row extent and sum pitch.
 * @param K Original input width with unchanged tail admission.
 * @param blocks_per_row Original producer operand or immutable physical geometry.
 * @param activeRows Immutable physical/live descriptor copied into this launch.
*/
template <int BLOCK_SIZE, bool Counted, class Rows>
__global__ __launch_bounds__(64, 8)
void quantizeActivationsQ8_blockwise_generic_kernel(
    const float *__restrict__ d_A_fp32,
    int8_t *__restrict__ d_A_int8,
    float *__restrict__ d_scales,
    int M, int K, int blocks_per_row, Rows activeRows)
{
    constexpr int ELEMS_PER_THREAD = (BLOCK_SIZE + 63) / 64;

    const int global_block = blockIdx.x;
    const int row = global_block / blocks_per_row;
    const int block_idx = global_block % blocks_per_row;
    if (row >= M) return;
    // Whole row/quantization subgroup agrees before any load, store or barrier.
    // Invalid interval publications trap before authored native row accesses.
    if constexpr (Counted)
    {
        if (!llaminar2::projectionRowIsActive(activeRows,row))
            return;
    }

    const int tid = threadIdx.x;
    const int k_start = block_idx * BLOCK_SIZE;
    const int k_end = min(k_start + BLOCK_SIZE, K);
    const int block_len = k_end - k_start;

    const float *src = d_A_fp32 + static_cast<size_t>(row) * K + k_start;
    int8_t *dst = d_A_int8 + static_cast<size_t>(row) * K + k_start;

    // Load elements and find local max
    float vals[ELEMS_PER_THREAD];
    float local_max = 0.0f;

    #pragma unroll
    for (int e = 0; e < ELEMS_PER_THREAD; ++e)
    {
        const int idx = tid + e * 64;
        if (idx < block_len)
        {
            vals[e] = src[idx];
            local_max = fmaxf(local_max, fabsf(vals[e]));
        }
        else
        {
            vals[e] = 0.0f;
        }
    }

    // Wave shuffle reduction (wave64)
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1)
    {
        local_max = fmaxf(local_max, __shfl_down(local_max, offset));
    }
    local_max = __shfl(local_max, 0);

    float scale = (local_max > 0.0f) ? (local_max / 127.0f) : 1.0f;
    float inv_scale = 1.0f / scale;

    if (tid == 0)
    {
        d_scales[static_cast<size_t>(row) * blocks_per_row + block_idx] = scale;
    }

    #pragma unroll
    for (int e = 0; e < ELEMS_PER_THREAD; ++e)
    {
        const int idx = tid + e * 64;
        if (idx < block_len)
        {
            int q = max(-127, min(127, static_cast<int>(rintf(vals[e] * inv_scale))));
            dst[idx] = static_cast<int8_t>(q);
        }
    }
}

/**
 * Variant V5: Two-pass vectorized — process entire rows with vec4.
 *
 * Pass 1: Find per-block max abs using vec4 loads, store to shared memory.
 * Pass 2: Quantize using vec4 loads and packed uint32 stores.
 *
 * This variant is optimized for wide rows (K >= 896) where vectorized
 * memory access dominates over compute.
 *
 * Grid:  (M, 1, 1) — one workgroup per row
 * Block: (256, 1, 1)
 *
 * Shared memory: blocks_per_row × sizeof(float) for per-block max values
  * @tparam Counted Read the device row authority only in the counted specialization.
 * @param d_A_fp32 Original producer operand or immutable physical geometry.
 * @param d_A_int8 Original producer operand or immutable physical geometry.
 * @param d_scales Original row-major per-block FP32 scale destination.
 * @param M Positive retained physical row extent and sum pitch.
 * @param K Original input width with unchanged tail admission.
 * @param blocks_per_row Original producer operand or immutable physical geometry.
 * @param activeRows Immutable physical/live descriptor copied into this launch.
*/
template<bool Counted, class Rows>
__global__ __launch_bounds__(256, 4)
void quantizeActivationsQ8_blockwise_v5_kernel(
    const float *__restrict__ d_A_fp32,
    int8_t *__restrict__ d_A_int8,
    float *__restrict__ d_scales,
    int M, int K, int blocks_per_row, Rows activeRows)
{
    constexpr int QUANT_BLOCK = 32;
    constexpr int WG_SIZE = 256;
    // Each thread processes 4 elements at a time via float4
    constexpr int ELEMS_PER_THREAD = 4;

    const int row = blockIdx.x;
    if (row >= M)
        return;
    // Whole row/quantization subgroup agrees before any load, store or barrier.
    // Invalid interval publications trap before authored native row accesses.
    if constexpr (Counted)
    {
        if (!llaminar2::projectionRowIsActive(activeRows,row))
            return;
    }

    const int tid = threadIdx.x;
    const float *row_in = d_A_fp32 + static_cast<size_t>(row) * K;
    int8_t *row_out = d_A_int8 + static_cast<size_t>(row) * K;
    float *row_scales = d_scales + static_cast<size_t>(row) * blocks_per_row;

    extern __shared__ float s_block_max[];

    // Initialize block max values
    for (int b = tid; b < blocks_per_row; b += WG_SIZE)
        s_block_max[b] = 0.0f;
    __syncthreads();

    // Pass 1: Vectorized max-abs finding
    // Each thread loads float4 and atomicMax's into the appropriate block slot
    const int K4 = K / ELEMS_PER_THREAD;
    for (int i = tid; i < K4; i += WG_SIZE)
    {
        const int k = i * ELEMS_PER_THREAD;
        const float4 v = *reinterpret_cast<const float4 *>(row_in + k);

        // All 4 elements may span at most 2 blocks (since block=32, stride=4)
        // But typically they're in the same block
        const int b0 = k / QUANT_BLOCK;

        float bmax = fabsf(v.x);
        bmax = fmaxf(bmax, fabsf(v.y));
        bmax = fmaxf(bmax, fabsf(v.z));
        bmax = fmaxf(bmax, fabsf(v.w));

        // Atomic max in shared memory (float atomics via CAS)
        float old_max = s_block_max[b0];
        while (bmax > old_max)
        {
            float assumed = old_max;
            old_max = __uint_as_float(atomicCAS(
                reinterpret_cast<unsigned int *>(&s_block_max[b0]),
                __float_as_uint(assumed),
                __float_as_uint(bmax)));
            if (old_max == assumed)
                break;
        }
    }
    // Handle tail elements
    for (int k = K4 * ELEMS_PER_THREAD + tid; k < K; k += WG_SIZE)
    {
        const int b = k / QUANT_BLOCK;
        float absval = fabsf(row_in[k]);
        float old_max = s_block_max[b];
        while (absval > old_max)
        {
            float assumed = old_max;
            old_max = __uint_as_float(atomicCAS(
                reinterpret_cast<unsigned int *>(&s_block_max[b]),
                __float_as_uint(assumed),
                __float_as_uint(absval)));
            if (old_max == assumed)
                break;
        }
    }
    __syncthreads();

    // Write scales to global memory
    for (int b = tid; b < blocks_per_row; b += WG_SIZE)
    {
        const float max_abs = s_block_max[b];
        const float scale =
            llaminar2::rocm::decode_equivalent::q8Scale(max_abs);
        row_scales[b] = scale;
        // Overwrite s_block_max with inv_scale for pass 2
        s_block_max[b] = 1.0f / scale;
    }
    __syncthreads();

    // Pass 2: Vectorized quantization using precomputed inv_scale from LDS
    for (int i = tid; i < K4; i += WG_SIZE)
    {
        const int k = i * ELEMS_PER_THREAD;
        const float4 v = *reinterpret_cast<const float4 *>(row_in + k);

        const int b = k / QUANT_BLOCK;
        const float inv_scale = s_block_max[b];

        const int q0 = llaminar2::rocm::decode_equivalent::quantizeQ8(v.x, inv_scale);
        const int q1 = llaminar2::rocm::decode_equivalent::quantizeQ8(v.y, inv_scale);
        const int q2 = llaminar2::rocm::decode_equivalent::quantizeQ8(v.z, inv_scale);
        const int q3 = llaminar2::rocm::decode_equivalent::quantizeQ8(v.w, inv_scale);

        const uint32_t packed =
            static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);

        *reinterpret_cast<uint32_t *>(row_out + k) = packed;
    }
    // Tail
    for (int k = K4 * ELEMS_PER_THREAD + tid; k < K; k += WG_SIZE)
    {
        const int b = k / QUANT_BLOCK;
        const float inv_scale = s_block_max[b];
        const int q = llaminar2::rocm::decode_equivalent::quantizeQ8(
            row_in[k], inv_scale);
        row_out[k] = static_cast<int8_t>(q);
    }
}

/**
 * @brief Publish Q8 blocks in one pass, without atomic maxima or shared memory.
 *
 * Eight neighbouring lanes own one complete 32-value block. Keeping each
 * lane's four inputs live avoids the former prefill producer's second load.
 * All reductions stay inside that eight-lane group, including a partial final
 * workgroup. Every nonempty group remains converged for its shuffles. Integer
 * sums are exact; maximum reduction does not reassociate FP32 accumulation.
 *
 * @tparam Aligned Rows and base addresses permit vector loads/packed stores.
 * @tparam WithSums Also publish the existing row-major INT32 block-sum ABI.
 * @param input Row-major finite FP32 activations, rows by width.
 * @param output Row-major INT8 payload with no padded row bytes.
 * @param scales One serial-equivalent FP32 scale per row/32-value block.
 * @param sums Optional row-major INT32 sums; unused when WithSums is false.
 * @param rows Positive physical row count, fixed by the captured launch.
 * @param width Positive physical row pitch, including a partial final block.
 * @param blocks_per_row Ceiling of width divided by 32.
  * @tparam Counted Read the device row authority only in the counted specialization.
 * @param activeRows Immutable physical/live descriptor copied into this launch.
*/
template<bool Aligned, bool WithSums, bool Counted, class Rows>
__global__ __launch_bounds__(128, 4)
void quantizeActivationsQ8_register_blocks_kernel(
    const float *__restrict__ input, int8_t *__restrict__ output,
    float *__restrict__ scales, int32_t *__restrict__ sums,
    int rows, int width, int blocks_per_row, Rows activeRows)
{
    constexpr int lanes_per_block = 8;
    const int group = (static_cast<int>(blockIdx.x) * 128 + threadIdx.x) / lanes_per_block;
    if (group >= rows * blocks_per_row) return;
    const int lane = threadIdx.x % lanes_per_block;
    const int row = group / blocks_per_row;
    // Whole row/quantization subgroup agrees before any load, store or barrier.
    // Invalid interval publications trap before authored native row accesses.
    if constexpr (Counted)
    {
        if (!llaminar2::projectionRowIsActive(activeRows,row))
            return;
    }

    const int column = (group % blocks_per_row) * 32 + lane * 4;
    const size_t index = static_cast<size_t>(row) * width + column;
    float4 values{};
    if constexpr (Aligned)
    {
        if (column < width) values = *reinterpret_cast<const float4 *>(input + index);
    }
    else
    {
        values.x = column < width ? input[index] : 0.f;
        values.y = column + 1 < width ? input[index + 1] : 0.f;
        values.z = column + 2 < width ? input[index + 2] : 0.f;
        values.w = column + 3 < width ? input[index + 3] : 0.f;
    }
    float maximum = fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)),
                          fmaxf(fabsf(values.z), fabsf(values.w)));
#pragma unroll
    for (int offset = 4; offset > 0; offset /= 2)
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, lanes_per_block));
    const float scale = llaminar2::rocm::decode_equivalent::q8Scale(maximum);
    const float inverse = 1.f / scale;
    if (lane == 0) scales[group] = scale;
    const int q0 = llaminar2::rocm::decode_equivalent::quantizeQ8(values.x, inverse);
    const int q1 = llaminar2::rocm::decode_equivalent::quantizeQ8(values.y, inverse);
    const int q2 = llaminar2::rocm::decode_equivalent::quantizeQ8(values.z, inverse);
    const int q3 = llaminar2::rocm::decode_equivalent::quantizeQ8(values.w, inverse);
    if constexpr (Aligned)
    {
        if (column < width)
            *reinterpret_cast<uint32_t *>(output + index) = uint32_t(uint8_t(q0)) |
                (uint32_t(uint8_t(q1)) << 8) | (uint32_t(uint8_t(q2)) << 16) |
                (uint32_t(uint8_t(q3)) << 24);
    }
    else
    {
        if (column < width) output[index] = static_cast<int8_t>(q0);
        if (column + 1 < width) output[index + 1] = static_cast<int8_t>(q1);
        if (column + 2 < width) output[index + 2] = static_cast<int8_t>(q2);
        if (column + 3 < width) output[index + 3] = static_cast<int8_t>(q3);
    }
    if constexpr (WithSums)
    {
        // Tail values are zero and contribute no bytes or integer sum. This
        // preserves the original row-major sum pitch for asymmetric codebooks.
        int sum = q0 + q1 + q2 + q3;
#pragma unroll
        for (int offset = 4; offset > 0; offset /= 2)
            sum += __shfl_xor(sum, offset, lanes_per_block);
        if (lane == 0) sums[group] = sum;
    }
}

/**
 * @brief Select vector versus scalar tail geometry before capture, never in it.
 * @tparam WithSums Whether the consuming codebook requires integer block sums.
 * @param input Borrowed row-major FP32 source, including unaligned views.
 * @param output Borrowed INT8 destination with the same row extent.
 * @param scales Borrowed per-row block-scale destination.
 * @param sums Borrowed block-sum destination when WithSums is true.
 * @param rows Positive physical rows; no host live-count readback is involved.
 * @param width Physical row stride, which may be unaligned or partially blocked.
 * @param stream Exact non-null producer stream inherited from the caller.
 * @param rowRange Immutable borrowed descriptor, copied into the selected native launch.
 */
template<bool WithSums>
static void launchRegisterBlockQuantization(
    const float *input, int8_t *output, float *scales, int32_t *sums,
    int rows, int width, hipStream_t stream, const llaminar2::DeviceRowRange* rowRange)
{
    return llaminar2::dispatchProjectionRows(rows,rowRange,[&](auto rowAuthority) {

    const bool countedRows = (rowRange && rowRange->countOwner()) || llaminar2::currentProjectionRowWork(rowAuthority.physicalRows());

    const int blocks_per_row = (width + 31) / 32;
    const dim3 grid((rows * blocks_per_row + 15) / 16);
    // A legal unaligned tensor view must not become an unaligned float4 read.
    // Pointer identity and width already belong to the enclosing captured graph.
    const bool aligned = width % 4 == 0 &&
        reinterpret_cast<uintptr_t>(input) % alignof(float4) == 0 &&
        reinterpret_cast<uintptr_t>(output) % alignof(uint32_t) == 0;
    if (aligned)
    {
        if (countedRows) {
            hipLaunchKernelGGL((quantizeActivationsQ8_register_blocks_kernel<true, WithSums, true, decltype(rowAuthority)>),
                grid, dim3(128), 0, stream, input, output, scales, sums, rows, width, blocks_per_row, rowAuthority);
        } else {
            hipLaunchKernelGGL((quantizeActivationsQ8_register_blocks_kernel<true, WithSums, false, decltype(rowAuthority)>),
                grid, dim3(128), 0, stream, input, output, scales, sums, rows, width, blocks_per_row, rowAuthority);
        }
    }
    else
    {
        if (countedRows) {
            hipLaunchKernelGGL((quantizeActivationsQ8_register_blocks_kernel<false, WithSums, true, decltype(rowAuthority)>),
                grid, dim3(128), 0, stream, input, output, scales, sums, rows, width, blocks_per_row, rowAuthority);
        } else {
            hipLaunchKernelGGL((quantizeActivationsQ8_register_blocks_kernel<false, WithSums, false, decltype(rowAuthority)>),
                grid, dim3(128), 0, stream, input, output, scales, sums, rows, width, blocks_per_row, rowAuthority);
        }
    }
});
}

// ============================================================================
// DISPATCH FUNCTIONS
// ============================================================================

/**
 * @brief Reject invalid immutable producer admission before any runtime submit.
 * @param m Positive retained physical row count.
 * @param k Positive original input width.
 * @param stream Exact ordinary stream; native legacy/per-thread sentinels reject.
 * @param rows Optional immutable descriptor; its live count is never host-read.
 */
static void validateHIPActivationProducer(int m,int k,void* stream,const llaminar2::DeviceRowRange* rows)
{
    if (m <= 0 || k <= 0)
        throw std::invalid_argument("Activation producer requires positive M and K");
    const auto native = static_cast<hipStream_t>(stream);
    if (!native || native == hipStreamLegacy || native == hipStreamPerThread)
        throw std::invalid_argument("Activation producer requires an explicit non-default stream");
    if (rows && rows->physicalRows() != m)
        throw std::invalid_argument("Counted quantizer row extent differs from physical matrix");
}

/**
 * @brief Submit one original epilogue specialization without owning storage.
 * @tparam CountedRows Compile-time selection of device prefix admission.
 * @param output Persistent FP32 output [m,n].
 * @param bias Optional original FP32 bias [n].
 * @param m Captured positive physical row count.
 * @param n Captured positive output width; product was admitted as INT32-safe.
 * @param alpha Original output multiplier.
 * @param stream Exact admitted native execution stream.
 * @param rows Validated immutable descriptor copied into native launch args.
 * @return Whether this exact launch succeeded; failures remain visible.
 */
template<bool CountedRows, class Rows>
static bool launchFp32Epilogue(float* output,const float* bias,int m,int n,float alpha,
    hipStream_t stream,Rows rows)
{
    constexpr int block_size = 256;
    const int total = m * n;
    const int grid_size = 1 + (total - 1) / block_size;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(applyFp32Epilogue_kernel<CountedRows, Rows>),
        dim3(grid_size),dim3(block_size),0,stream,output,bias,m,n,alpha,rows);
    const auto error = hipGetLastError();
    if (error != hipSuccess)
    {
        fprintf(stderr,"[rocmQuantGemm_applyFp32Epilogue] Kernel launch failed: %s (M=%d, N=%d)\n",
            hipGetErrorString(error),m,n);
        return false;
    }
    return true;
}

extern "C"
{
    // -------------------------------------------------------------------------
    // Device management
    // -------------------------------------------------------------------------

    bool rocmQuantGemm_setDevice(int rocm_device_id)
    {
        hipError_t err = static_cast<hipError_t>(llaminar2::HipDeviceGuard::setDevice(rocm_device_id));
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmQuantGemm_setDevice] Failed to set device %d: %s\n",
                    rocm_device_id, hipGetErrorString(err));
            return false;
        }
        return true;
    }

    // =========================================================================
    // INT8 ALLOCATION HELPER
    // =========================================================================
    
    bool rocmQuantGemm_allocInt8(int8_t **d_ptr, size_t count, int rocm_device_id)
    {
        *d_ptr = nullptr;
        if (count == 0)
            return true;
        auto *backend = llaminar2::getROCmBackend();
        if (!backend)
            return false;
        *d_ptr = static_cast<int8_t *>(
            backend->allocate(count * sizeof(int8_t), rocm_device_id));
        return *d_ptr != nullptr;
    }

    // =========================================================================
    // BLOCKWISE ACTIVATION QUANTIZATION LAUNCHER
    // =========================================================================

    /**
     * @brief Launch blockwise activation quantization kernel
     *
     * Quantizes activations with per-block scales.
     * block_size: quantization block size (32, 64, or 128 elements).
     * For block_size=32: Variant selected by LLAMINAR_ROCM_BLOCKWISE_QUANT_VARIANT env var.
     * For block_size=64/128: Uses generic kernel (1 wave64 per block).
     */
    bool rocmQuantGemm_quantizeActivationsBlockwise_rows(
        const float *d_A_fp32,
        int8_t *d_A_int8,
        float *d_scales_blockwise,
        int M, int K,
        int rocm_device_id, void *stream,
        int block_size, const llaminar2::DeviceRowRange* rowRange)
    {
        validateHIPActivationProducer(M, K, stream, rowRange);
        return llaminar2::dispatchProjectionRows(M,rowRange,[&](auto rowAuthority) {

        const bool countedRows = (rowRange && rowRange->countOwner()) || llaminar2::currentProjectionRowWork(rowAuthority.physicalRows());

        if (!rocmQuantGemm_setDevice(rocm_device_id))
            return false;

        if (!stream || !d_A_fp32 || !d_A_int8 || !d_scales_blockwise)
        {
            fprintf(stderr, "[rocmQuantGemm_quantizeActivationsBlockwise] "
                "Nonempty quantization requires buffers and an explicit stream\n");
            return false;
        }

        hipStream_t s = static_cast<hipStream_t>(stream);

        // For non-standard block sizes, use the generic kernel
        if (block_size == 64 || block_size == 128)
        {
            const int blocks_per_row = (K + block_size - 1) / block_size;
            const int total_blocks = M * blocks_per_row;
            dim3 grid(total_blocks, 1, 1);
            dim3 blk(64, 1, 1);

            if (block_size == 64)
            {
                if (countedRows) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(quantizeActivationsQ8_blockwise_generic_kernel<64, true, decltype(rowAuthority)>),
                        grid, blk, 0, s,
                        d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, rowAuthority);
                } else {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(quantizeActivationsQ8_blockwise_generic_kernel<64, false, decltype(rowAuthority)>),
                        grid, blk, 0, s,
                        d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, rowAuthority);
                }
            }
            else
            {
                if (countedRows) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(quantizeActivationsQ8_blockwise_generic_kernel<128, true, decltype(rowAuthority)>),
                        grid, blk, 0, s,
                        d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, rowAuthority);
                } else {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(quantizeActivationsQ8_blockwise_generic_kernel<128, false, decltype(rowAuthority)>),
                        grid, blk, 0, s,
                        d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, rowAuthority);
                }
            }

            hipError_t err = hipGetLastError();
            if (err != hipSuccess)
            {
                fprintf(stderr, "[rocmQuantGemm_quantizeActivationsBlockwise] Generic kernel (block_size=%d) launch failed: %s\n",
                    block_size, hipGetErrorString(err));
                return false;
            }
            return true;
        }

        // Standard block_size=32 path
        constexpr int QUANT_BLOCK = 32;
        const int blocks_per_row = (K + QUANT_BLOCK - 1) / QUANT_BLOCK;
        const int total_blocks = M * blocks_per_row;

        // Keep the independently measured small-row decoder unchanged. Larger
        // batches use one-pass register blocks. Manual variants remain explicit
        // diagnostic comparisons; auto never tries one kernel after another.
        int variant = llaminar2::debugEnv().rocm.blockwise_quant_variant;
        if (variant == 0)
        {
            if (M <= 1)      variant = 4;  // V4: Minimal WG, best single-row latency
            else if (M <= 16) variant = 2;  // V2: Retained grouped decode geometry
            else              variant = 6;  // Register-owned, one-pass prefill
        }

        switch (variant)
        {
            case 6:
            {
                launchRegisterBlockQuantization<false>(
                    d_A_fp32, d_A_int8, d_scales_blockwise, nullptr, M, K, s, rowRange);
                break;
            }
            case 2:
            {
                // V2: Multi-block per workgroup (8 blocks × 32 threads = 256)
                constexpr int BLOCKS_PER_WG = 8;
                dim3 grid((total_blocks + BLOCKS_PER_WG - 1) / BLOCKS_PER_WG, 1, 1);
                dim3 block(256, 1, 1);
                if (countedRows) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(quantizeActivationsQ8_blockwise_v2_kernel<BLOCKS_PER_WG, true>),
                        grid, block, 0, s,
                        d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, total_blocks, rowAuthority);
                } else {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(quantizeActivationsQ8_blockwise_v2_kernel<BLOCKS_PER_WG, false>),
                        grid, block, 0, s,
                        d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, total_blocks, rowAuthority);
                }
                break;
            }
            case 3:
            {
                // V3: Row-coarsened, sequential blocks with vec4
                dim3 grid(M, 1, 1);
                dim3 block(256, 1, 1);
                size_t shared_bytes = static_cast<size_t>(blocks_per_row) * sizeof(float);
                if (countedRows) {
                    hipLaunchKernelGGL(
                        (quantizeActivationsQ8_blockwise_v3_kernel<true, decltype(rowAuthority)>),
                        grid, block, shared_bytes, s,
                        d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, rowAuthority);
                } else {
                    hipLaunchKernelGGL(
                        (quantizeActivationsQ8_blockwise_v3_kernel<false, decltype(rowAuthority)>),
                        grid, block, shared_bytes, s,
                        d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, rowAuthority);
                }
                break;
            }
            case 4:
            {
                // Full-wave64 paired blocks (2 x 32-element blocks/CTA) when K%32==0 and total_blocks>=2
                if ((K & 31) == 0 && total_blocks >= 2)
                {
                    dim3 grid((total_blocks + 1) / 2, 1, 1);
                    dim3 block(64, 1, 1);
                    if (countedRows) {
                        hipLaunchKernelGGL(
                            (quantizeActivationsQ8_blockwise_v4_wave64_kernel<true, decltype(rowAuthority)>),
                            grid, block, 0, s,
                            d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, total_blocks, rowAuthority);
                    } else {
                        hipLaunchKernelGGL(
                            (quantizeActivationsQ8_blockwise_v4_wave64_kernel<false, decltype(rowAuthority)>),
                            grid, block, 0, s,
                            d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, total_blocks, rowAuthority);
                    }
                }
                else
                {
                    // V4: Minimal WG — 32 threads, 1 block/WG (handles non-multiple-of-32 K tails)
                    dim3 grid(total_blocks, 1, 1);
                    dim3 block(32, 1, 1);
                    if (countedRows) {
                        hipLaunchKernelGGL(
                            (quantizeActivationsQ8_blockwise_v4_kernel<true, decltype(rowAuthority)>),
                            grid, block, 0, s,
                            d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, rowAuthority);
                    } else {
                        hipLaunchKernelGGL(
                            (quantizeActivationsQ8_blockwise_v4_kernel<false, decltype(rowAuthority)>),
                            grid, block, 0, s,
                            d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, rowAuthority);
                    }
                }
                break;
            }
            case 5:
            {
                // V5: Two-pass vectorized (vec4 loads, atomicCAS max, vec4 quant)
                dim3 grid(M, 1, 1);
                dim3 block(256, 1, 1);
                size_t shared_bytes = static_cast<size_t>(blocks_per_row) * sizeof(float);
                if (countedRows) {
                    hipLaunchKernelGGL(
                        (quantizeActivationsQ8_blockwise_v5_kernel<true, decltype(rowAuthority)>),
                        grid, block, shared_bytes, s,
                        d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, rowAuthority);
                } else {
                    hipLaunchKernelGGL(
                        (quantizeActivationsQ8_blockwise_v5_kernel<false, decltype(rowAuthority)>),
                        grid, block, shared_bytes, s,
                        d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, rowAuthority);
                }
                break;
            }
            default:
            {
                // V1 (default): Original — 64 threads, 1 block/WG
                dim3 grid(total_blocks, 1, 1);
                dim3 block(64, 1, 1);
                if (countedRows) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(quantizeActivationsQ8_blockwise_kernel<QUANT_BLOCK, true, decltype(rowAuthority)>),
                        grid, block, 0, s,
                        d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, rowAuthority);
                } else {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(quantizeActivationsQ8_blockwise_kernel<QUANT_BLOCK, false, decltype(rowAuthority)>),
                        grid, block, 0, s,
                        d_A_fp32, d_A_int8, d_scales_blockwise, M, K, blocks_per_row, rowAuthority);
                }
                break;
            }
        }

        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmQuantGemm_quantizeActivationsBlockwise] Kernel V%d launch failed: %s\n",
                variant, hipGetErrorString(err));
            return false;
        }

        return true;
    });
}

    /** @brief Preserve the ordinary producer ABI; no live-count predicate is selected. */
    bool rocmQuantGemm_quantizeActivationsBlockwise(
        const float *d_A_fp32,
        int8_t *d_A_int8,
        float *d_scales_blockwise,
        int M, int K,
        int rocm_device_id, void *stream,
        int block_size)
    {
        return rocmQuantGemm_quantizeActivationsBlockwise_rows(d_A_fp32, d_A_int8, d_scales_blockwise, M, K, rocm_device_id, stream, block_size, nullptr);
    }
    bool rocmQuantGemm_quantizeActivationsBlockwiseWithSums_rows(
        const float *d_A_fp32,
        int8_t *d_A_int8,
        float *d_scales_blockwise,
        int32_t *d_sums_blockwise,
        int M, int K,
        int rocm_device_id, void *stream,
        int block_size, const llaminar2::DeviceRowRange* rowRange)
    {

        if (!d_sums_blockwise)
        {
            return rocmQuantGemm_quantizeActivationsBlockwise_rows(
                d_A_fp32, d_A_int8, d_scales_blockwise,
                M, K, rocm_device_id, stream, block_size, rowRange);
        }
        validateHIPActivationProducer(M, K, stream, rowRange);
        return llaminar2::dispatchProjectionRows(M,rowRange,[&](auto rowAuthority) {

        const bool countedRows = (rowRange && rowRange->countOwner()) || llaminar2::currentProjectionRowWork(rowAuthority.physicalRows());

        if (!rocmQuantGemm_setDevice(rocm_device_id))
            return false;

        if (!stream || !d_A_fp32 || !d_A_int8 || !d_scales_blockwise)
        {
            fprintf(stderr, "[rocmQuantGemm_quantizeActivationsBlockwiseWithSums] "
                "Nonempty quantization requires buffers and an explicit stream\n");
            return false;
        }

        if (block_size != 32)
        {
            fprintf(stderr,
                "[rocmQuantGemm_quantizeActivationsBlockwiseWithSums] block_size=%d is unsupported; expected 32 (M=%d K=%d)\n",
                block_size, M, K);
            return false;
        }

        constexpr int QUANT_BLOCK = 32;
        const int blocks_per_row = (K + QUANT_BLOCK - 1) / QUANT_BLOCK;
        const int total_blocks = M * blocks_per_row;
        if (M > 16)
            launchRegisterBlockQuantization<true>(
                d_A_fp32, d_A_int8, d_scales_blockwise, d_sums_blockwise,
                M, K, static_cast<hipStream_t>(stream), rowRange);
        else if (M >= 2 && (K & 31) == 0 &&
                 ((reinterpret_cast<std::uintptr_t>(d_A_fp32) & 15u) == 0u) &&
                 ((reinterpret_cast<std::uintptr_t>(d_A_int8) & 3u) == 0u))
        {
            const dim3 grid((total_blocks + 31) / 32, 1, 1);
            const dim3 block(256, 1, 1);
            if (countedRows) {
                hipLaunchKernelGGL(
                    (quantizeActivationsQ8_blockwise_f4_with_sums_kernel<true, decltype(rowAuthority)>),
                    grid, block, 0, static_cast<hipStream_t>(stream),
                    d_A_fp32, d_A_int8, d_scales_blockwise, d_sums_blockwise,
                    M, K, blocks_per_row, total_blocks, rowAuthority);
            } else {
                hipLaunchKernelGGL(
                    (quantizeActivationsQ8_blockwise_f4_with_sums_kernel<false, decltype(rowAuthority)>),
                    grid, block, 0, static_cast<hipStream_t>(stream),
                    d_A_fp32, d_A_int8, d_scales_blockwise, d_sums_blockwise,
                    M, K, blocks_per_row, total_blocks, rowAuthority);
            }
        }
        else
            if (countedRows) {
                hipLaunchKernelGGL(
                    (quantizeActivationsQ8_blockwise_v4_with_sums_kernel<true, decltype(rowAuthority)>),
                    dim3(total_blocks, 1, 1), dim3(32, 1, 1), 0, static_cast<hipStream_t>(stream),
                    d_A_fp32, d_A_int8, d_scales_blockwise, d_sums_blockwise,
                    M, K, blocks_per_row, rowAuthority);
        } else {
            hipLaunchKernelGGL(
                (quantizeActivationsQ8_blockwise_v4_with_sums_kernel<false, decltype(rowAuthority)>),
                dim3(total_blocks, 1, 1), dim3(32, 1, 1), 0, static_cast<hipStream_t>(stream),
                d_A_fp32, d_A_int8, d_scales_blockwise, d_sums_blockwise,
                M, K, blocks_per_row, rowAuthority);
        }

        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmQuantGemm_quantizeActivationsBlockwiseWithSums] Kernel launch failed: %s\n",
                hipGetErrorString(err));
            return false;
        }

        return true;
    });
}

    /** @brief Preserve the ordinary producer ABI; no live-count predicate is selected. */
    bool rocmQuantGemm_quantizeActivationsBlockwiseWithSums(
        const float *d_A_fp32,
        int8_t *d_A_int8,
        float *d_scales_blockwise,
        int32_t *d_sums_blockwise,
        int M, int K,
        int rocm_device_id, void *stream,
        int block_size)
    {
        return rocmQuantGemm_quantizeActivationsBlockwiseWithSums_rows(d_A_fp32, d_A_int8, d_scales_blockwise, d_sums_blockwise, M, K, rocm_device_id, stream, block_size, nullptr);
    }

    // =========================================================================
    // MEMORY MANAGEMENT UTILITIES
    // =========================================================================

    void rocmQuantGemm_freeDevice(void *d_ptr, int rocm_device_id)
    {
        if (!d_ptr)
            return;
        auto *backend = llaminar2::getROCmBackend();
        if (!backend)
            throw std::runtime_error(
                "[ROCmQuantGemm] ROCm backend unavailable while releasing packed weights");
        backend->free(d_ptr, rocm_device_id);
    }

    bool rocmQuantGemm_allocFloat(float **d_ptr, size_t count, int rocm_device_id)
    {
        *d_ptr = nullptr;
        if (count == 0)
            return true;
        auto *backend = llaminar2::getROCmBackend();
        if (!backend)
            return false;
        *d_ptr = static_cast<float *>(
            backend->allocate(count * sizeof(float), rocm_device_id));
        return *d_ptr != nullptr;
    }

    // =========================================================================
    // APPLY SCALING WITH FULL EPILOGUE (alpha, beta, bias)
    // =========================================================================

    bool rocmQuantGemm_applyScaling(
        const int32_t *d_C_int32,    // [M×N] INT32 GEMM output
        float *d_C_fp32,             // [M×N] FP32 output
        const float *d_scales_A,     // [M] per-row scales
        const float *d_scales_B,     // [N] per-column scales
        int M, int N,
        float alpha, float beta,
        const float *d_C_existing,   // For beta != 0 (nullable)
        const float *d_bias,         // [N] optional bias (nullable)
        int rocm_device_id, void* stream)
    {
        // Validate required pointers
        if (!d_C_int32 || !d_C_fp32 || !d_scales_A || !d_scales_B)
        {
            fprintf(stderr, "[rocmQuantGemm_applyScaling] Null pointer: "
                    "d_C_int32=%p d_C_fp32=%p d_scales_A=%p d_scales_B=%p\n",
                    (void *)d_C_int32, (void *)d_C_fp32,
                    (void *)d_scales_A, (void *)d_scales_B);
            return false;
        }

        if (!rocmQuantGemm_setDevice(rocm_device_id))
            return false;

        // Decode-specialized fast path:
        // M=1 dominates INT8 VNNI decode and the generic 16x16 kernel wastes
        // 15/16 threads in this shape. Use a 1D vectorized kernel instead.
        if (M == 1 && beta == 0.0f && d_C_existing == nullptr && d_bias == nullptr)
        {
            const int block_size = 256;
            const int elems_per_thread = 4;
            const int grid_size = (N + block_size * elems_per_thread - 1) / (block_size * elems_per_thread);

            hipLaunchKernelGGL(
                applyScaling_m1_vec4_kernel,
                dim3(grid_size), dim3(block_size), 0, static_cast<hipStream_t>(stream),
                d_C_int32, d_C_fp32, d_scales_A, d_scales_B, N, alpha);

            hipError_t err = hipGetLastError();
            if (err != hipSuccess)
            {
                fprintf(stderr, "[rocmQuantGemm_applyScaling] applyScaling_m1_vec4_kernel launch failed: %s "
                        "(M=%d, N=%d)\n", hipGetErrorString(err), M, N);
                return false;
            }
            return true;
        }

        // Vectorized 1D flat path for M > 1:
        // Uses sequential access through the entire M×N buffer (HBM-friendly)
        // with a fixed block count regardless of shape dimensions.
        if (N % 4 == 0)
        {
            constexpr int BLOCK_X = 256;
            const int total_vec4 = M * (N / 4);
            // Cap grid to ~480 blocks for MI60 (60 CUs × 8 waves/CU occupancy target)
            constexpr int MAX_BLOCKS = 480;
            const int natural_blocks = (total_vec4 + BLOCK_X - 1) / BLOCK_X;
            const int grid_size = (natural_blocks < MAX_BLOCKS) ? natural_blocks : MAX_BLOCKS;

            hipLaunchKernelGGL(
                applyScaling_vec4_flat_kernel,
                dim3(grid_size), dim3(BLOCK_X), 0, static_cast<hipStream_t>(stream),
                d_C_int32, d_C_fp32, d_scales_A, d_scales_B,
                M, N, total_vec4, alpha, beta, d_C_existing, d_bias);
        }
        else
        {
            // Fallback for N not divisible by 4 (shouldn't happen in practice)
            dim3 block(16, 16);
            dim3 grid((N + 15) / 16, (M + 15) / 16);
            hipLaunchKernelGGL(
                applyScaling_full_kernel,
                grid, block, 0, static_cast<hipStream_t>(stream),
                d_C_int32, d_C_fp32, d_scales_A, d_scales_B,
                M, N, alpha, beta, d_C_existing, d_bias);
        }

        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmQuantGemm_applyScaling] applyScaling_vec4_2d_kernel launch failed: %s "
                    "(M=%d, N=%d)\n", hipGetErrorString(err), M, N);
            return false;
        }

        // No sync needed - coherence system handles sync when data is read
        return true;
    }

    // =========================================================================
    // Apply Scale-A Only Kernel (for grouped ratio-VNNI decode path)
    //
    // When sub-row grouping is used, the GEMV kernel already applies per-group
    // weight scales during FP32 partial accumulation. The remaining scaling is
    // just the activation scale:
    //   output[m,n] = alpha * C_fp32_grouped[m,n] * scale_A[m]
    //                 + beta * existing[m,n] + bias[n]
    // =========================================================================

    __global__ void applyScaleA_m1_vec4_kernel(
        const float* __restrict__ d_C_fp32_grouped,  // [N] FP32 with B-scales already applied
        float* __restrict__ d_output,                 // [N] FP32 output
        const float* __restrict__ d_scale_A,          // [1] activation scale
        int N,
        float alpha)
    {
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        const int n4 = tid * 4;

        const float row_scale = alpha * d_scale_A[0];

        if (n4 + 3 < N)
        {
            const float4 v = *reinterpret_cast<const float4*>(d_C_fp32_grouped + n4);

            float4 out;
            out.x = v.x * row_scale;
            out.y = v.y * row_scale;
            out.z = v.z * row_scale;
            out.w = v.w * row_scale;

            *reinterpret_cast<float4*>(d_output + n4) = out;
            return;
        }

        for (int n = n4; n < N && n < n4 + 4; ++n)
        {
            d_output[n] = d_C_fp32_grouped[n] * row_scale;
        }
    }

    __global__ void applyScaleA_full_kernel(
        const float* __restrict__ d_C_fp32_grouped,  // [M×N] FP32 with B-scales applied
        float* __restrict__ d_output,                 // [M×N] FP32 output
        const float* __restrict__ d_scale_A,          // [M] activation scales
        int M, int N,
        float alpha, float beta,
        const float* __restrict__ d_C_existing,       // [M×N] existing (for beta != 0)
        const float* __restrict__ d_bias)             // [N] optional bias
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int total = M * N;
        if (idx >= total) return;

        const int m = idx / N;
        const int n = idx % N;

        float result = alpha * d_C_fp32_grouped[idx] * d_scale_A[m];

        if (beta != 0.0f && d_C_existing != nullptr)
        {
            result += beta * d_C_existing[idx];
        }
        if (d_bias != nullptr)
        {
            result += d_bias[n];
        }

        d_output[idx] = result;
    }

    bool rocmQuantGemm_applyScaleA_fp32(
        const float *d_C_fp32_grouped,   // [M×N] FP32 with B-scales already applied
        float *d_output,                  // [M×N] FP32 output
        const float *d_scales_A,          // [M] per-row activation scales
        int M, int N,
        float alpha, float beta,
        const float *d_C_existing,
        const float *d_bias,
        int rocm_device_id, void* stream)
    {
        if (!d_C_fp32_grouped || !d_output || !d_scales_A)
        {
            fprintf(stderr, "[rocmQuantGemm_applyScaleA_fp32] Null pointer\n");
            return false;
        }

        if (!rocmQuantGemm_setDevice(rocm_device_id))
            return false;

        // Decode-specialized fast path (M=1, no beta/bias)
        if (M == 1 && beta == 0.0f && d_C_existing == nullptr && d_bias == nullptr)
        {
            const int block_size = 256;
            const int elems_per_thread = 4;
            const int grid_size = (N + block_size * elems_per_thread - 1) / (block_size * elems_per_thread);

            hipLaunchKernelGGL(
                applyScaleA_m1_vec4_kernel,
                dim3(grid_size), dim3(block_size), 0, static_cast<hipStream_t>(stream),
                d_C_fp32_grouped, d_output, d_scales_A, N, alpha);
        }
        else
        {
            const int block_size = 256;
            const int total = M * N;
            const int grid_size = (total + block_size - 1) / block_size;

            hipLaunchKernelGGL(
                applyScaleA_full_kernel,
                dim3(grid_size), dim3(block_size), 0, static_cast<hipStream_t>(stream),
                d_C_fp32_grouped, d_output, d_scales_A,
                M, N, alpha, beta, d_C_existing, d_bias);
        }

        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmQuantGemm_applyScaleA_fp32] Kernel launch failed: %s (M=%d, N=%d)\n",
                    hipGetErrorString(err), M, N);
            return false;
        }

        return true;
    }

    bool rocmQuantGemm_applyFp32Epilogue(
        float *d_output, const float *d_bias, int M, int N,
        float alpha, int rocm_device_id, void *stream)
    {
        return rocmQuantGemm_applyFp32Epilogue_rows(
            d_output,d_bias,M,N,alpha,rocm_device_id,stream,nullptr);
    }

    bool rocmQuantGemm_applyFp32Epilogue_rows(
        float *d_output, const float *d_bias, int M, int N,
        float alpha, int rocm_device_id, void *stream,
        const llaminar2::DeviceRowRange *rows)
    {
        // Immutable metadata is validated before device selection or any HIP API.
        const auto native = static_cast<hipStream_t>(stream);
        if (M <= 0 || N <= 0 || M > std::numeric_limits<int>::max() / N)
            throw std::invalid_argument("FP32 epilogue requires positive, INT32-safe M and N");
        if (!native || native == hipStreamLegacy || native == hipStreamPerThread)
            throw std::invalid_argument("FP32 epilogue requires an explicit non-default stream");
        if (rows && rows->physicalRows() != M)
            throw std::invalid_argument("FP32 epilogue row extent differs from physical matrix");
        if (!d_output) return false;
        if (!rocmQuantGemm_setDevice(rocm_device_id)) return false;
        if (alpha == 1.0f && d_bias == nullptr) return true;
        return llaminar2::dispatchProjectionRows(M,rows,[&](auto authority) {
        if ((rows && rows->countOwner()) || llaminar2::currentProjectionRowWork(M))
            return launchFp32Epilogue<true>(d_output,d_bias,M,N,alpha,native,authority);
        return launchFp32Epilogue<false>(d_output,d_bias,M,N,alpha,native,authority);
        });
    }

    bool rocmQuantGemm_applyFp32CombineEpilogue(
        const float *d_computed,
        float *d_output,
        const float *d_existing,
        const float *d_bias,
        int M, int N,
        float alpha, float beta,
        int rocm_device_id, void *stream,
        const llaminar2::DeviceRowRange *rows)
    {
        const auto native = static_cast<hipStream_t>(stream);
        if (M <= 0 || N <= 0 || M > std::numeric_limits<int>::max() / N)
            throw std::invalid_argument("FP32 combine requires positive, INT32-safe M and N");
        if (!native || native == hipStreamLegacy || native == hipStreamPerThread)
            throw std::invalid_argument("FP32 combine requires an explicit non-default stream");
        if (rows && rows->physicalRows() != M)
            throw std::invalid_argument("FP32 combine row extent differs from physical matrix");
        if (!d_computed || !d_output)
        {
            fprintf(stderr, "[rocmQuantGemm_applyFp32CombineEpilogue] Null pointer: d_computed=%p d_output=%p\n",
                    (const void *)d_computed, (void *)d_output);
            return false;
        }

        if (beta != 0.0f && d_existing == nullptr)
        {
            fprintf(stderr, "[rocmQuantGemm_applyFp32CombineEpilogue] d_existing required when beta != 0 (M=%d N=%d)\n",
                    M, N);
            return false;
        }

        if (!rocmQuantGemm_setDevice(rocm_device_id))
            return false;

        if (d_computed == d_output && beta == 0.0f)
        {
            return rocmQuantGemm_applyFp32Epilogue_rows(
                d_output, d_bias, M, N, alpha, rocm_device_id, stream, rows);
        }

        const int block_size = 256;
        const int total = M * N;
        const int grid_size = 1 + (total - 1) / block_size;
        llaminar2::dispatchProjectionRows(M,rows,[&](auto authority) {
            auto submit = [&]<bool Counted>() {
                hipLaunchKernelGGL(
                    (applyFp32CombineEpilogue_kernel<decltype(authority),Counted>),
                    dim3(grid_size), dim3(block_size), 0, native,
                    d_computed, d_output, d_existing, d_bias, M, N, alpha, beta,authority);
            };
            if constexpr (std::is_same_v<decltype(authority),llaminar2::ProjectionRowWork>)
                submit.template operator()<true>();
            else
            {
                if (rows && rows->countOwner()) submit.template operator()<true>();
                else submit.template operator()<false>();
            }
        });

        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmQuantGemm_applyFp32CombineEpilogue] Kernel launch failed: %s (M=%d, N=%d)\n",
                    hipGetErrorString(err), M, N);
            return false;
        }

        return true;
    }
    // =========================================================================
    // WEIGHT-ONLY SCALING EPILOGUE (for blockwise activation-scaled GEMM)
    // =========================================================================
    //
    // When the GEMM kernel has already applied per-block activation scales,
    // the epilogue only needs to apply weight scales:
    //   output[m,n] = alpha * C_fp32[m,n] * scale_B[n] + beta * existing + bias
    //
    // Input is FP32 (not INT32) because the blockwise kernel converts to float.

    __global__ void applyScaling_weightOnly_vec4_flat_kernel(
        const float* __restrict__ d_C_fp32_in,  // [M×N] FP32 with act-scales applied
        float* __restrict__ d_output,            // [M×N] FP32 final output
        const float* __restrict__ d_scale_B,     // [N] per-column weight scales
        int M, int N, int total_vec4,
        float alpha, float beta,
        const float* __restrict__ d_C_existing,
        const float* __restrict__ d_bias)
    {
        const int N4 = N / 4;

        for (int vi = blockIdx.x * blockDim.x + threadIdx.x;
             vi < total_vec4;
             vi += gridDim.x * blockDim.x)
        {
            const int row = vi / N4;
            const int col4 = (vi - row * N4) * 4;
            const int idx = row * N + col4;

            const float4 vals = *reinterpret_cast<const float4*>(d_C_fp32_in + idx);
            const float4 sb = *reinterpret_cast<const float4*>(d_scale_B + col4);

            float4 out;
            out.x = alpha * vals.x * sb.x;
            out.y = alpha * vals.y * sb.y;
            out.z = alpha * vals.z * sb.z;
            out.w = alpha * vals.w * sb.w;

            if (beta != 0.0f && d_C_existing != nullptr)
            {
                const float4 ex = *reinterpret_cast<const float4*>(d_C_existing + idx);
                out.x += beta * ex.x;
                out.y += beta * ex.y;
                out.z += beta * ex.z;
                out.w += beta * ex.w;
            }

            if (d_bias != nullptr)
            {
                const float4 b = *reinterpret_cast<const float4*>(d_bias + col4);
                out.x += b.x;
                out.y += b.y;
                out.z += b.z;
                out.w += b.w;
            }

            *reinterpret_cast<float4*>(d_output + idx) = out;
        }
    }

    bool rocmQuantGemm_applyScaling_weightOnly(
        const float *d_C_fp32_in,    // [M×N] FP32 with activation scales applied
        float *d_output,              // [M×N] FP32 final output
        const float *d_scales_B,      // [N] per-column weight scales
        int M, int N,
        float alpha, float beta,
        const float *d_C_existing,
        const float *d_bias,
        int rocm_device_id, void* stream)
    {
        if (!d_C_fp32_in || !d_output || !d_scales_B)
        {
            fprintf(stderr, "[rocmQuantGemm_applyScaling_weightOnly] Null pointer\n");
            return false;
        }

        if (!rocmQuantGemm_setDevice(rocm_device_id))
            return false;

        constexpr int BLOCK_X = 256;
        const int total_vec4 = M * (N / 4);
        constexpr int MAX_BLOCKS = 480;
        const int natural_blocks = (total_vec4 + BLOCK_X - 1) / BLOCK_X;
        const int grid_size = (natural_blocks < MAX_BLOCKS) ? natural_blocks : MAX_BLOCKS;

        hipLaunchKernelGGL(
            applyScaling_weightOnly_vec4_flat_kernel,
            dim3(grid_size), dim3(BLOCK_X), 0, static_cast<hipStream_t>(stream),
            d_C_fp32_in, d_output, d_scales_B,
            M, N, total_vec4, alpha, beta, d_C_existing, d_bias);

        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmQuantGemm_applyScaling_weightOnly] Launch failed: %s (M=%d, N=%d)\n",
                    hipGetErrorString(err), M, N);
            return false;
        }

        return true;
    }

    // =========================================================================
    // IN-PLACE BIAS ADDITION KERNEL
    // =========================================================================

    __global__ void biasAdd_kernel(float *output, const float *bias, int M, int N)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= M * N)
            return;
        
        const int col = idx % N;
        output[idx] += bias[col];
    }

    bool rocmQuantGemm_biasAdd(
        float *d_output,       // [M × N] FP32 output (modified in-place)
        const float *d_bias,   // [N] bias vector
        int M, int N,
        int rocm_device_id, void* stream)
    {
        if (!d_output || !d_bias)
        {
            fprintf(stderr, "[rocmQuantGemm_biasAdd] Null pointer: d_output=%p d_bias=%p\n",
                    (void *)d_output, (void *)d_bias);
            return false;
        }

        if (!rocmQuantGemm_setDevice(rocm_device_id))
            return false;

        const int total = M * N;
        const int block_size = 256;
        const int grid_size = (total + block_size - 1) / block_size;

        hipLaunchKernelGGL(
            biasAdd_kernel,
            dim3(grid_size), dim3(block_size), 0, static_cast<hipStream_t>(stream),
            d_output, d_bias, M, N);

        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmQuantGemm_biasAdd] biasAdd_kernel launch failed: %s\n",
                    hipGetErrorString(err));
            return false;
        }

        // No sync needed - coherence system handles sync when data is read
        return true;
    }

} // extern "C"
