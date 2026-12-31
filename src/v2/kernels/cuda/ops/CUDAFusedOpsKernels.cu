/**
 * @file CUDAFusedOpsKernels.cu
 * @brief Fused CUDA element-wise kernels for LLM inference optimization
 *
 * Contains fused operations that eliminate intermediate memory round-trips:
 * 1. Fused SwiGLU + Blockwise INT8 Quantization (replaces SwiGLU + quant kernels)
 * 2. Fused Residual Add + RMSNorm (replaces residual_add + rmsnorm kernels)
 *
 * Design: Each fused kernel reads inputs once and produces final outputs,
 * avoiding writing intermediate FP32 tensors to global memory.
 * Quantized activations and scales are row-major; optional integer block sums
 * use the same block-major representation as the ordinary CUDA quantizer.
 * Counted producers retain immutable DeviceRowRange metadata by value. Their
 * compile-time specialization rejects inactive rows before source/scratch access;
 * ordinary kernels compile out every live-count read and predicate.
 */

#include "CUDAHelpers.cuh"
#include "kernels/cuda/gemm/CUDADenseK32Activation.cuh"
#include "kernels/cuda/gemm/CUDAQuantisedActivationProducers.h"
#include <stdexcept>
#include <cstdint>
#include <cstdio>

// =========================================================================
// 1. Fused SwiGLU + Blockwise INT8 Quantization
// =========================================================================

/**
 * @brief Fused SwiGLU activation + blockwise INT8 quantization
 *
 * Computes: silu(gate) * up, then quantizes each 32-element block to INT8.
 * Replaces two separate kernels (swiglu_fp32 + quantize_activations_blockwise)
 * by eliminating the intermediate FP32 write+read of SwiGLU output.
 *
 * Memory savings per call: 2 × M × K × sizeof(float) (write + read eliminated)
 *
 * Uses 2D grid for K-parallel execution:
 * Grid:  (grid_x, M) — multiple CUDA blocks share the K-blocks of each row
 * Block: (128, 1, 1) — 4 warps, each processes one 32-element quant block at a time
 *
 * Each 32-element K-block is independently quantized, so K-parallelism is trivial.
 * This is critical for decode (M=1) where a 1D grid of M blocks wastes 81 of 82 SMs.
 *
 * @param gate Row-major M by K gate projection.
 * @param up Row-major M by K up projection.
 * @param A_int8 Row-major M by K quantized activation destination.
 * @param scales_A_blockwise Row-major M by K/32 FP32 scale destination.
 * @param sums_A_blockwise Optional block-major K/32 by M INT32 sum destination.
 * @param M Positive physical row count shared with the consuming graph.
 * @param K Positive input width divisible by 32.
  * @tparam Counted Read the device row authority only in the counted specialization.
 * @param activeRows Immutable physical/live descriptor copied into this launch.
*/
template<bool Counted>
__global__ void fused_swiglu_quantize_blockwise_kernel(
    const float *__restrict__ gate,         // [M × K]
    const float *__restrict__ up,           // [M × K]
    int8_t *__restrict__ A_int8,            // [M × K] output
    float *__restrict__ scales_A_blockwise, // [M × num_blocks] output
    int32_t *__restrict__ sums_A_blockwise, // [num_blocks × M] optional quantized sums
    int M, int K, llaminar2::DeviceRowRange activeRows)
{
    const int row = blockIdx.y;
    if (row >= M)
        return;
    // Whole row/quantization subgroup agrees before any load, store or barrier.
    // Counted invalid publications trap in DeviceRowRange::activeRows().
    if constexpr (Counted)
    {
        if (row >= activeRows.activeRows())
            return;
    }

    constexpr int BLOCK_SIZE = 32;
    const int num_blocks = K / BLOCK_SIZE;
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    // Global warp index across all blocks in this row
    const int global_warp = blockIdx.x * num_warps + warp_id;
    const int total_warps = gridDim.x * num_warps;

    const float *row_gate = gate + row * K;
    const float *row_up = up + row * K;
    int8_t *row_int8 = A_int8 + row * K;
    float *row_scales = scales_A_blockwise + row * num_blocks;

    for (int b = global_warp; b < num_blocks; b += total_warps)
    {
        const int k_start = b * BLOCK_SIZE;

        // Coalesced load: each lane reads one element from gate and up
        float g = row_gate[k_start + lane];
        float u = row_up[k_start + lane];

        // SwiGLU: silu(gate) * up
        float val = (g / (1.0f + expf(-g))) * u;

        // Warp-level max_abs reduction via shuffle
        float abs_val = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
        {
            abs_val = fmaxf(abs_val, __shfl_xor_sync(0xFFFFFFFF, abs_val, mask));
        }

        float scale = (abs_val > 0.0f) ? (abs_val / 127.0f) : 1.0f;
        float inv_scale = 1.0f / scale;

        if (lane == 0)
            row_scales[b] = scale;

        // Quantize, coalesced write, and optionally record the quantized
        // block sum for asymmetric NativeQuantised min correction.
        float qval = val * inv_scale;
        const int32_t q = static_cast<int32_t>(
            rintf(fminf(127.0f, fmaxf(-127.0f, qval))));
        row_int8[k_start + lane] = static_cast<int8_t>(q);

        if (sums_A_blockwise)
        {
            int32_t sum_q = q;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
                sum_q += __shfl_xor_sync(0xFFFFFFFF, sum_q, mask);
            if (lane == 0)
                // Publish directly in the consumer's coalesced layout. This
                // changes neither activation bytes nor the integer reduction.
                sums_A_blockwise[b * M + row] = sum_q;
        }
    }
}

// =========================================================================
// 2. Fused Residual Add + RMSNorm
// =========================================================================

/**
 * @brief Fused residual add + RMSNorm in a single kernel
 *
 * Computes:
 *   hidden[row] = input[row] + residual[row]          (residual add)
 *   output[row] = rmsnorm(hidden[row], gamma, eps)     (normalize)
 *
 * Writes TWO outputs:
 *   - residual_output: the sum (for skip connections in next residual add)
 *   - norm_output: the normalized result (feeds into next GEMM)
 *
 * Eliminates the intermediate write of residual sum to global memory
 * followed by a read in the RMSNorm kernel.
 *
 * Memory savings: 2 × rows × cols × sizeof(float) per fusion point
 *
 * Optimized for decode (rows=1): 1024 threads, warp shuffle reduction,
 * register-cached residual sums eliminate Pass 2 global memory re-read.
 *
 * Grid:  (rows, 1, 1) — one CUDA block per row
 * Block: (1024, 1, 1) for cols>256, (256, 1, 1) for small cols
 */
// Optimized fused residual add + RMS norm kernel.
// - Uses 1024 threads (better SM utilization for d_model=3584)
// - Keeps residual sums in registers across passes (no global re-read)
// - Warp shuffle reduction (no shared memory needed for final warp)
template <bool PublishQ8>
__global__ void fused_residual_rmsnorm_fp32_kernel(
    const float *__restrict__ input,
    const float *__restrict__ residual,
    const float *__restrict__ gamma,
    float *__restrict__ residual_output, // hidden state (sum) for skip connections
    float *__restrict__ norm_output,     // normalized output for next GEMM
    int cols,
    float epsilon,
    llaminar2::ActivationQ8Target q8) // INT8 form of norm_output for the next projection
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    const float *row_input = input + row * cols;
    const float *row_residual = residual + row * cols;
    float *row_res_out = residual_output + row * cols;
    float *row_norm_out = norm_output + row * cols;

    // Pass 1: Add residual, compute sum of squares, write residual output.
    // Keep per-thread partial sums in registers for Pass 2.
    // With 1024 threads and cols=3584, each thread handles ~3.5 elements
    // (at most 4 iterations).
    constexpr int kMaxPerThread = 16; // handles up to cols=16384
    float local_sums[kMaxPerThread];
    int local_count = 0;

    float sum_sq = 0.0f;
    for (int i = tid; i < cols; i += stride)
    {
        float sum = row_input[i] + row_residual[i];
        row_res_out[i] = sum;
        local_sums[local_count++] = sum;
        sum_sq += sum * sum;
    }

    // Warp shuffle reduction — no shared memory needed
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
    {
        sum_sq += __shfl_xor_sync(0xFFFFFFFF, sum_sq, offset);
    }

    // Cross-warp reduction via shared memory (only one value per warp)
    __shared__ float warp_sums[32]; // max 32 warps per block
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    if (lane == 0)
    {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    // First warp reduces all warp partial sums
    if (warp_id == 0)
    {
        const int num_warps = blockDim.x >> 5;
        float val = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        {
            val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
        }
        if (lane == 0)
        {
            warp_sums[0] = val;
        }
    }
    __syncthreads();

    float inv_rms = rsqrtf(warp_sums[0] / cols + epsilon);

    // Pass 2: Normalize using register-cached residual sums (no global re-read)
    int idx = 0;
    for (int i = tid; i < cols; i += stride)
    {
        const float normalized = local_sums[idx++] * inv_rms * gamma[i];
        row_norm_out[i] = normalized;
        // The lanes of a warp hold 32 consecutive columns.
        if constexpr (PublishQ8)
            llaminar2::cuda::retained_projection::publishDenseK32Warp(q8, normalized, row, i - lane, static_cast<unsigned>(lane));
    }
}

/**
 * @brief Fused residual add + RMSNorm with BF16 I/O
 * Optimized: register-cached sums, warp shuffle reduction.
 */
__global__ void fused_residual_rmsnorm_bf16_kernel(
    const uint16_t *__restrict__ input,
    const uint16_t *__restrict__ residual,
    const float *__restrict__ gamma,
    uint16_t *__restrict__ residual_output,
    uint16_t *__restrict__ norm_output,
    int cols,
    float epsilon)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    const uint16_t *row_input = input + row * cols;
    const uint16_t *row_residual = residual + row * cols;
    uint16_t *row_res_out = residual_output + row * cols;
    uint16_t *row_norm_out = norm_output + row * cols;

    constexpr int kMaxPerThread = 16;
    float local_sums[kMaxPerThread];
    int local_count = 0;

    float sum_sq = 0.0f;
    for (int i = tid; i < cols; i += stride)
    {
        float sum = bf16_to_float(row_input[i]) + bf16_to_float(row_residual[i]);
        row_res_out[i] = float_to_bf16(sum);
        local_sums[local_count++] = sum;
        sum_sq += sum * sum;
    }

    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        sum_sq += __shfl_xor_sync(0xFFFFFFFF, sum_sq, offset);

    __shared__ float warp_sums[32];
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (lane == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0)
    {
        const int num_warps = blockDim.x >> 5;
        float val = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1)
            val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
        if (lane == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float inv_rms = rsqrtf(warp_sums[0] / cols + epsilon);

    int idx = 0;
    for (int i = tid; i < cols; i += stride)
    {
        row_norm_out[i] = float_to_bf16(local_sums[idx++] * inv_rms * gamma[i]);
    }
}

/**
 * @brief Fused residual add + RMSNorm with FP16 I/O
 * Optimized: register-cached sums, warp shuffle reduction.
 */
__global__ void fused_residual_rmsnorm_fp16_kernel(
    const uint16_t *__restrict__ input,
    const uint16_t *__restrict__ residual,
    const float *__restrict__ gamma,
    uint16_t *__restrict__ residual_output,
    uint16_t *__restrict__ norm_output,
    int cols,
    float epsilon)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    const uint16_t *row_input = input + row * cols;
    const uint16_t *row_residual = residual + row * cols;
    uint16_t *row_res_out = residual_output + row * cols;
    uint16_t *row_norm_out = norm_output + row * cols;

    constexpr int kMaxPerThread = 16;
    float local_sums[kMaxPerThread];
    int local_count = 0;

    float sum_sq = 0.0f;
    for (int i = tid; i < cols; i += stride)
    {
        float sum = fp16_to_float(row_input[i]) + fp16_to_float(row_residual[i]);
        row_res_out[i] = float_to_fp16(sum);
        local_sums[local_count++] = sum;
        sum_sq += sum * sum;
    }

    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        sum_sq += __shfl_xor_sync(0xFFFFFFFF, sum_sq, offset);

    __shared__ float warp_sums[32];
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (lane == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0)
    {
        const int num_warps = blockDim.x >> 5;
        float val = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1)
            val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
        if (lane == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float inv_rms = rsqrtf(warp_sums[0] / cols + epsilon);

    int idx = 0;
    for (int i = tid; i < cols; i += stride)
    {
        row_norm_out[i] = float_to_fp16(local_sums[idx++] * inv_rms * gamma[i]);
    }
}

// =========================================================================
// Extern "C" Wrapper Functions
// =========================================================================

/**
 * @brief Reject invalid immutable producer admission before any runtime submit.
 * @param m Positive retained physical row count.
 * @param k Positive original input width.
 * @param stream Exact ordinary stream; native legacy/per-thread sentinels reject.
 * @param rows Optional immutable descriptor; its live count is never host-read.
 */
static void validateCUDAActivationProducer(int m,int k,void* stream,const llaminar2::DeviceRowRange* rows)
{
    if (m <= 0 || k <= 0)
        throw std::invalid_argument("Activation producer requires positive M and K");
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        throw std::invalid_argument("Activation producer requires an explicit non-default stream");
    if (rows && rows->physicalRows() != m)
        throw std::invalid_argument("Counted quantizer row extent differs from physical matrix");
}

extern "C"
{

    // =====================================================================
    // Fused SwiGLU + Blockwise Quantization
    // =====================================================================
    bool cudaOps_fused_swiglu_quantize_blockwise_rows(
        const float *gate,
        const float *up,
        int8_t *A_int8,
        float *scales_A_blockwise,
        int M, int K,
        int device_idx,
        void *stream, const llaminar2::DeviceRowRange* rowRange)
    {

        return cudaOps_fused_swiglu_quantize_blockwise_with_sums_rows(
            gate, up, A_int8, scales_A_blockwise, nullptr,
            M, K, device_idx, stream, rowRange);
    }

    /** @brief Preserve the ordinary producer ABI; no live-count predicate is selected. */
    bool cudaOps_fused_swiglu_quantize_blockwise(
        const float *gate,
        const float *up,
        int8_t *A_int8,
        float *scales_A_blockwise,
        int M, int K,
        int device_idx,
        void *stream)
    {
        return cudaOps_fused_swiglu_quantize_blockwise_rows(gate, up, A_int8, scales_A_blockwise, M, K, device_idx, stream, nullptr);
    }
    bool cudaOps_fused_swiglu_quantize_blockwise_with_sums_rows(
        const float *gate,
        const float *up,
        int8_t *A_int8,
        float *scales_A_blockwise,
        int32_t *sums_A_blockwise,
        int M, int K,
        int device_idx,
        void *stream, const llaminar2::DeviceRowRange* rowRange)
    {
        validateCUDAActivationProducer(M, K, stream, rowRange);
        const auto rowAuthority = rowRange ? *rowRange : llaminar2::DeviceRowRange::fullyActive(M);
        const bool countedRows = rowRange && rowRange->countOwner();

        cudaSetDevice(device_idx);

        // 2D grid: blockIdx.x distributes K-blocks, blockIdx.y distributes rows.
        // For decode (M=1), this ensures all SMs participate instead of just 1.
        constexpr int NUM_WARPS = 4;
        constexpr int BLOCK_SIZE = NUM_WARPS * 32; // 128 threads
        const int num_k_blocks = K / 32;
        // Target enough blocks per row to fill the GPU (~2 waves over all SMs)
        int grid_x = (num_k_blocks + NUM_WARPS - 1) / NUM_WARPS;
        if (grid_x > 256)
            grid_x = 256; // Cap to avoid excessive blocks for prefill

        dim3 grid(grid_x, M);
        dim3 block(BLOCK_SIZE);

        if (countedRows) {
            fused_swiglu_quantize_blockwise_kernel<true><<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
                gate, up, A_int8, scales_A_blockwise, sums_A_blockwise, M, K, rowAuthority);
        } else {
            fused_swiglu_quantize_blockwise_kernel<false><<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
                gate, up, A_int8, scales_A_blockwise, sums_A_blockwise, M, K, rowAuthority);
        }

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr, "[CUDAFusedOps] fused_swiglu_quantize_blockwise launch failed: %s\n",
                cudaGetErrorString(err));
            return false;
        }
        return true;
    }

    /** @brief Preserve the ordinary producer ABI; no live-count predicate is selected. */
    bool cudaOps_fused_swiglu_quantize_blockwise_with_sums(
        const float *gate,
        const float *up,
        int8_t *A_int8,
        float *scales_A_blockwise,
        int32_t *sums_A_blockwise,
        int M, int K,
        int device_idx,
        void *stream)
    {
        return cudaOps_fused_swiglu_quantize_blockwise_with_sums_rows(gate, up, A_int8, scales_A_blockwise, sums_A_blockwise, M, K, device_idx, stream, nullptr);
    }

    // =====================================================================
    // Fused Residual Add + RMSNorm
    // =====================================================================

    bool cudaOps_fused_residual_rmsnorm_fp32(
        const float *input,
        const float *residual,
        const float *gamma,
        float *residual_output,
        float *norm_output,
        int rows, int cols,
        float epsilon,
        int device_idx,
        void *stream,
        const llaminar2::ActivationQ8Target *q8)
    {
        if (!input || !residual || !gamma || !residual_output || !norm_output ||
            rows <= 0 || cols <= 0 || !stream || (q8 && (q8->rows != rows || q8->columns != cols || cols % 32)))
            return false;

        cudaSetDevice(device_idx);

        int threads_per_block = (cols <= 256) ? 256 : 1024;
        int num_blocks = rows;

        if (q8)
            fused_residual_rmsnorm_fp32_kernel<true><<<num_blocks, threads_per_block, 0,
                                                       static_cast<cudaStream_t>(stream)>>>(
                input, residual, gamma, residual_output, norm_output, cols, epsilon, *q8);
        else
            fused_residual_rmsnorm_fp32_kernel<false><<<num_blocks, threads_per_block, 0,
                                                        static_cast<cudaStream_t>(stream)>>>(
                input, residual, gamma, residual_output, norm_output, cols, epsilon, {});

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr, "[CUDAFusedOps] fused_residual_rmsnorm_fp32 launch failed: %s\n",
                    cudaGetErrorString(err));
            return false;
        }
        return true;
    }

    bool cudaOps_fused_residual_rmsnorm_bf16(
        const uint16_t *input,
        const uint16_t *residual,
        const float *gamma,
        uint16_t *residual_output,
        uint16_t *norm_output,
        int rows, int cols,
        float epsilon,
        int device_idx,
        void *stream)
    {
        if (!input || !residual || !gamma || !residual_output || !norm_output ||
            rows <= 0 || cols <= 0 || !stream)
            return false;

        cudaSetDevice(device_idx);

        int threads_per_block = (cols <= 256) ? 256 : 1024;
        int num_blocks = rows;

        fused_residual_rmsnorm_bf16_kernel<<<num_blocks, threads_per_block, 0,
                                             static_cast<cudaStream_t>(stream)>>>(
            input, residual, gamma, residual_output, norm_output, cols, epsilon);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr, "[CUDAFusedOps] fused_residual_rmsnorm_bf16 launch failed: %s\n",
                    cudaGetErrorString(err));
            return false;
        }
        return true;
    }

    bool cudaOps_fused_residual_rmsnorm_fp16(
        const uint16_t *input,
        const uint16_t *residual,
        const float *gamma,
        uint16_t *residual_output,
        uint16_t *norm_output,
        int rows, int cols,
        float epsilon,
        int device_idx,
        void *stream)
    {
        if (!input || !residual || !gamma || !residual_output || !norm_output ||
            rows <= 0 || cols <= 0 || !stream)
            return false;

        cudaSetDevice(device_idx);

        int threads_per_block = (cols <= 256) ? 256 : 1024;
        int num_blocks = rows;

        fused_residual_rmsnorm_fp16_kernel<<<num_blocks, threads_per_block, 0,
                                             static_cast<cudaStream_t>(stream)>>>(
            input, residual, gamma, residual_output, norm_output, cols, epsilon);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr, "[CUDAFusedOps] fused_residual_rmsnorm_fp16 launch failed: %s\n",
                    cudaGetErrorString(err));
            return false;
        }
        return true;
    }

} // extern "C"
