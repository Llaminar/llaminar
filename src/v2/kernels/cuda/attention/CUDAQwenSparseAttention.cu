/**
 * @file CUDAQwenSparseAttention.cu
 * @brief Allocation-free CUDA launch implementation of sparse Qwen4Exp execution.
 *
 * This boundary rejects default streams and surfaces native launch failures.
 * Dynamic shape/state diagnostics remain device-owned inside captured kernels.
 */
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/qwen4exp/QwenSparseQueryRowWork.h"
#include "../../qwen4exp/QwenSparseReplay.h"
#include "CUDAQwenSparseAttention.h"
#include "kernels/qwen4exp/QwenSparseGPU.cuh"
#include "CUDAQwenSparseScreening.cuh"
#include "CUDAQwenSparseFP16Attention.cuh"
#include "CUDAQwenSparseQ81Attention.cuh"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
namespace llaminar2::qwen4exp
{
namespace
{
/** @brief Reject null and special default streams before any graph operation. */
void requireStream(cudaStream_t stream)
{
    if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread)
        throw std::invalid_argument("CUDA Qwen sparse attention requires an exact non-default stream");
}
/** @brief Surface an immediate native launch failure without synchronization. */
void checkLaunch()
{
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA Qwen sparse launch: ") + cudaGetErrorString(status));
}
/** @brief Capture-safe authority lookup for SM80+ Tensor Core support on the active CUDA device. */
bool currentDeviceSupportsSm80()
{
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0)
        return false;
    try
    {
        return llaminar2::cudaHardwareMetadata().at(dev).sm_major >= 8;
    }
    catch (...)
    {
        return false;
    }
}
/** @brief Capture-safe authority lookup for active CUDA device multiprocessor count. */
int currentDeviceSmCount()
{
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0)
        return 0;
    try
    {
        const int sms = llaminar2::cudaHardwareMetadata().at(dev).sm_count;
        return sms > 0 ? sms : 0;
    }
    catch (...)
    {
        return 0;
    }
}
/**
 * @brief One-time per-device cached `cudaSharedmemCarveoutMaxShared` setup for one kernel symbol.
 * @tparam KernelFn Unique kernel function address (distinct static cache per kernel symbol).
 */
template <auto KernelFn>
void ensureMaxSharedCarveout()
{
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0)
        return;
    static std::array<std::atomic<std::uint8_t>, 32> configured{};
    if (dev < static_cast<int>(configured.size()))
    {
        auto &slot = configured[static_cast<std::size_t>(dev)];
        if (slot.load(std::memory_order_relaxed) != 0u)
            return;
        (void)cudaFuncSetAttribute(
            KernelFn,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        slot.store(1u, std::memory_order_relaxed);
    }
    else
    {
        (void)cudaFuncSetAttribute(
            KernelFn,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
    }
}
/** @brief Maximum owned query-head count sharing a single 12-head GQA KV group. */
int maxKvGroupHeads(const QwenSparseAttention &p)
{
    if (p.query_heads <= 0)
        return 0;
    const int gqa = p.gqa_group_size;
    const int firstKv = p.query_head_start / gqa;
    const int lastKv = (p.query_head_start + p.query_heads - 1) / gqa;
    int best = 0;
    for (int g = firstKv; g <= lastKv; ++g)
    {
        const int lo = std::max(0, g * gqa - p.query_head_start);
        const int hi = std::min(p.query_heads, (g + 1) * gqa - p.query_head_start);
        best = std::max(best, hi - lo);
    }
    return best;
}

/** @brief Exact 32-lane binary reduction matching scorePools shuffleDown(16,8,4,2,1) at lane 0. */
__device__ __forceinline__ float cudaReduce32ExactLane0(float v) noexcept
{
    v += __shfl_down_sync(0xffffffffu, v, 16, 32);
    v += __shfl_down_sync(0xffffffffu, v, 8, 32);
    v += __shfl_down_sync(0xffffffffu, v, 4, 32);
    v += __shfl_down_sync(0xffffffffu, v, 2, 32);
    v += __shfl_down_sync(0xffffffffu, v, 1, 32);
    return v;
}
/** @brief Exact 16-lane binary reduction matching shuffleDown(8,4,2,1) at sub-lane 0. */
__device__ __forceinline__ float cudaReduce16ExactLane0(float v) noexcept
{
    v += __shfl_down_sync(0xffffffffu, v, 8, 16);
    v += __shfl_down_sync(0xffffffffu, v, 4, 16);
    v += __shfl_down_sync(0xffffffffu, v, 2, 16);
    v += __shfl_down_sync(0xffffffffu, v, 1, 16);
    return v;
}
/** @brief Exact 8-lane binary reduction matching shuffleDown(4,2,1) at sub-lane 0. */
__device__ __forceinline__ float cudaReduce8ExactLane0(float v) noexcept
{
    v += __shfl_down_sync(0xffffffffu, v, 4, 8);
    v += __shfl_down_sync(0xffffffffu, v, 2, 8);
    v += __shfl_down_sync(0xffffffffu, v, 1, 8);
    return v;
}

/**
 * @brief Multi-row tiled exact FP32 pool scorer (32 rows/CTA, 8-lane exact 4+5+4+1).
 * @details Reuses every 512B pooled index key across 32 rows via SMEM with overlapped
 * float4 prefetch and coalesced global score flushes. Preserves bit-identical FP32
 * arithmetic (`memcmp == 0` vs `scorePools`), exact poison outside live ranked causal
 * ranges, and 0B spills on SM86.
 */
template <int KChunk>
__global__ __launch_bounds__(256, 2) void scorePoolsTiled32(const __grid_constant__ QwenSparseIndexer p)
{
    const auto r = cuda_sparse_detail::indexerReplay(p);
    cuda_sparse_detail::require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row_base = int(blockIdx.y) * 32;
    if (row_base >= r.live_rows)
        return;
    const int max_row = (row_base + 31 < r.live_rows - 1) ? (row_base + 31) : (r.live_rows - 1);
    const int max_blocks = (r.prefix_tokens + max_row + 1) / 4;
    if (max_blocks <= QwenSparseBlocks)
        return;
    const int k_start = int(blockIdx.x) * KChunk;
    if (k_start >= max_blocks)
        return;
    const int k_end = (k_start + KChunk < max_blocks) ? (k_start + KChunk) : max_blocks;

    __shared__ float sK[16][128];
    __shared__ float sQ23[32][2][132];
    __shared__ float sOut[32][17];
    __shared__ int sRowBlocks[32];

    const int tid = int(threadIdx.x);
    const int row_local = tid >> 3;
    const int lane = tid & 7;
    const int row = row_base + row_local;
    const int raw_blocks = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
    const int row_blocks = (raw_blocks > QwenSparseBlocks) ? raw_blocks : 0;
    if (lane == 0)
        sRowBlocks[row_local] = row_blocks;

    float q01[2][16];
    if (row_blocks > 0)
    {
        const float *q_row = p.prepared_query + std::size_t(row) * 512 + lane;
        #pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            const float *qh = q_row + h * 128;
            q01[h][0]  = qh[0];   q01[h][1]  = qh[32];  q01[h][2]  = qh[64];  q01[h][3]  = qh[96];
            q01[h][4]  = qh[16];  q01[h][5]  = qh[48];  q01[h][6]  = qh[80];  q01[h][7]  = qh[112];
            q01[h][8]  = qh[8];   q01[h][9]  = qh[40];  q01[h][10] = qh[72];  q01[h][11] = qh[104];
            q01[h][12] = qh[24];  q01[h][13] = qh[56];  q01[h][14] = qh[88];  q01[h][15] = qh[120];
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            const float *qh = p.prepared_query + std::size_t(row) * 512 + (h + 2) * 128;
            #pragma unroll
            for (int d = lane; d < 128; d += 8)
                sQ23[row_local][h][d] = qh[d];
        }
    }
    else
    {
        #pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            #pragma unroll
            for (int j = 0; j < 16; ++j)
                q01[h][j] = 0.0f;
            #pragma unroll
            for (int d = lane; d < 128; d += 8)
                sQ23[row_local][h][d] = 0.0f;
        }
    }

    const int kp0 = tid >> 5;
    const int kp1 = kp0 + 8;
    const int kc = (tid & 31) * 4;
    const int r_out0 = tid >> 4;
    const int r_out1 = r_out0 + 16;
    const int k_out = tid & 15;

    auto loadTile = [&](int base, float4 &pf0, float4 &pf1) {
        const int b0 = base + kp0;
        const int b1 = base + kp1;
        pf0 = (b0 < k_end) ? *reinterpret_cast<const float4 *>(p.pooled_keys + std::size_t(b0) * 128 + kc)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        pf1 = (b1 < k_end) ? *reinterpret_cast<const float4 *>(p.pooled_keys + std::size_t(b1) * 128 + kc)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };
    auto storeTile = [&](const float4 &pf0, const float4 &pf1) {
        *reinterpret_cast<float4 *>(&sK[kp0][kc]) = pf0;
        *reinterpret_cast<float4 *>(&sK[kp1][kc]) = pf1;
    };
    auto evalPool = [&](int k) {
        const float *kk = &sK[k][lane];
        const float *q2 = &sQ23[row_local][0][lane];
        const float *q3 = &sQ23[row_local][1][lane];
        float a0[4];
        {
            const float k0 = kk[0], k1 = kk[32], k2 = kk[64], k3 = kk[96];
            a0[0] = fmaf(q01[0][3], k3, fmaf(q01[0][2], k2, fmaf(q01[0][1], k1, fmaf(q01[0][0], k0, 0.0f))));
            a0[1] = fmaf(q01[1][3], k3, fmaf(q01[1][2], k2, fmaf(q01[1][1], k1, fmaf(q01[1][0], k0, 0.0f))));
            a0[2] = fmaf(q2[96],    k3, fmaf(q2[64],    k2, fmaf(q2[32],    k1, fmaf(q2[0],     k0, 0.0f))));
            a0[3] = fmaf(q3[96],    k3, fmaf(q3[64],    k2, fmaf(q3[32],    k1, fmaf(q3[0],     k0, 0.0f))));
        }
        {
            const float k0 = kk[16], k1 = kk[48], k2 = kk[80], k3 = kk[112];
            a0[0] += fmaf(q01[0][7], k3, fmaf(q01[0][6], k2, fmaf(q01[0][5], k1, fmaf(q01[0][4], k0, 0.0f))));
            a0[1] += fmaf(q01[1][7], k3, fmaf(q01[1][6], k2, fmaf(q01[1][5], k1, fmaf(q01[1][4], k0, 0.0f))));
            a0[2] += fmaf(q2[112],   k3, fmaf(q2[80],    k2, fmaf(q2[48],    k1, fmaf(q2[16],    k0, 0.0f))));
            a0[3] += fmaf(q3[112],   k3, fmaf(q3[80],    k2, fmaf(q3[48],    k1, fmaf(q3[16],    k0, 0.0f))));
        }
        float a1[4];
        {
            const float k0 = kk[8], k1 = kk[40], k2 = kk[72], k3 = kk[104];
            a1[0] = fmaf(q01[0][11], k3, fmaf(q01[0][10], k2, fmaf(q01[0][9], k1, fmaf(q01[0][8], k0, 0.0f))));
            a1[1] = fmaf(q01[1][11], k3, fmaf(q01[1][10], k2, fmaf(q01[1][9], k1, fmaf(q01[1][8], k0, 0.0f))));
            a1[2] = fmaf(q2[104],    k3, fmaf(q2[72],     k2, fmaf(q2[40],    k1, fmaf(q2[8],     k0, 0.0f))));
            a1[3] = fmaf(q3[104],    k3, fmaf(q3[72],     k2, fmaf(q3[40],    k1, fmaf(q3[8],     k0, 0.0f))));
        }
        {
            const float k0 = kk[24], k1 = kk[56], k2 = kk[88], k3 = kk[120];
            a1[0] += fmaf(q01[0][15], k3, fmaf(q01[0][14], k2, fmaf(q01[0][13], k1, fmaf(q01[0][12], k0, 0.0f))));
            a1[1] += fmaf(q01[1][15], k3, fmaf(q01[1][14], k2, fmaf(q01[1][13], k1, fmaf(q01[1][12], k0, 0.0f))));
            a1[2] += fmaf(q2[120],    k3, fmaf(q2[88],     k2, fmaf(q2[56],     k1, fmaf(q2[24],     k0, 0.0f))));
            a1[3] += fmaf(q3[120],    k3, fmaf(q3[88],     k2, fmaf(q3[56],     k1, fmaf(q3[24],     k0, 0.0f))));
        }
        float b0 = cudaReduce8ExactLane0(a0[0] + a1[0]);
        float b1 = cudaReduce8ExactLane0(a0[1] + a1[1]);
        float b2 = cudaReduce8ExactLane0(a0[2] + a1[2]);
        float b3 = cudaReduce8ExactLane0(a0[3] + a1[3]);
        if (lane == 0)
        {
            float score = 0.0f;
            score += fmaxf(0.0f, b0);
            score += fmaxf(0.0f, b1);
            score += fmaxf(0.0f, b2);
            score += fmaxf(0.0f, b3);
            sOut[row_local][k] = score * 0.08838834764831844055f;
        }
    };

    float4 pf0, pf1;
    loadTile(k_start, pf0, pf1);
    storeTile(pf0, pf1);
    __syncthreads();

    bool all_finite = true;
    #pragma unroll 1
    for (int tile_base = k_start; tile_base < k_end; tile_base += 16)
    {
        const int next_tile = tile_base + 16;
        if (next_tile < k_end)
            loadTile(next_tile, pf0, pf1);
        const int tile_len = (k_end - tile_base < 16) ? (k_end - tile_base) : 16;

        #pragma unroll 1
        for (int k = 0; k < tile_len; ++k)
            evalPool(k);
        __syncthreads();
        const int blk = tile_base + k_out;
        if (k_out < tile_len)
        {
            if (blk < sRowBlocks[r_out0])
            {
                const float sc = sOut[r_out0][k_out];
                all_finite = all_finite && isfinite(sc);
                p.scores[std::size_t(row_base + r_out0) * p.block_capacity + blk] = sc;
            }
            if (blk < sRowBlocks[r_out1])
            {
                const float sc = sOut[r_out1][k_out];
                all_finite = all_finite && isfinite(sc);
                p.scores[std::size_t(row_base + r_out1) * p.block_capacity + blk] = sc;
            }
        }
        if (next_tile < k_end)
        {
            storeTile(pf0, pf1);
            __syncthreads();
        }
    }
    cuda_sparse_detail::require(all_finite);
}

/**
 * @brief Multi-row tiled exact FP32 pool scorer (16 rows/CTA, 16-lane exact 4+5+4+1).
 * @details Reuses every 512B pooled index key across up to 16 live rows (ideal for
 * M=2..33 grouped verifier / medium-M prefill) with 0B spills on SM86.
 */
template <int KChunk>
__global__ __launch_bounds__(256, 2) void scorePoolsTiled16(const __grid_constant__ QwenSparseIndexer p)
{
    const auto r = cuda_sparse_detail::indexerReplay(p);
    cuda_sparse_detail::require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row_base = int(blockIdx.y) * 16;
    if (row_base >= r.live_rows)
        return;
    const int max_row = (row_base + 15 < r.live_rows - 1) ? (row_base + 15) : (r.live_rows - 1);
    const int max_blocks = (r.prefix_tokens + max_row + 1) / 4;
    if (max_blocks <= QwenSparseBlocks)
        return;
    const int k_start = int(blockIdx.x) * KChunk;
    if (k_start >= max_blocks)
        return;
    const int k_end = (k_start + KChunk < max_blocks) ? (k_start + KChunk) : max_blocks;

    __shared__ float sK[16][128];
    __shared__ float sOut[16][17];
    __shared__ int sRowBlocks[16];

    const int tid = int(threadIdx.x);
    const int row_local = tid >> 4;
    const int lane = tid & 15;
    const int row = row_base + row_local;
    const int raw_blocks = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
    const int row_blocks = (raw_blocks > QwenSparseBlocks) ? raw_blocks : 0;
    if (lane == 0)
        sRowBlocks[row_local] = row_blocks;

    float q[4][8];
    if (row_blocks > 0)
    {
        const float *q_row = p.prepared_query + std::size_t(row) * 512 + lane;
        #pragma unroll
        for (int h = 0; h < 4; ++h)
        {
            const float *qh = q_row + h * 128;
            q[h][0] = qh[0];  q[h][1] = qh[32]; q[h][2] = qh[64]; q[h][3] = qh[96];
            q[h][4] = qh[16]; q[h][5] = qh[48]; q[h][6] = qh[80]; q[h][7] = qh[112];
        }
    }
    else
    {
        #pragma unroll
        for (int h = 0; h < 4; ++h)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                q[h][j] = 0.0f;
    }

    const int kp0 = tid >> 5;
    const int kp1 = kp0 + 8;
    const int kc = (tid & 31) * 4;
    const int r_out = tid >> 4;
    const int k_out = tid & 15;

    auto loadTile = [&](int base, float4 &pf0, float4 &pf1) {
        const int b0 = base + kp0;
        const int b1 = base + kp1;
        pf0 = (b0 < k_end) ? *reinterpret_cast<const float4 *>(p.pooled_keys + std::size_t(b0) * 128 + kc)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        pf1 = (b1 < k_end) ? *reinterpret_cast<const float4 *>(p.pooled_keys + std::size_t(b1) * 128 + kc)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };
    auto storeTile = [&](const float4 &pf0, const float4 &pf1) {
        *reinterpret_cast<float4 *>(&sK[kp0][kc]) = pf0;
        *reinterpret_cast<float4 *>(&sK[kp1][kc]) = pf1;
    };

    float4 pf0, pf1;
    loadTile(k_start, pf0, pf1);
    storeTile(pf0, pf1);
    __syncthreads();

    bool all_finite = true;
    for (int tile_base = k_start; tile_base < k_end; tile_base += 16)
    {
        const int next_tile = tile_base + 16;
        if (next_tile < k_end)
            loadTile(next_tile, pf0, pf1);
        const int tile_len = (k_end - tile_base < 16) ? (k_end - tile_base) : 16;

        for (int k = 0; k < tile_len; ++k)
        {
            const float *kk = &sK[k][lane];
            const float k0 = kk[0], k1 = kk[32], k2 = kk[64], k3 = kk[96];
            const float k4 = kk[16], k5 = kk[48], k6 = kk[80], k7 = kk[112];
            float d0 = fmaf(q[0][3], k3, fmaf(q[0][2], k2, fmaf(q[0][1], k1, fmaf(q[0][0], k0, 0.0f))))
                     + fmaf(q[0][7], k7, fmaf(q[0][6], k6, fmaf(q[0][5], k5, fmaf(q[0][4], k4, 0.0f))));
            float d1 = fmaf(q[1][3], k3, fmaf(q[1][2], k2, fmaf(q[1][1], k1, fmaf(q[1][0], k0, 0.0f))))
                     + fmaf(q[1][7], k7, fmaf(q[1][6], k6, fmaf(q[1][5], k5, fmaf(q[1][4], k4, 0.0f))));
            float d2 = fmaf(q[2][3], k3, fmaf(q[2][2], k2, fmaf(q[2][1], k1, fmaf(q[2][0], k0, 0.0f))))
                     + fmaf(q[2][7], k7, fmaf(q[2][6], k6, fmaf(q[2][5], k5, fmaf(q[2][4], k4, 0.0f))));
            float d3 = fmaf(q[3][3], k3, fmaf(q[3][2], k2, fmaf(q[3][1], k1, fmaf(q[3][0], k0, 0.0f))))
                     + fmaf(q[3][7], k7, fmaf(q[3][6], k6, fmaf(q[3][5], k5, fmaf(q[3][4], k4, 0.0f))));
            d0 = cudaReduce16ExactLane0(d0);
            d1 = cudaReduce16ExactLane0(d1);
            d2 = cudaReduce16ExactLane0(d2);
            d3 = cudaReduce16ExactLane0(d3);
            if (lane == 0)
            {
                float score = 0.0f;
                score += fmaxf(0.0f, d0);
                score += fmaxf(0.0f, d1);
                score += fmaxf(0.0f, d2);
                score += fmaxf(0.0f, d3);
                sOut[row_local][k] = score * 0.08838834764831844055f;
            }
        }
        __syncthreads();
        const int blk = tile_base + k_out;
        if (k_out < tile_len && blk < sRowBlocks[r_out])
        {
            const float sc = sOut[r_out][k_out];
            all_finite = all_finite && isfinite(sc);
            p.scores[std::size_t(row_base + r_out) * p.block_capacity + blk] = sc;
        }
        if (next_tile < k_end)
        {
            storeTile(pf0, pf1);
            __syncthreads();
        }
    }
    cuda_sparse_detail::require(all_finite);
}

/**
 * @brief Persistent Q-in-register exact FP32 pool scorer for single-row long context.
 * @details Loads the single row's 4x128 prepared_query ONCE into 16 registers per thread and
 * streams KChunk pools per CTA (8 pools/step across 256 threads) with coalesced SMEM flush.
 */
template <int KChunk>
__global__ __launch_bounds__(256, 4) void scorePoolsSingleRow(const __grid_constant__ QwenSparseIndexer p)
{
    const auto r = cuda_sparse_detail::indexerReplay(p);
    cuda_sparse_detail::require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row = p.terminal_row_only ? (r.live_rows - 1) : 0;
    const int blocks = (r.prefix_tokens + row + 1) / 4;
    if (blocks <= QwenSparseBlocks)
        return;
    const int k_start = int(blockIdx.x) * KChunk;
    if (k_start >= blocks)
        return;
    const int k_end = (k_start + KChunk < blocks) ? (k_start + KChunk) : blocks;

    const int tid = int(threadIdx.x);
    const int subgroup = tid >> 5;
    const int lane = tid & 31;
    const float *q_base = p.prepared_query + std::size_t(row) * 512 + lane;
    const float q00 = q_base[0],   q01 = q_base[32],  q02 = q_base[64],  q03 = q_base[96];
    const float q10 = q_base[128], q11 = q_base[160], q12 = q_base[192], q13 = q_base[224];
    const float q20 = q_base[256], q21 = q_base[288], q22 = q_base[320], q23 = q_base[352];
    const float q30 = q_base[384], q31 = q_base[416], q32 = q_base[448], q33 = q_base[480];

    __shared__ float sOut[KChunk];
    bool all_finite = true;
    for (int off = 0; off < KChunk; off += 8)
    {
        const int blk = k_start + off + subgroup;
        if (blk < k_end)
        {
            const float *k_ptr = p.pooled_keys + std::size_t(blk) * 128 + lane;
            const float k0 = k_ptr[0], k1 = k_ptr[32], k2 = k_ptr[64], k3 = k_ptr[96];
            float v0 = fmaf(q03, k3, fmaf(q02, k2, fmaf(q01, k1, fmaf(q00, k0, 0.0f))));
            float v1 = fmaf(q13, k3, fmaf(q12, k2, fmaf(q11, k1, fmaf(q10, k0, 0.0f))));
            float v2 = fmaf(q23, k3, fmaf(q22, k2, fmaf(q21, k1, fmaf(q20, k0, 0.0f))));
            float v3 = fmaf(q33, k3, fmaf(q32, k2, fmaf(q31, k1, fmaf(q30, k0, 0.0f))));
            v0 = cudaReduce32ExactLane0(v0);
            v1 = cudaReduce32ExactLane0(v1);
            v2 = cudaReduce32ExactLane0(v2);
            v3 = cudaReduce32ExactLane0(v3);
            if (lane == 0)
            {
                float score = 0.0f;
                score += fmaxf(0.0f, v0);
                score += fmaxf(0.0f, v1);
                score += fmaxf(0.0f, v2);
                score += fmaxf(0.0f, v3);
                score *= 0.08838834764831844055f;
                all_finite = all_finite && isfinite(score);
                sOut[off + subgroup] = score;
            }
        }
    }
    cuda_sparse_detail::require(all_finite);
    __syncthreads();
    const int n_out = k_end - k_start;
    if (tid < n_out)
        p.scores[std::size_t(row) * p.block_capacity + (k_start + tid)] = sOut[tid];
}

/**
 * @brief Single-launch fused ProvenNoRanking (`v <= 2051`) pool preparation + identity selection.
 * @details First `pool_blocks` CTAs execute `preparePoolBlock` (bit-exact with `preparePools`,
 * including Q8 sidecar emission when `p.pooled_keys_q8 != nullptr`); remaining `select_rows`
 * CTAs write identity selection (`output[t] = t`, `selected_count = visible`) with 512 B SMEM.
 */
__global__ __launch_bounds__(128, 4) void preparePoolsAndNoRankingSelect(
    const __grid_constant__ QwenSparseIndexer p)
{
    const int pool_blocks = (p.row_capacity + 6) / 4;
    const int physical_block = int(blockIdx.x);
    __shared__ float shared[128];
    if (physical_block < pool_blocks)
    {
        cuda_sparse_detail::preparePoolBlock(p, physical_block, shared);
        return;
    }
    const auto r = cuda_sparse_detail::indexerReplay(p);
    cuda_sparse_detail::require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    const int tid = int(threadIdx.x);
    const int row = p.terminal_row_only ? (r.live_rows - 1) : (physical_block - pool_blocks);
    if (row < 0 || row >= p.row_capacity)
        return;
    if (row >= r.live_rows)
    {
        if (tid == 0)
        {
            p.selected_count[row] = 0;
            if (p.selection_observations)
                p.selection_observations[row] = {0, 0, 0, 0};
        }
        return;
    }
    const int visible = r.prefix_tokens + row + 1;
    cuda_sparse_detail::require(visible <= QwenSparseSelected);
    auto *output = p.selected + std::size_t(row) * QwenSparseSelected;
    for (int token = tid; token < visible; token += 128)
        output[token] = token;
    if (tid == 0)
    {
        p.selected_count[row] = visible;
        if (p.selection_observations)
            p.selection_observations[row] = {0, 0, 0, 0};
    }
}

/**
 * @brief Adaptive tail-wave `splitK`-part reducer paired with `selectedAttention{FP16,Q81}PrefillFA2Sparse1RowTC<true>`.
 * @details Exits immediately when `r.prefix_tokens < 1024` (where the producer already wrote direct outputs
 * without splitting); otherwise folds the `splitK` (`2..4`) split partitions for tail rows
 * `fullRows..row_capacity-1` in exact ascending FP32 FMA order with optional `Q8_1` inverse Hadamard,
 * optional sigmoid gating, and exact observations.
 */
template <bool IsQ81 = false>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ >= 1200)
__global__ __launch_bounds__(256, 2)
#else
__global__ __launch_bounds__(256, 4)
#endif
void reduceAttentionPartitionsSparseTail(
    const __grid_constant__ QwenSparseAttention p, int fullRows, int splitK)
{
    const auto r = cuda_sparse_detail::replay(p.replay, p.row_capacity, p.token_capacity);
    if (p.terminal_row_only || r.prefix_tokens < 1024)
        return;
    const int row = fullRows + int(blockIdx.x);
    const int head = int(blockIdx.y), d = int(threadIdx.x);
    if (row < 0 || row >= p.row_capacity)
        return;
    if (row >= r.live_rows)
    {
        if (d == 0 && p.observations)
            p.observations[row * p.query_heads + head] = {};
        return;
    }
    const auto *parts = p.gpu_partials + (std::size_t(row) * p.query_heads + head) * 8;
    float *output = p.output + (std::size_t(row) * p.query_heads + head) * 256;
    __shared__ float scales[8];
    __shared__ float denominator;
    __shared__ float rotated_values[IsQ81 ? 256 : 1];
    if (d == 0)
    {
        float maximum = -INFINITY;
        for (int part = 0; part < splitK; ++part)
            maximum = fmaxf(maximum, parts[part].maximum);
        float sum = 0.0f;
        for (int part = 0; part < splitK; ++part)
        {
            const float pd = parts[part].denominator;
            scales[part] = (pd == 0.0f) ? 0.0f : expf(parts[part].maximum - maximum);
            sum = fmaf(pd, scales[part], sum);
        }
        cuda_sparse_detail::require(isfinite(sum) && sum > 0.0f);
        denominator = sum;
        if (p.observations)
        {
            QwenSparseAttentionObservation obs{};
            for (int part = 0; part < splitK; ++part)
            {
                obs.key_elements += parts[part].key_elements;
                obs.value_elements += parts[part].value_elements;
            }
            obs.selected_tokens = static_cast<std::uint32_t>(p.selected_count[row]);
            p.observations[row * p.query_heads + head] = obs;
        }
    }
    __syncthreads();
    float numerator = 0.0f;
    for (int part = 0; part < splitK; ++part)
    {
        const float pd = parts[part].denominator;
        const float w = (pd == 0.0f) ? 0.0f : parts[part].weighted[d];
        numerator = fmaf(w, scales[part], numerator);
    }
    float result = numerator / denominator;
    if constexpr (IsQ81)
    {
        if (p.kv.values.q81_hadamard_basis != kv_hadamard::KVHadamardBasis::None)
            result = kv_hadamard::applyInverseHadamardBlockCoop(
                result, rotated_values, d, 256, p.kv.values.q81_hadamard_basis, p.kv.values.q81_hadamard_rotary_dim);
    }
    if (p.gate)
        result *= 1.0f / (1.0f + expf(-p.gate[(std::size_t(row) * p.query_heads + head) * 256 + d]));
    output[d] = result;
}

/** @brief Validate native FP16 tiled attention alignment and bank contracts before capture/launch. */
void validateFP16TiledInputs(const QwenSparseAttention &p, const char *context)
{
    if (p.arithmetic != QwenSparseAttentionArithmetic::TileFP16WithFP32Totals &&
        p.arithmetic != QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33)
        throw std::invalid_argument(std::string(context) + " requires a sealed FP16 arithmetic program");
    validateQwenSparseAttention(p);
    if (!p.gpu_partials || p.kv.keys.codec != TensorType::FP16 || p.kv.values.codec != TensorType::FP16)
        throw std::invalid_argument(std::string(context) + " requires native FP16 KV and admitted scratch");
    for (const auto *bank : {&p.kv.keys, &p.kv.values})
        if (reinterpret_cast<std::uintptr_t>(bank->data) % 16 ||
            bank->token_stride_bytes % 16 || bank->head_stride_bytes % 16)
            throw std::invalid_argument(std::string(context) + " requires 16-byte aligned native bank rows");
    if (p.kv.key_policy.transformsOnRead() && p.kv.key_rotary_dim != 64)
        throw std::invalid_argument(std::string(context) + " requires the explicit 64-coordinate pre-RoPE policy");
    if (p.terminal_row_only && p.kv.key_policy.transformsOnRead())
        throw std::invalid_argument(std::string(context) + " terminal_row_only requires post-RoPE FP16 KV");
}

/** @brief Shared dispatcher for FP16 tiled attention producer (G4/G6/G12 KV-sharing, bit-identical). */
void launchFP16TilesOnly(
    const QwenSparseAttention &p,
    const std::uint16_t *spec_ancestor_mask,
    bool skip_proven_sparse,
    cudaStream_t stream)
{
    const int tile_rows = p.terminal_row_only ? 1 : p.row_capacity;
    const int maxGroup = maxKvGroupHeads(p);
    const auto launchGroup = [&]<bool Transform, int Parts, bool TreeMask, int GroupHeads>() {
        constexpr int Threads = GroupHeads * 32;
        if constexpr (Parts == 33 && !Transform && GroupHeads == 6)
        {
            ensureMaxSharedCarveout<cuda_sparse_detail::selectedAttentionFP16Tiles<Transform, Parts, TreeMask, GroupHeads>>();
        }
        const dim3 grid(
            tile_rows,
            qsaHeadSlotGridY(p.query_head_start, p.query_heads, p.gqa_group_size, GroupHeads),
            Parts);
        cuda_sparse_detail::selectedAttentionFP16Tiles<Transform, Parts, TreeMask, GroupHeads>
            <<<grid, Threads, 0, stream>>>(p, spec_ancestor_mask, skip_proven_sparse);
        checkLaunch();
    };
    const bool transform = p.kv.key_policy.transformsOnRead();
    const bool tree = (spec_ancestor_mask != nullptr);
    if (p.arithmetic == QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33)
    {
        if (!transform && !detail::isRotated(p.kv.values) && p.query_heads > 0 && currentDeviceSupportsSm80())
        {
            const int firstKvGroup = p.query_head_start / p.gqa_group_size;
            const int lastKvGroup = (p.query_head_start + p.query_heads - 1) / p.gqa_group_size;
            const int kvGroups = lastKvGroup - firstKvGroup + 1;
            const dim3 grid(tile_rows, kvGroups, 33);
            if (tree)
            {
                ensureMaxSharedCarveout<cuda_sparse_detail::selectedAttentionFP16TilesTC33_8W_WIDE<true>>();
                cuda_sparse_detail::selectedAttentionFP16TilesTC33_8W_WIDE<true>
                    <<<grid, 256, 0, stream>>>(p, spec_ancestor_mask, skip_proven_sparse);
            }
            else
            {
                ensureMaxSharedCarveout<cuda_sparse_detail::selectedAttentionFP16TilesTC33_8W_WIDE<false>>();
                cuda_sparse_detail::selectedAttentionFP16TilesTC33_8W_WIDE<false>
                    <<<grid, 256, 0, stream>>>(p, spec_ancestor_mask, skip_proven_sparse);
            }
            checkLaunch();
            return;
        }
        // Fallback for pre-RoPE transform or < SM80 devices:
        // At M=1 (tile_rows == 1), G=6 launches 66 CTAs (vs 33 for G=12) to fill SM86's 82 SMs;
        // at M >= 2 (grouped verifier), G=12 saturates all SMs with 2x fewer KV reads and 0 diff bits.
        if (transform)
        {
            if (tree) launchGroup.template operator()<true, 33, true, 6>();
            else launchGroup.template operator()<true, 33, false, 6>();
        }
        else if (maxGroup > 6 && tile_rows >= 2)
        {
            if (tree) launchGroup.template operator()<false, 33, true, 12>();
            else launchGroup.template operator()<false, 33, false, 12>();
        }
        else
        {
            if (tree) launchGroup.template operator()<false, 33, true, 6>();
            else launchGroup.template operator()<false, 33, false, 6>();
        }
    }
    else
    {
        // Parts=8 serves L2-resident short contexts (prefix < 2051) at 4 CTAs/SM (REG<=107);
        // proven-sparse long-context prefill (prefix >= 2051) runs on selectedAttentionFP16PrefillFA2Sparse1RowTC.
        if (transform)
        {
            if (tree) launchGroup.template operator()<true, 8, true, 4>();
            else launchGroup.template operator()<true, 8, false, 4>();
        }
        else
        {
            if (tree) launchGroup.template operator()<false, 8, true, 4>();
            else launchGroup.template operator()<false, 8, false, 4>();
        }
    }
}
} // namespace

void cudaQwenSparseIndexerProvenNoRankingFused(const QwenSparseIndexer &p, cudaStream_t stream)
{
    requireStream(stream);
    validateQwenSparseIndexer(p);
    if (p.query_demand != QwenSparseQueryDemand::ProvenNoRanking)
        throw std::invalid_argument("cudaQwenSparseIndexerProvenNoRankingFused requires ProvenNoRanking");
    const auto preparation = qwenSparsePreparationGrid(p.row_capacity);
    const int select_rows = p.terminal_row_only ? 1 : p.row_capacity;
    preparePoolsAndNoRankingSelect<<<preparation.pool_blocks + select_rows, 128, 0, stream>>>(p);
    checkLaunch();
}

void cudaQwenSparseIndexer(const QwenSparseIndexer &p, cudaStream_t stream)
{
    requireStream(stream);
    validateQwenSparseIndexer(p);
    const auto preparation = qwenSparsePreparationGrid(p.row_capacity);
    if (p.query_demand == QwenSparseQueryDemand::ProvenNoRanking)
    {
        // Required pool history remains live; no query CTA or score dispatch exists.
        cuda_sparse_detail::preparePools<<<preparation.pool_blocks, 128, 0, stream>>>(p);
        checkLaunch();
        cudaQwenSparseSelectPools(p, stream);
        return;
    }
    const auto queryWork = qwenSparseIndexerQueryWork(p).repeatEachRow(4);
    // Prefill screening path (M > 16, pooled_keys_q8 + query_q8_meta active): fuse
    // preparePools + prepareQueries + prepareQueryQ8Kernel into ONE launch per QSA layer
    // (-24 native graph nodes across 12 QSA layers, 0-ULP bit-identical).
    const bool use_fused_prefill_prep_q8 =
        !p.terminal_row_only &&
        p.pooled_keys_q8 != nullptr &&
        p.query_q8_meta != nullptr &&
        p.block_capacity > QwenSparseBlocks &&
        p.row_capacity > 16;
    if (use_fused_prefill_prep_q8)
    {
        constexpr int KChunk = 256;
        const int select_rows = p.row_capacity;
        const int fused_blocks = preparation.pool_blocks + select_rows;
        const dim3 grid((select_rows + 31) / 32, (p.block_capacity + KChunk - 1) / KChunk);
        if (currentDeviceSupportsSm80())
        {
            if (p.query_demand == QwenSparseQueryDemand::RankingOnly)
                cuda_sparse_detail::preparePoolsAndQueriesFusedQ8Kernel<true, 2, true><<<fused_blocks, 128, 0, stream>>>(p, queryWork);
            else
                cuda_sparse_detail::preparePoolsAndQueriesFusedQ8Kernel<false, 2, true><<<fused_blocks, 128, 0, stream>>>(p, queryWork);
            checkLaunch();
            ensureMaxSharedCarveout<cuda_sparse_detail::screenPools2QImma32x64BF16_PrePack<KChunk>>();
            cuda_sparse_detail::screenPools2QImma32x64BF16_PrePack<KChunk><<<grid, 256, 0, stream>>>(p);
            checkLaunch();
        }
        else
        {
            if (p.query_demand == QwenSparseQueryDemand::RankingOnly)
                cuda_sparse_detail::preparePoolsAndQueriesFusedQ8Kernel<true, 0, false><<<fused_blocks, 128, 0, stream>>>(p, queryWork);
            else
                cuda_sparse_detail::preparePoolsAndQueriesFusedQ8Kernel<false, 0, false><<<fused_blocks, 128, 0, stream>>>(p, queryWork);
            checkLaunch();
            cuda_sparse_detail::screenPoolsQ8Imma32x64BF16<KChunk><<<grid, 256, 0, stream>>>(p);
            checkLaunch();
        }
        ensureMaxSharedCarveout<cuda_sparse_detail::refineAndSelectSingleCTAKernel>();
        cuda_sparse_detail::refineAndSelectSingleCTAKernel<<<select_rows, 256, 0, stream>>>(p);
        checkLaunch();
        return;
    }
    // Geometry is immutable before capture: grouped decode retains one fused
    // dispatch; prefill retains its independently scheduled original programs.
    if (!p.terminal_row_only && preparation.program == QwenSparsePreparationProgram::FusedGrouped)
    {
        if (p.query_demand == QwenSparseQueryDemand::RankingOnly)
            cuda_sparse_detail::preparePoolsAndQueries<true><<<preparation.total_blocks, 128, 0, stream>>>(p, queryWork);
        else
            cuda_sparse_detail::preparePoolsAndQueries<false><<<preparation.total_blocks, 128, 0, stream>>>(p, queryWork);
        checkLaunch();
    }
    else
    {
        cuda_sparse_detail::preparePools<<<preparation.pool_blocks, 128, 0, stream>>>(p);
        checkLaunch();
        const int query_blocks = p.terminal_row_only ? QwenSparseIndexHeads : preparation.query_blocks;
        if (p.query_demand == QwenSparseQueryDemand::RankingOnly)
            cuda_sparse_detail::prepareQueries<true><<<query_blocks, 128, 0, stream>>>(p, queryWork);
        else
            cuda_sparse_detail::prepareQueries<false><<<query_blocks, 128, 0, stream>>>(p, queryWork);
        checkLaunch();
    }
    if (p.pooled_keys_q8 != nullptr && p.query_q8_meta != nullptr && p.block_capacity > QwenSparseBlocks)
    {
        const int select_rows = p.terminal_row_only ? 1 : p.row_capacity;
        auto resolveDecodeMode = [&](int rows) noexcept -> QwenSparseDecodeScreenMode {
            if (p.decode_screen_mode != QwenSparseDecodeScreenMode::Auto)
                return p.decode_screen_mode;
            // Track 76 RTX 3090 (sm_86) decode dispatch: FP32 Q x K8 (e_q == 0) through M <= 5,
            // 2-Slice Q8 IMMA m16n8k32 for M = 6..16.
            return (rows <= 5) ? QwenSparseDecodeScreenMode::FP32 : QwenSparseDecodeScreenMode::TwoSlice;
        };
        auto launchDecodeScreen = [&]<bool ClearMultiHist>(QwenSparseDecodeScreenMode mode) {
            switch (mode)
            {
            case QwenSparseDecodeScreenMode::FP32:
                cuda_sparse_detail::prepareQueryQ8Kernel<ClearMultiHist, 1><<<select_rows, 128, 0, stream>>>(p);
                checkLaunch();
                if (p.terminal_row_only || p.row_capacity == 1)
                {
                    const int grid_x = (p.block_capacity + 63) / 64;
                    cuda_sparse_detail::screenPoolsFP32SingleRow256<<<grid_x, 256, 0, stream>>>(p);
                }
                else
                {
                    constexpr int KChunk = 64;
                    const dim3 grid((p.row_capacity + 7) / 8, (p.block_capacity + KChunk - 1) / KChunk);
                    cuda_sparse_detail::screenPoolsFP32Tiled8x32<KChunk><<<grid, 256, 0, stream>>>(p);
                }
                checkLaunch();
                break;
            case QwenSparseDecodeScreenMode::TwoSlice:
            {
                cuda_sparse_detail::prepareQueryQ8Kernel<ClearMultiHist, 2><<<select_rows, 128, 0, stream>>>(p);
                checkLaunch();
                if (p.block_capacity >= 8192)
                {
                    constexpr int KChunk = 256;
                    const dim3 grid((select_rows + 15) / 16, (p.block_capacity + KChunk - 1) / KChunk);
                    cuda_sparse_detail::screenPools2QImma16x64BF16<KChunk><<<grid, 256, 0, stream>>>(p);
                }
                else
                {
                    constexpr int KChunk = 64;
                    const dim3 grid((select_rows + 15) / 16, (p.block_capacity + KChunk - 1) / KChunk);
                    cuda_sparse_detail::screenPools2QImma16x64BF16<KChunk><<<grid, 256, 0, stream>>>(p);
                }
                checkLaunch();
                break;
            }
            case QwenSparseDecodeScreenMode::OneSlice:
                cuda_sparse_detail::prepareQueryQ8Kernel<ClearMultiHist, 0><<<select_rows, 128, 0, stream>>>(p);
                checkLaunch();
                if (p.terminal_row_only || p.row_capacity == 1)
                {
                    const int grid_x = (p.block_capacity + 63) / 64;
                    cuda_sparse_detail::screenPools1QSingleRow256BF16<<<grid_x, 256, 0, stream>>>(p);
                }
                else
                {
                    constexpr int KChunk = 128;
                    const dim3 grid((p.row_capacity + 15) / 16, (p.block_capacity + KChunk - 1) / KChunk);
                    cuda_sparse_detail::screenPools1QTiled16x16BF16<KChunk><<<grid, 256, 0, stream>>>(p);
                }
                checkLaunch();
                break;
            case QwenSparseDecodeScreenMode::Auto:
                break;
            }
        };

        const bool use_multi_cta = (select_rows <= 16) && (p.block_capacity >= 2048);
        if (use_multi_cta)
        {
            // Decode / grouped MTP (M <= 16, block_capacity >= 2048): Track 76 zero-query-error
            // directed-BF16 Joint-16 screening + dual 992-bin (t_L, t_H) DefIn + P-way 16-lane refine.
            const auto mode = resolveDecodeMode(select_rows);
            const bool fused_m1_hist =
                (mode == QwenSparseDecodeScreenMode::FP32) && (p.terminal_row_only || p.row_capacity == 1);
            const int P = (select_rows >= 12)
                ? std::min(8, p.block_capacity / 1024)
                : std::min(16, p.block_capacity / 1024);
            const int slice_cap = (p.block_capacity / P) & ~1;
            if (fused_m1_hist)
            {
                cuda_sparse_detail::prepareQueryQ8Kernel<true, 1><<<select_rows, 128, 0, stream>>>(p);
                checkLaunch();
                constexpr int KChunk = 128;
                const int grid_x = (p.block_capacity + KChunk - 1) / KChunk;
                cuda_sparse_detail::screenPoolsFP32SingleRow256FusedHist<KChunk><<<grid_x, 256, 0, stream>>>(p);
                checkLaunch();
            }
            else
            {
                launchDecodeScreen.template operator()<true>(mode);
                cuda_sparse_detail::histBF16Dual992MultiCTAKernel<<<dim3(P, select_rows), 256, 0, stream>>>(p, P, slice_cap);
                checkLaunch();
            }
            cuda_sparse_detail::refineSliceMultiCTAKernel<<<dim3(P, select_rows), 256, 0, stream>>>(p, P, slice_cap);
            checkLaunch();
            cuda_sparse_detail::mergeSlicesMultiCTAKernel<<<select_rows, 256, 0, stream>>>(p, P, slice_cap);
            checkLaunch();
        }
        else if (select_rows <= 16)
        {
            // Small-context decode (M <= 16, 512 < block_capacity < 2048): Track 76 screening + fused 1-CTA refine.
            launchDecodeScreen.template operator()<false>(resolveDecodeMode(select_rows));
            cuda_sparse_detail::refineAndSelectSingleCTAKernel<<<select_rows, 256, 0, stream>>>(p);
            checkLaunch();
        }
        else
        {
            // Prefill (M > 16): on SM80+, pre-packed 2-Slice IMMA m16n8k32 BF16 screening slashes
            // ambiguous pools reaching refineAndSelectSingleCTAKernel while remaining strictly 0-ULP.
            constexpr int KChunk = 256;
            const dim3 grid((select_rows + 31) / 32, (p.block_capacity + KChunk - 1) / KChunk);
            if (currentDeviceSupportsSm80())
            {
                cuda_sparse_detail::prepareQueryQ8Kernel<false, 2, true><<<select_rows, 128, 0, stream>>>(p);
                checkLaunch();
                ensureMaxSharedCarveout<cuda_sparse_detail::screenPools2QImma32x64BF16_PrePack<KChunk>>();
                cuda_sparse_detail::screenPools2QImma32x64BF16_PrePack<KChunk><<<grid, 256, 0, stream>>>(p);
                checkLaunch();
            }
            else
            {
                cuda_sparse_detail::prepareQueryQ8Kernel<false, 0><<<select_rows, 128, 0, stream>>>(p);
                checkLaunch();
                cuda_sparse_detail::screenPoolsQ8Imma32x64BF16<KChunk><<<grid, 256, 0, stream>>>(p);
                checkLaunch();
            }
            ensureMaxSharedCarveout<cuda_sparse_detail::refineAndSelectSingleCTAKernel>();
            cuda_sparse_detail::refineAndSelectSingleCTAKernel<<<select_rows, 256, 0, stream>>>(p);
            checkLaunch();
        }
        return;
    }
    const int score_rows = p.terminal_row_only ? 1 : p.row_capacity;
    const bool aligned_k = (reinterpret_cast<std::uintptr_t>(p.pooled_keys) % 16 == 0);
    if (!p.terminal_row_only && p.row_capacity > 33 && aligned_k)
    {
        constexpr int KChunk = 128;
        const dim3 grid((p.block_capacity + KChunk - 1) / KChunk, (p.row_capacity + 31) / 32);
        scorePoolsTiled32<KChunk><<<grid, 256, 0, stream>>>(p);
    }
    else if (!p.terminal_row_only && p.row_capacity >= 2 && p.block_capacity >= 4096 && aligned_k)
    {
        constexpr int KChunk = 128;
        const dim3 grid((p.block_capacity + KChunk - 1) / KChunk, (p.row_capacity + 15) / 16);
        scorePoolsTiled16<KChunk><<<grid, 256, 0, stream>>>(p);
    }
    else if ((p.terminal_row_only || p.row_capacity == 1) && p.block_capacity >= 4096)
    {
        constexpr int KChunk = 64;
        const dim3 grid((p.block_capacity + KChunk - 1) / KChunk, 1);
        scorePoolsSingleRow<KChunk><<<grid, 256, 0, stream>>>(p);
    }
    else
    {
        cuda_sparse_detail::scorePools<<<dim3((p.block_capacity + 7) / 8, score_rows), 256, 0, stream>>>(p);
    }
    checkLaunch();
    cudaQwenSparseSelectPools(p, stream);
}

void cudaQwenSparseSelectPools(const QwenSparseIndexer &p, cudaStream_t stream)
{
    requireStream(stream);
    validateQwenSparseSelection(p);
    const int select_rows = p.terminal_row_only ? 1 : p.row_capacity;
    switch (p.pool_selection)
    {
    case QwenSparsePoolSelection::Installed:
        if (p.terminal_row_only || p.row_capacity <= attention::kMaxGroupedVerifierAttentionRows)
            cuda_sparse_detail::selectPoolsWide<<<select_rows, 256, 0, stream>>>(p);
        else cuda_sparse_detail::selectPools<<<(p.row_capacity + 7) / 8, 256, 0, stream>>>(p);
        break;
    case QwenSparsePoolSelection::Bounded256_512:
        cuda_sparse_detail::selectPoolsBounded<256, 512><<<select_rows, 256, 0, stream>>>(p); break;
    case QwenSparsePoolSelection::Bounded512_512:
        cuda_sparse_detail::selectPoolsBounded<512, 512><<<select_rows, 256, 0, stream>>>(p); break;
    case QwenSparsePoolSelection::Bounded1024_1024:
        cuda_sparse_detail::selectPoolsBounded<1024, 1024><<<select_rows, 256, 0, stream>>>(p); break;
    default: throw std::invalid_argument("QSA selection policy is unknown");
    }
    checkLaunch();
}

void cudaQwenSparseAttention(const QwenSparseAttention &p, cudaStream_t stream)
{
    requireStream(stream);
    validateQwenSparseAttentionArithmetic(p.arithmetic, DeviceType::CUDA);
    if (p.arithmetic == QwenSparseAttentionArithmetic::TileFP16WithFP32Totals ||
        p.arithmetic == QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33)
    {
        cudaQwenSparseFP16Attention(p, stream);
        return;
    }
    if (p.terminal_row_only)
        throw std::invalid_argument("CUDA Qwen sparse terminal_row_only requires native FP16 tiled attention");
    validateQwenSparseAttention(p);
    if (!p.gpu_partials) throw std::invalid_argument("CUDA Qwen sparse attention requires admitted fixed-partition scratch");
    if (detail::isRotated(p.kv.keys))
    {
        cuda_sparse_detail::rotateQueries<<<dim3(p.row_capacity, p.query_heads), 256, 0, stream>>>(p);
        checkLaunch();
    }
    cuda_sparse_detail::dispatchAttention(p.kv, [&]<TensorType Key, TensorType Value>() {
        if constexpr (Key == TensorType::Q8_1 && Value == TensorType::Q8_1)
        {
            const bool alignedQ81 =
                (reinterpret_cast<std::uintptr_t>(p.kv.keys.data) % alignof(Q8_1Block) == 0) &&
                (p.kv.keys.token_stride_bytes % alignof(Q8_1Block) == 0) &&
                (p.kv.keys.head_stride_bytes % alignof(Q8_1Block) == 0) &&
                (reinterpret_cast<std::uintptr_t>(p.kv.values.data) % alignof(Q8_1Block) == 0) &&
                (p.kv.values.token_stride_bytes % alignof(Q8_1Block) == 0) &&
                (p.kv.values.head_stride_bytes % alignof(Q8_1Block) == 0);
            const bool transforms = p.kv.key_policy.transformsOnRead();
            const bool supportedTransform = !transforms ||
                (p.kv.key_rotary_dim == 64 &&
                 (p.kv.key_rotary_source == QwenSparseRotarySource::CanonicalEngineTheta ||
                  p.kv.key_rotary_source == QwenSparseRotarySource::TablePlanes));
            if (alignedQ81 && !transforms && !detail::isRotated(p.kv.values) &&
                p.row_capacity > 16 && !p.terminal_row_only && p.query_heads > 0 &&
                currentDeviceSupportsSm80())
            {
                const int firstKvGroup = p.query_head_start / p.gqa_group_size;
                const int lastKvGroup = (p.query_head_start + p.query_heads - 1) / p.gqa_group_size;
                const int numKvGroups = lastKvGroup - firstKvGroup + 1;
                const int smCount = currentDeviceSmCount();
                const int fullWave = 2 * smCount;
                const int totalCtas = numKvGroups * p.row_capacity;
                const int tailCtas = (fullWave > 0) ? (totalCtas % fullWave) : 0;
                int splitK = 1;
                if (fullWave > 0 && tailCtas > 0 && (tailCtas % numKvGroups) == 0)
                {
                    if (tailCtas * 4 <= fullWave)
                        splitK = 4;
                    else if (tailCtas * 2 <= fullWave)
                        splitK = 2;
                    else if (tailCtas * 3 <= 2 * fullWave)
                        splitK = 3;
                }
                const int tailRows = (splitK > 1) ? (tailCtas / numKvGroups) : 0;
                const int fullRows = p.row_capacity - tailRows;
                const int gridY = (splitK > 1) ? (fullRows + tailRows * splitK) : p.row_capacity;
                ensureMaxSharedCarveout<cuda_sparse_detail::selectedAttentionQ81PrefillFA2Sparse1RowTC<true>>();
                cuda_sparse_detail::selectedAttentionQ81PrefillFA2Sparse1RowTC<true>
                    <<<dim3(numKvGroups, gridY, 1), 256, 0, stream>>>(p, fullRows, splitK);
                checkLaunch();
                if (splitK > 1)
                {
                    reduceAttentionPartitionsSparseTail<true>
                        <<<dim3(tailRows, p.query_heads, 1), 256, 0, stream>>>(p, fullRows, splitK);
                    checkLaunch();
                }
                return;
            }
            if (alignedQ81 && supportedTransform && !detail::isRotated(p.kv.values) && p.query_heads > 0)
            {
                const auto launchQ81 = [&]<bool TransformKeys, bool CanonicalTheta>() {
                    if (p.row_capacity == 1 || p.query_heads < 6)
                    {
                        cuda_sparse_detail::selectedAttentionQ81RegQ1<TransformKeys, CanonicalTheta>
                            <<<dim3(p.row_capacity, p.query_heads, QwenSparsePartitions), 256, 0, stream>>>(p);
                    }
                    else if (p.row_capacity <= 8 || p.query_heads < 12)
                    {
                        const int headGroups6 = qsaHeadSlotGridY(p.query_head_start, p.query_heads, p.gqa_group_size, 6);
                        cuda_sparse_detail::selectedAttentionQ81SQ4_256T<TransformKeys, CanonicalTheta, 6>
                            <<<dim3(p.row_capacity, headGroups6, QwenSparsePartitions), 256, 0, stream>>>(p);
                    }
                    else if (p.row_capacity <= 16)
                    {
                        const int headGroups12 = qsaHeadSlotGridY(p.query_head_start, p.query_heads, p.gqa_group_size, 12);
                        ensureMaxSharedCarveout<cuda_sparse_detail::selectedAttentionQ81SQ4_256T<TransformKeys, CanonicalTheta, 12>>();
                        cuda_sparse_detail::selectedAttentionQ81SQ4_256T<TransformKeys, CanonicalTheta, 12>
                            <<<dim3(p.row_capacity, headGroups12, QwenSparsePartitions), 256, 0, stream>>>(p);
                    }
                    else
                    {
                        const int headGroups12 = qsaHeadSlotGridY(p.query_head_start, p.query_heads, p.gqa_group_size, p.gqa_group_size);
                        ensureMaxSharedCarveout<cuda_sparse_detail::selectedAttentionQ81SQ4_128T_G12<TransformKeys, CanonicalTheta>>();
                        cuda_sparse_detail::selectedAttentionQ81SQ4_128T_G12<TransformKeys, CanonicalTheta>
                            <<<dim3(p.row_capacity, headGroups12, QwenSparsePartitions), 128, 0, stream>>>(p);
                    }
                };
                if (!transforms)
                    launchQ81.template operator()<false, false>();
                else if (p.kv.key_rotary_source == QwenSparseRotarySource::CanonicalEngineTheta)
                    launchQ81.template operator()<true, true>();
                else
                    launchQ81.template operator()<true, false>();
                checkLaunch();
                cuda_sparse_detail::reduceAttentionPartitions<Value><<<dim3(p.row_capacity, p.query_heads), 256, 0, stream>>>(p);
                return;
            }
        }
        if constexpr(Key==TensorType::TQ4 || Key==TensorType::TQ8)
            cuda_sparse_detail::selectedAttentionPartitions<Key,Value,false><<<dim3(p.row_capacity,p.query_heads,QwenSparsePartitions),256,0,stream>>>(p);
        else if(p.kv.key_policy.transformsOnRead())
            cuda_sparse_detail::selectedAttentionPartitions<Key,Value,true><<<dim3(p.row_capacity,p.query_heads,QwenSparsePartitions),256,0,stream>>>(p);
        else cuda_sparse_detail::selectedAttentionPartitions<Key,Value,false><<<dim3(p.row_capacity,p.query_heads,QwenSparsePartitions),256,0,stream>>>(p);
        checkLaunch();
        cuda_sparse_detail::reduceAttentionPartitions<Value><<<dim3(p.row_capacity, p.query_heads), 256, 0, stream>>>(p);
    });
    checkLaunch();
}

void cudaQwenSparseQ81TilesOnly(const QwenSparseAttention &p, cudaStream_t stream)
{
    requireStream(stream);
    if (p.arithmetic != QwenSparseAttentionArithmetic::FixedFP32)
        throw std::invalid_argument("cudaQwenSparseQ81TilesOnly requires FixedFP32 arithmetic");
    validateQwenSparseAttention(p);
    if (!p.gpu_partials || p.kv.keys.codec != TensorType::Q8_1 || p.kv.values.codec != TensorType::Q8_1 ||
        p.query_heads <= 0)
        throw std::invalid_argument("cudaQwenSparseQ81TilesOnly requires native Q8_1 KV banks and admitted partials");
    const bool alignedQ81 =
        (reinterpret_cast<std::uintptr_t>(p.kv.keys.data) % alignof(Q8_1Block) == 0) &&
        (p.kv.keys.token_stride_bytes % alignof(Q8_1Block) == 0) &&
        (p.kv.keys.head_stride_bytes % alignof(Q8_1Block) == 0) &&
        (reinterpret_cast<std::uintptr_t>(p.kv.values.data) % alignof(Q8_1Block) == 0) &&
        (p.kv.values.token_stride_bytes % alignof(Q8_1Block) == 0) &&
        (p.kv.values.head_stride_bytes % alignof(Q8_1Block) == 0);
    const bool transforms = p.kv.key_policy.transformsOnRead();
    const bool supportedTransform = !transforms ||
        (p.kv.key_rotary_dim == 64 &&
         (p.kv.key_rotary_source == QwenSparseRotarySource::CanonicalEngineTheta ||
          p.kv.key_rotary_source == QwenSparseRotarySource::TablePlanes));
    if (alignedQ81 && supportedTransform)
    {
        const auto launchQ81 = [&]<bool TransformKeys, bool CanonicalTheta>() {
            if (p.row_capacity == 1 || p.query_heads < 6)
            {
                cuda_sparse_detail::selectedAttentionQ81RegQ1<TransformKeys, CanonicalTheta>
                    <<<dim3(p.row_capacity, p.query_heads, QwenSparsePartitions), 256, 0, stream>>>(p);
            }
            else if (p.row_capacity <= 8 || p.query_heads < 12)
            {
                const int headGroups6 = qsaHeadSlotGridY(p.query_head_start, p.query_heads, p.gqa_group_size, 6);
                cuda_sparse_detail::selectedAttentionQ81SQ4_256T<TransformKeys, CanonicalTheta, 6>
                    <<<dim3(p.row_capacity, headGroups6, QwenSparsePartitions), 256, 0, stream>>>(p);
            }
            else if (p.row_capacity <= 16)
            {
                const int headGroups12 = qsaHeadSlotGridY(p.query_head_start, p.query_heads, p.gqa_group_size, 12);
                ensureMaxSharedCarveout<cuda_sparse_detail::selectedAttentionQ81SQ4_256T<TransformKeys, CanonicalTheta, 12>>();
                cuda_sparse_detail::selectedAttentionQ81SQ4_256T<TransformKeys, CanonicalTheta, 12>
                    <<<dim3(p.row_capacity, headGroups12, QwenSparsePartitions), 256, 0, stream>>>(p);
            }
            else
            {
                const int headGroups12 = qsaHeadSlotGridY(p.query_head_start, p.query_heads, p.gqa_group_size, p.gqa_group_size);
                ensureMaxSharedCarveout<cuda_sparse_detail::selectedAttentionQ81SQ4_128T_G12<TransformKeys, CanonicalTheta>>();
                cuda_sparse_detail::selectedAttentionQ81SQ4_128T_G12<TransformKeys, CanonicalTheta>
                    <<<dim3(p.row_capacity, headGroups12, QwenSparsePartitions), 128, 0, stream>>>(p);
            }
        };
        if (!transforms)
            launchQ81.template operator()<false, false>();
        else if (p.kv.key_rotary_source == QwenSparseRotarySource::CanonicalEngineTheta)
            launchQ81.template operator()<true, true>();
        else
            launchQ81.template operator()<true, false>();
        checkLaunch();
        return;
    }
    if (transforms)
        cuda_sparse_detail::selectedAttentionPartitions<TensorType::Q8_1, TensorType::Q8_1, true>
            <<<dim3(p.row_capacity, p.query_heads, QwenSparsePartitions), 256, 0, stream>>>(p);
    else
        cuda_sparse_detail::selectedAttentionPartitions<TensorType::Q8_1, TensorType::Q8_1, false>
            <<<dim3(p.row_capacity, p.query_heads, QwenSparsePartitions), 256, 0, stream>>>(p);
    checkLaunch();
}

void cudaQwenSparseFP16TilesOnly(const QwenSparseAttention &p, cudaStream_t stream)
{
    requireStream(stream);
    validateFP16TiledInputs(p, "CUDA FP16 tiled entry");
    launchFP16TilesOnly(p, nullptr, false, stream);
}

void cudaQwenSparseFP16TilesOnlyTree(
    const QwenSparseAttention &p,
    const std::uint16_t *spec_ancestor_mask,
    cudaStream_t stream)
{
    if (!spec_ancestor_mask)
    {
        cudaQwenSparseFP16TilesOnly(p, stream);
        return;
    }
    requireStream(stream);
    validateFP16TiledInputs(p, "CUDA FP16 tiled tree entry");
    launchFP16TilesOnly(p, spec_ancestor_mask, false, stream);
}

void cudaQwenSparseFP16AttentionTree(
    const QwenSparseAttention &p,
    const std::uint16_t *spec_ancestor_mask,
    cudaStream_t stream)
{
    cudaQwenSparseFP16TilesOnlyTree(p, spec_ancestor_mask, stream);
    if (p.arithmetic == QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33)
        cuda_sparse_detail::reduceAttentionPartitions<TensorType::FP16, 33>
            <<<dim3(p.row_capacity, p.query_heads), 256, 0, stream>>>(p);
    else
        cuda_sparse_detail::reduceAttentionPartitions<TensorType::FP16, 8>
            <<<dim3(p.row_capacity, p.query_heads), 256, 0, stream>>>(p);
    checkLaunch();
}

void cudaQwenSparseFP16AttentionG12(const QwenSparseAttention &p, cudaStream_t stream)
{
    requireStream(stream);
    if (p.arithmetic != QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33)
        throw std::invalid_argument("cudaQwenSparseFP16AttentionG12 requires TileFP16WithFP32Totals33");
    validateQwenSparseAttention(p);
    if (!p.gpu_partials || p.kv.keys.codec != TensorType::FP16 || p.kv.values.codec != TensorType::FP16 ||
        p.kv.key_policy.transformsOnRead() || detail::isRotated(p.kv.values))
        throw std::invalid_argument("cudaQwenSparseFP16AttentionG12 requires post-RoPE native FP16 KV and admitted scratch");
    for (const auto *bank : {&p.kv.keys, &p.kv.values})
        if (reinterpret_cast<std::uintptr_t>(bank->data) % 16 ||
            bank->token_stride_bytes % 16 || bank->head_stride_bytes % 16)
            throw std::invalid_argument("cudaQwenSparseFP16AttentionG12 requires 16-byte aligned native bank rows");
    const int tile_rows = p.terminal_row_only ? 1 : p.row_capacity;
    const int firstKvGroup = p.query_head_start / p.gqa_group_size;
    const int lastKvGroup = (p.query_head_start + p.query_heads - 1) / p.gqa_group_size;
    const int kvGroups = (p.query_heads > 0) ? (lastKvGroup - firstKvGroup + 1) : 0;
    if (kvGroups > 0 && currentDeviceSupportsSm80())
    {
        ensureMaxSharedCarveout<cuda_sparse_detail::selectedAttentionFP16TilesTC33_8W_WIDE<false>>();
        cuda_sparse_detail::selectedAttentionFP16TilesTC33_8W_WIDE<false>
            <<<dim3(tile_rows, kvGroups, 33), 256, 0, stream>>>(p, nullptr, false);
    }
    else if (kvGroups > 0)
    {
        cuda_sparse_detail::selectedAttentionFP16Tiles<false, 33, false, 12>
            <<<dim3(tile_rows, kvGroups, 33), 384, 0, stream>>>(p, nullptr, false);
    }
    checkLaunch();
    cuda_sparse_detail::reduceAttentionPartitions<TensorType::FP16, 33>
        <<<dim3(tile_rows, p.query_heads), 256, 0, stream>>>(p);
    checkLaunch();
}

void cudaQwenSparseFP16Attention(const QwenSparseAttention &p, cudaStream_t stream)
{
    requireStream(stream);
    validateFP16TiledInputs(p, "CUDA FP16 tiled attention");
    const bool useAllPrefixTC =
        (p.arithmetic == QwenSparseAttentionArithmetic::TileFP16WithFP32Totals) &&
        (p.row_capacity > 16) &&
        !p.terminal_row_only &&
        !p.kv.key_policy.transformsOnRead() &&
        !detail::isRotated(p.kv.values) &&
        (p.query_heads > 0) &&
        currentDeviceSupportsSm80();
    if (useAllPrefixTC)
    {
        const int firstKvGroup = p.query_head_start / p.gqa_group_size;
        const int lastKvGroup = (p.query_head_start + p.query_heads - 1) / p.gqa_group_size;
        const int numKvGroups = lastKvGroup - firstKvGroup + 1;
        const int smCount = currentDeviceSmCount();
        const int fullWave = 2 * smCount;
        const int totalCtas = numKvGroups * p.row_capacity;
        const int tailCtas = (fullWave > 0) ? (totalCtas % fullWave) : 0;
        int splitK = 1;
        if (fullWave > 0 && tailCtas > 0 && (tailCtas % numKvGroups) == 0)
        {
            // Keep splitK <= 4 so partial write/reduce traffic stays tiny while eliminating tail-wave SM idleness
            // across all production prefill buckets (M=32/64/256/384/512 on any SM count).
            if (tailCtas * 4 <= fullWave)
                splitK = 4;
            else if (tailCtas * 2 <= fullWave)
                splitK = 2;
            else if (tailCtas * 3 <= 2 * fullWave)
                splitK = 3;
        }
        const int tailRows = (splitK > 1) ? (tailCtas / numKvGroups) : 0;
        const int fullRows = p.row_capacity - tailRows;
        const int gridY = (splitK > 1) ? (fullRows + tailRows * splitK) : p.row_capacity;
        ensureMaxSharedCarveout<cuda_sparse_detail::selectedAttentionFP16PrefillFA2Sparse1RowTC<true>>();
        cuda_sparse_detail::selectedAttentionFP16PrefillFA2Sparse1RowTC<true>
            <<<dim3(numKvGroups, gridY, 1), 256, 0, stream>>>(p, fullRows, splitK);
        checkLaunch();
        if (splitK > 1)
        {
            reduceAttentionPartitionsSparseTail<false>
                <<<dim3(tailRows, p.query_heads, 1), 256, 0, stream>>>(p, fullRows, splitK);
            checkLaunch();
        }
        return;
    }
    launchFP16TilesOnly(p, nullptr, false, stream);
    const int reduce_rows = p.terminal_row_only ? 1 : p.row_capacity;
    if (p.arithmetic == QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33)
    {
        cuda_sparse_detail::reduceAttentionPartitions<TensorType::FP16, 33>
            <<<dim3(reduce_rows, p.query_heads), 256, 0, stream>>>(p);
        checkLaunch();
    }
    else
    {
        cuda_sparse_detail::reduceAttentionPartitions<TensorType::FP16, 8>
            <<<dim3(reduce_rows, p.query_heads), 256, 0, stream>>>(p);
        checkLaunch();
    }
}

void cudaQwenSparseSnapshotPrior(const QwenSparsePriorSnapshot &p, void *rawStream)
{
    const auto stream = static_cast<cudaStream_t>(rawStream);
    requireStream(stream);
    validateQwenSparsePriorSnapshot(p);
    cuda_sparse_detail::snapshotPrior<<<1, 128, 0, stream>>>(p);
    checkLaunch();
}

void cudaQwenSparseCommitPartial(const QwenSparsePartialCommit &p, cudaStream_t stream)
{
    requireStream(stream);
    validateQwenSparsePartialCommit(p);
    cuda_sparse_detail::commitPartial<<<1, 128, 0, stream>>>(p);
    checkLaunch();
}

void cudaQwenSparseQuantizePoolsRange(
    const float *pooled_keys,
    QwenSparsePoolQ8Record *pooled_keys_q8,
    int first_block,
    int block_count,
    cudaStream_t stream)
{
    requireStream(stream);
    if (first_block < 0 || block_count < 0)
        throw std::invalid_argument("CUDA Qwen sparse Q8 pool quantization requires nonnegative block range");
    if (block_count == 0)
        return;
    if (!pooled_keys || !pooled_keys_q8)
        throw std::invalid_argument("CUDA Qwen sparse Q8 pool quantization requires non-null device banks");
    if (reinterpret_cast<std::uintptr_t>(pooled_keys) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(pooled_keys_q8) % alignof(QwenSparsePoolQ8Record) != 0)
        throw std::invalid_argument("CUDA Qwen sparse Q8 pool quantization requires aligned device banks");
    cuda_sparse_detail::quantizePoolsRangeKernel<<<static_cast<unsigned>(block_count), 128, 0, stream>>>(
        pooled_keys, pooled_keys_q8, first_block, block_count);
    checkLaunch();
}
void cudaQwenSparseQuantizePoolsRangeOnStream(
    const float *pooled_keys,
    QwenSparsePoolQ8Record *pooled_keys_q8,
    int first_block,
    int block_count,
    void *stream)
{
    cudaQwenSparseQuantizePoolsRange(
        pooled_keys, pooled_keys_q8, first_block, block_count, static_cast<cudaStream_t>(stream));
}

void cudaQwenSparseScreenIntervalsOnly(const QwenSparseIndexer &p, cudaStream_t stream)
{
    requireStream(stream);
    validateQwenSparseIndexer(p);
    if (!p.pooled_keys_q8 || !p.query_q8_meta || p.block_capacity <= QwenSparseBlocks)
        throw std::invalid_argument("cudaQwenSparseScreenIntervalsOnly requires Q8 screening banks and block_capacity > 512");
    const int select_rows = p.terminal_row_only ? 1 : p.row_capacity;
    if (select_rows > 16)
    {
        cuda_sparse_detail::prepareQueryQ8Kernel<false, 0><<<select_rows, 128, 0, stream>>>(p);
        checkLaunch();
        constexpr int KChunk = 256;
        const dim3 grid((select_rows + 31) / 32, (p.block_capacity + KChunk - 1) / KChunk);
        cuda_sparse_detail::screenPoolsQ8Imma32x64BF16<KChunk><<<grid, 256, 0, stream>>>(p);
        checkLaunch();
        return;
    }
    const QwenSparseDecodeScreenMode mode = (p.decode_screen_mode != QwenSparseDecodeScreenMode::Auto)
        ? p.decode_screen_mode
        : ((select_rows <= 5) ? QwenSparseDecodeScreenMode::FP32 : QwenSparseDecodeScreenMode::TwoSlice);
    switch (mode)
    {
    case QwenSparseDecodeScreenMode::FP32:
        cuda_sparse_detail::prepareQueryQ8Kernel<false, 1><<<select_rows, 128, 0, stream>>>(p);
        checkLaunch();
        if (p.terminal_row_only || p.row_capacity == 1)
            cuda_sparse_detail::screenPoolsFP32SingleRow256<<<(p.block_capacity + 63) / 64, 256, 0, stream>>>(p);
        else
        {
            constexpr int KChunk = 64;
            cuda_sparse_detail::screenPoolsFP32Tiled8x32<KChunk>
                <<<dim3((p.row_capacity + 7) / 8, (p.block_capacity + KChunk - 1) / KChunk), 256, 0, stream>>>(p);
        }
        checkLaunch();
        break;
    case QwenSparseDecodeScreenMode::TwoSlice:
    {
        cuda_sparse_detail::prepareQueryQ8Kernel<false, 2><<<select_rows, 128, 0, stream>>>(p);
        checkLaunch();
        if (p.block_capacity >= 8192)
        {
            constexpr int KChunk = 256;
            cuda_sparse_detail::screenPools2QImma16x64BF16<KChunk>
                <<<dim3((select_rows + 15) / 16, (p.block_capacity + KChunk - 1) / KChunk), 256, 0, stream>>>(p);
        }
        else
        {
            constexpr int KChunk = 64;
            cuda_sparse_detail::screenPools2QImma16x64BF16<KChunk>
                <<<dim3((select_rows + 15) / 16, (p.block_capacity + KChunk - 1) / KChunk), 256, 0, stream>>>(p);
        }
        checkLaunch();
        break;
    }
    case QwenSparseDecodeScreenMode::OneSlice:
        cuda_sparse_detail::prepareQueryQ8Kernel<false, 0><<<select_rows, 128, 0, stream>>>(p);
        checkLaunch();
        if (p.terminal_row_only || p.row_capacity == 1)
            cuda_sparse_detail::screenPools1QSingleRow256BF16<<<(p.block_capacity + 63) / 64, 256, 0, stream>>>(p);
        else
        {
            constexpr int KChunk = 128;
            cuda_sparse_detail::screenPools1QTiled16x16BF16<KChunk>
                <<<dim3((p.row_capacity + 15) / 16, (p.block_capacity + KChunk - 1) / KChunk), 256, 0, stream>>>(p);
        }
        checkLaunch();
        break;
    case QwenSparseDecodeScreenMode::Auto:
        break;
    }
}

namespace
{
/** @brief Typed CUDA implementation of the compute-stage sparse primitive boundary. */
class CUDAQwenSparseAttentionKernels final : public IQwenSparseAttentionKernels
{
public:
    /** @copydoc IQwenSparseAttentionKernels::indexer */
    void indexer(const QwenSparseIndexer &p, void *stream) const override
    {
        auto cudaStream = static_cast<cudaStream_t>(stream);
        if (p.query_demand == QwenSparseQueryDemand::ProvenNoRanking)
            cudaQwenSparseIndexerProvenNoRankingFused(p, cudaStream);
        else
            cudaQwenSparseIndexer(p, cudaStream);
    }
    /** @copydoc IQwenSparseAttentionKernels::attention */
    void attention(const QwenSparseAttention &p, void *stream) const override
    {
        cudaQwenSparseAttention(p, static_cast<cudaStream_t>(stream));
    }
    /** @copydoc IQwenSparseAttentionKernels::prepareReplay */
    void prepareReplay(const QwenSparsePrepareReplay &p, void *stream) const override
    {
        cudaQwenSparsePrepareReplay(p, stream);
    }
    /** @copydoc IQwenSparseAttentionKernels::snapshotPrior */
    void snapshotPrior(const QwenSparsePriorSnapshot &p, void *stream) const override
    {
        cudaQwenSparseSnapshotPrior(p, stream);
    }
    /** @copydoc IQwenSparseAttentionKernels::commitPartial */
    void commitPartial(const QwenSparsePartialCommit &p, void *stream) const override
    {
        cudaQwenSparseCommitPartial(p, static_cast<cudaStream_t>(stream));
    }
    /** @copydoc IQwenSparseAttentionKernels::retainCandidates */
    void retainCandidates(const QwenSparseCandidateRetention &p, void *stream) const override
    {
        cudaQwenStateTransfer(qwenSparseCandidateTransfer(p), stream);
    }
};
} // namespace
std::unique_ptr<IQwenSparseAttentionKernels> createCUDAQwenSparseAttentionKernels()
{
    return std::make_unique<CUDAQwenSparseAttentionKernels>();
}
} // namespace llaminar2::qwen4exp
