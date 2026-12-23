/**
 * @file ROCmQwenSparseAttention.hip
 * @brief Allocation-free HIP launch implementation of sparse Qwen4Exp execution.
 *
 * This boundary rejects default streams and surfaces native launch failures.
 * Dynamic shape/state diagnostics remain device-owned inside captured kernels.
 */
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/qwen4exp/QwenSparseQueryRowWork.h"
#include "../../qwen4exp/QwenSparseReplay.h"
#include "ROCmQwenSparseAttention.h"
#include "kernels/qwen4exp/QwenSparseGPU.cuh"
#include "ROCmQwenSparseScreening.cuh"
#include "ROCmQwenSparseFP16Attention.cuh"
#include "ROCmQwenSparseQ81Attention.cuh"
#include <algorithm>
#include <array>
#include <atomic>
#include <stdexcept>
#include <string>
namespace llaminar2::qwen4exp
{
namespace
{
/** @brief Reject null and special default streams before any graph operation. */
void requireStream(hipStream_t stream)
{
    if (!stream || stream == hipStreamLegacy || stream == hipStreamPerThread)
        throw std::invalid_argument("ROCm Qwen sparse attention requires an exact non-default stream");
}
/** @brief Surface an immediate native launch failure without synchronization. */
void checkLaunch()
{
    const auto status = hipGetLastError();
    if (status != hipSuccess)
        throw std::runtime_error(std::string("ROCm Qwen sparse launch: ") + hipGetErrorString(status));
}
/**
 * @brief Cached safe cooperative 1-WG/CU grid width for `screenRefineMergeM1CoopKernel`.
 * @details Reads immutable physical device facts from `rocmHardwareMetadata()` (never querying
 *          `hipDeviceGetAttribute` directly at launch time), honors `rocmSafe1WGPerCUPersistentCUs`
 *          (MI50 60-CU -> 56-CU CWSR guard), and caps at 32 CTAs so all CTAs remain simultaneously
 *          resident with ample SE headroom on every ROCm GPU.
 */
int qsaM1CoopGridSize()
{
    const auto &hardware = llaminar2::requireROCmCurrentHardware(
        hipGetDevice,
        [](int ordinal) -> const llaminar2::ROCmDeviceHardware & {
            return llaminar2::rocmHardwareMetadata().at(ordinal);
        });
    const int dev = hardware.ordinal;
    if (dev < 0)
        return 0;
    static std::array<std::atomic<int>, 64> cached{};
    if (dev < static_cast<int>(cached.size()))
    {
        const int hit = cached[static_cast<std::size_t>(dev)].load(std::memory_order_acquire);
        if (hit > 0)
            return hit;
    }
    int max_per_cu = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_per_cu,
            reinterpret_cast<const void *>(rocm_sparse_detail::screenRefineMergeM1CoopKernel),
            256, 0) != hipSuccess ||
        hardware.compute_units <= 0 || max_per_cu <= 0)
    {
        return 0;
    }
    // Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation deadlock guard.
    const int safe_cus = llaminar2::rocmSafe1WGPerCUPersistentCUs(hardware);
    const int grid = std::min(32, std::max(1, safe_cus));
    if (dev < static_cast<int>(cached.size()))
        cached[static_cast<std::size_t>(dev)].store(grid, std::memory_order_release);
    return grid;
}

/**
 * @brief Multi-row tiled exact FP32 pool scorer (32 rows/CTA, 8-lane exact 4+5+4+1).
 * @details Reuses every 512B pooled index key across 32 rows via LDS with overlapped
 * float4 prefetch and coalesced global score flushes. Preserves bit-identical FP32
 * arithmetic, exact poison outside live ranked causal ranges, and 0B spills on
 * gfx906 and gfx1100.
 */
template <int KChunk>
__global__ __launch_bounds__(256, 2) void scorePoolsTiled32(QwenSparseIndexer p)
{
    const auto r = rocm_sparse_detail::indexerReplay(p);
    rocm_sparse_detail::require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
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

    float q[4][16];
    if (row_blocks > 0)
    {
        const float *q_row = p.prepared_query + std::size_t(row) * 512 + lane;
        #pragma unroll
        for (int h = 0; h < 4; ++h)
        {
            const float *qh = q_row + h * 128;
            q[h][0]  = qh[0];   q[h][1]  = qh[32];  q[h][2]  = qh[64];  q[h][3]  = qh[96];
            q[h][4]  = qh[16];  q[h][5]  = qh[48];  q[h][6]  = qh[80];  q[h][7]  = qh[112];
            q[h][8]  = qh[8];   q[h][9]  = qh[40];  q[h][10] = qh[72];  q[h][11] = qh[104];
            q[h][12] = qh[24];  q[h][13] = qh[56];  q[h][14] = qh[88];  q[h][15] = qh[120];
        }
    }
    else
    {
        #pragma unroll
        for (int h = 0; h < 4; ++h)
        {
            #pragma unroll
            for (int j = 0; j < 16; ++j)
                q[h][j] = 0.0f;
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
        float a0[4];
        {
            const float k0 = kk[0], k1 = kk[32], k2 = kk[64], k3 = kk[96];
            #pragma unroll
            for (int h = 0; h < 4; ++h)
                a0[h] = fmaf(q[h][3], k3, fmaf(q[h][2], k2, fmaf(q[h][1], k1, fmaf(q[h][0], k0, 0.0f))));
        }
        {
            const float k0 = kk[16], k1 = kk[48], k2 = kk[80], k3 = kk[112];
            #pragma unroll
            for (int h = 0; h < 4; ++h)
            {
                const float s2 = fmaf(q[h][7], k3, fmaf(q[h][6], k2, fmaf(q[h][5], k1, fmaf(q[h][4], k0, 0.0f))));
                a0[h] = a0[h] + s2;
            }
        }
        float a1[4];
        {
            const float k0 = kk[8], k1 = kk[40], k2 = kk[72], k3 = kk[104];
            #pragma unroll
            for (int h = 0; h < 4; ++h)
                a1[h] = fmaf(q[h][11], k3, fmaf(q[h][10], k2, fmaf(q[h][9], k1, fmaf(q[h][8], k0, 0.0f))));
        }
        {
            const float k0 = kk[24], k1 = kk[56], k2 = kk[88], k3 = kk[120];
            #pragma unroll
            for (int h = 0; h < 4; ++h)
            {
                const float s3 = fmaf(q[h][15], k3, fmaf(q[h][14], k2, fmaf(q[h][13], k1, fmaf(q[h][12], k0, 0.0f))));
                a1[h] = a1[h] + s3;
            }
        }
        float b0 = rocm_sparse_detail::reduce8ExactLane0(a0[0] + a1[0]);
        float b1 = rocm_sparse_detail::reduce8ExactLane0(a0[1] + a1[1]);
        float b2 = rocm_sparse_detail::reduce8ExactLane0(a0[2] + a1[2]);
        float b3 = rocm_sparse_detail::reduce8ExactLane0(a0[3] + a1[3]);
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
    for (int tile_base = k_start; tile_base < k_end; tile_base += 16)
    {
        const int next_tile = tile_base + 16;
        if (next_tile < k_end)
            loadTile(next_tile, pf0, pf1);
        const int tile_len = (k_end - tile_base < 16) ? (k_end - tile_base) : 16;

        if (tile_len == 16)
        {
            #pragma unroll 2
            for (int k = 0; k < 16; ++k)
                evalPool(k);
        }
        else
        {
            for (int k = 0; k < tile_len; ++k)
                evalPool(k);
        }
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
    rocm_sparse_detail::require(all_finite);
}

/**
 * @brief Multi-row tiled exact FP32 pool scorer (16 rows/CTA, 16-lane exact 4+5+4+1).
 * @details Uses <=64 VGPRs (4 CTAs/CU on gfx906) and reuses every 512B K_pool load across
 * up to 16 live rows (ideal for M=2..33 grouped verifier / medium-M prefill).
 */
template <int KChunk>
__global__ __launch_bounds__(256, 4) void scorePoolsTiled16(QwenSparseIndexer p)
{
    const auto r = rocm_sparse_detail::indexerReplay(p);
    rocm_sparse_detail::require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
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
            d0 = rocm_sparse_detail::reduce16ExactLane0(d0);
            d1 = rocm_sparse_detail::reduce16ExactLane0(d1);
            d2 = rocm_sparse_detail::reduce16ExactLane0(d2);
            d3 = rocm_sparse_detail::reduce16ExactLane0(d3);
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
    rocm_sparse_detail::require(all_finite);
}

/**
 * @brief Persistent Q-in-register exact FP32 pool scorer for single-row long context.
 * @details Loads the single row's 4x128 prepared_query ONCE into 16 VGPRs per thread and
 * streams KChunk pools per CTA (8 pools/step across 256 threads) with coalesced LDS flush.
 */
template <int KChunk>
__global__ __launch_bounds__(256, 4) void scorePoolsSingleRow(QwenSparseIndexer p)
{
    const auto r = rocm_sparse_detail::indexerReplay(p);
    rocm_sparse_detail::require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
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
            v0 = rocm_sparse_detail::reduce32ExactLane0(v0);
            v1 = rocm_sparse_detail::reduce32ExactLane0(v1);
            v2 = rocm_sparse_detail::reduce32ExactLane0(v2);
            v3 = rocm_sparse_detail::reduce32ExactLane0(v3);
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
    rocm_sparse_detail::require(all_finite);
    __syncthreads();
    const int n_out = k_end - k_start;
    if (tid < n_out)
        p.scores[std::size_t(row) * p.block_capacity + (k_start + tid)] = sOut[tid];
}

#if defined(__HIP_DEVICE_COMPILE__)
/** @brief Exact binary-tree wave64 sum reduction matching shared-memory width 32..1 order. */
__device__ __forceinline__ float wave64TreeSumExact(float v)
{
    v += __shfl_down(v, 32, 64);
    v += __shfl_down(v, 16, 64);
    v += __shfl_down(v, 8, 64);
    v += __shfl_down(v, 4, 64);
    v += __shfl_down(v, 2, 64);
    v += __shfl_down(v, 1, 64);
    return v;
}

/** @brief Exact binary-tree wave64 max reduction matching shared-memory width 32..1 order. */
__device__ __forceinline__ float wave64TreeMaxExact(float v)
{
    v = fmaxf(v, __shfl_down(v, 32, 64));
    v = fmaxf(v, __shfl_down(v, 16, 64));
    v = fmaxf(v, __shfl_down(v, 8, 64));
    v = fmaxf(v, __shfl_down(v, 4, 64));
    v = fmaxf(v, __shfl_down(v, 2, 64));
    v = fmaxf(v, __shfl_down(v, 1, 64));
    return v;
}

/**
 * @brief Wave64 ROCm Q8 pool record emitter bit-identical to `emitPoolQ8Record`.
 * @details Uses `shared256[128..192]` for `max_abs` to avoid a leading barrier after
 * `prepareHead`, merges `sum_e2` and `sum_q2` across one cross-wave barrier, and executes
 * exact binary-tree `__shfl_down(32..1)` reductions (3 barriers total vs 27 in `emitPoolQ8Record`).
 */
__device__ __forceinline__ void emitPoolQ8RecordROCmW64(
    float value, float *shared256, QwenSparsePoolQ8Record *dst)
{
    const int d = int(threadIdx.x);
    if (d >= 64)
        shared256[128 + (d - 64)] = fabsf(value);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if (d < 64)
    {
        const float m = wave64TreeMaxExact(fmaxf(fabsf(value), shared256[128 + d]));
        if (d == 0)
            shared256[192] = m;
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    const float max_abs = shared256[192];
    if (max_abs == 0.0f)
    {
        dst->codes[d] = 0;
        if (d == 0)
        {
            dst->scale = 0.0f;
            dst->residual_l2_hi = 0u;
            dst->proxy_l2_hi = 0u;
        }
        return;
    }
    const float scale = max_abs * (1.0f / 127.0f);
    if (!isfinite(max_abs) || !isfinite(scale) || scale < 1.0e-34f || scale > 1.0e34f)
    {
        dst->codes[d] = 0;
        if (d == 0)
        {
            dst->scale = 0.0f;
            dst->residual_l2_hi = 0x7c00u;
            dst->proxy_l2_hi = 0x7c00u;
        }
        return;
    }
    const float inv_scale = 1.0f / scale;
    const float scaled = fminf(127.0f, fmaxf(-127.0f, value * inv_scale));
    const int qi = static_cast<int>(rintf(scaled));
    dst->codes[d] = static_cast<std::int8_t>(qi);
    const float err = fmaf(-static_cast<float>(qi), scale, value);
    float e2 = err * err;
    if (err != 0.0f && !(e2 > 0.0f))
        e2 = 1.0e-30f;
    const float q2 = static_cast<float>(qi * qi);
    if (d >= 64)
    {
        shared256[d - 64] = e2;
        shared256[64 + (d - 64)] = q2;
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if (d < 64)
    {
        const float sum_e2 = wave64TreeSumExact(e2 + shared256[d]);
        const float sum_q2 = wave64TreeSumExact(q2 + shared256[64 + d]);
        if (d == 0)
        {
            dst->scale = scale;
            dst->residual_l2_hi = isfinite(sum_e2)
                ? rocm_sparse_detail::qsaEncodeFP16RoundUp(sqrtf(sum_e2) * 1.00001f)
                : std::uint16_t{0x7c00u};
            const float proxy_l2 = isfinite(sum_q2) ? (sqrtf(sum_q2) * scale * 1.00001f) : 0.0f;
            dst->proxy_l2_hi = isfinite(sum_q2)
                ? rocm_sparse_detail::qsaEncodeFP16RoundUp((sum_q2 > 0.0f && proxy_l2 < 0x1.0p-24f) ? 0x1.0p-24f : proxy_l2)
                : std::uint16_t{0x7c00u};
        }
    }
}
#endif

/**
 * @brief Single-launch fused ProvenNoRanking (`v <= 2051`) pool preparation + identity selection.
 * @details First `pool_blocks` CTAs prepare completed pool blocks (single `prepareHead` call site
 * and wave64 exact Q8 reduction: bit-exact with `preparePoolBlock`, shrinking `gfx906` `.text` to
 * `11,744 B` from `~20.7 KB` and `s_barrier` count to `7` from `62`); remaining `select_rows` CTAs execute
 * identity selection (`output[t] = t`, `selected_count = visible`) with 1 KiB LDS.
 */
__global__ __launch_bounds__(128, 4) void preparePoolsAndNoRankingSelect(
    const QwenSparseIndexer p)
{
    const int pool_blocks = (p.row_capacity + 6) / 4;
    const int physical_block = int(blockIdx.x);
    __shared__ float shared[256];
    const auto r = rocm_sparse_detail::indexerReplay(p);
    rocm_sparse_detail::require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    const int tid = int(threadIdx.x);
    if (physical_block < pool_blocks)
    {
        const int block = r.prefix_tokens / 4 + physical_block;
        if (block >= (r.prefix_tokens + r.live_rows) / 4)
            return;
        const int position = r.position_origin + block * 4;
        rocm_sparse_detail::require(
            position >= 0 &&
            (p.rotary_source != QwenSparseRotarySource::TablePlanes || position < p.position_capacity) &&
            block < p.block_capacity);
        float pool_input = 0.0f;
        bool used_prepooled = false;
        if (p.prepooled_raw_keys)
        {
            const int p_rem = r.prefix_tokens & 3;
            const int lead = min(r.live_rows, (4 - p_rem) & 3);
            const int first_full_block = (r.prefix_tokens + lead) >> 2;
            if (block >= first_full_block)
            {
                const float raw = p.raw_keys[std::size_t(lead + (block - first_full_block)) * 128 + tid];
                pool_input = detail::roundRepresentation(raw, p.representation);
                used_prepooled = true;
            }
        }
        if (!used_prepooled)
        {
            float pooled = 0.0f;
            #pragma unroll
            for (int member = 0; member < 4; ++member)
            {
                const int token = block * 4 + member;
                const float raw = token < r.prefix_tokens
                    ? p.partial_keys[std::size_t(token - (r.prefix_tokens / 4) * 4) * 128 + tid]
                    : p.raw_keys[std::size_t(token - r.prefix_tokens) * 128 + tid];
                const float value = detail::roundRepresentation(raw, p.representation);
                pooled = member == 0 ? value : pooled + value;
            }
            pool_input = detail::roundRepresentation(pooled * 0.25f, p.representation);
        }
        const float prepared = rocm_sparse_detail::prepareHead(
            pool_input, p.key_norm, position, p, p.pooled_keys + std::size_t(block) * 128, shared);
        if (p.pooled_keys_q8)
        {
#if defined(__HIP_DEVICE_COMPILE__)
            if (__builtin_amdgcn_wavefrontsize() == 64u)
                emitPoolQ8RecordROCmW64(prepared, shared, p.pooled_keys_q8 + block);
            else
#endif
                rocm_sparse_detail::emitPoolQ8Record(prepared, shared, p.pooled_keys_q8 + block);
        }
        return;
    }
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
    rocm_sparse_detail::require(visible <= QwenSparseSelected);
    auto *output = p.selected + std::size_t(row) * QwenSparseSelected;
    if ((reinterpret_cast<std::uintptr_t>(output) & 15u) == 0u)
    {
        const int vec_end = visible & ~3;
        for (int base = tid * 4; base < vec_end; base += 512)
            *reinterpret_cast<int4 *>(output + base) = make_int4(base, base + 1, base + 2, base + 3);
        if (vec_end + tid < visible)
            output[vec_end + tid] = vec_end + tid;
    }
    else
    {
        for (int token = tid; token < visible; token += 128)
            output[token] = token;
    }
    if (tid == 0)
    {
        p.selected_count[row] = visible;
        if (p.selection_observations)
            p.selection_observations[row] = {0, 0, 0, 0};
    }
}
}
void rocmQwenSparseIndexerProvenNoRankingFused(const QwenSparseIndexer &p, hipStream_t stream)
{
    requireStream(stream);
    validateQwenSparseIndexer(p);
    if (p.query_demand != QwenSparseQueryDemand::ProvenNoRanking)
        throw std::invalid_argument("rocmQwenSparseIndexerProvenNoRankingFused requires ProvenNoRanking");
    const auto preparation = qwenSparsePreparationGrid(p.row_capacity);
    const int select_rows = p.terminal_row_only ? 1 : p.row_capacity;
    preparePoolsAndNoRankingSelect<<<preparation.pool_blocks + select_rows, 128, 0, stream>>>(p);
    checkLaunch();
}
void rocmQwenSparseIndexer(const QwenSparseIndexer &p, hipStream_t stream)
{
    requireStream(stream);
    validateQwenSparseIndexer(p);
    const auto preparation = qwenSparsePreparationGrid(p.row_capacity);
    if (p.query_demand == QwenSparseQueryDemand::ProvenNoRanking)
    {
        // Required pool history remains live; no query CTA or score dispatch exists.
        rocm_sparse_detail::preparePools<<<preparation.pool_blocks, 128, 0, stream>>>(p);
        checkLaunch();
        rocmQwenSparseSelectPools(p, stream);
        return;
    }
    const auto queryWork=qwenSparseIndexerQueryWork(p).repeatEachRow(4);
    auto resolveDecodeMode = [&](int /*rows*/) noexcept -> QwenSparseDecodeScreenMode {
        if (p.decode_screen_mode != QwenSparseDecodeScreenMode::Auto)
            return p.decode_screen_mode;
        // Track 76 ROCm (gfx906/gfx1100) empirical decode dispatch across 16K/32K/64K x M={1,2,4,8,16}:
        // FP32 Q x K8 (e_q == 0, 4x64 SGPR-q native v_fma_f32) outperforms 2-Slice Q8 sdot4 on
        // non-IMMA AMD GPUs across M = 1..16 (14/15 outright wins, up to -47.3 us vs 2Q and 1.96x vs Oracle).
        return QwenSparseDecodeScreenMode::FP32;
    };
    // M=1 resident 2-kernel cooperative indexer (preparePools+QueryQ8 -> screen+refine+merge):
    // eliminates 3 inter-kernel launches and capacity-strided launch waste while preserving
    // bit-identical FP32 4+5+4+1 selection (`memcmp == 0` vs unscreened oracle).
    if (!p.terminal_row_only && p.row_capacity == 1 &&
        p.pooled_keys_q8 != nullptr && p.query_q8_meta != nullptr &&
        p.block_capacity >= 2048 &&
        resolveDecodeMode(1) == QwenSparseDecodeScreenMode::FP32)
    {
        const int coop_grid = qsaM1CoopGridSize();
        if (coop_grid > 0)
        {
            if (p.query_demand == QwenSparseQueryDemand::RankingOnly)
                rocm_sparse_detail::preparePoolsAndQueryQ8M1FusedKernel<true><<<3, 128, 0, stream>>>(p, queryWork);
            else
                rocm_sparse_detail::preparePoolsAndQueryQ8M1FusedKernel<false><<<3, 128, 0, stream>>>(p, queryWork);
            checkLaunch();
            rocm_sparse_detail::screenRefineMergeM1CoopKernel<<<coop_grid, 256, 0, stream>>>(p);
            checkLaunch();
            return;
        }
    }
    // Geometry is immutable before capture: grouped decode retains one fused
    // dispatch; prefill retains its independently scheduled original programs.
    // Track 31B terminal-row-only lightcone always retains full preparePools while
    // dispatching ONLY the single terminal row (4 query CTAs, 1 score row, 1 select CTA).
    if (!p.terminal_row_only && preparation.program == QwenSparsePreparationProgram::FusedGrouped)
    {
        if(p.query_demand==QwenSparseQueryDemand::RankingOnly)
            rocm_sparse_detail::preparePoolsAndQueries<true><<<preparation.total_blocks, 128, 0, stream>>>(p,queryWork);
        else
            rocm_sparse_detail::preparePoolsAndQueries<false><<<preparation.total_blocks, 128, 0, stream>>>(p,queryWork);
        checkLaunch();
    }
    else
    {
        rocm_sparse_detail::preparePools<<<preparation.pool_blocks, 128, 0, stream>>>(p);
        checkLaunch();
        const int query_blocks = p.terminal_row_only ? QwenSparseIndexHeads : preparation.query_blocks;
        if (p.query_demand == QwenSparseQueryDemand::RankingOnly)
            rocm_sparse_detail::prepareQueries<true><<<query_blocks, 128, 0, stream>>>(p,queryWork);
        else
            rocm_sparse_detail::prepareQueries<false><<<query_blocks, 128, 0, stream>>>(p,queryWork);
        checkLaunch();
    }
    if (p.pooled_keys_q8 != nullptr && p.query_q8_meta != nullptr && p.block_capacity > QwenSparseBlocks)
    {
        const int select_rows = p.terminal_row_only ? 1 : p.row_capacity;
        auto launchDecodeScreen = [&]<bool ClearMultiHist>(QwenSparseDecodeScreenMode mode) -> bool {
            switch (mode)
            {
            case QwenSparseDecodeScreenMode::FP32:
                rocm_sparse_detail::prepareQueryQ8Kernel<ClearMultiHist, 1><<<select_rows, 128, 0, stream>>>(p);
                checkLaunch();
                if (p.terminal_row_only || p.row_capacity == 1)
                {
                    if constexpr (ClearMultiHist)
                    {
                        constexpr int KChunk = 128;
                        const int grid_x = (p.block_capacity + KChunk - 1) / KChunk;
                        rocm_sparse_detail::screenPoolsFP32SingleRow256FusedHist<KChunk><<<grid_x, 256, 0, stream>>>(p);
                        checkLaunch();
                        return true;
                    }
                    const int grid_x = (p.block_capacity + 63) / 64;
                    rocm_sparse_detail::screenPoolsFP32SingleRow256<<<grid_x, 256, 0, stream>>>(p);
                }
                else if (p.row_capacity > 4)
                {
                    constexpr int KChunk = 64;
                    const dim3 grid((p.row_capacity + 7) / 8, (p.block_capacity + KChunk - 1) / KChunk);
                    rocm_sparse_detail::screenPoolsFP32Tiled8x64<KChunk><<<grid, 256, 0, stream>>>(p);
                }
                else
                {
                    constexpr int KChunk = 64;
                    const dim3 grid((p.row_capacity + 3) / 4, (p.block_capacity + KChunk - 1) / KChunk);
                    rocm_sparse_detail::screenPoolsFP32Tiled4x64<KChunk><<<grid, 256, 0, stream>>>(p);
                }
                checkLaunch();
                return false;
            case QwenSparseDecodeScreenMode::TwoSlice:
                rocm_sparse_detail::prepareQueryQ8Kernel<ClearMultiHist, 2><<<select_rows, 128, 0, stream>>>(p);
                checkLaunch();
                if (p.terminal_row_only || p.row_capacity == 1)
                {
                    const int grid_x = (p.block_capacity + 63) / 64;
                    rocm_sparse_detail::screenPools2QSingleRow256BF16<<<grid_x, 256, 0, stream>>>(p);
                }
                else
                {
                    constexpr int KChunk = 64;
                    const dim3 grid((p.row_capacity + 3) / 4, (p.block_capacity + KChunk - 1) / KChunk);
                    rocm_sparse_detail::screenPools2QTiled4x64BF16<KChunk><<<grid, 256, 0, stream>>>(p);
                }
                checkLaunch();
                return false;
            case QwenSparseDecodeScreenMode::OneSlice:
                rocm_sparse_detail::prepareQueryQ8Kernel<ClearMultiHist, 0><<<select_rows, 128, 0, stream>>>(p);
                checkLaunch();
                if (p.terminal_row_only || p.row_capacity == 1)
                {
                    const int grid_x = (p.block_capacity + 63) / 64;
                    rocm_sparse_detail::screenPools1QSingleRow256BF16<<<grid_x, 256, 0, stream>>>(p);
                }
                else
                {
                    constexpr int KChunk = 128;
                    const dim3 grid((p.row_capacity + 15) / 16, (p.block_capacity + KChunk - 1) / KChunk);
                    rocm_sparse_detail::screenPools1QTiled16x16BF16<KChunk><<<grid, 256, 0, stream>>>(p);
                }
                checkLaunch();
                return false;
            case QwenSparseDecodeScreenMode::Auto:
                return false;
            }
            return false;
        };

        const bool use_multi_cta = (select_rows <= 16) && (p.block_capacity >= 2048);
        if (use_multi_cta)
        {
            const bool fused_hist_emitted =
                launchDecodeScreen.template operator()<true>(resolveDecodeMode(select_rows));
            const int P = std::min(16, p.block_capacity / 1024);
            const int slice_cap = (p.block_capacity / P) & ~1;
            if (!fused_hist_emitted)
            {
                rocm_sparse_detail::histBF16Dual992MultiCTAKernel<<<dim3(P, select_rows), 256, 0, stream>>>(p, P, slice_cap);
                checkLaunch();
            }
            rocm_sparse_detail::refineSliceMultiCTAKernel<<<dim3(P, select_rows), 256, 0, stream>>>(p, P, slice_cap);
            checkLaunch();
            rocm_sparse_detail::mergeSlicesMultiCTAKernel<<<select_rows, 256, 0, stream>>>(p, P, slice_cap);
            checkLaunch();
        }
        else if (select_rows <= 16)
        {
            launchDecodeScreen.template operator()<false>(resolveDecodeMode(select_rows));
            rocm_sparse_detail::refineAndSelectSingleCTAKernel<<<select_rows, 256, 0, stream>>>(p);
            checkLaunch();
        }
        else
        {
            // Phase 2A v2 BF16 prefill lane:
            // 16x64 uint4 sdot4 + swizzled K-tile grid + LDS-staged branchless BF16 Joint ReLU,
            // paired 1-to-1 with 10-bit dual BF16 hist + DefIn skip + 16-lane zero-ds_bpermute DPP refine.
            rocm_sparse_detail::prepareQueryQ8Kernel<false, 0><<<select_rows, 128, 0, stream>>>(p);
            checkLaunch();
            constexpr int KChunk = 256;
            const dim3 grid((select_rows + 15) / 16, (p.block_capacity + KChunk - 1) / KChunk);
            rocm_sparse_detail::screenPoolsQ8Tiled16x64BF16<KChunk><<<grid, 256, 0, stream>>>(p);
            checkLaunch();
            rocm_sparse_detail::refineAndSelectSingleCTAKernel<<<select_rows, 256, 0, stream>>>(p);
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
        rocm_sparse_detail::scorePools<<<dim3((p.block_capacity + 7) / 8, score_rows), 256, 0, stream>>>(p);
    }
    checkLaunch();
    rocmQwenSparseSelectPools(p, stream);
}
void rocmQwenSparseSelectPools(const QwenSparseIndexer &p, hipStream_t stream)
{
    requireStream(stream);
    validateQwenSparseSelection(p);
    const int select_rows = p.terminal_row_only ? 1 : p.row_capacity;
    switch (p.pool_selection)
    {
    case QwenSparsePoolSelection::Installed:
        if (p.terminal_row_only || p.row_capacity <= attention::kMaxGroupedVerifierAttentionRows)
            rocm_sparse_detail::selectPoolsWide<<<select_rows, 256, 0, stream>>>(p);
        else rocm_sparse_detail::selectPools<<<(p.row_capacity + 7) / 8, 256, 0, stream>>>(p);
        break;
    case QwenSparsePoolSelection::Bounded256_512:
        rocm_sparse_detail::selectPoolsBounded<256, 512><<<select_rows, 256, 0, stream>>>(p); break;
    case QwenSparsePoolSelection::Bounded512_512:
        rocm_sparse_detail::selectPoolsBounded<512, 512><<<select_rows, 256, 0, stream>>>(p); break;
    case QwenSparsePoolSelection::Bounded1024_1024:
        rocm_sparse_detail::selectPoolsBounded<1024, 1024><<<select_rows, 256, 0, stream>>>(p); break;
    default: throw std::invalid_argument("QSA selection policy is unknown");
    }
    checkLaunch();
}

void rocmQwenSparseAttention(const QwenSparseAttention &p, hipStream_t stream)
{
    requireStream(stream);
    validateQwenSparseAttentionArithmetic(p.arithmetic,DeviceType::ROCm);
    if(p.arithmetic==QwenSparseAttentionArithmetic::TileFP16WithFP32Totals ||
       p.arithmetic==QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33) {
        rocmQwenSparseFP16Attention(p,stream);
        return;
    }
    validateQwenSparseAttention(p);
    if (p.terminal_row_only)
        throw std::invalid_argument("ROCm Qwen sparse terminal_row_only requires native FP16 prefill FA2 attention");
    if (!p.gpu_partials) throw std::invalid_argument("ROCm Qwen sparse attention requires admitted fixed-partition scratch");
    if (detail::isRotated(p.kv.keys))
    {
        rocm_sparse_detail::rotateQueries<<<dim3(p.row_capacity, p.query_heads), 256, 0, stream>>>(p);
        checkLaunch();
    }
    rocm_sparse_detail::dispatchAttention(p.kv, [&]<TensorType Key, TensorType Value>() {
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
            if (alignedQ81 && supportedTransform && !detail::isRotated(p.kv.values) && p.query_heads > 0)
            {
                if (p.row_capacity > 16 && !transforms &&
                    p.kv.keys.token_stride_bytes == p.kv.values.token_stride_bytes &&
                    static_cast<std::uint64_t>(p.token_capacity) * p.kv.keys.token_stride_bytes <= 0x7fffffffull)
                {
                    const int headGroups6 = qsaHeadSlotGridY(p.query_head_start, p.query_heads, p.gqa_group_size, 6);
                    rocm_sparse_detail::selectedAttentionQ81PrefillFA2FD2ROCm
                        <<<dim3(p.row_capacity, headGroups6, 1), 128, 0, stream>>>(p);
                    return;
                }
                const auto launchQ81 = [&]<bool TransformKeys, bool CanonicalTheta>() {
                    if (p.row_capacity == 1)
                    {
                        rocm_sparse_detail::selectedAttentionQ81Tile8U4Bal8ROCm<TransformKeys, CanonicalTheta, 1>
                            <<<dim3(p.row_capacity, p.query_heads, QwenSparsePartitions), 256, 0, stream>>>(p);
                    }
                    else if (p.query_heads >= 12 && p.row_capacity > 8)
                    {
                        const int headGroups12 = qsaHeadSlotGridY(p.query_head_start, p.query_heads, p.gqa_group_size, 12);
                        rocm_sparse_detail::selectedAttentionQ81Tile8U4Bal8ROCm<TransformKeys, CanonicalTheta, 12>
                            <<<dim3(p.row_capacity, headGroups12, QwenSparsePartitions), 256, 0, stream>>>(p);
                    }
                    else if (p.query_heads >= 6)
                    {
                        const int headGroups6 = qsaHeadSlotGridY(p.query_head_start, p.query_heads, p.gqa_group_size, 6);
                        rocm_sparse_detail::selectedAttentionQ81Tile8U4Bal8ROCm<TransformKeys, CanonicalTheta, 6>
                            <<<dim3(p.row_capacity, headGroups6, QwenSparsePartitions), 256, 0, stream>>>(p);
                    }
                    else if (p.query_heads >= 2)
                    {
                        const int headGroups2 = qsaHeadSlotGridY(p.query_head_start, p.query_heads, p.gqa_group_size, 2);
                        rocm_sparse_detail::selectedAttentionQ81Tile8U4Bal8ROCm<TransformKeys, CanonicalTheta, 2>
                            <<<dim3(p.row_capacity, headGroups2, QwenSparsePartitions), 256, 0, stream>>>(p);
                    }
                    else
                    {
                        rocm_sparse_detail::selectedAttentionQ81Tile8U4Bal8ROCm<TransformKeys, CanonicalTheta, 1>
                            <<<dim3(p.row_capacity, p.query_heads, QwenSparsePartitions), 256, 0, stream>>>(p);
                    }
                };
                if (!transforms)
                    launchQ81.template operator()<false, false>();
                else if (p.kv.key_rotary_source == QwenSparseRotarySource::CanonicalEngineTheta)
                    launchQ81.template operator()<true, true>();
                else
                    launchQ81.template operator()<true, false>();
                checkLaunch();
                const int reduceHeadPairs = (p.query_heads + 1) / 2;
                rocm_sparse_detail::reduceAttentionPartitionsQ81Wave64DualHROCm
                    <<<dim3(p.row_capacity, reduceHeadPairs), 64, 0, stream>>>(p);
                return;
            }
        }
        if constexpr(Key==TensorType::TQ4 || Key==TensorType::TQ8)
            rocm_sparse_detail::selectedAttentionPartitions<Key,Value,false><<<dim3(p.row_capacity,p.query_heads,QwenSparsePartitions),256,0,stream>>>(p);
        else if(p.kv.key_policy.transformsOnRead())
            rocm_sparse_detail::selectedAttentionPartitions<Key,Value,true><<<dim3(p.row_capacity,p.query_heads,QwenSparsePartitions),256,0,stream>>>(p);
        else rocm_sparse_detail::selectedAttentionPartitions<Key,Value,false><<<dim3(p.row_capacity,p.query_heads,QwenSparsePartitions),256,0,stream>>>(p);
        checkLaunch();
        rocm_sparse_detail::reduceAttentionPartitions<Value><<<dim3(p.row_capacity, p.query_heads), 256, 0, stream>>>(p);
    });
    checkLaunch();
}
void rocmQwenSparseFP16TilesOnly(const QwenSparseAttention& p, hipStream_t stream)
{
    requireStream(stream);
    if(p.arithmetic!=QwenSparseAttentionArithmetic::TileFP16WithFP32Totals &&
       p.arithmetic!=QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33)
        throw std::invalid_argument("ROCm FP16 tiled entry requires a sealed FP16 arithmetic program");
    validateQwenSparseAttention(p);
    if (!p.gpu_partials || p.kv.keys.codec != TensorType::FP16 || p.kv.values.codec != TensorType::FP16)
        throw std::invalid_argument("ROCm FP16 tiled attention requires native FP16 KV and admitted program-specific scratch");
    for (const auto* bank : {&p.kv.keys, &p.kv.values})
        if (reinterpret_cast<std::uintptr_t>(bank->data) % 16 || bank->token_stride_bytes % 16 || bank->head_stride_bytes % 16)
            throw std::invalid_argument("ROCm FP16 tiled attention requires16-byte aligned native bank rows");
    if (p.kv.key_policy.transformsOnRead() && p.kv.key_rotary_dim != 64)
        throw std::invalid_argument("ROCm FP16 tiled attention requires the explicit64-coordinate pre-RoPE policy");
    const auto launch = [&]<int Parts>() {
        constexpr int GroupHeads = Parts == 33 ? 6 : 4;
        constexpr int Threads = GroupHeads * 64;
        const int headGroups = qsaHeadSlotGridY(p.query_head_start, p.query_heads, p.gqa_group_size, GroupHeads);
        if constexpr (Parts == 8)
        {
            if (p.row_capacity > 16 && !p.kv.key_policy.transformsOnRead())
            {
                if ((p.query_head_start % 6) == 0 && (p.query_heads % 6) == 0 && (p.gqa_group_size % 6) == 0)
                {
                    const dim3 mqGrid((p.row_capacity + 3) / 4, p.query_heads / 6, Parts);
                    rocm_sparse_detail::selectedAttentionFP16PrefillMQ4Tiles<4, 6, false><<<mqGrid, 384, 0, stream>>>(p);
                }
                else
                {
                    const dim3 mqGrid((p.row_capacity + 3) / 4, headGroups, Parts);
                    rocm_sparse_detail::selectedAttentionFP16PrefillMQ4Tiles<4, 4, false><<<mqGrid, Threads, 0, stream>>>(p);
                }
                checkLaunch();
                return;
            }
        }
        const dim3 grid(p.row_capacity, headGroups, Parts);
        if (p.kv.key_policy.transformsOnRead())
            rocm_sparse_detail::selectedAttentionFP16Tiles<true,Parts><<<grid,Threads,0,stream>>>(p);
        else if constexpr (Parts == 33)
        {
            if (p.row_capacity >= 2)
                rocm_sparse_detail::selectedAttentionFP16Tiles33_512T<<<grid, 512, 0, stream>>>(p);
            else
                rocm_sparse_detail::selectedAttentionFP16Tiles<false, 33><<<grid, 1024, 0, stream>>>(p);
        }
        else
        {
            rocm_sparse_detail::selectedAttentionFP16Tiles<false,Parts><<<grid,Threads,0,stream>>>(p);
        }
        checkLaunch();
    };
    if(p.arithmetic==QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33)
        launch.template operator()<33>();
    else
        launch.template operator()<8>();
}
void rocmQwenSparseFP16AttentionG12(const QwenSparseAttention &p, hipStream_t stream)
{
    requireStream(stream);
    if (p.arithmetic != QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33)
        throw std::invalid_argument("rocmQwenSparseFP16AttentionG12 requires TileFP16WithFP32Totals33");
    validateQwenSparseAttention(p);
    if (!p.gpu_partials || p.kv.keys.codec != TensorType::FP16 || p.kv.values.codec != TensorType::FP16 ||
        p.kv.key_policy.transformsOnRead() || detail::isRotated(p.kv.values))
        throw std::invalid_argument("rocmQwenSparseFP16AttentionG12 requires post-RoPE native FP16 KV and admitted scratch");
    for (const auto *bank : {&p.kv.keys, &p.kv.values})
        if (reinterpret_cast<std::uintptr_t>(bank->data) % 16 ||
            bank->token_stride_bytes % 16 || bank->head_stride_bytes % 16)
            throw std::invalid_argument("rocmQwenSparseFP16AttentionG12 requires 16-byte aligned native bank rows");
    const int kvGroups = qsaHeadSlotGridY(p.query_head_start, p.query_heads, p.gqa_group_size, 12);
    rocm_sparse_detail::selectedAttentionFP16Tiles33G12<<<dim3(p.row_capacity, kvGroups, 33), 1024, 0, stream>>>(p);
    checkLaunch();
    rocm_sparse_detail::reduceAttentionPartitionsFP16_33
        <<<dim3(p.row_capacity, p.query_heads), 256, 0, stream>>>(p);
    checkLaunch();
}
void rocmQwenSparseFP16Attention(const QwenSparseAttention& p, hipStream_t stream)
{
    requireStream(stream);
    if (p.arithmetic == QwenSparseAttentionArithmetic::TileFP16WithFP32Totals &&
        p.row_capacity > 16 &&
        !p.kv.key_policy.transformsOnRead() &&
        !detail::isRotated(p.kv.values) &&
        p.query_heads > 0)
    {
        validateQwenSparseAttention(p);
        if (p.kv.keys.codec != TensorType::FP16 || p.kv.values.codec != TensorType::FP16)
            throw std::invalid_argument("ROCm FP16 tiled attention requires native FP16 KV");
        for (const auto *bank : {&p.kv.keys, &p.kv.values})
            if (reinterpret_cast<std::uintptr_t>(bank->data) % 16 ||
                bank->token_stride_bytes % 16 || bank->head_stride_bytes % 16)
                throw std::invalid_argument("ROCm FP16 tiled attention requires 16-byte aligned native bank rows");
        const int qBlocks = p.terminal_row_only ? 1 : ((p.row_capacity + 15) / 16);
        const int reduceRows = p.terminal_row_only ? 1 : p.row_capacity;
        if (p.row_capacity <= 128 && p.gpu_partials != nullptr)
        {
            const dim3 grid(p.query_heads, qBlocks, 4);
            rocm_sparse_detail::selectedAttentionFP16PrefillFA2<4, 2><<<grid, 256, 0, stream>>>(p);
            checkLaunch();
            rocm_sparse_detail::reduceAttentionPartitionsFA2<4><<<dim3(reduceRows, p.query_heads), 256, 0, stream>>>(p);
        }
        else
        {
            const dim3 grid(p.query_heads, qBlocks, 1);
            rocm_sparse_detail::selectedAttentionFP16PrefillFA2<1, 4><<<grid, 256, 0, stream>>>(p);
            if (!p.terminal_row_only && p.token_capacity > QwenSparseSelected)
            {
                checkLaunch();
                const int gqa = p.gqa_group_size;
                const int firstKvGroup = p.query_head_start / gqa;
                const int lastKvGroup = (p.query_head_start + p.query_heads - 1) / gqa;
                const int numKvGroups = lastKvGroup - firstKvGroup + 1;
                int maxGroupSize = 0;
                for (int g = firstKvGroup; g <= lastKvGroup; ++g)
                {
                    const int lo = std::max(0, g * gqa - p.query_head_start);
                    const int hi = std::min(p.query_heads, (g + 1) * gqa - p.query_head_start);
                    maxGroupSize = std::max(maxGroupSize, hi - lo);
                }
                // Single-head 32-bit positive byte-offset guard (overflow-safe; bit 31 guaranteed 0).
                const std::size_t kStride = p.kv.keys.token_stride_bytes;
                const bool useOff32 =
                    (kStride == p.kv.values.token_stride_bytes) &&
                    (kStride >= 512u) &&
                    (kStride < rocm_sparse_detail::kFA2SparseMaxOff32Bytes) &&
                    (static_cast<std::uint64_t>(p.token_capacity) <
                     rocm_sparse_detail::kFA2SparseMaxOff32Bytes / static_cast<std::uint64_t>(kStride));
                const dim3 sparseGrid(numKvGroups, p.row_capacity, 1);
                if (maxGroupSize > 6)
                {
                    // Wide12=true: 256 threads (4 waves x 3 heads), 8,448 B LDS, 64 VGPRs (4 CTAs/CU on gfx906).
                    if (useOff32)
                        rocm_sparse_detail::selectedAttentionFP16PrefillFA2Sparse1Row<true, true><<<sparseGrid, 256, 0, stream>>>(p);
                    else
                        rocm_sparse_detail::selectedAttentionFP16PrefillFA2Sparse1Row<true, false><<<sparseGrid, 256, 0, stream>>>(p);
                }
                else
                {
                    // Wide12=false: 128 threads (2 waves x 3 heads), 8,448 B LDS, 73 VGPRs (6 CTAs/CU = 12 waves/CU on gfx906).
                    if (useOff32)
                        rocm_sparse_detail::selectedAttentionFP16PrefillFA2Sparse1Row<false, true><<<sparseGrid, 128, 0, stream>>>(p);
                    else
                        rocm_sparse_detail::selectedAttentionFP16PrefillFA2Sparse1Row<false, false><<<sparseGrid, 128, 0, stream>>>(p);
                }
            }
        }
        checkLaunch();
        return;
    }
    if (p.terminal_row_only)
        throw std::invalid_argument("ROCm FP16 terminal_row_only requires prefill FA2 geometry (>16 rows, post-RoPE FP16 KV)");
    rocmQwenSparseFP16TilesOnly(p, stream);
    if(p.arithmetic==QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33)
        rocm_sparse_detail::reduceAttentionPartitionsFP16_33
            <<<dim3(p.row_capacity,p.query_heads),256,0,stream>>>(p);
    else
        rocm_sparse_detail::reduceAttentionPartitions<TensorType::FP16,8>
            <<<dim3(p.row_capacity,p.query_heads),256,0,stream>>>(p);
    checkLaunch();
}


void rocmQwenSparseSnapshotPrior(const QwenSparsePriorSnapshot& p,void* rawStream)
{
    const auto stream=static_cast<hipStream_t>(rawStream);
    requireStream(stream);validateQwenSparsePriorSnapshot(p);
    rocm_sparse_detail::snapshotPrior<<<1,128,0,stream>>>(p);checkLaunch();
}
namespace
{
struct QwenSparsePartialCommitBatchPacket
{
    int count;
    QwenSparsePartialCommit entries[16];
};

__global__ __launch_bounds__(128, 2)
void commitPartialBatched(QwenSparsePartialCommitBatchPacket pkt)
{
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= pkt.count)
        return;
    const QwenSparsePartialCommit p = pkt.entries[idx];
    const auto r = rocm_sparse_detail::replay(
        p.replay,
        p.acceptance.candidates().rowsPerRequest(),
        p.transaction_prior ? p.token_capacity : 0x7fffffff);
    rocm_sparse_detail::require(
        !p.transaction_prior || p.transaction_prior->row_capacity == p.acceptance.candidates().rowsPerRequest());
    const int accepted = p.acceptance.resolveNative(0);
    rocm_sparse_detail::require(accepted >= 0 && accepted <= r.live_rows);
    if (r.live_rows == 0 || (accepted == 0 && !p.transaction_prior))
        return;
    const int total = r.prefix_tokens + accepted;
    const int begin = total / 4 * 4;
    const int d = static_cast<int>(threadIdx.x);
    float values[3];
    for (int member = 0; member < total % 4; ++member)
    {
        const int token = begin + member;
        values[member] = token < r.prefix_tokens
            ? p.prior_partial[std::size_t(token - (r.prefix_tokens / 4) * 4) * 128 + d]
            : p.raw_keys[std::size_t(token - r.prefix_tokens) * 128 + d];
    }
    __syncthreads();
    for (int member = 0; member < total % 4; ++member)
        p.partial_keys[member * 128 + d] = values[member];
    if (d == 0 && p.work_counters.bound())
        rocm_sparse_detail::require(addNativeCounter64(
            p.work_counters.metric(QwenSparseWorkCounter::AcceptedPayload),
            std::uint64_t(total % 4) * 128 * sizeof(float)));
}
} // namespace

void rocmQwenSparseCommitPartial(const QwenSparsePartialCommit &p, hipStream_t stream)
{
    requireStream(stream);
    validateQwenSparsePartialCommit(p);
    rocm_sparse_detail::commitPartial<<<1, 128, 0, stream>>>(p);
    checkLaunch();
}
void rocmQwenSparseCommitPartialBatched(const QwenSparsePartialCommit *params, std::size_t count, hipStream_t stream)
{
    requireStream(stream);
    if (count == 0)
        return;
    if (!params)
        throw std::invalid_argument("ROCm Qwen sparse batched commitPartial received null entries");
    if (count == 1)
    {
        rocmQwenSparseCommitPartial(params[0], stream);
        return;
    }
    for (std::size_t base = 0; base < count; base += 16)
    {
        const std::size_t n = std::min<std::size_t>(count - base, 16);
        const QwenSparsePartialCommit &p0 = params[base];
        QwenSparsePartialCommitBatchPacket pkt{
            static_cast<int>(n),
            {p0, p0, p0, p0, p0, p0, p0, p0, p0, p0, p0, p0, p0, p0, p0, p0}};
        for (std::size_t i = 0; i < n; ++i)
        {
            validateQwenSparsePartialCommit(params[base + i]);
            pkt.entries[i] = params[base + i];
        }
        commitPartialBatched<<<static_cast<unsigned>(n), 128, 0, stream>>>(pkt);
        checkLaunch();
    }
}
void rocmQwenSparseQuantizePoolsRange(
    const float *pooled_keys, QwenSparsePoolQ8Record *pooled_keys_q8,
    int first_block, int block_count, hipStream_t stream)
{
    requireStream(stream);
    if (first_block < 0 || block_count < 0)
        throw std::invalid_argument("ROCm Qwen sparse Q8 pool quantization requires nonnegative block range");
    if (block_count == 0)
        return;
    if (!pooled_keys || !pooled_keys_q8)
        throw std::invalid_argument("ROCm Qwen sparse Q8 pool quantization requires non-null device banks");
    if (reinterpret_cast<std::uintptr_t>(pooled_keys) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(pooled_keys_q8) % alignof(QwenSparsePoolQ8Record) != 0)
        throw std::invalid_argument("ROCm Qwen sparse Q8 pool quantization requires aligned device banks");
    rocm_sparse_detail::quantizePoolsRangeKernel<<<static_cast<unsigned>(block_count), 128, 0, stream>>>(
        pooled_keys, pooled_keys_q8, first_block, block_count);
    checkLaunch();
}
namespace
{
/** @brief Typed HIP implementation of the compute-stage sparse primitive boundary. */
class ROCmQwenSparseAttentionKernels final : public IQwenSparseAttentionKernels
{
public:
    /** @copydoc IQwenSparseAttentionKernels::indexer */
    void indexer(const QwenSparseIndexer &p, void *stream) const override
    {
        auto hipStream = static_cast<hipStream_t>(stream);
        if (p.query_demand == QwenSparseQueryDemand::ProvenNoRanking)
            rocmQwenSparseIndexerProvenNoRankingFused(p, hipStream);
        else
            rocmQwenSparseIndexer(p, hipStream);
    }
    /** @copydoc IQwenSparseAttentionKernels::attention */
    void attention(const QwenSparseAttention &p, void *stream) const override
    {
        auto hipStream = static_cast<hipStream_t>(stream);
        if (p.arithmetic == QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33 &&
            !p.terminal_row_only &&
            p.gpu_partials != nullptr &&
            p.kv.keys.codec == TensorType::FP16 &&
            p.kv.values.codec == TensorType::FP16 &&
            !p.kv.key_policy.transformsOnRead() &&
            !detail::isRotated(p.kv.values) &&
            p.query_heads > 0 &&
            (reinterpret_cast<std::uintptr_t>(p.kv.keys.data) % 16 == 0) &&
            (p.kv.keys.token_stride_bytes % 16 == 0) &&
            (p.kv.keys.head_stride_bytes % 16 == 0) &&
            (reinterpret_cast<std::uintptr_t>(p.kv.values.data) % 16 == 0) &&
            (p.kv.values.token_stride_bytes % 16 == 0) &&
            (p.kv.values.head_stride_bytes % 16 == 0))
        {
            requireStream(hipStream);
            validateQwenSparseAttention(p);
            const int gqa = p.gqa_group_size;
            const int firstKvGroup = p.query_head_start / gqa;
            const int lastKvGroup = (p.query_head_start + p.query_heads - 1) / gqa;
            int maxGroupSize = 0;
            for (int g = firstKvGroup; g <= lastKvGroup; ++g)
            {
                const int lo = std::max(0, g * gqa - p.query_head_start);
                const int hi = std::min(p.query_heads, (g + 1) * gqa - p.query_head_start);
                maxGroupSize = std::max(maxGroupSize, hi - lo);
            }
            if (maxGroupSize > 6 && p.row_capacity >= 2)
            {
                const std::size_t kStride = p.kv.keys.token_stride_bytes;
                const bool useOff32 =
                    (kStride == p.kv.values.token_stride_bytes) &&
                    (kStride >= 512u) &&
                    (kStride < rocm_sparse_detail::kFA2SparseMaxOff32Bytes) &&
                    (static_cast<std::uint64_t>(p.token_capacity) <
                     rocm_sparse_detail::kFA2SparseMaxOff32Bytes / static_cast<std::uint64_t>(kStride));
                const int kvGroups = qsaHeadSlotGridY(p.query_head_start, p.query_heads, gqa, 12);
                const dim3 grid(p.row_capacity, kvGroups, 33);
                if (useOff32)
                    rocm_sparse_detail::selectedAttentionFP16Tiles33_vQ3H<true, true><<<grid, 256, 0, hipStream>>>(p);
                else
                    rocm_sparse_detail::selectedAttentionFP16Tiles33_vQ3H<true, false><<<grid, 256, 0, hipStream>>>(p);
                checkLaunch();
                rocm_sparse_detail::reduceAttentionPartitionsFP16_33_64T
                    <<<dim3(p.row_capacity, p.query_heads), 64, 0, hipStream>>>(p);
                checkLaunch();
                return;
            }
        }
        rocmQwenSparseAttention(p, hipStream);
    }
    /** @copydoc IQwenSparseAttentionKernels::prepareReplay */
    void prepareReplay(const QwenSparsePrepareReplay &p,void *stream) const override { rocmQwenSparsePrepareReplay(p,stream); }
    /** @copydoc IQwenSparseAttentionKernels::snapshotPrior */
    void snapshotPrior(const QwenSparsePriorSnapshot& p,void* stream) const override { rocmQwenSparseSnapshotPrior(p,stream); }
    /** @copydoc IQwenSparseAttentionKernels::commitPartial */
    void commitPartial(const QwenSparsePartialCommit &p, void *stream) const override { rocmQwenSparseCommitPartial(p, static_cast<hipStream_t>(stream)); }
    /** @copydoc IQwenSparseAttentionKernels::retainCandidates */
    void retainCandidates(const QwenSparseCandidateRetention &p,void *stream) const override
    {
        rocmQwenStateTransfer(qwenSparseCandidateTransfer(p),stream);
    }
};
}
std::unique_ptr<IQwenSparseAttentionKernels> createROCmQwenSparseAttentionKernels()
{
    return std::make_unique<ROCmQwenSparseAttentionKernels>();
}
void rocmQwenSparseQuantizePoolsRangeOnStream(
    const float *pooled_keys, QwenSparsePoolQ8Record *pooled_keys_q8,
    int first_block, int block_count, void *stream)
{
    rocmQwenSparseQuantizePoolsRange(
        pooled_keys, pooled_keys_q8, first_block, block_count, static_cast<hipStream_t>(stream));
}

void rocmQwenSparseScreenIntervalsOnly(const QwenSparseIndexer &p, hipStream_t stream)
{
    requireStream(stream);
    validateQwenSparseIndexer(p);
    if (!p.pooled_keys_q8 || !p.query_q8_meta || p.block_capacity <= QwenSparseBlocks)
        throw std::invalid_argument("rocmQwenSparseScreenIntervalsOnly requires Q8 screening banks and block_capacity > 512");
    const int select_rows = p.terminal_row_only ? 1 : p.row_capacity;
    if (select_rows > 16)
    {
        rocm_sparse_detail::prepareQueryQ8Kernel<false, 0><<<select_rows, 128, 0, stream>>>(p);
        checkLaunch();
        constexpr int KChunk = 256;
        const dim3 grid((select_rows + 15) / 16, (p.block_capacity + KChunk - 1) / KChunk);
        rocm_sparse_detail::screenPoolsQ8Tiled16x64BF16<KChunk><<<grid, 256, 0, stream>>>(p);
        checkLaunch();
        return;
    }
    const QwenSparseDecodeScreenMode mode = (p.decode_screen_mode != QwenSparseDecodeScreenMode::Auto)
        ? p.decode_screen_mode
        : QwenSparseDecodeScreenMode::FP32;
    switch (mode)
    {
    case QwenSparseDecodeScreenMode::FP32:
        rocm_sparse_detail::prepareQueryQ8Kernel<false, 1><<<select_rows, 128, 0, stream>>>(p);
        checkLaunch();
        if (p.terminal_row_only || p.row_capacity == 1)
            rocm_sparse_detail::screenPoolsFP32SingleRow256<<<(p.block_capacity + 63) / 64, 256, 0, stream>>>(p);
        else if (p.row_capacity > 4)
        {
            constexpr int KChunk = 64;
            rocm_sparse_detail::screenPoolsFP32Tiled8x64<KChunk>
                <<<dim3((p.row_capacity + 7) / 8, (p.block_capacity + KChunk - 1) / KChunk), 256, 0, stream>>>(p);
        }
        else
        {
            constexpr int KChunk = 64;
            rocm_sparse_detail::screenPoolsFP32Tiled4x64<KChunk>
                <<<dim3((p.row_capacity + 3) / 4, (p.block_capacity + KChunk - 1) / KChunk), 256, 0, stream>>>(p);
        }
        checkLaunch();
        break;
    case QwenSparseDecodeScreenMode::TwoSlice:
        rocm_sparse_detail::prepareQueryQ8Kernel<false, 2><<<select_rows, 128, 0, stream>>>(p);
        checkLaunch();
        if (p.terminal_row_only || p.row_capacity == 1)
            rocm_sparse_detail::screenPools2QSingleRow256BF16<<<(p.block_capacity + 63) / 64, 256, 0, stream>>>(p);
        else
        {
            constexpr int KChunk = 64;
            rocm_sparse_detail::screenPools2QTiled4x64BF16<KChunk>
                <<<dim3((p.row_capacity + 3) / 4, (p.block_capacity + KChunk - 1) / KChunk), 256, 0, stream>>>(p);
        }
        checkLaunch();
        break;
    case QwenSparseDecodeScreenMode::OneSlice:
        rocm_sparse_detail::prepareQueryQ8Kernel<false, 0><<<select_rows, 128, 0, stream>>>(p);
        checkLaunch();
        if (p.terminal_row_only || p.row_capacity == 1)
            rocm_sparse_detail::screenPools1QSingleRow256BF16<<<(p.block_capacity + 63) / 64, 256, 0, stream>>>(p);
        else
        {
            constexpr int KChunk = 128;
            rocm_sparse_detail::screenPools1QTiled16x16BF16<KChunk>
                <<<dim3((p.row_capacity + 15) / 16, (p.block_capacity + KChunk - 1) / KChunk), 256, 0, stream>>>(p);
        }
        checkLaunch();
        break;
    case QwenSparseDecodeScreenMode::Auto:
        break;
    }
}
}
