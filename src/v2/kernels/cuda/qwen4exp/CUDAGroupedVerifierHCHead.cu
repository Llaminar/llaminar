/**
 * @file CUDAGroupedVerifierHCHead.cu
 * @brief Persistent cooperative CUDA terminal HC Head megakernels (`M = 1` Q8_0 2-barrier
 *        4-CTA/SM fast path for SingleQ8 & TwoTermQ8, plus complete all-19-codebook M = 1..16).
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCHead.h"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/OriginalSingleQ8Block32.cuh"
#include "kernels/cuda/moe/CUDARetainedHCPrefix.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierFloat.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace llaminar2::cudamoe_detail
{
    bool ensureCudaMoEIQGridTablesInitialized(int device_ordinal);
}

namespace llaminar2::cuda::grouped_verifier_hc_head
{
namespace
{
    constexpr unsigned kThreads = 256u;

    __device__ __forceinline__ int2 ldGlobalCsInt2(const int2 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        int2 v;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ uint16_t ldGlobalCsU16(const uint16_t *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint16_t v;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ void prefetchGlobalL2(const void *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
        (void)p;
#endif
    }

    /** @brief Exact optional ResidualWrite + 256-lane BranchRMSNorm + SingleQ8 across `4 * live` branches. */
    __device__ __forceinline__ void runWriteNormQ8(
        const GroupedVerifierHCHeadInvocation &inv,
        int live,
        std::int8_t *__restrict__ norm_codes,
        float *__restrict__ norm_scales,
        float *__restrict__ sh_norm256)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const int H = inv.hidden;
        const std::size_t h_sz = static_cast<std::size_t>(H);
        const unsigned blocks_h = static_cast<unsigned>(H) >> 5;
        const int total_branches = live * 4;

#pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_branches; task += static_cast<int>(gridDim.x))
        {
            const int row = task >> 2;
            const int br = task & 3;
            const std::size_t base = static_cast<std::size_t>(task) * h_sz;
            const float *gain = inv.norm_gain + static_cast<std::size_t>(br) * h_sz;
            float *trunk = inv.trunk_out + base;
            float *norm_out = inv.normalized_out + base;

            float partial = 0.0f;
            if (inv.has_previous_write)
            {
                const float gate = qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[task]);
                const float *res = inv.prev_write_residual + base;
                const float *blk = inv.prev_write_block + static_cast<std::size_t>(row) * h_sz;
                for (int c = static_cast<int>(tid); c < H; c += static_cast<int>(kThreads))
                {
                    const float x = qwen4exp::branch_norm_native::residualValue(res[c], gate, blk[c]);
                    trunk[c] = x;
                    partial = fmaf(x, x, partial);
                }
            }
            else
            {
                for (int c = static_cast<int>(tid); c < H; c += static_cast<int>(kThreads))
                {
                    const float x = trunk[c];
                    partial = fmaf(x, x, partial);
                }
            }

            const float total = qwen4exp::branch_norm_native::squareSum(partial, sh_norm256, tid, true);
            const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total, H, inv.hc_eps);

#pragma unroll 1
            for (unsigned b = warp; b < blocks_h; b += 8u)
            {
                const unsigned c = (b << 5) | lane;
                const float nv = qwen4exp::branch_norm_native::normalizedElement(trunk[c], inv_rms, gain[c]);
                norm_out[c] = nv;
                const std::size_t q_off = base + static_cast<std::size_t>(b << 5);
                const std::size_t s_off = static_cast<std::size_t>(task) * blocks_h + b;
                original_single_q8::publish(nv, true, norm_codes + q_off, norm_scales + s_off, nullptr, lane);
            }
            if (task + static_cast<int>(gridDim.x) < total_branches)
                __syncthreads();
        }
    }

    /** @brief Exact TwoTermQ8 warp-32 block quantization matching `GPUHCDownPublication.cuh`. */
    __device__ __forceinline__ void quantizeTwoTermBlock32(
        float value,
        std::int8_t *__restrict__ p_codes,
        float *__restrict__ p_scale,
        std::int8_t *__restrict__ r_codes,
        float *__restrict__ r_scale,
        unsigned lane)
    {
        float maximum = fabsf(value);
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, dist, 32));
        const float stored = hc_down_publication::scale(maximum);
        const int primary = hc_down_publication::quantize(value, stored);
        p_codes[lane] = static_cast<std::int8_t>(primary);
        const float residual = device_fp32_contract::add(
            value, -device_fp32_contract::multiply(stored, static_cast<float>(primary)));
        if (!isfinite(residual))
            __trap();
        float res_max = fabsf(residual);
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1)
            res_max = fmaxf(res_max, __shfl_xor_sync(0xffffffffu, res_max, dist, 32));
        const float res_scale = hc_down_publication::scale(res_max);
        r_codes[lane] = static_cast<std::int8_t>(hc_down_publication::quantize(residual, res_scale));
        if (lane == 0u)
        {
            *p_scale = stored;
            *r_scale = res_scale;
        }
    }

    /**
     * @brief Persistent 2-barrier 4-CTA/SM M=1 Q8_0 terminal HC Head megakernel (`R = 320`).
     *
     * - Phase 1: Optional `ResidualWrite` + exact `BranchRMSNorm` + `SingleQ8` (4 CTAs).
     * - Barrier 1 (`grid.sync()`).
     * - Phase 2: Flat warp-level `(part, subtile8)` streaming `ld.global.cs.v2.u32` `hc_down`
     *   (`46 * 40 = 1,840` warps -> 1 single wave on 320 CTAs * 8 warps = 2,560 warps!).
     * - Barrier 2 (`grid.sync()`).
     * - Phase 3 (ZERO Barrier 3!): Every CTA folds L2-hot `down_partials` -> `/4-SiLU` ->
     *   `SingleQ8` or `TwoTermQ8` directly into SMEM (`< 4 KB`), runs exact 8-channel x 4-branch
     *   streaming `hc_up` (`320` tiles = 1.000 wave on `320` CTAs!), and fuses `ResidualRead` ->
     *   `mixed_out` directly in registers!
     */
    template <bool TwoTermUp>
    __global__ __launch_bounds__(kThreads, 4)
    void cudaGroupedVerifierHCHeadM1Q8Kernel(
        const __grid_constant__ GroupedVerifierHCHeadInvocation inv)
    {
        constexpr unsigned kMaxR = 320u;
        constexpr unsigned kMaxRBlocks = 10u;
        const unsigned r_dim = static_cast<unsigned>(inv.low_rank);
        const unsigned r_blocks = r_dim >> 5;
        const unsigned r_half_blocks = r_blocks >> 1;

        const int live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live <= 0)
            return;
        if (live > inv.row_capacity)
            __trap();

        __shared__ union
        {
            float norm256[256];
            struct
            {
                alignas(16) std::int8_t p_codes[kMaxR];
                alignas(16) std::int8_t r_codes[TwoTermUp ? kMaxR : 16u];
                alignas(16) float p_scales[kMaxRBlocks];
                alignas(16) float r_scales[TwoTermUp ? kMaxRBlocks : 4u];
                float up_p[4][kMaxRBlocks][8];
                float up_r[TwoTermUp ? 4 : 1][TwoTermUp ? kMaxRBlocks : 1][TwoTermUp ? 8 : 1];
                float logit[4][8];
            } p3;
        } sh;

        auto grid = cooperative_groups::this_grid();
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *norm_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[0]);
        auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
        auto *down_p_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[2]);
        auto *down_p_scales = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
        auto *down_r_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[4]);
        auto *down_r_scales = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
        auto *down_partials = reinterpret_cast<float *>(sb + inv.scratch_off[6]);

        // Phase 1: Optional ResidualWrite + BranchRMSNorm + SingleQ8 (4 CTAs);
        // idle CTAs warm hc_down (3.48 MB <= 6 MB L2) via non-blocking prefetch.global.L2.
        if (bid < 4u)
        {
            runWriteNormQ8(inv, 1, norm_codes, norm_scales, sh.norm256);
        }
        else if (gdim > 4u)
        {
            const std::size_t p_lines =
                (static_cast<std::size_t>(inv.hc_down.weights.blocks_per_row) * r_dim * 32u) >> 7;
            const std::size_t s_lines =
                (static_cast<std::size_t>(inv.hc_down.weights.blocks_per_row) * r_dim * 2u) >> 7;
            const std::size_t cl = static_cast<std::size_t>(bid - 4u) * kThreads + tid;
            if (cl < p_lines)
                prefetchGlobalL2(inv.hc_down.weights.payload + (cl << 7));
            else if (cl - p_lines < s_lines)
                prefetchGlobalL2(static_cast<const unsigned char *>(inv.hc_down.weights.scales) + ((cl - p_lines) << 7));
        }
        grid.sync();

        // Phase 2: Flat warp-level 8-col (4 lanes/col x int2 = 256B coalesced) pipelined hc_down.
        const unsigned down_kb = static_cast<unsigned>(inv.hc_down.k_partitions);
        {
            const auto &wd = inv.hc_down.weights;
            const auto *wd_scales = static_cast<const uint16_t *>(wd.scales);
            const unsigned total_blocks = static_cast<unsigned>(wd.blocks_per_row);
            const unsigned bps = static_cast<unsigned>(inv.hc_down.blocks_per_partition);
            const unsigned sub_tiles = r_dim >> 3;
            const unsigned total_warps = gdim * 8u;
            const unsigned g_warp = bid * 8u + warp;
            const unsigned total_tasks = down_kb * sub_tiles;
            const unsigned col_in_sub = lane >> 2;
            const unsigned q_part = lane & 3u;

#pragma unroll 1
            for (unsigned task = g_warp; task < total_tasks; task += total_warps)
            {
                const unsigned part = task / sub_tiles;
                const unsigned sub = task - part * sub_tiles;
                const unsigned col = (sub << 3) | col_in_sub;
                const unsigned b_begin = part * bps;
                const unsigned b_end = min(total_blocks, b_begin + bps);
                float sum = 0.0f;
                if (b_begin < b_end)
                {
                    unsigned elem = b_begin * r_dim + col;
                    int2 w_cur = ldGlobalCsInt2(
                        reinterpret_cast<const int2 *>(wd.payload + static_cast<std::size_t>(elem) * 32u) + q_part);
                    uint16_t sc_cur = (q_part == 0u) ? ldGlobalCsU16(wd_scales + elem) : 0u;
#pragma unroll 1
                    for (unsigned b = b_begin; b < b_end; ++b)
                    {
                        int2 w_nxt = make_int2(0, 0);
                        uint16_t sc_nxt = 0u;
                        if (b + 1u < b_end)
                        {
                            const unsigned ne = elem + r_dim;
                            w_nxt = ldGlobalCsInt2(
                                reinterpret_cast<const int2 *>(wd.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                            if (q_part == 0u)
                                sc_nxt = ldGlobalCsU16(wd_scales + ne);
                        }
                        const int2 a2 =
                            reinterpret_cast<const int2 *>(norm_codes + static_cast<std::size_t>(b) * 32u)[q_part];
                        int d = __dp4a(w_cur.y, a2.y, __dp4a(w_cur.x, a2.x, 0));
                        d += __shfl_xor_sync(0xffffffffu, d, 1);
                        d += __shfl_xor_sync(0xffffffffu, d, 2);
                        if (q_part == 0u)
                        {
                            const float ws = __half2float(__ushort_as_half(sc_cur));
                            sum = __fadd_rn(sum,
                                device_native_quantised_contract::singleScaleBlock(d, ws, norm_scales[b]));
                        }
                        w_cur = w_nxt;
                        sc_cur = sc_nxt;
                        elem += r_dim;
                    }
                }
                if (q_part == 0u)
                    down_partials[part * r_dim + col] = sum;
            }
        }
        grid.sync();

        // Phase 2b: r_blocks-CTA parallel fold of down_partials
        // -> /4-SiLU -> Q8 into compact scratch; idle CTAs warm hc_up into L2!
        if (bid < r_blocks)
        {
            if (warp == 0u)
            {
                for (unsigned blk = bid; blk < r_blocks; blk += gdim)
                {
                    const unsigned col = (blk << 5) | lane;
                    float raw = 0.0f;
                    const float *dp = down_partials + col;
                    unsigned p = 0u;
#pragma unroll 1
                    for (; p + 3u < down_kb; p += 4u)
                    {
                        const float v0 = dp[(p + 0u) * r_dim];
                        const float v1 = dp[(p + 1u) * r_dim];
                        const float v2 = dp[(p + 2u) * r_dim];
                        const float v3 = dp[(p + 3u) * r_dim];
                        raw = __fadd_rn(raw, v0);
                        raw = __fadd_rn(raw, v1);
                        raw = __fadd_rn(raw, v2);
                        raw = __fadd_rn(raw, v3);
                    }
                    for (; p < down_kb; ++p)
                        raw = __fadd_rn(raw, dp[p * r_dim]);
                    if (inv.hc_down.output != nullptr)
                        inv.hc_down.output[col] = raw;
                    const float scaled = raw * 0.25f;
                    const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                    if (!isfinite(val))
                        __trap();
                    if (inv.activated_down_out != nullptr)
                        inv.activated_down_out[col] = val;
                    if constexpr (TwoTermUp)
                    {
                        quantizeTwoTermBlock32(
                            val,
                            down_p_codes + (blk << 5), down_p_scales + blk,
                            down_r_codes + (blk << 5), down_r_scales + blk,
                            lane);
                    }
                    else
                    {
                        original_single_q8::publish(
                            val, true, down_p_codes + (blk << 5), down_p_scales + blk, nullptr, lane);
                    }
                }
            }
        }
        else if (gdim > r_blocks)
        {
            const std::size_t up_elems = static_cast<std::size_t>(r_blocks) * static_cast<std::size_t>(inv.hidden) * 4u;
            const std::size_t p_lines = (up_elems * 32u) >> 7;
            const std::size_t s_lines = (up_elems * 2u) >> 7;
            const std::size_t cl = static_cast<std::size_t>(bid - r_blocks) * kThreads + tid;
            if (cl < p_lines)
                prefetchGlobalL2(inv.hc_up.weights.payload + (cl << 7));
            else if (cl - p_lines < s_lines)
                prefetchGlobalL2(static_cast<const unsigned char *>(inv.hc_up.weights.scales) + ((cl - p_lines) << 7));
        }
        grid.sync();

        // Phase 3a: Stage compact quantized down vector into SMEM (single L2 broadcast!).
        if (tid < (r_dim >> 4))
        {
            reinterpret_cast<uint4 *>(sh.p3.p_codes)[tid] =
                reinterpret_cast<const uint4 *>(down_p_codes)[tid];
            if constexpr (TwoTermUp)
            {
                reinterpret_cast<uint4 *>(sh.p3.r_codes)[tid] =
                    reinterpret_cast<const uint4 *>(down_r_codes)[tid];
            }
        }
        if (tid < r_blocks)
        {
            sh.p3.p_scales[tid] = down_p_scales[tid];
            if constexpr (TwoTermUp)
                sh.p3.r_scales[tid] = down_r_scales[tid];
        }
        __syncthreads();

        // Phase 3b: Coalesced 8-channel x 4-branch streaming hc_up + fused ResidualRead -> mixed_out.
        const unsigned H = static_cast<unsigned>(inv.hidden);
        const unsigned n_up = H * 4u;
        const auto &wu = inv.hc_up.weights;
        const auto *wu_scales = static_cast<const uint16_t *>(wu.scales);
        const unsigned ch_tiles = H >> 3;
        const unsigned br_w = warp >> 1;  // 0..3
        const unsigned bk0 = (warp & 1u) * r_half_blocks;
        const unsigned ch_in_tile = lane >> 2; // 0..7
        const unsigned q_part = lane & 3u;     // 0..3

#pragma unroll 1
        for (unsigned tile = bid; tile < ch_tiles; tile += gdim)
        {
            const unsigned ch_base = tile << 3;
            const unsigned col = br_w * H + ch_base + ch_in_tile;
            unsigned elem = bk0 * n_up + col;
            int2 w_cur = ldGlobalCsInt2(
                reinterpret_cast<const int2 *>(wu.payload + static_cast<std::size_t>(elem) * 32u) + q_part);
            uint16_t sc_cur = (q_part == 0u) ? ldGlobalCsU16(wu_scales + elem) : 0u;
#pragma unroll 1
            for (unsigned j = 0u; j < r_half_blocks; ++j)
            {
                const unsigned bk = bk0 + j;
                int2 w_nxt = make_int2(0, 0);
                uint16_t sc_nxt = 0u;
                if (j + 1u < r_half_blocks)
                {
                    const unsigned ne = elem + n_up;
                    w_nxt = ldGlobalCsInt2(
                        reinterpret_cast<const int2 *>(wu.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                    if (q_part == 0u)
                        sc_nxt = ldGlobalCsU16(wu_scales + ne);
                }
                const int2 p2 = reinterpret_cast<const int2 *>(sh.p3.p_codes + bk * 32u)[q_part];
                int dp = __dp4a(w_cur.y, p2.y, __dp4a(w_cur.x, p2.x, 0));
                dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                dp += __shfl_xor_sync(0xffffffffu, dp, 2);
                int dr = 0;
                if constexpr (TwoTermUp)
                {
                    const int2 r2 = reinterpret_cast<const int2 *>(sh.p3.r_codes + bk * 32u)[q_part];
                    dr = __dp4a(w_cur.y, r2.y, __dp4a(w_cur.x, r2.x, 0));
                    dr += __shfl_xor_sync(0xffffffffu, dr, 1);
                    dr += __shfl_xor_sync(0xffffffffu, dr, 2);
                }
                if (q_part == 0u)
                {
                    const float ws = __half2float(__ushort_as_half(sc_cur));
                    sh.p3.up_p[br_w][bk][ch_in_tile] =
                        device_native_quantised_contract::singleScaleBlock(dp, ws, sh.p3.p_scales[bk]);
                    if constexpr (TwoTermUp)
                    {
                        sh.p3.up_r[br_w][bk][ch_in_tile] =
                            device_native_quantised_contract::singleScaleBlock(dr, ws, sh.p3.r_scales[bk]);
                    }
                }
                w_cur = w_nxt;
                sc_cur = sc_nxt;
                elem += n_up;
            }
            __syncthreads();

            if (tid < 32u)
            {
                const unsigned br = tid >> 3;
                const unsigned ch = tid & 7u;
                float sp = 0.0f;
                float sr = 0.0f;
#pragma unroll 1
                for (unsigned bk = 0u; bk < r_blocks; ++bk)
                {
                    sp = __fadd_rn(sp, sh.p3.up_p[br][bk][ch]);
                    if constexpr (TwoTermUp)
                        sr = __fadd_rn(sr, sh.p3.up_r[br][bk][ch]);
                }
                const float logit = TwoTermUp ? __fadd_rn(sp, sr) : sp;
                if (inv.hc_up.output != nullptr)
                    inv.hc_up.output[br * H + ch_base + ch] = logit;
                const float l0 = __shfl_sync(0xffffffffu, logit, ch);
                const float l1 = __shfl_sync(0xffffffffu, logit, 8u + ch);
                const float l2 = __shfl_sync(0xffffffffu, logit, 16u + ch);
                const float l3 = __shfl_sync(0xffffffffu, logit, 24u + ch);
                if (tid < 8u)
                {
                    const unsigned gc = ch_base + tid;
                    float mixed = 0.0f;
                    mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, l0, inv.normalized_out[0u * H + gc]);
                    mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, l1, inv.normalized_out[1u * H + gc]);
                    mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, l2, inv.normalized_out[2u * H + gc]);
                    mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, l3, inv.normalized_out[3u * H + gc]);
                    inv.mixed_out[gc] = mixed * 0.25f;
                }
            }
            if (tile + gdim < ch_tiles)
                __syncthreads();
        }
    }

    /** @brief Complete all-19-codebook M = 1..16 terminal HC Head cooperative megakernel (SingleQ8 & TwoTermQ8). */
    template <std::uint8_t DownCb, std::uint8_t UpCb = DownCb>
    __global__ __launch_bounds__(kThreads, 2)
    void cudaGroupedVerifierHCHeadGeneralKernel(
        const __grid_constant__ GroupedVerifierHCHeadInvocation inv)
    {
        const int live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live <= 0)
            return;
        if (live > inv.row_capacity)
            __trap();

        __shared__ union
        {
            float norm256[256];
            float parts[8][32];
            struct
            {
                float p[8][32];
                float r[8][32];
            } dual;
        } sh;

        auto grid = cooperative_groups::this_grid();
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const unsigned H = static_cast<unsigned>(inv.hidden);
        const unsigned R = static_cast<unsigned>(inv.low_rank);
        const unsigned blocks_4h = (4u * H) >> 5;
        const unsigned blocks_r = R >> 5;

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *norm_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[0]);
        auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
        auto *down_p_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[2]);
        auto *down_p_scales = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
        auto *down_r_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[4]);
        auto *down_r_scales = reinterpret_cast<float *>(sb + inv.scratch_off[5]);

        // Phase 1: Optional ResidualWrite + BranchRMSNorm + SingleQ8.
        runWriteNormQ8(inv, live, norm_codes, norm_scales, sh.norm256);
        grid.sync();

        // Phase 2: hc_down [R, 4*H] across all live rows.
        if (DownCb == 0u && inv.hc_down.isFloating())
        {
            grouped_verifier::runVerifierFloatProjection(
                inv.normalized_out, inv.hc_down, inv.hc_down.output, nullptr,
                live, inv.low_rank, static_cast<int>(bid), static_cast<int>(gdim), sh.norm256);
        }
        else
        {
            const auto &wd = inv.hc_down.weights;
            const auto *wd_scales = static_cast<const uint16_t *>(wd.scales);
            const unsigned kb = static_cast<unsigned>(inv.hc_down.k_partitions);
            const unsigned bps = static_cast<unsigned>(inv.hc_down.blocks_per_partition);
            const unsigned r_tiles = (R + 31u) >> 5;
            const unsigned total_tasks = static_cast<unsigned>(live) * r_tiles;
#pragma unroll 1
            for (unsigned task = bid; task < total_tasks; task += gdim)
            {
                const unsigned row = task / r_tiles;
                const unsigned col = ((task - row * r_tiles) << 5) | lane;
                const bool valid = (col < R);
                const std::int8_t *rc = norm_codes + static_cast<std::size_t>(row) * (4u * H);
                const float *rs = norm_scales + static_cast<std::size_t>(row) * blocks_4h;
                float total = 0.0f;
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
                {
                    const unsigned chunk = min(8u, kb - p_base);
                    float sum = 0.0f;
                    if (warp < chunk && valid)
                    {
                        const unsigned b0 = (p_base + warp) * bps;
                        const unsigned b1 = min(blocks_4h, b0 + bps);
#pragma unroll 1
                        for (unsigned b = b0; b < b1; ++b)
                        {
                            if constexpr (DownCb == 19u)
                            {
                                const std::size_t lin = static_cast<std::size_t>(b) * R + col;
                                const float ws = __half2float(__ushort_as_half(ldGlobalCsU16(wd_scales + lin)));
                                sum = __fadd_rn(sum, moe::retainedHCQ8Contribution(
                                    wd.payload + lin * 32u, rc + b * 32u, ws, rs[b]));
                            }
                            else if constexpr (DownCb != 0u)
                            {
                                sum = __fadd_rn(sum, ::llaminar2::cuda::retained_projection::retainedNativeQuantisedBlockContribution<DownCb>(
                                    wd, b, col, rc + b * 32u, rs[b]));
                            }
                            else
                            {
                                sum = __fadd_rn(sum, moe::retainedNativeQuantisedBlockDynamic(
                                    wd, b, col, rc + b * 32u, rs[b]));
                            }
                        }
                    }
                    if (warp < chunk)
                        sh.parts[warp][lane] = sum;
                    __syncthreads();
                    if (warp == 0u && valid)
                    {
#pragma unroll 1
                        for (unsigned dp = 0u; dp < chunk; ++dp)
                            total = __fadd_rn(total, sh.parts[dp][lane]);
                    }
                    __syncthreads();
                }
                if (warp == 0u && valid)
                    inv.hc_down.output[static_cast<std::size_t>(row) * R + col] = total;
            }
        }
        grid.sync();

        // Phase 3a: /4-SiLU (+ SingleQ8 or TwoTermQ8 when hc_up is quantised).
        float *act_down = inv.activated_down_out
            ? inv.activated_down_out
            : reinterpret_cast<float *>(sb + inv.scratch_off[6]);
        if (UpCb == 0u && inv.hc_up.isFloating())
        {
            retained_prefill::phasePrefillHCDownSiluFloatOnly(
                live, inv.low_rank, inv.hc_down.output, act_down, nullptr, 1,
                static_cast<int>(bid), static_cast<int>(gdim));
        }
        else
        {
            const unsigned total_blks = static_cast<unsigned>(live) * blocks_r;
            const unsigned g_warp = bid * 8u + warp;
            const unsigned total_warps = gdim * 8u;
#pragma unroll 1
            for (unsigned b = g_warp; b < total_blks; b += total_warps)
            {
                const std::size_t off = static_cast<std::size_t>(b) * 32u + lane;
                const float scaled = inv.hc_down.output[off] * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (!isfinite(val))
                    __trap();
                if (inv.activated_down_out != nullptr)
                    inv.activated_down_out[off] = val;
                if (inv.two_term_up)
                {
                    quantizeTwoTermBlock32(
                        val,
                        down_p_codes + static_cast<std::size_t>(b) * 32u, down_p_scales + b,
                        down_r_codes + static_cast<std::size_t>(b) * 32u, down_r_scales + b,
                        lane);
                }
                else
                {
                    original_single_q8::publish(
                        val, true, down_p_codes + static_cast<std::size_t>(b) * 32u, down_p_scales + b, nullptr, lane);
                }
            }
        }
        grid.sync();

        // Phase 3b: hc_up [4*H, R] (Floating, SingleQ8, or TwoTermQ8).
        if (UpCb == 0u && inv.hc_up.isFloating())
        {
            grouped_verifier::runVerifierFloatProjection(
                act_down, inv.hc_up, inv.hc_up.output, nullptr,
                live, 4 * inv.hidden, static_cast<int>(bid), static_cast<int>(gdim), sh.norm256);
        }
        else
        {
            const auto &wu = inv.hc_up.weights;
            const auto *wu_scales = static_cast<const uint16_t *>(wu.scales);
            const unsigned n_up = 4u * H;
            const unsigned kb = inv.two_term_up ? 1u : static_cast<unsigned>(inv.hc_up.k_partitions);
            const unsigned bps = inv.two_term_up ? blocks_r : static_cast<unsigned>(inv.hc_up.blocks_per_partition);
            const unsigned tiles = (n_up + 31u) >> 5;
            const unsigned total_tasks = static_cast<unsigned>(live) * tiles;
#pragma unroll 1
            for (unsigned task = bid; task < total_tasks; task += gdim)
            {
                const unsigned row = task / tiles;
                const unsigned col = ((task - row * tiles) << 5) | lane;
                const bool valid = (col < n_up);
                const std::int8_t *pc = down_p_codes + static_cast<std::size_t>(row) * R;
                const float *ps = down_p_scales + static_cast<std::size_t>(row) * blocks_r;
                const std::int8_t *rc = down_r_codes + static_cast<std::size_t>(row) * R;
                const float *rs = down_r_scales + static_cast<std::size_t>(row) * blocks_r;
                float tp = 0.0f;
                float tr = 0.0f;
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
                {
                    const unsigned chunk = min(8u, kb - p_base);
                    float sp = 0.0f, sr = 0.0f;
                    if (warp < chunk && valid)
                    {
                        const unsigned b0 = (p_base + warp) * bps;
                        const unsigned b1 = min(blocks_r, b0 + bps);
#pragma unroll 1
                        for (unsigned b = b0; b < b1; ++b)
                        {
                            if constexpr (UpCb == 19u)
                            {
                                const std::size_t lin = static_cast<std::size_t>(b) * n_up + col;
                                const float ws = __half2float(__ushort_as_half(ldGlobalCsU16(wu_scales + lin)));
                                if (inv.two_term_up)
                                {
                                    float po = 0.0f, ro = 0.0f;
                                    moe::retainedHCQ8DualContribution(
                                        wu.payload + lin * 32u, pc + b * 32u, rc + b * 32u, ws, ps[b], rs[b], po, ro);
                                    sp = __fadd_rn(sp, po);
                                    sr = __fadd_rn(sr, ro);
                                }
                                else
                                {
                                    sp = __fadd_rn(sp, moe::retainedHCQ8Contribution(
                                        wu.payload + lin * 32u, pc + b * 32u, ws, ps[b]));
                                }
                            }
                            else if constexpr (UpCb != 0u)
                            {
                                sp = __fadd_rn(sp, ::llaminar2::cuda::retained_projection::retainedNativeQuantisedBlockContribution<UpCb>(
                                    wu, b, col, pc + b * 32u, ps[b]));
                                if (inv.two_term_up)
                                {
                                    sr = __fadd_rn(sr, ::llaminar2::cuda::retained_projection::retainedNativeQuantisedBlockContribution<UpCb>(
                                        wu, b, col, rc + b * 32u, rs[b]));
                                }
                            }
                            else
                            {
                                sp = __fadd_rn(sp, moe::retainedNativeQuantisedBlockDynamic(
                                    wu, b, col, pc + b * 32u, ps[b]));
                                if (inv.two_term_up)
                                {
                                    sr = __fadd_rn(sr, moe::retainedNativeQuantisedBlockDynamic(
                                        wu, b, col, rc + b * 32u, rs[b]));
                                }
                            }
                        }
                    }
                    if (warp < chunk)
                    {
                        sh.dual.p[warp][lane] = sp;
                        if (inv.two_term_up)
                            sh.dual.r[warp][lane] = sr;
                    }
                    __syncthreads();
                    if (warp == 0u && valid)
                    {
#pragma unroll 1
                        for (unsigned dp = 0u; dp < chunk; ++dp)
                        {
                            tp = __fadd_rn(tp, sh.dual.p[dp][lane]);
                            if (inv.two_term_up)
                                tr = __fadd_rn(tr, sh.dual.r[dp][lane]);
                        }
                    }
                    __syncthreads();
                }
                if (warp == 0u && valid)
                    inv.hc_up.output[static_cast<std::size_t>(row) * n_up + col] = inv.two_term_up ? __fadd_rn(tp, tr) : tp;
            }
        }
        grid.sync();

        // Phase 3c: ResidualRead -> mixed_out.
        const unsigned total_out = static_cast<unsigned>(live) * H;
        const unsigned grid_threads = gdim * kThreads;
        for (unsigned idx = bid * kThreads + tid; idx < total_out; idx += grid_threads)
        {
            const unsigned row = idx / H;
            const unsigned ch = idx - row * H;
            const std::size_t row4 = static_cast<std::size_t>(row) * (4u * H);
            float mixed = 0.0f;
#pragma unroll
            for (unsigned br = 0u; br < 4u; ++br)
            {
                const std::size_t off = row4 + static_cast<std::size_t>(br) * H + ch;
                mixed = qwen4exp::branch_norm_native::appendReadBranch(
                    mixed, inv.hc_up.output[off], inv.normalized_out[off]);
            }
            inv.mixed_out[idx] = mixed * 0.25f;
        }
    }

    /** @brief Roofline 0-ULP M=1..16 Floating / Mixed-{Float, Q8_0} terminal HC Head megakernel. */
    __global__ __launch_bounds__(kThreads, 2)
    void cudaGroupedVerifierHCHeadFloatKernel(
        const __grid_constant__ GroupedVerifierHCHeadInvocation inv)
    {
        const int live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live <= 0)
            return;
        if (live > inv.row_capacity)
            __trap();

        __shared__ union
        {
            float norm256[256];
            float parts[8][32];
            struct
            {
                float p[8][32];
                float r[8][32];
            } dual;
        } sh;

        auto grid = cooperative_groups::this_grid();
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const unsigned H = static_cast<unsigned>(inv.hidden);
        const unsigned R = static_cast<unsigned>(inv.low_rank);
        const unsigned blocks_4h = (4u * H) >> 5;
        const unsigned blocks_r = R >> 5;

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *norm_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[0]);
        auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
        auto *down_p_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[2]);
        auto *down_p_scales = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
        auto *down_r_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[4]);
        auto *down_r_scales = reinterpret_cast<float *>(sb + inv.scratch_off[5]);

        runWriteNormQ8(inv, live, norm_codes, norm_scales, sh.norm256);
        grid.sync();

        // Phase 2: hc_down (Floating or Q8_0)
        if (inv.hc_down.isFloating())
        {
            grouped_verifier::runVerifierFloatProjection(
                inv.normalized_out, inv.hc_down, inv.hc_down.output, nullptr,
                live, inv.low_rank, static_cast<int>(bid), static_cast<int>(gdim), sh.norm256);
        }
        else
        {
            const auto &wd = inv.hc_down.weights;
            const auto *wd_scales = static_cast<const uint16_t *>(wd.scales);
            const unsigned kb = static_cast<unsigned>(inv.hc_down.k_partitions);
            const unsigned bps = static_cast<unsigned>(inv.hc_down.blocks_per_partition);
            const unsigned r_tiles = (R + 31u) >> 5;
            const unsigned total_tasks = static_cast<unsigned>(live) * r_tiles;
#pragma unroll 1
            for (unsigned task = bid; task < total_tasks; task += gdim)
            {
                const unsigned row = task / r_tiles;
                const unsigned col = ((task - row * r_tiles) << 5) | lane;
                const bool valid = (col < R);
                const std::int8_t *rc = norm_codes + static_cast<std::size_t>(row) * (4u * H);
                const float *rs = norm_scales + static_cast<std::size_t>(row) * blocks_4h;
                float total = 0.0f;
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
                {
                    const unsigned chunk = min(8u, kb - p_base);
                    float sum = 0.0f;
                    if (warp < chunk && valid)
                    {
                        const unsigned b0 = (p_base + warp) * bps;
                        const unsigned b1 = min(blocks_4h, b0 + bps);
#pragma unroll 1
                        for (unsigned b = b0; b < b1; ++b)
                        {
                            const std::size_t lin = static_cast<std::size_t>(b) * R + col;
                            const float ws = __half2float(__ushort_as_half(ldGlobalCsU16(wd_scales + lin)));
                            sum = __fadd_rn(sum, moe::retainedHCQ8Contribution(
                                wd.payload + lin * 32u, rc + b * 32u, ws, rs[b]));
                        }
                    }
                    if (warp < chunk) sh.parts[warp][lane] = sum;
                    __syncthreads();
                    if (warp == 0u && valid)
                    {
#pragma unroll 1
                        for (unsigned dp = 0u; dp < chunk; ++dp)
                            total = __fadd_rn(total, sh.parts[dp][lane]);
                    }
                    __syncthreads();
                }
                if (warp == 0u && valid)
                    inv.hc_down.output[static_cast<std::size_t>(row) * R + col] = total;
            }
        }
        grid.sync();

        // Phase 3a + 3b: /4-SiLU + hc_up (Floating or Q8_0)
        float *act_down = inv.activated_down_out
            ? inv.activated_down_out
            : reinterpret_cast<float *>(sb + inv.scratch_off[6]);
        if (inv.hc_up.isFloating())
        {
            retained_prefill::phasePrefillHCDownSiluFloatOnly(
                live, inv.low_rank, inv.hc_down.output, act_down, nullptr, 1,
                static_cast<int>(bid), static_cast<int>(gdim));
            grid.sync();
            grouped_verifier::runVerifierFloatProjection(
                act_down, inv.hc_up, inv.hc_up.output, nullptr,
                live, 4 * inv.hidden, static_cast<int>(bid), static_cast<int>(gdim), sh.norm256);
        }
        else
        {
            const unsigned total_blks = static_cast<unsigned>(live) * blocks_r;
            const unsigned g_warp = bid * 8u + warp;
            const unsigned total_warps = gdim * 8u;
#pragma unroll 1
            for (unsigned b = g_warp; b < total_blks; b += total_warps)
            {
                const std::size_t off = static_cast<std::size_t>(b) * 32u + lane;
                const float scaled = inv.hc_down.output[off] * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (!isfinite(val)) __trap();
                if (inv.activated_down_out != nullptr) inv.activated_down_out[off] = val;
                if (inv.two_term_up)
                {
                    quantizeTwoTermBlock32(
                        val, down_p_codes + static_cast<std::size_t>(b) * 32u, down_p_scales + b,
                        down_r_codes + static_cast<std::size_t>(b) * 32u, down_r_scales + b, lane);
                }
                else
                {
                    original_single_q8::publish(
                        val, true, down_p_codes + static_cast<std::size_t>(b) * 32u, down_p_scales + b, nullptr, lane);
                }
            }
            grid.sync();

            const auto &wu = inv.hc_up.weights;
            const auto *wu_scales = static_cast<const uint16_t *>(wu.scales);
            const unsigned n_up = 4u * H;
            const unsigned kb = inv.two_term_up ? 1u : static_cast<unsigned>(inv.hc_up.k_partitions);
            const unsigned bps = inv.two_term_up ? blocks_r : static_cast<unsigned>(inv.hc_up.blocks_per_partition);
            const unsigned tiles = (n_up + 31u) >> 5;
            const unsigned total_tasks = static_cast<unsigned>(live) * tiles;
#pragma unroll 1
            for (unsigned task = bid; task < total_tasks; task += gdim)
            {
                const unsigned row = task / tiles;
                const unsigned col = ((task - row * tiles) << 5) | lane;
                const bool valid = (col < n_up);
                const std::int8_t *pc = down_p_codes + static_cast<std::size_t>(row) * R;
                const float *ps = down_p_scales + static_cast<std::size_t>(row) * blocks_r;
                const std::int8_t *rc = down_r_codes + static_cast<std::size_t>(row) * R;
                const float *rs = down_r_scales + static_cast<std::size_t>(row) * blocks_r;
                float tp = 0.0f, tr = 0.0f;
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
                {
                    const unsigned chunk = min(8u, kb - p_base);
                    float sp = 0.0f, sr = 0.0f;
                    if (warp < chunk && valid)
                    {
                        const unsigned b0 = (p_base + warp) * bps;
                        const unsigned b1 = min(blocks_r, b0 + bps);
#pragma unroll 1
                        for (unsigned b = b0; b < b1; ++b)
                        {
                            const std::size_t lin = static_cast<std::size_t>(b) * n_up + col;
                            const float ws = __half2float(__ushort_as_half(ldGlobalCsU16(wu_scales + lin)));
                            if (inv.two_term_up)
                            {
                                float po = 0.0f, ro = 0.0f;
                                moe::retainedHCQ8DualContribution(
                                    wu.payload + lin * 32u, pc + b * 32u, rc + b * 32u, ws, ps[b], rs[b], po, ro);
                                sp = __fadd_rn(sp, po);
                                sr = __fadd_rn(sr, ro);
                            }
                            else
                            {
                                sp = __fadd_rn(sp, moe::retainedHCQ8Contribution(
                                    wu.payload + lin * 32u, pc + b * 32u, ws, ps[b]));
                            }
                        }
                    }
                    if (warp < chunk)
                    {
                        sh.dual.p[warp][lane] = sp;
                        if (inv.two_term_up) sh.dual.r[warp][lane] = sr;
                    }
                    __syncthreads();
                    if (warp == 0u && valid)
                    {
#pragma unroll 1
                        for (unsigned dp = 0u; dp < chunk; ++dp)
                        {
                            tp = __fadd_rn(tp, sh.dual.p[dp][lane]);
                            if (inv.two_term_up) tr = __fadd_rn(tr, sh.dual.r[dp][lane]);
                        }
                    }
                    __syncthreads();
                }
                if (warp == 0u && valid)
                    inv.hc_up.output[static_cast<std::size_t>(row) * n_up + col] = inv.two_term_up ? __fadd_rn(tp, tr) : tp;
            }
        }
        grid.sync();

        // Phase 3c: ResidualRead -> mixed_out.
        const unsigned total_out = static_cast<unsigned>(live) * H;
        const unsigned grid_threads = gdim * kThreads;
        for (unsigned idx = bid * kThreads + tid; idx < total_out; idx += grid_threads)
        {
            const unsigned row = idx / H;
            const unsigned ch = idx - row * H;
            const std::size_t row4 = static_cast<std::size_t>(row) * (4u * H);
            float mixed = 0.0f;
#pragma unroll
            for (unsigned br = 0u; br < 4u; ++br)
            {
                const std::size_t off = row4 + static_cast<std::size_t>(br) * H + ch;
                mixed = qwen4exp::branch_norm_native::appendReadBranch(
                    mixed, inv.hc_up.output[off], inv.normalized_out[off]);
            }
            inv.mixed_out[idx] = mixed * 0.25f;
        }
    }
} // namespace

GroupedVerifierHCHeadAdmission prepareCUDAGroupedVerifierHCHead(
    DeviceId device,
    GroupedVerifierHCHeadInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDAGroupedVerifierHCHead requires a valid CUDA device and workspace generation");

    const std::size_t req_scratch = populateCUDAGroupedVerifierHCHeadScratchOffsets(
        inv.row_capacity, inv.hidden, inv.low_rank, inv.scratch_off);
    const bool hc_down_ok = inv.hc_down.validFor(inv.low_rank, 4 * inv.hidden) && inv.hc_down.output != nullptr;
    const bool hc_up_ok = inv.hc_up.output != nullptr &&
        (inv.hc_up.isFloating()
            ? inv.hc_up.validFor(4 * inv.hidden, inv.low_rank)
            : (inv.hc_up.weights.valid() && inv.hc_up.weights.n == 4 * inv.hidden &&
               inv.hc_up.weights.k == inv.low_rank &&
               (inv.two_term_up || (inv.hc_up.k_partitions > 0 && inv.hc_up.blocks_per_partition > 0))));
    if (inv.row_capacity <= 0 || inv.row_capacity > kMaxVerifierRows ||
        inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        inv.low_rank <= 0 || (inv.low_rank % 32) != 0 ||
        !std::isfinite(inv.hc_eps) || inv.hc_eps <= 0.0f ||
        !inv.trunk_out || !inv.norm_gain || !inv.normalized_out || !inv.mixed_out ||
        (inv.has_previous_write && (!inv.prev_write_residual || !inv.prev_write_block || !inv.prev_write_gates)) ||
        !hc_down_ok || !hc_up_ok ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDAGroupedVerifierHCHead received invalid operands or scratch");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal))
        throw std::runtime_error("CUDAGroupedVerifierHCHead failed to initialize device IQ lookup tables");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const bool any_float = inv.hc_down.isFloating() || inv.hc_up.isFloating();
    const std::uint8_t d_cb = inv.hc_down.weights.codebook_id;
    const std::uint8_t u_cb = inv.hc_up.weights.codebook_id;
    const bool q8_pair = (!any_float) && (d_cb == 19u) && (u_cb == 19u);
    const bool m1_q8_ok = q8_pair && (inv.row_capacity == 1) &&
                          (inv.low_rank == 256 || inv.low_rank == 320) &&
                          (inv.two_term_up || inv.hc_up.k_partitions == 1 ||
                           inv.hc_up.k_partitions == (inv.low_rank / 32));

    VerifierHCHeadMode mode = VerifierHCHeadMode::GeneralCompat;
    const void *entry = reinterpret_cast<const void *>(&cudaGroupedVerifierHCHeadGeneralKernel<0u, 0u>);
    if (any_float)
    {
        const bool d_q8_or_f = inv.hc_down.isFloating() || d_cb == 19u;
        const bool u_q8_or_f = inv.hc_up.isFloating() || u_cb == 19u;
        if (d_q8_or_f && u_q8_or_f)
        {
            mode = VerifierHCHeadMode::FloatMixed;
            entry = reinterpret_cast<const void *>(&cudaGroupedVerifierHCHeadFloatKernel);
        }
    }
    else if (m1_q8_ok)
    {
        mode = inv.two_term_up ? VerifierHCHeadMode::M1Q8TwoTermFast : VerifierHCHeadMode::M1Q8SingleFast;
        entry = inv.two_term_up
            ? reinterpret_cast<const void *>(&cudaGroupedVerifierHCHeadM1Q8Kernel<true>)
            : reinterpret_cast<const void *>(&cudaGroupedVerifierHCHeadM1Q8Kernel<false>);
    }
    else if (q8_pair)
    {
        mode = VerifierHCHeadMode::GeneralQ8Fast;
        entry = reinterpret_cast<const void *>(&cudaGroupedVerifierHCHeadGeneralKernel<19u, 19u>);
    }
    else if (d_cb == 19u && u_cb == 8u)
    {
        mode = VerifierHCHeadMode::GeneralQ8Q6Fast;
        entry = reinterpret_cast<const void *>(&cudaGroupedVerifierHCHeadGeneralKernel<19u, 8u>);
    }
    else if (d_cb == 8u && u_cb == 8u)
    {
        mode = VerifierHCHeadMode::GeneralQ6Fast;
        entry = reinterpret_cast<const void *>(&cudaGroupedVerifierHCHeadGeneralKernel<8u, 8u>);
    }
    else if (d_cb == 7u && u_cb == 7u)
    {
        mode = VerifierHCHeadMode::GeneralQ5Fast;
        entry = reinterpret_cast<const void *>(&cudaGroupedVerifierHCHeadGeneralKernel<7u, 7u>);
    }
    else if (d_cb == 5u && u_cb == 5u)
    {
        mode = VerifierHCHeadMode::GeneralQ4Fast;
        entry = reinterpret_cast<const void *>(&cudaGroupedVerifierHCHeadGeneralKernel<5u, 5u>);
    }

    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 4 ? 2u : 0u);
    const auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDAGroupedVerifierHCHead requires zero register spills");
    unsigned grid = admitted.maximumGrid();
    if (m1_q8_ok)
    {
        const unsigned ch_tiles = static_cast<unsigned>(inv.hidden) >> 3;
        if (ch_tiles >= 4u && grid > ch_tiles)
            grid = ch_tiles;
    }
    if (grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierHCHead requires at least 4 resident CTAs");

    if (isVerifierHCHeadCompatMode(mode))
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDAGroupedVerifierHCHead",
            device.toString(),
            "down=" + std::to_string(int(inv.hc_down.weights.codebook_id)) +
                " up=" + std::to_string(int(inv.hc_up.weights.codebook_id)));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_verifier_hc_head_compat_codebook_dispatches", 1.0,
            "setup", device.toString(),
            {{"down_cb", std::to_string(inv.hc_down.weights.codebook_id)},
             {"up_cb", std::to_string(inv.hc_up.weights.codebook_id)}});
    }

    return {inv, admitted, grid, mode};
}

void launchCUDAGroupedVerifierHCHead(
    const GroupedVerifierHCHeadAdmission &admission,
    void *stream,
    std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierHCHead received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}
} // namespace llaminar2::cuda::grouped_verifier_hc_head
