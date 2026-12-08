/**
 * @file CUDAGroupedVerifierQSA.cu
 * @brief Cooperative admission, fast 4-CTA/SM M = 1 Q8_0 DenseFA specializations, compat-guard
 *        instrumentation, and launchers for M = 1..16 CUDA Grouped Verifier QSA / DenseFA.
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.h"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/OriginalSingleQ8Block32.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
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

namespace llaminar2::cuda::grouped_verifier_qsa
{
namespace detail
{
    const void *lookupVerifierQSAPreShard1Entry(VerifierQSACodebookMode mode) noexcept;
    const void *lookupVerifierQSAPreShardCompatEntry() noexcept;
    const void *lookupVerifierQSAPostShard1Entry(VerifierQSACodebookMode mode) noexcept;
    const void *lookupVerifierQSAPostShardCompatEntry() noexcept;
} // namespace detail

namespace
{
    constexpr unsigned kThreads = 256u;
    constexpr unsigned kMaxM1Hidden = 2560u;
    constexpr unsigned kMaxM1PostFeature = 6144u; // 24 local Q heads x 256
    constexpr unsigned kM1Rank = 320u;
    constexpr unsigned kM1RankBlocks = 10u;
    constexpr unsigned kM1PartChunk = 16u;

    bool validProj(const VerifierProjection &p, int n, int k, bool require_out = true) noexcept
    {
        return p.weights.valid() && p.weights.n == n && p.weights.k == k &&
               (!require_out || p.output != nullptr) && p.k_partitions > 0 && p.blocks_per_partition > 0;
    }

    __device__ __forceinline__ int2 ldCsInt2(const int2 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        int2 v;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ uint16_t ldCsU16(const uint16_t *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint16_t v;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ float qsaM1HeadRMSNorm256(
        float val, const float *__restrict__ gamma, float eps, float *__restrict__ warp_sums)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        float sq = val * val;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1)
            sq += __shfl_xor_sync(0xffffffffu, sq, m);
        if (lane == 0u) warp_sums[warp] = sq;
        __syncthreads();
        const float total =
            ((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])) +
            ((warp_sums[4] + warp_sums[5]) + (warp_sums[6] + warp_sums[7]));
        const float inv_rms = rsqrtf(total / 256.0f + eps);
        return val * inv_rms * gamma[tid];
    }

    /** @brief Exact TwoTermQ8 warp-32 block quantization matching `GPUHCDownPublication.cuh`. */
    __device__ __forceinline__ void quantizeTwoTermBlock32M1(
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

    /** @brief 2-block software-pipelined 8-col Q8_0 warp range (4 lanes/col x int2 = 256B coalesced `ld.global.cs`). */
    __device__ __forceinline__ float accQ8SubTile8CsSmem(
        const DeviceNativeQuantisedMatrixDesc &w,
        const uint16_t *__restrict__ w_scales,
        const std::int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned col_base,
        unsigned b_begin,
        unsigned b_end,
        unsigned lane)
    {
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned col = col_base + (lane >> 2);
        const unsigned q_part = lane & 3u;
        const bool valid_col = (col < n);
        if (b_begin >= b_end)
            return 0.0f;

        unsigned elem = b_begin * n + col;
        int2 w_cur = valid_col
            ? ldCsInt2(reinterpret_cast<const int2 *>(w.payload + static_cast<std::size_t>(elem) * 32u) + q_part)
            : make_int2(0, 0);
        uint16_t sc_cur = (q_part == 0u && valid_col) ? ldCsU16(w_scales + elem) : 0u;
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = b_begin; b < b_end; ++b)
        {
            int2 w_nxt = make_int2(0, 0);
            uint16_t sc_nxt = 0u;
            if (b + 1u < b_end && valid_col)
            {
                const unsigned ne = elem + n;
                w_nxt = ldCsInt2(reinterpret_cast<const int2 *>(w.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                if (q_part == 0u)
                    sc_nxt = ldCsU16(w_scales + ne);
            }
            const int2 a2 = reinterpret_cast<const int2 *>(act_codes + b * 32u)[q_part];
            int d = __dp4a(w_cur.y, a2.y, __dp4a(w_cur.x, a2.x, 0));
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            if (q_part == 0u && valid_col)
            {
                const float ws = __half2float(__ushort_as_half(sc_cur));
                sum = __fadd_rn(sum,
                    device_native_quantised_contract::singleScaleBlock(d, ws, act_scales[b]));
            }
            w_cur = w_nxt;
            sc_cur = sc_nxt;
            elem += n;
        }
        return sum;
    }

    /** @brief Run one M=1 Q8_0 projection using 100%-active warp groups with SMEM-staged activations (0-ULP!). */
    template <bool SplitQGate>
    __device__ __forceinline__ void runM1Q8ProjSmem(
        const VerifierProjection &proj,
        const std::int8_t *__restrict__ s_codes,
        const float *__restrict__ s_scales,
        float (*s_parts)[kM1PartChunk][8],
        float (*s_acc)[8],
        float *__restrict__ dst_q,
        float *__restrict__ dst_gate,
        unsigned bid,
        unsigned gdim,
        unsigned tid)
    {
        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned total_blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
        const auto *w_scales = static_cast<const uint16_t *>(w.scales);
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned col_in_sub = lane >> 2;
        const unsigned q_part = lane & 3u;
        const unsigned num_sub8 = (n + 7u) >> 3;

        auto storeCol = [&](unsigned col, float val) __attribute__((always_inline)) {
            if constexpr (SplitQGate)
            {
                const unsigned head = col >> 9;
                const unsigned within = col & 511u;
                const unsigned off = head * 256u;
                if (within < 256u)
                    dst_q[off + within] = val;
                else
                    dst_gate[off + (within - 256u)] = val;
            }
            else
            {
                proj.output[col] = val;
            }
        };

        if (kb == 1u)
        {
            const unsigned g_warp = bid * 8u + warp;
            const unsigned total_warps = gdim * 8u;
#pragma unroll 1
            for (unsigned sub = g_warp; sub < num_sub8; sub += total_warps)
            {
                const unsigned col_base = sub << 3;
                const float val = accQ8SubTile8CsSmem(
                    w, w_scales, s_codes, s_scales, col_base, 0u, total_blocks, lane);
                if (q_part == 0u && (col_base + col_in_sub) < n)
                    storeCol(col_base + col_in_sub, val);
            }
            return;
        }

        // Pack 4 (kb<=2), 2 (kb<=4), or 1 (kb>=5) concurrent 8-col tiles per 8-warp CTA -> 100% active warps!
        const unsigned grp_warps = (kb <= 2u) ? 2u : ((kb <= 4u) ? 4u : 8u);
        const unsigned grps_per_cta = 8u / grp_warps;
        const unsigned grp = warp / grp_warps;
        const unsigned lw = warp - grp * grp_warps;
        const unsigned cta_rounds = (num_sub8 + grps_per_cta - 1u) / grps_per_cta;

#pragma unroll 1
        for (unsigned r = bid; r < cta_rounds; r += gdim)
        {
            const unsigned sub = r * grps_per_cta + grp;
            const unsigned col_base = sub << 3;
            const bool active_grp = (sub < num_sub8);
            if (lw == 0u && lane < 8u)
                s_acc[grp][lane] = 0.0f;
            __syncthreads();

#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += kM1PartChunk)
            {
                const unsigned chunk = min(kM1PartChunk, kb - p_base);
                if (active_grp)
                {
#pragma unroll 1
                    for (unsigned dp = lw; dp < chunk; dp += grp_warps)
                    {
                        const unsigned b0 = (p_base + dp) * bps;
                        const unsigned b1 = min(total_blocks, b0 + bps);
                        const float sum = accQ8SubTile8CsSmem(
                            w, w_scales, s_codes, s_scales, col_base, b0, b1, lane);
                        if (q_part == 0u)
                            s_parts[grp][dp][col_in_sub] = sum;
                    }
                }
                __syncthreads();
                if (active_grp && lw == 0u && lane < 8u && (col_base + lane) < n)
                {
                    float tot = s_acc[grp][lane];
#pragma unroll 1
                    for (unsigned dp = 0u; dp < chunk; ++dp)
                        tot = __fadd_rn(tot, s_parts[grp][dp][lane]);
                    s_acc[grp][lane] = tot;
                }
                __syncthreads();
            }
            if (active_grp && lw == 0u && lane < 8u && (col_base + lane) < n)
                storeCol(col_base + lane, s_acc[grp][lane]);
            if (r + gdim < cta_rounds)
                __syncthreads();
        }
    }

    /** @brief Phase-exclusive SMEM for 4-CTA/SM M=1 Q8_0 DenseFA Pre (<= 8,192 B, fits default 48 KB SMEM!). */
    union DenseFAM1PreShared
    {
        float norm256[256];
        struct
        {
            alignas(16) std::int8_t p_codes[kM1Rank];
            alignas(16) std::int8_t r_codes[kM1Rank];
            alignas(16) float p_scales[kM1RankBlocks];
            alignas(16) float r_scales[kM1RankBlocks];
            float up_p[4][kM1RankBlocks][8];
            float up_r[4][kM1RankBlocks][8];
            float logit[4][8];
            float mixed32[32];
        } hc;
        struct
        {
            alignas(16) std::int8_t act_codes[kMaxM1Hidden];        // 2,560 B
            alignas(16) float act_scales[kMaxM1Hidden / 32u];       //   320 B
            float parts[4][kM1PartChunk][8];                        // 2,048 B
            float acc[4][8];                                        //   128 B
        } qkv;                                                      // 5,056 B
        struct
        {
            float vals[256];
            float warp_sums[8];
            float s_sin[128];
            float s_cos[128];
        } post;
    };
    static_assert(sizeof(DenseFAM1PreShared) <= 8192u);

    /**
     * @brief Persistent 4-CTA/SM M=1 Q8_0 DenseFA Pre-Attention megakernel (`blk.48` draft hops).
     *
     * Replaces padded 16-row IMMA (`160` CTAs, `20,992 B` SMEM, ~79 us) with a 4-CTA/SM (`320` CTAs
     * on 82-SM sm_86, `<= 8 KB` SMEM, `<= 64` regs, `0B` spills) streaming `ld.global.cs` DP4A pipeline:
     *   - Phase 1: Optional `ResidualWrite` + exact `BranchRMSNorm` + `SingleQ8` (4 CTAs).
     *   - Phase 2: Flat warp-level `(part, subtile8)` `hc_down` || Q8_0 `hc_injection` (zero extra barrier!).
     *   - Phase 3: In-CTA L2-hot fold of `hc_down` partials -> `/4-SiLU` + `TwoTermQ8` in SMEM ->
     *              coalesced 8-ch x 4-branch `hc_up` + fused `ResidualRead -> mixed_out` (320 exact tiles!).
     *   - Phase 4: Inline SingleQ8 of `mixed_out` directly into CTA SMEM -> 100%-active streaming
     *              `wq(SplitQGate)` + `wk` + `wv` (zero global Q8 round-trip for `mixed_out`!).
     *   - Phase 5: Per-head Q/K RMSNorm + split-half RoPE + FP16 KV ring append + metadata advance.
     */
    __global__ __launch_bounds__(kThreads, 4)
    void cudaGroupedVerifierDenseFAPreM1Q8Kernel(
        const __grid_constant__ GroupedVerifierQSAPreInvocation inv)
    {
        const int live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live <= 0)
            return;
        if (live > 1)
            __trap();

        __shared__ DenseFAM1PreShared sh;
        auto grid = cooperative_groups::this_grid();
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const unsigned H = static_cast<unsigned>(inv.hidden);
        const unsigned blocks_h = H >> 5;

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *norm_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[0]);
        auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
        auto *down_partials = reinterpret_cast<float *>(sb + inv.scratch_off[8]);

        // Phase 1: Optional ResidualWrite + exact 256-lane BranchRMSNorm + SingleQ8 (4 branches).
        for (unsigned br = bid; br < 4u; br += gdim)
        {
            const std::size_t base = static_cast<std::size_t>(br) * H;
            const float *gain = inv.norm_gain + base;
            float *trunk = inv.trunk_out + base;
            float *norm_out = inv.normalized_out + base;
            float partial = 0.0f;
            if (inv.has_previous_write)
            {
                const float gate = qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[br]);
                const float *res = inv.prev_write_residual + base;
                const float *blk = inv.prev_write_block;
                for (unsigned c = tid; c < H; c += kThreads)
                {
                    const float x = qwen4exp::branch_norm_native::residualValue(res[c], gate, blk[c]);
                    trunk[c] = x;
                    partial = fmaf(x, x, partial);
                }
            }
            else
            {
                for (unsigned c = tid; c < H; c += kThreads)
                {
                    const float x = trunk[c];
                    partial = fmaf(x, x, partial);
                }
            }
            const float total = qwen4exp::branch_norm_native::squareSum(partial, sh.norm256, tid, true);
            const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total, static_cast<int>(H), inv.hc_eps);
#pragma unroll 1
            for (unsigned b = warp; b < blocks_h; b += 8u)
            {
                const unsigned c = (b << 5) | lane;
                const float nv = qwen4exp::branch_norm_native::normalizedElement(trunk[c], inv_rms, gain[c]);
                norm_out[c] = nv;
                original_single_q8::publish(
                    nv, true, norm_codes + base + (b << 5), norm_scales + br * blocks_h + b, nullptr, lane);
            }
            if (br + gdim < 4u)
                __syncthreads();
        }
        grid.sync();

        // Phase 2: Flat warp-level hc_down [320, 4*H] || Q8_0 hc_injection [4, 4*H].
        const unsigned down_kb = static_cast<unsigned>(inv.hc_down.k_partitions);
        {
            const auto &wd = inv.hc_down.weights;
            const auto *wd_scales = static_cast<const uint16_t *>(wd.scales);
            const unsigned total_blocks = static_cast<unsigned>(wd.blocks_per_row);
            const unsigned bps = static_cast<unsigned>(inv.hc_down.blocks_per_partition);
            constexpr unsigned kSubTiles = kM1Rank >> 3; // 40
            const unsigned down_tasks = down_kb * kSubTiles;
            const bool has_q_inj = (inv.injection_out != nullptr &&
                                    inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
            const unsigned total_tasks = down_tasks + (has_q_inj ? 4u : 0u);
            const unsigned g_warp = bid * 8u + warp;
            const unsigned total_warps = gdim * 8u;
            const unsigned col_in_sub = lane >> 2;
            const unsigned q_part = lane & 3u;

#pragma unroll 1
            for (unsigned task = g_warp; task < total_tasks; task += total_warps)
            {
                if (task < down_tasks)
                {
                    const unsigned part = task / kSubTiles;
                    const unsigned sub = task - part * kSubTiles;
                    const unsigned col = (sub << 3) | col_in_sub;
                    const unsigned b0 = part * bps;
                    const unsigned b1 = min(total_blocks, b0 + bps);
                    float sum = 0.0f;
                    if (b0 < b1)
                    {
                        unsigned elem = b0 * kM1Rank + col;
                        int2 w_cur = ldCsInt2(
                            reinterpret_cast<const int2 *>(wd.payload + static_cast<std::size_t>(elem) * 32u) + q_part);
                        uint16_t sc_cur = (q_part == 0u) ? ldCsU16(wd_scales + elem) : 0u;
#pragma unroll 1
                        for (unsigned b = b0; b < b1; ++b)
                        {
                            int2 w_nxt = make_int2(0, 0);
                            uint16_t sc_nxt = 0u;
                            if (b + 1u < b1)
                            {
                                const unsigned ne = elem + kM1Rank;
                                w_nxt = ldCsInt2(
                                    reinterpret_cast<const int2 *>(wd.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                                if (q_part == 0u)
                                    sc_nxt = ldCsU16(wd_scales + ne);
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
                            elem += kM1Rank;
                        }
                    }
                    if (q_part == 0u)
                        down_partials[part * kM1Rank + col] = sum;
                }
                else
                {
                    // Exact ascending K-partition Q8_0 hc_injection row (1 warp/col, 100% hidden in Phase 2 tail).
                    const unsigned inj_col = task - down_tasks;
                    const auto &wi = inv.hc_injection_quant.weights;
                    const auto *wi_scales = static_cast<const uint16_t *>(wi.scales);
                    const unsigned i_blocks = static_cast<unsigned>(wi.blocks_per_row);
                    const unsigned i_kb = static_cast<unsigned>(inv.hc_injection_quant.k_partitions);
                    const unsigned i_bps = static_cast<unsigned>(inv.hc_injection_quant.blocks_per_partition);
                    const unsigned n_i = static_cast<unsigned>(wi.n); // 4
                    float total = 0.0f;
#pragma unroll 1
                    for (unsigned p = 0u; p < i_kb; ++p)
                    {
                        const unsigned b0 = p * i_bps;
                        const unsigned b1 = min(i_blocks, b0 + i_bps);
                        float psum = 0.0f;
#pragma unroll 1
                        for (unsigned b = b0; b < b1; ++b)
                        {
                            const unsigned elem = b * n_i + inj_col;
                            int d = 0;
                            if (lane < 8u)
                            {
                                const int wv = reinterpret_cast<const int *>(
                                    wi.payload + static_cast<std::size_t>(elem) * 32u)[lane];
                                const int av = reinterpret_cast<const int *>(
                                    norm_codes + static_cast<std::size_t>(b) * 32u)[lane];
                                d = __dp4a(wv, av, 0);
                            }
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            d += __shfl_xor_sync(0xffffffffu, d, 2);
                            d += __shfl_xor_sync(0xffffffffu, d, 4);
                            if (lane == 0u)
                            {
                                const float ws = __half2float(__ushort_as_half(ldCsU16(wi_scales + elem)));
                                psum = __fadd_rn(psum,
                                    device_native_quantised_contract::singleScaleBlock(d, ws, norm_scales[b]));
                            }
                        }
                        if (lane == 0u)
                            total = __fadd_rn(total, psum);
                    }
                    if (lane == 0u)
                        inv.injection_out[inj_col] = total;
                }
            }
        }
        grid.sync();

        // Phase 3: In-CTA fold of hc_down partials -> /4-SiLU + TwoTermQ8 -> coalesced hc_up + ResidualRead.
        {
#pragma unroll 1
            for (unsigned blk = warp; blk < kM1RankBlocks; blk += 8u)
            {
                const unsigned col = (blk << 5) | lane;
                float raw = 0.0f;
                const float *dp = down_partials + col;
#pragma unroll 1
                for (unsigned p = 0u; p < down_kb; ++p)
                    raw = __fadd_rn(raw, dp[p * kM1Rank]);
                if (bid == 0u)
                    inv.hc_down.output[col] = raw;
                const float scaled = raw * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (!isfinite(val))
                    __trap();
                if (bid == 0u && inv.activated_down_out != nullptr)
                    inv.activated_down_out[col] = val;
                quantizeTwoTermBlock32M1(
                    val,
                    sh.hc.p_codes + (blk << 5), sh.hc.p_scales + blk,
                    sh.hc.r_codes + (blk << 5), sh.hc.r_scales + blk,
                    lane);
            }
            __syncthreads();

            const auto &wu = inv.hc_up_weights;
            const auto *wu_scales = static_cast<const uint16_t *>(wu.scales);
            const unsigned n_up = H * 4u;
            const unsigned ch_tiles = H >> 3; // 320 tiles -> 1.000 exact wave on 320 CTAs!
            const unsigned br_w = warp >> 1;
            const unsigned bk0 = (warp & 1u) * 5u;
            const unsigned ch_in_tile = lane >> 2;
            const unsigned q_part = lane & 3u;
#pragma unroll 1
            for (unsigned tile = bid; tile < ch_tiles; tile += gdim)
            {
                const unsigned ch_base = tile << 3;
                const unsigned col = br_w * H + ch_base + ch_in_tile;
                unsigned elem = bk0 * n_up + col;
                int2 w_cur = ldCsInt2(
                    reinterpret_cast<const int2 *>(wu.payload + static_cast<std::size_t>(elem) * 32u) + q_part);
                uint16_t sc_cur = (q_part == 0u) ? ldCsU16(wu_scales + elem) : 0u;
#pragma unroll
                for (unsigned j = 0u; j < 5u; ++j)
                {
                    const unsigned bk = bk0 + j;
                    int2 w_nxt = make_int2(0, 0);
                    uint16_t sc_nxt = 0u;
                    if (j + 1u < 5u)
                    {
                        const unsigned ne = elem + n_up;
                        w_nxt = ldCsInt2(
                            reinterpret_cast<const int2 *>(wu.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                        if (q_part == 0u)
                            sc_nxt = ldCsU16(wu_scales + ne);
                    }
                    const int2 p2 = reinterpret_cast<const int2 *>(sh.hc.p_codes + bk * 32u)[q_part];
                    const int2 r2 = reinterpret_cast<const int2 *>(sh.hc.r_codes + bk * 32u)[q_part];
                    int dp = __dp4a(w_cur.y, p2.y, __dp4a(w_cur.x, p2.x, 0));
                    int dr = __dp4a(w_cur.y, r2.y, __dp4a(w_cur.x, r2.x, 0));
                    dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                    dp += __shfl_xor_sync(0xffffffffu, dp, 2);
                    dr += __shfl_xor_sync(0xffffffffu, dr, 1);
                    dr += __shfl_xor_sync(0xffffffffu, dr, 2);
                    if (q_part == 0u)
                    {
                        const float ws = __half2float(__ushort_as_half(sc_cur));
                        sh.hc.up_p[br_w][bk][ch_in_tile] =
                            device_native_quantised_contract::singleScaleBlock(dp, ws, sh.hc.p_scales[bk]);
                        sh.hc.up_r[br_w][bk][ch_in_tile] =
                            device_native_quantised_contract::singleScaleBlock(dr, ws, sh.hc.r_scales[bk]);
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
                    float sp = 0.0f, sr = 0.0f;
#pragma unroll
                    for (unsigned bk = 0u; bk < kM1RankBlocks; ++bk)
                    {
                        sp = __fadd_rn(sp, sh.hc.up_p[br][bk][ch]);
                        sr = __fadd_rn(sr, sh.hc.up_r[br][bk][ch]);
                    }
                    const float logit = __fadd_rn(sp, sr);
                    inv.read_logits_out[br * H + ch_base + ch] = logit;
                    sh.hc.logit[br][ch] = logit;
                }
                __syncthreads();
                if (tid < 8u)
                {
                    const unsigned ch = ch_base + tid;
                    float mixed = 0.0f;
#pragma unroll
                    for (unsigned br = 0u; br < 4u; ++br)
                    {
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(
                            mixed, sh.hc.logit[br][tid], inv.normalized_out[br * H + ch]);
                    }
                    inv.mixed_out[ch] = mixed * 0.25f;
                }
                if (tile + gdim < ch_tiles)
                    __syncthreads();
            }
        }
        grid.sync();

        // Phase 4: Inline SingleQ8 of L2-hot mixed_out directly into CTA SMEM + 100%-active Wq/Wk/Wv.
        {
            const float *mixed = inv.mixed_out;
#pragma unroll 1
            for (unsigned b = warp; b < blocks_h; b += 8u)
            {
                const float v = mixed[(b << 5) + lane];
                original_single_q8::publish(v, true, sh.qkv.act_codes + (b << 5), sh.qkv.act_scales + b, nullptr, lane);
            }
            __syncthreads();

            runM1Q8ProjSmem<true>(inv.wq, sh.qkv.act_codes, sh.qkv.act_scales,
                sh.qkv.parts, sh.qkv.acc, inv.Q, inv.fa_gate, bid, gdim, tid);
            __syncthreads();
            // Offset Wk/Wv CTA indices across tail so small K/V waves spread across fresh SMs.
            const unsigned wq_sub = (static_cast<unsigned>(inv.wq.weights.n) + 7u) >> 3;
            const unsigned bid_k = (bid + gdim - (wq_sub % gdim)) % gdim;
            runM1Q8ProjSmem<false>(inv.wk, sh.qkv.act_codes, sh.qkv.act_scales,
                sh.qkv.parts, sh.qkv.acc, nullptr, nullptr, bid_k, gdim, tid);
            __syncthreads();
            const unsigned wk_sub = (static_cast<unsigned>(inv.wk.weights.n) + 7u) >> 3;
            const unsigned bid_v = (bid_k + gdim - (wk_sub % gdim)) % gdim;
            runM1Q8ProjSmem<false>(inv.wv, sh.qkv.act_codes, sh.qkv.act_scales,
                sh.qkv.parts, sh.qkv.acc, nullptr, nullptr, bid_v, gdim, tid);
        }

        const int prefix = *inv.d_cached_tokens;
        const int cursor = *inv.d_ring_head;
        const int cap = inv.kv_token_capacity;
        const int pos0 = inv.position_ids_device[0];
        grid.sync();

        // Phase 5: Per-head Q/K RMSNorm + split-half RoPE + FP16 KV ring append + metadata advance.
        if (bid == 0u && tid == 0u)
        {
            *inv.d_ring_head = (cursor + 1) % cap;
            const int next_cached = prefix + 1;
            *inv.d_cached_tokens = (next_cached > cap) ? cap : next_cached;
        }

        const unsigned n_q = static_cast<unsigned>(inv.local_q_heads);
        const unsigned n_kv = static_cast<unsigned>(inv.local_kv_heads);
        const unsigned total_heads = n_q + n_kv;
        if (bid >= total_heads)
            return;

        const unsigned rotary_dim = static_cast<unsigned>(inv.rotary_dim);
        const unsigned half_rotary = rotary_dim >> 1;
        if (tid < half_rotary)
        {
            const float exponent = (2.0f * static_cast<float>(tid)) / static_cast<float>(rotary_dim);
            const float inv_freq = expf(inv.rope_neg_log_theta * exponent);
            __sincosf(static_cast<float>(pos0) * inv_freq, &sh.post.s_sin[tid], &sh.post.s_cos[tid]);
        }
        __syncthreads();

#pragma unroll 1
        for (unsigned h = bid; h < total_heads; h += gdim)
        {
            if (h < n_q)
            {
                float *q_head = inv.Q + static_cast<std::size_t>(h) * 256u;
                float val = q_head[tid];
                if (inv.q_norm_gamma != nullptr)
                    val = qsaM1HeadRMSNorm256(val, inv.q_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
                sh.post.vals[tid] = val;
                __syncthreads();
                float out = val;
                if (tid < half_rotary)
                    out = sh.post.vals[tid] * sh.post.s_cos[tid] -
                          sh.post.vals[tid + half_rotary] * sh.post.s_sin[tid];
                else if (tid < rotary_dim)
                {
                    const unsigned p = tid - half_rotary;
                    out = sh.post.vals[p] * sh.post.s_sin[p] + sh.post.vals[tid] * sh.post.s_cos[p];
                }
                q_head[tid] = out;
                __syncthreads();
            }
            else
            {
                const unsigned kv_h = h - n_q;
                float *k_head = inv.wk.output + static_cast<std::size_t>(kv_h) * 256u;
                const float *v_head = inv.wv.output + static_cast<std::size_t>(kv_h) * 256u;
                float kval = k_head[tid];
                const float vval = v_head[tid];
                if (inv.k_norm_gamma != nullptr)
                    kval = qsaM1HeadRMSNorm256(kval, inv.k_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
                if (!inv.skip_k_rope)
                {
                    sh.post.vals[tid] = kval;
                    __syncthreads();
                    if (tid < half_rotary)
                        kval = sh.post.vals[tid] * sh.post.s_cos[tid] -
                               sh.post.vals[tid + half_rotary] * sh.post.s_sin[tid];
                    else if (tid < rotary_dim)
                    {
                        const unsigned p = tid - half_rotary;
                        kval = sh.post.vals[p] * sh.post.s_sin[p] + sh.post.vals[tid] * sh.post.s_cos[p];
                    }
                    __syncthreads();
                }
                k_head[tid] = kval;
                const std::size_t byte_off =
                    static_cast<std::size_t>(cursor) * inv.kv_token_stride_bytes +
                    static_cast<std::size_t>(kv_h) * inv.kv_head_stride_bytes;
                reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_keys_data) + byte_off)[tid] =
                    __float2half_rn(kval);
                reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_values_data) + byte_off)[tid] =
                    __float2half_rn(vval);
            }
        }
    }

    /** @brief Persistent 4-CTA/SM M=1 Q8_0 DenseFA Post megakernel (sigmoid gate + SingleQ8 + streaming Wo). */
    __global__ __launch_bounds__(kThreads, 4)
    void cudaGroupedVerifierDenseFAPostM1Q8Kernel(
        const __grid_constant__ GroupedVerifierQSAPostInvocation inv)
    {
        const int live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live <= 0)
            return;
        if (live > 1)
            __trap();

        __shared__ struct
        {
            alignas(16) std::int8_t act_codes[kMaxM1PostFeature];        // 6,144 B
            alignas(16) float act_scales[kMaxM1PostFeature / 32u];       //   768 B
            float parts[4][kM1PartChunk][8];                             // 2,048 B
            float acc[4][8];                                             //   128 B
        } sh;                                                            // 9,088 B (4 CTAs/SM <= 48 KB!)

        auto grid = cooperative_groups::this_grid();
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const unsigned n_q = static_cast<unsigned>(inv.local_q_heads);
        const unsigned feature_dim = n_q * 256u;
        const unsigned total_blocks = feature_dim >> 5;

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *q8_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[0]);
        auto *q8_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);

        // Phase 1: Exact sigmoid(fa_gate) * attn_output + inline blockwise SingleQ8.
        for (unsigned h = bid; h < n_q; h += gdim)
        {
            const unsigned off = h * 256u + tid;
            const float gate = 1.0f / (1.0f + expf(-inv.fa_gate[off]));
            const float gated = gate * inv.attn_output[off];
            inv.attn_output[off] = gated;
            const unsigned blk = h * 8u + warp;
            original_single_q8::publish(gated, true, q8_codes + (blk << 5), q8_scales + blk, nullptr, lane);
        }
        grid.sync();

        // Phase 2: Vectorized SMEM stage of Q8 activations + exact 1-wave 8-col streaming Wo (320 CTAs!).
        const unsigned q8_u4 = feature_dim >> 4;
        const auto *src_u4 = reinterpret_cast<const uint4 *>(q8_codes);
        auto *dst_u4 = reinterpret_cast<uint4 *>(sh.act_codes);
#pragma unroll 1
        for (unsigned i = tid; i < q8_u4; i += kThreads)
            dst_u4[i] = src_u4[i];
        for (unsigned i = tid; i < total_blocks; i += kThreads)
            sh.act_scales[i] = q8_scales[i];
        __syncthreads();

        runM1Q8ProjSmem<false>(inv.wo, sh.act_codes, sh.act_scales,
            sh.parts, sh.acc, nullptr, nullptr, bid, gdim, tid);
    }
} // namespace

GroupedVerifierQSAPreAdmission prepareCUDAGroupedVerifierQSAPre(
    DeviceId device,
    GroupedVerifierQSAPreInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre requires a valid CUDA device and workspace generation");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const std::size_t req_scratch = populateCUDAGroupedVerifierQSAPreScratchOffsets(
        inv.row_capacity, inv.hidden, inv.low_rank, inv.scratch_off);
    if (inv.row_capacity <= 0 || inv.row_capacity > kMaxVerifierRows ||
        inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        inv.low_rank <= 0 || (inv.low_rank % 32) != 0 ||
        inv.local_q_heads <= 0 || inv.local_kv_heads <= 0 ||
        !inv.trunk_out || !inv.norm_gain || !inv.normalized_out ||
        !inv.read_logits_out || !inv.mixed_out ||
        !validProj(inv.hc_down, inv.low_rank, 4 * inv.hidden) ||
        !inv.hc_up_weights.valid() || inv.hc_up_weights.n != 4 * inv.hidden || inv.hc_up_weights.k != inv.low_rank ||
        !validProj(inv.wq, inv.local_q_heads * 512, inv.hidden, false) ||
        !validProj(inv.wk, inv.local_kv_heads * 256, inv.hidden) ||
        !validProj(inv.wv, inv.local_kv_heads * 256, inv.hidden) ||
        !inv.Q || !inv.fa_gate || !inv.position_ids_device ||
        !inv.d_ring_head || !inv.d_cached_tokens || inv.kv_token_capacity <= 0 ||
        !inv.kv_keys_data || !inv.kv_values_data ||
        (static_cast<bool>(inv.replay_out) != static_cast<bool>(inv.row_params_out)) ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre received invalid operands or scratch");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal))
        throw std::runtime_error("CUDAGroupedVerifierQSAPre failed to initialize device IQ lookup tables");

    const std::uint8_t wq_cb = inv.wq.weights.codebook_id;
    const unsigned hd_kb = static_cast<unsigned>(inv.hc_down.k_partitions);
    const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
    const unsigned hd_slots1 = (static_cast<unsigned>(inv.local_q_heads) * 256u) / static_cast<unsigned>(inv.low_rank);
    const unsigned hd_slots2 = (inv.fa_gate != nullptr) ? hd_slots1 : 0u;
    const bool hc_allwarp_ok =
        ((inv.hc_injection.encoding != WeightEncoding::NativeQuantised) ||
         (inv.hc_injection_quant.weights.valid() && inv.hc_injection_quant.weights.codebook_id == 19u)) &&
        (hd_kb >= 8u) && ((inv.low_rank & 15) == 0) &&
        (hd_kb <= hd_slots0 + hd_slots1 + hd_slots2) &&
        (hardware.sm_count > 18);
    const bool key_fast = !inv.qsa_key_out || (inv.qsa_key_float.encoding != WeightEncoding::Absent) ||
        (inv.qsa_key_quant.weights.valid() &&
         (inv.qsa_key_quant.weights.codebook_id == 19u || inv.qsa_key_quant.weights.codebook_id == wq_cb));
    const bool query_fast = !inv.qsa_query_out || (inv.qsa_query_float.encoding != WeightEncoding::Absent) ||
        (inv.qsa_query_quant.weights.valid() &&
         (inv.qsa_query_quant.weights.codebook_id == 19u || inv.qsa_query_quant.weights.codebook_id == wq_cb));

    const bool dense_fa_m1_q8 =
        (inv.row_capacity == 1) &&
        (inv.low_rank == static_cast<int>(kM1Rank)) &&
        (static_cast<unsigned>(inv.hidden) <= kMaxM1Hidden) &&
        (inv.hc_down.weights.codebook_id == 19u) &&
        (inv.hc_up_weights.codebook_id == 19u) &&
        (wq_cb == 19u) && (inv.wk.weights.codebook_id == 19u) && (inv.wv.weights.codebook_id == 19u) &&
        (inv.qsa_key_out == nullptr) && (inv.qsa_query_out == nullptr) &&
        (inv.replay_out == nullptr) && (inv.transaction_prior_out == nullptr) &&
        (inv.tree_meta == nullptr) &&
        (inv.injection_out == nullptr ||
         (inv.hc_injection.encoding == WeightEncoding::NativeQuantised &&
          inv.hc_injection_quant.weights.valid() &&
          inv.hc_injection_quant.weights.codebook_id == 19u));

    VerifierQSACodebookMode mode = dense_fa_m1_q8
        ? VerifierQSACodebookMode::Q8Only
        : selectVerifierQSAPreCodebookMode(
              inv.hc_down.weights.codebook_id, inv.hc_up_weights.codebook_id,
              wq_cb, inv.wk.weights.codebook_id, inv.wv.weights.codebook_id,
              key_fast, query_fast, hc_allwarp_ok);

    const void *entry = dense_fa_m1_q8
        ? reinterpret_cast<const void *>(&cudaGroupedVerifierDenseFAPreM1Q8Kernel)
        : detail::lookupVerifierQSAPreShard1Entry(mode);
    if (!entry) entry = detail::lookupVerifierQSAPreShardCompatEntry();

    // DenseFA M=1 Q8_0 uses <= 8 KB SMEM -> 4 CTAs/SM (320 CTAs on 82-SM sm_86!).
    // General M=1..16 uses 20,992 B SMEM -> 2 CTAs/SM (160 CTAs on 82-SM sm_86).
    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 4 ? 2u : 0u);
    auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (!dense_fa_m1_q8 && !isVerifierQSACompatCodebookMode(mode) && admitted.maximumGrid() <= 32u)
    {
        mode = VerifierQSACodebookMode::GeneralCompat;
        entry = detail::lookupVerifierQSAPreShardCompatEntry();
        admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
            device, entry, kThreads, 0u, workspace_generation,
            NativeResidentLaunchPolicy::Cooperative, co_residency);
    }

    if (isVerifierQSACompatCodebookMode(mode))
    {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed))
            LOG_WARN("[CUDAGroupedVerifierQSAPre] Dispatching guarded GeneralCompat shard for wq_cb=" << int(wq_cb)
                     << " wk=" << int(inv.wk.weights.codebook_id) << " wv=" << int(inv.wv.weights.codebook_id)
                     << " hc=(" << int(inv.hc_down.weights.codebook_id) << "," << int(inv.hc_up_weights.codebook_id)
                     << ") allwarp=" << hc_allwarp_ok << " key_ok=" << key_fast << " qry_ok=" << query_fast
                     << " hd_kb=" << hd_kb << " slots=" << (hd_slots0 + hd_slots1 + hd_slots2)
                     << " inj_enc=" << int(inv.hc_injection.encoding) << " inj_cb=" << int(inv.hc_injection_quant.weights.codebook_id));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_verifier_qsa_pre_compat_codebook_dispatches", 1.0,
            "setup", device.toString(), {{"wq_cb", std::to_string(wq_cb)}});
    }

    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre requires zero register spills");
    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre requires at least 4 resident CTAs");

    return {inv, admitted, grid, mode};
}

void launchCUDAGroupedVerifierQSAPre(
    const GroupedVerifierQSAPreAdmission &admission, void *stream, std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}

GroupedVerifierQSAPostAdmission prepareCUDAGroupedVerifierQSAPost(
    DeviceId device,
    GroupedVerifierQSAPostInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost requires a valid CUDA device and workspace generation");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const std::size_t req_scratch = populateCUDAGroupedVerifierQSAPostScratchOffsets(
        inv.row_capacity, inv.local_q_heads, inv.scratch_off);
    const bool dense_fa_post = (inv.gpu_partials == nullptr);
    const bool valid_parts = dense_fa_post
        ? (inv.attention_parts == 0)
        : (inv.attention_parts == 33 || inv.attention_parts == 8);
    if (inv.row_capacity <= 0 || inv.row_capacity > kMaxVerifierRows ||
        inv.local_q_heads <= 0 || inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        !valid_parts || !inv.fa_gate || !inv.attn_output ||
        !validProj(inv.wo, inv.hidden, inv.local_q_heads * 256) ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost received invalid operands or scratch");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal))
        throw std::runtime_error("CUDAGroupedVerifierQSAPost failed to initialize device IQ lookup tables");

    const std::uint8_t wo_cb = inv.wo.weights.codebook_id;
    const VerifierQSACodebookMode mode = selectVerifierQSAPostCodebookMode(wo_cb);
    const bool use_m1_q8_dense_post =
        dense_fa_post && (inv.row_capacity == 1) && (wo_cb == 19u) &&
        (static_cast<unsigned>(inv.local_q_heads) * 256u <= kMaxM1PostFeature);

    const void *entry = use_m1_q8_dense_post
        ? reinterpret_cast<const void *>(&cudaGroupedVerifierDenseFAPostM1Q8Kernel)
        : detail::lookupVerifierQSAPostShard1Entry(mode);
    if (!entry) entry = detail::lookupVerifierQSAPostShardCompatEntry();

    if (isVerifierQSACompatCodebookMode(mode))
    {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed))
            LOG_WARN("[CUDAGroupedVerifierQSAPost] Dispatching guarded GeneralCompat shard for wo_cb=" << int(wo_cb));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_verifier_qsa_post_compat_codebook_dispatches", 1.0,
            "setup", device.toString(), {{"wo_cb", std::to_string(wo_cb)}});
    }

    if (!use_m1_q8_dense_post)
        (void)cudaFuncSetAttribute(entry, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 4 ? 2u : 0u);
    const auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost requires zero register spills");
    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost requires at least 4 resident CTAs");

    return {inv, admitted, grid, mode};
}

void launchCUDAGroupedVerifierQSAPost(
    const GroupedVerifierQSAPostAdmission &admission, void *stream, std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}
} // namespace llaminar2::cuda::grouped_verifier_qsa
