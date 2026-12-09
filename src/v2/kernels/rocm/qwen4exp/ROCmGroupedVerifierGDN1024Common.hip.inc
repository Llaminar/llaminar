/**
 * @file ROCmGroupedVerifierGDN1024Common.hip.inc
 * @brief Single-launch 1024-thread (60 CTAs = 1 CTA/CU on MI50, 64 KB LDS) persistent
 *        cooperative megakernel body for ROCm Grouped MTP Verifier GDN layers across
 *        M = 1..16 live rows.
 *
 * Preserves 0-ULP serial-M1 equivalence, 0B spills on gfx906 & gfx1100, and complete
 * live-work sizing:
 *   - Phases 1..3: `executeVerifierHCPrefix1024Q8<true, false>` (concurrent FP32/Q8 injection,
 *     1.00x HBM2 wave-coalesced HC_Down & HC_Up, 3 grid barriers).
 *   - Phase 4: 1-shot 25.6 KB LDS `mixed_q8/meta` + `slc`-only 1.00x-HBM2 `QKV + Z` +
 *     1-pass 4-team/CTA exact `a/b` FP32 projection.
 *   - Phase 5: 1024-thread vectorized ShortConv1d + SiLU + per-row snapshot capture.
 *   - Phase 6a: 48-CTA (4 chunks/head x 32 vi/chunk x 16 lanes/vi) ValueMajor GDN recurrence
 *     with 8-row parallel LDS Q/K L2-norm staging, zero-barrier recurrence loop, and NT state I/O.
 *   - Phase 6b: 8-head/CTA GatedRMSNorm + SingleQ8 (12 CTAs, 1 single pass).
 *   - Phase 7: 1-shot 15.4 KB LDS `gdn_out_q8/meta` + `slc`-only 1.00x-HBM2 `ssm_out`.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Dense.cuh"
#include "kernels/rocm/common/ROCmKernargField.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier_gdn::detail
{
    using namespace grouped_verifier;

    template <int Owner>
    __device__ __forceinline__ void gdn1024QuarterStep(
        float &accumulator,
        const float (&state)[8],
        float4 v0,
        float4 v1,
        int segment,
        int quarter) noexcept
    {
        if (segment == Owner)
        {
            accumulator = fmaf(state[0], v0.x, accumulator);
            accumulator = fmaf(state[1], v0.y, accumulator);
            accumulator = fmaf(state[2], v0.z, accumulator);
            accumulator = fmaf(state[3], v0.w, accumulator);
            accumulator = fmaf(state[4], v1.x, accumulator);
            accumulator = fmaf(state[5], v1.y, accumulator);
            accumulator = fmaf(state[6], v1.z, accumulator);
            accumulator = fmaf(state[7], v1.w, accumulator);
        }
        if constexpr (Owner < 3)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            constexpr int kQuadBroadcast = (Owner == 0) ? 0x00 : ((Owner == 1) ? 0x55 : 0xAA);
            accumulator = __uint_as_float(static_cast<unsigned>(
                __builtin_amdgcn_mov_dpp(
                    static_cast<int>(__float_as_uint(accumulator)), kQuadBroadcast, 0xF, 0xF, true)));
            (void)quarter;
#else
            accumulator = __shfl(accumulator, quarter * 4 + Owner, 16);
#endif
        }
        else
        {
            (void)quarter;
        }
    }

    /** @brief Exact ordered 4-segment quarter dot (16 lanes/vi, state[8]) using 1-cycle DPP quad_perm on GFX9! */
    __device__ __forceinline__ float gdn1024OrderedQuarterDot8(
        const float (&state)[8],
        float4 v0,
        float4 v1,
        int segment,
        int quarter) noexcept
    {
        float accumulator = 0.0f;
        gdn1024QuarterStep<0>(accumulator, state, v0, v1, segment, quarter);
        gdn1024QuarterStep<1>(accumulator, state, v0, v1, segment, quarter);
        gdn1024QuarterStep<2>(accumulator, state, v0, v1, segment, quarter);
        gdn1024QuarterStep<3>(accumulator, state, v0, v1, segment, quarter);
        return accumulator;
    }

    /** @brief Exact ascending 0..3 quarter fold (16 lanes/vi) matching scalar M1 GDN recurrence. */
    __device__ __forceinline__ float gdn1024OrderedQuarterFold16(float quarter_value) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        // Bit-mode ds_swizzle (bit 15 == 0): and=0x10 preserves bit 4 (local_vi & 1) across 32-lane halves,
        // eliminating 4x VGPR lane-address compute + ds_bpermute latency per dot while remaining 0-bit identical.
        const unsigned qbits = __float_as_uint(quarter_value);
        float total = 0.0f;
        total += __uint_as_float(__builtin_amdgcn_ds_swizzle(qbits, (3 << 5) | 0x10));
        total += __uint_as_float(__builtin_amdgcn_ds_swizzle(qbits, (7 << 5) | 0x10));
        total += __uint_as_float(__builtin_amdgcn_ds_swizzle(qbits, (11 << 5) | 0x10));
        total += __uint_as_float(__builtin_amdgcn_ds_swizzle(qbits, (15 << 5) | 0x10));
        return total;
#else
        float total = 0.0f;
#pragma unroll
        for (int quarter = 0; quarter < 4; ++quarter)
            total += __shfl(quarter_value, quarter * 4 + 3, 16);
        return total;
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /**
     * @brief Exact ascending 0..3 quarter fold delivered at `group_lane == 15` via 1-cycle GFX9
     *        DPP `row_shr:4` (`0x114`) shifts across each 16-lane DPP row (`local_vi`).
     *
     * Eliminates 4 serialized `ds_swizzle` LDS waits per dot (leaving 1 broadcast for `delta` and
     * 0 for `out_val`). The `asm`-anchored `0.0f + q0` preserves IEEE `-0.0f -> +0.0f` sign identity
     * with `float total = 0.0f; total += q0; total += q1; total += q2; total += q3;`.
     */
    __device__ __forceinline__ float gdn1024OrderedQuarterFold16Lane15Dpp(float quarter_value) noexcept
    {
#pragma clang fp contract(off)
        const auto shr4 = [](float v) __attribute__((always_inline)) -> float {
            return __uint_as_float(static_cast<unsigned>(
                __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(v)), 0x114, 0xF, 0xF, true)));
        };
        const float t0 = shr4(quarter_value);
        float zero = 0.0f;
        __asm__ volatile("" : "+v"(zero));
        float acc = (zero + t0) + quarter_value; // group_lane 7:  (0.0f + q0) + q1
        acc = shr4(acc) + quarter_value;         // group_lane 11: ((0.0f + q0) + q1) + q2
        acc = shr4(acc) + quarter_value;         // group_lane 15: (((0.0f + q0) + q1) + q2) + q3
        return acc;
    }
#endif

    /**
     * @brief Exact width-32 SingleQ8 quantization using GFX9 ds_swizzle reductions and packed 32-bit int8 stores.
     *
     * When `WriteBlockSum == false` (symmetric weight codebooks such as Q8_0 and Q6_K that never read `meta.y`),
     * omits the 5-stage integer sum reduction cleanly with 0-bit output identity.
     */
    template <bool WriteBlockSum>
    __device__ __forceinline__ void gdn1024QuantizeBlock32Fast(
        float val,
        std::int8_t *dst_q8,
        float2 *dst_meta,
        std::size_t elem_off,
        std::size_t blk_off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const int wl = static_cast<int>(threadIdx.x) & 31;
        float maximum = fabsf(val);
        maximum = fmaxf(maximum, swizzleXorFloat1024<16>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<8>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<4>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<2>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<1>(maximum));
        const float scale = fastCanonicalQ8Scale(maximum);
        const int q = rocm::decode_equivalent::quantizeQ8(val, 1.0f / scale);
        const unsigned b0 = static_cast<unsigned>(q) & 0xFFu;
        const unsigned b1 = static_cast<unsigned>(swizzleXorInt1024<1>(q)) & 0xFFu;
        const unsigned b2 = static_cast<unsigned>(swizzleXorInt1024<2>(q)) & 0xFFu;
        const unsigned b3 = static_cast<unsigned>(swizzleXorInt1024<3>(q)) & 0xFFu;
        if ((wl & 3) == 0)
        {
            *reinterpret_cast<unsigned *>(dst_q8 + elem_off) =
                b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        float sum_f = 0.0f;
        if constexpr (WriteBlockSum)
        {
            int sum = q;
            sum += swizzleXorInt1024<16>(sum);
            sum += swizzleXorInt1024<8>(sum);
            sum += swizzleXorInt1024<4>(sum);
            sum += swizzleXorInt1024<2>(sum);
            sum += swizzleXorInt1024<1>(sum);
            sum_f = static_cast<float>(sum);
        }
        if (wl == 0)
            dst_meta[blk_off] = make_float2(scale, sum_f);
#else
        quantizeBlock32Exact(val, dst_q8, dst_meta, elem_off, blk_off);
#endif
    }

    /**
     * @brief Exact 0-bit-identical 8-row Q8_0 block accumulator with `r_cnt == 8` cross-row LDS prefetch
     *        and dual-chain `dlo + dhi` `v_dot4` ILP (+1 VGPR, zero extra spill).
     */
    __device__ __forceinline__ void gdn1024AccumQ8Fast8(
        int bk,
        int bpr,
        int r_cnt,
        const int4 *lds_q8_i4,
        const float2 *lds_meta,
        const uint4 &w0,
        const uint4 &w1,
        float wsf,
        float &a0, float &a1, float &a2, float &a3,
        float &a4, float &a5, float &a6, float &a7) noexcept
    {
        if (__builtin_expect(r_cnt == 8, 1))
        {
            const float m0 = lds_meta[0 * bpr + bk].x, m1 = lds_meta[1 * bpr + bk].x;
            const float m2 = lds_meta[2 * bpr + bk].x, m3 = lds_meta[3 * bpr + bk].x;
            const float m4 = lds_meta[4 * bpr + bk].x, m5 = lds_meta[5 * bpr + bk].x;
            const float m6 = lds_meta[6 * bpr + bk].x, m7 = lds_meta[7 * bpr + bk].x;
            int4 c0 = lds_q8_i4[(0 * bpr + bk) * 2], c1 = lds_q8_i4[(0 * bpr + bk) * 2 + 1];
            auto step = [&](int next_r, int4 &n0, int4 &n1,
                            const int4 &x0, const int4 &x1, float m, float &acc) __attribute__((always_inline)) {
                if (next_r < 8)
                {
                    n0 = lds_q8_i4[(next_r * bpr + bk) * 2];
                    n1 = lds_q8_i4[(next_r * bpr + bk) * 2 + 1];
                }
                int dlo = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0.x), 0);
                int dhi = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1.x), 0);
                dlo = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0.y), dlo);
                dhi = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1.y), dhi);
                dlo = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0.z), dlo);
                dhi = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1.z), dhi);
                dlo = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0.w), dlo);
                dhi = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1.w), dhi);
                acc = device_fp32_contract::add(
                    acc, device_native_quantised_contract::singleScaleBlock(dlo + dhi, wsf, m));
            };
            int4 n0{}, n1{};
            step(1, n0, n1, c0, c1, m0, a0); step(2, c0, c1, n0, n1, m1, a1);
            step(3, n0, n1, c0, c1, m2, a2); step(4, c0, c1, n0, n1, m3, a3);
            step(5, n0, n1, c0, c1, m4, a4); step(6, c0, c1, n0, n1, m5, a5);
            step(7, n0, n1, c0, c1, m6, a6); step(8, c0, c1, n0, n1, m7, a7);
        }
        else
        {
#pragma unroll 1
            for (int r = 0; r < r_cnt; ++r)
            {
                const int idx = r * bpr + bk;
                const int4 x0 = lds_q8_i4[idx * 2], x1 = lds_q8_i4[idx * 2 + 1];
                int dlo = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0.x), 0);
                int dhi = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1.x), 0);
                dlo = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0.y), dlo);
                dhi = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1.y), dhi);
                dlo = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0.z), dlo);
                dhi = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1.z), dhi);
                dlo = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0.w), dlo);
                dhi = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1.w), dhi);
                const float term = device_native_quantised_contract::singleScaleBlock(dlo + dhi, wsf, lds_meta[idx].x);
                if (r == 0) a0 = device_fp32_contract::add(a0, term);
                else if (r == 1) a1 = device_fp32_contract::add(a1, term);
                else if (r == 2) a2 = device_fp32_contract::add(a2, term);
                else if (r == 3) a3 = device_fp32_contract::add(a3, term);
                else if (r == 4) a4 = device_fp32_contract::add(a4, term);
                else if (r == 5) a5 = device_fp32_contract::add(a5, term);
                else if (r == 6) a6 = device_fp32_contract::add(a6, term);
                else a7 = device_fp32_contract::add(a7, term);
            }
        }
    }

    /**
     * @brief Exact 0-bit-identical 8-row Q6_K dual-scale block accumulator with `r_cnt == 8` cross-row LDS prefetch.
     */
    __device__ __forceinline__ void gdn1024AccumQ6KFast8(
        int bk,
        int bpr,
        int r_cnt,
        const int4 *lds_q8_i4,
        const float2 *lds_meta,
        std::int32_t w0, std::int32_t w1, std::int32_t w2, std::int32_t w3,
        std::int32_t w4, std::int32_t w5, std::int32_t w6, std::int32_t w7,
        float s_lo,
        float s_hi,
        float &a0, float &a1, float &a2, float &a3,
        float &a4, float &a5, float &a6, float &a7) noexcept
    {
        if (__builtin_expect(r_cnt == 8, 1))
        {
            const float m0 = lds_meta[0 * bpr + bk].x, m1 = lds_meta[1 * bpr + bk].x;
            const float m2 = lds_meta[2 * bpr + bk].x, m3 = lds_meta[3 * bpr + bk].x;
            const float m4 = lds_meta[4 * bpr + bk].x, m5 = lds_meta[5 * bpr + bk].x;
            const float m6 = lds_meta[6 * bpr + bk].x, m7 = lds_meta[7 * bpr + bk].x;
            int4 c0 = lds_q8_i4[(0 * bpr + bk) * 2], c1 = lds_q8_i4[(0 * bpr + bk) * 2 + 1];
            auto step = [&](int next_r, int4 &n0, int4 &n1,
                            const int4 &x0, const int4 &x1, float m, float &acc) __attribute__((always_inline)) {
                if (next_r < 8)
                {
                    n0 = lds_q8_i4[(next_r * bpr + bk) * 2];
                    n1 = lds_q8_i4[(next_r * bpr + bk) * 2 + 1];
                }
                int dlo = rocm_integer_contract::signedDot4(x0.x, w0, 0);
                int dhi = rocm_integer_contract::signedDot4(x1.x, w4, 0);
                dlo = rocm_integer_contract::signedDot4(x0.y, w1, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.y, w5, dhi);
                dlo = rocm_integer_contract::signedDot4(x0.z, w2, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.z, w6, dhi);
                dlo = rocm_integer_contract::signedDot4(x0.w, w3, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.w, w7, dhi);
                acc = device_fp32_contract::add(
                    acc, device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi, m));
            };
            int4 n0{}, n1{};
            step(1, n0, n1, c0, c1, m0, a0); step(2, c0, c1, n0, n1, m1, a1);
            step(3, n0, n1, c0, c1, m2, a2); step(4, c0, c1, n0, n1, m3, a3);
            step(5, n0, n1, c0, c1, m4, a4); step(6, c0, c1, n0, n1, m5, a5);
            step(7, n0, n1, c0, c1, m6, a6); step(8, c0, c1, n0, n1, m7, a7);
        }
        else
        {
#pragma unroll 1
            for (int r = 0; r < r_cnt; ++r)
            {
                const int idx = r * bpr + bk;
                const int4 x0 = lds_q8_i4[idx * 2], x1 = lds_q8_i4[idx * 2 + 1];
                int dlo = rocm_integer_contract::signedDot4(x0.x, w0, 0);
                int dhi = rocm_integer_contract::signedDot4(x1.x, w4, 0);
                dlo = rocm_integer_contract::signedDot4(x0.y, w1, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.y, w5, dhi);
                dlo = rocm_integer_contract::signedDot4(x0.z, w2, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.z, w6, dhi);
                dlo = rocm_integer_contract::signedDot4(x0.w, w3, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.w, w7, dhi);
                const float term = device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi, lds_meta[idx].x);
                if (r == 0) a0 = device_fp32_contract::add(a0, term);
                else if (r == 1) a1 = device_fp32_contract::add(a1, term);
                else if (r == 2) a2 = device_fp32_contract::add(a2, term);
                else if (r == 3) a3 = device_fp32_contract::add(a3, term);
                else if (r == 4) a4 = device_fp32_contract::add(a4, term);
                else if (r == 5) a5 = device_fp32_contract::add(a5, term);
                else if (r == 6) a6 = device_fp32_contract::add(a6, term);
                else a7 = device_fp32_contract::add(a7, term);
            }
        }
    }

    /**
     * @brief Exact 0-bit-identical 8-row Q5_K affine block accumulator (`singleScaleBlock + singleScaleCorrection`)
     *        with `r_cnt == 8` cross-row LDS prefetch (streams `float2` meta per row to stay well under 64 VGPRs).
     */
    __device__ __forceinline__ void gdn1024AccumQ5KFast8(
        int bk,
        int bpr,
        int r_cnt,
        const int4 *lds_q8_i4,
        const float2 *lds_meta,
        std::int32_t w0, std::int32_t w1, std::int32_t w2, std::int32_t w3,
        std::int32_t w4, std::int32_t w5, std::int32_t w6, std::int32_t w7,
        float s_lo,
        float s_min,
        float &a0, float &a1, float &a2, float &a3,
        float &a4, float &a5, float &a6, float &a7) noexcept
    {
        if (__builtin_expect(r_cnt == 8, 1))
        {
            int4 c0 = lds_q8_i4[(0 * bpr + bk) * 2], c1 = lds_q8_i4[(0 * bpr + bk) * 2 + 1];
            float2 cm = lds_meta[0 * bpr + bk];
            auto step = [&](int next_r, int4 &n0, int4 &n1, float2 &nm,
                            const int4 &x0, const int4 &x1, float2 mt, float &acc) __attribute__((always_inline)) {
                if (next_r < 8)
                {
                    n0 = lds_q8_i4[(next_r * bpr + bk) * 2];
                    n1 = lds_q8_i4[(next_r * bpr + bk) * 2 + 1];
                    nm = lds_meta[next_r * bpr + bk];
                }
                int dlo = rocm_integer_contract::signedDot4(x0.x, w0, 0);
                int dhi = rocm_integer_contract::signedDot4(x1.x, w4, 0);
                dlo = rocm_integer_contract::signedDot4(x0.y, w1, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.y, w5, dhi);
                dlo = rocm_integer_contract::signedDot4(x0.z, w2, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.z, w6, dhi);
                dlo = rocm_integer_contract::signedDot4(x0.w, w3, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.w, w7, dhi);
                const float c = device_native_quantised_contract::singleScaleBlock(dlo + dhi, s_lo, mt.x);
                const float corr = device_native_quantised_contract::singleScaleCorrection(
                    static_cast<std::int32_t>(mt.y), s_min, mt.x);
                acc = device_fp32_contract::add(acc, device_native_quantised_contract::accumulate(c, corr));
            };
            int4 n0{}, n1{};
            float2 nm{};
            step(1, n0, n1, nm, c0, c1, cm, a0); step(2, c0, c1, cm, n0, n1, nm, a1);
            step(3, n0, n1, nm, c0, c1, cm, a2); step(4, c0, c1, cm, n0, n1, nm, a3);
            step(5, n0, n1, nm, c0, c1, cm, a4); step(6, c0, c1, cm, n0, n1, nm, a5);
            step(7, n0, n1, nm, c0, c1, cm, a6); step(8, c0, c1, cm, n0, n1, nm, a7);
        }
        else
        {
#pragma unroll 1
            for (int r = 0; r < r_cnt; ++r)
            {
                const int idx = r * bpr + bk;
                const int4 x0 = lds_q8_i4[idx * 2], x1 = lds_q8_i4[idx * 2 + 1];
                const float2 mt = lds_meta[idx];
                int dlo = rocm_integer_contract::signedDot4(x0.x, w0, 0);
                int dhi = rocm_integer_contract::signedDot4(x1.x, w4, 0);
                dlo = rocm_integer_contract::signedDot4(x0.y, w1, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.y, w5, dhi);
                dlo = rocm_integer_contract::signedDot4(x0.z, w2, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.z, w6, dhi);
                dlo = rocm_integer_contract::signedDot4(x0.w, w3, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.w, w7, dhi);
                const float c = device_native_quantised_contract::singleScaleBlock(dlo + dhi, s_lo, mt.x);
                const float corr = device_native_quantised_contract::singleScaleCorrection(
                    static_cast<std::int32_t>(mt.y), s_min, mt.x);
                const float term = device_native_quantised_contract::accumulate(c, corr);
                if (r == 0) a0 = device_fp32_contract::add(a0, term);
                else if (r == 1) a1 = device_fp32_contract::add(a1, term);
                else if (r == 2) a2 = device_fp32_contract::add(a2, term);
                else if (r == 3) a3 = device_fp32_contract::add(a3, term);
                else if (r == 4) a4 = device_fp32_contract::add(a4, term);
                else if (r == 5) a5 = device_fp32_contract::add(a5, term);
                else if (r == 6) a6 = device_fp32_contract::add(a6, term);
                else a7 = device_fp32_contract::add(a7, term);
            }
        }
    }

    /** @brief Arithmetic mode for `w_a`/`w_b` inside `groupedVerifierGDNCompact8FastKernel`. */
    enum class GDNFastABMode : int
    {
        FP32 = 0,
        FP16 = 1,
        Q8_0 = 2,
    };

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /**
     * @brief Exact 0-bit-identical GFX9 wave64 `Q8_0` (`codebook_id == 19`) `a_out`/`b_out` projection
     *        for one `(row, col)` task across arbitrary `k_partitions >= 1`, zero LDS and zero barriers.
     *
     * Matches `orderedQuantisedProjMultiRow<-1>` ascending k-partition fold order identically.
     */
    __device__ __forceinline__ void gdn1024QuantisedQ8ABWave64(
        const VerifierMatrixOperand &w_op,
        int row,
        int col,
        int lane,
        int hidden,
        int n_cols,
        const int4 *act_q8_row_i4,
        const float2 *act_meta_row,
        float *dst) noexcept
    {
        const int blocks = hidden >> 5;
        const int kb = (w_op.k_partitions > 0)
            ? ((w_op.k_partitions > blocks) ? blocks : w_op.k_partitions)
            : 1;
        const int stride = (blocks + kb - 1) / kb;
        const auto up = fast_cb::hoistUniformPlanes(w_op.quantised, static_cast<std::uint32_t>(n_cols));
        const auto rwp = fast_cb::makeSlcBufferRsrc(up.payload);
        const auto rws = fast_cb::makeSlcBufferRsrc(up.scales);
        float running = 0.0f;
#pragma unroll 1
        for (int p_base = 0; p_base < kb; p_base += 64)
        {
            const int p = p_base + lane;
            float part = 0.0f;
            if (p < kb)
            {
                const int b_begin = p * stride;
                const int b_end = (b_begin + stride < blocks) ? (b_begin + stride) : blocks;
#pragma unroll 1
                for (int b = b_begin; b < b_end; ++b)
                {
                    const std::uint32_t lin =
                        static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    const uint4 w0 = fast_cb::loadBufL1D4(rwp, lin << 5u);
                    const uint4 w1 = fast_cb::loadBufL1D4(rwp, (lin << 5u) | 16u);
                    const std::uint16_t sv = fast_cb::loadBufL1D16(rws, lin << 1u);
                    const int4 x0 = act_q8_row_i4[b * 2];
                    const int4 x1 = act_q8_row_i4[b * 2 + 1];
                    int dlo = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0.x), 0);
                    int dhi = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1.x), 0);
                    dlo = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0.y), dlo);
                    dhi = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1.y), dhi);
                    dlo = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0.z), dlo);
                    dhi = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1.z), dhi);
                    dlo = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0.w), dlo);
                    dhi = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1.w), dhi);
                    part = device_fp32_contract::add(
                        part, device_native_quantised_contract::singleScaleBlock(
                                  dlo + dhi, __half2float(__ushort_as_half(sv)), act_meta_row[b].x));
                }
            }
            if (kb == 1)
            {
                running = part;
            }
            else
            {
                const int p_cnt = (kb - p_base < 64) ? (kb - p_base) : 64;
#pragma unroll 1
                for (int pi = 0; pi < p_cnt; ++pi)
                {
                    const float pv = __shfl(part, pi, 64);
                    if (lane == 0)
                        running = device_fp32_contract::add(running, pv);
                }
            }
        }
        if (lane == 0)
        {
            dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_cols) +
                static_cast<std::size_t>(col)] = running;
        }
    }
#endif

    /**
     * @brief Portable (GFX9 + GFX11 wave32) 256-thread team exact `0-ULP` `Q8_0` `a_out`/`b_out`
     *        projection with CTA-uniform `workgroupJoin` ordering across arbitrary `k_partitions >= 1`.
     */
    __device__ __forceinline__ void gdn1024QuantisedQ8AB4TeamsTask(
        const VerifierMatrixOperand &w_op,
        int row,
        int col,
        bool active,
        int hidden,
        int n_cols,
        const std::int8_t *mixed_q8,
        const float2 *mixed_meta,
        float *dst,
        float *team_lds,
        int t256) noexcept
    {
        const int blocks = hidden >> 5;
        const int max_kb = (blocks > 0) ? blocks : 1;
        const int kb_a = active
            ? ((w_op.k_partitions > 0) ? ((w_op.k_partitions > max_kb) ? max_kb : w_op.k_partitions) : 1)
            : 1;
        const int stride = (blocks + kb_a - 1) / kb_a;
        const auto up = active
            ? fast_cb::hoistUniformPlanes(w_op.quantised, static_cast<std::uint32_t>(n_cols))
            : fast_cb::UniformMatrixPlanes{};
        const auto *act_q8_row = active
            ? (reinterpret_cast<const int4 *>(mixed_q8) +
               static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks) * 2u)
            : nullptr;
        const float2 *act_meta_row = active
            ? (mixed_meta + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks))
            : nullptr;
        float running = 0.0f;
#pragma unroll 1
        for (int p_base = 0; p_base < max_kb; p_base += 256)
        {
            const int p = p_base + t256;
            if (active && p < kb_a)
            {
                float part = 0.0f;
                const int b_begin = p * stride;
                const int b_end = (b_begin + stride < blocks) ? (b_begin + stride) : blocks;
#pragma unroll 1
                for (int b = b_begin; b < b_end; ++b)
                {
                    const std::size_t lin =
                        static_cast<std::size_t>(b) * static_cast<std::size_t>(up.n) +
                        static_cast<std::uint32_t>(col);
                    const uint4 w0 = fast_cb::loadG4<false>(up.payload + lin * 32u);
                    const uint4 w1 = fast_cb::loadG4<false>(up.payload + lin * 32u + 16u);
                    const std::uint16_t sv =
                        fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up.scales) + lin);
                    const int4 x0 = act_q8_row[b * 2];
                    const int4 x1 = act_q8_row[b * 2 + 1];
                    int dlo = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0.x), 0);
                    int dhi = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1.x), 0);
                    dlo = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0.y), dlo);
                    dhi = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1.y), dhi);
                    dlo = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0.z), dlo);
                    dhi = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1.z), dhi);
                    dlo = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0.w), dlo);
                    dhi = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1.w), dhi);
                    part = device_fp32_contract::add(
                        part, device_native_quantised_contract::singleScaleBlock(
                                  dlo + dhi, __half2float(__ushort_as_half(sv)), act_meta_row[b].x));
                }
                team_lds[t256] = part;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (active && t256 == 0 && p_base < kb_a)
            {
                if (kb_a == 1)
                {
                    running = team_lds[0];
                }
                else
                {
                    const int p_cnt = (kb_a - p_base < 256) ? (kb_a - p_base) : 256;
#pragma unroll 1
                    for (int pi = 0; pi < p_cnt; ++pi)
                        running = device_fp32_contract::add(running, team_lds[pi]);
                }
            }
            if (p_base + 256 < max_kb)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        if (active && t256 == 0)
        {
            dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_cols) +
                static_cast<std::size_t>(col)] = running;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }

    __device__ __forceinline__ bool gdn1024IsFullSnapshotRetention(
        gdn::GDNDenseRetentionProgram prog,
        int live,
        int rows_cap) noexcept
    {
        if (live < 0 || live > rows_cap)
            __builtin_trap();
        return prog.mode == gdn::GDNDenseRetentionMode::FullSnapshots ||
               (prog.mode == gdn::GDNDenseRetentionMode::LiveRowThreshold &&
                static_cast<unsigned>(live) < prog.compact_min_live_rows);
    }

    __device__ __forceinline__ void gdn1024WriteCompactHeader(
        float *storage,
        std::size_t head_stride_floats,
        gdn::GDNDenseCompactEncoding encoding,
        gdn::GDNDenseRetentionProgram policy,
        int rows_cap,
        std::uint64_t generation,
        GDNRecurrenceStateLayout layout,
        gdn::GDNDenseCompactArithmetic arithmetic,
        int head_idx,
        unsigned observed_rows,
        unsigned planned_rows,
        std::uint32_t suppressed_cp_mask = 0u) noexcept
    {
        using G = gdn::GDNDenseCompactGeometry;
        float *words = storage + static_cast<std::size_t>(head_idx) * head_stride_floats;
        words[G::format_word] = __uint_as_float(static_cast<std::uint32_t>(encoding));
        words[G::published_rows_word] = __uint_as_float(observed_rows);
        words[G::planned_rows_word] = __uint_as_float(planned_rows);
        words[G::generation_low_word] = __uint_as_float(static_cast<std::uint32_t>(generation));
        words[G::generation_high_word] = __uint_as_float(static_cast<std::uint32_t>(generation >> 32u));
        words[G::layout_word] = __uint_as_float(static_cast<std::uint32_t>(layout));
        words[G::arithmetic_word] = __uint_as_float(static_cast<std::uint32_t>(arithmetic));
        if (encoding == gdn::GDNDenseCompactEncoding::SplitRetentionV1)
        {
            const bool full_snap = gdn1024IsFullSnapshotRetention(policy, static_cast<int>(planned_rows), rows_cap);
            const auto mode = full_snap ? gdn::GDNDenseRetentionMode::FullSnapshots
                                        : gdn::GDNDenseRetentionMode::ExactCorrections;
            words[G::retention_mode_word] = __uint_as_float(static_cast<std::uint32_t>(mode));
            words[G::retention_program_word] = __uint_as_float(static_cast<std::uint32_t>(policy.mode));
            words[G::compact_min_live_rows_word] = __uint_as_float(policy.compact_min_live_rows);
        }
        if (suppressed_cp_mask != 0u)
        {
            words[14] = __uint_as_float(kROCmGDNLeafSuppressedMagic);
            words[15] = __uint_as_float(suppressed_cp_mask);
            words[13] = __uint_as_float(
                kROCmGDNLeafSuppressedMagic ^ static_cast<std::uint32_t>(generation) ^ suppressed_cp_mask);
        }
        else
        {
            words[13] = __uint_as_float(0u);
            words[14] = __uint_as_float(0u);
            words[15] = __uint_as_float(0u);
        }
    }

    /** @brief Overlaid 60 KB LDS union for 1024-thread persistent GDN verifier (1 CTA/CU). */
    union VerifierGDN1024Shared
    {
        alignas(16) std::uint8_t raw[kPrefix1024LdsFloats * sizeof(float)]; // 61,440 B
        float prefix[kPrefix1024LdsFloats];
        struct
        {
            float q_rows[8][128];          ///<  4,096 B
            float k_rows[16][128];         ///<  8,192 B (all <= 16 rows retained in LDS for zero-read tree branch switch!)
            float v_rows[8][64];           ///<  2,048 B (staged per-chunk v_val -> ZERO global loads in recurrence loop!)
            float delta_tree[16][64];      ///<  4,096 B (CTA-local per-vi deltas for 0-ULP tree ancestor replay!)
            float sg_q[8][4];              ///<    128 B
            float sg_k[8][4];              ///<    128 B
            float decay[16];               ///<     64 B
            float beta[8];                 ///<     32 B
            alignas(16) float cp_slab[64][128]; ///< 32,768 B (100% zero-hole contiguous init/cp I/O + LDS cp0 cache!)
        } rec;
        struct
        {
            float sg_sq[8][4];    ///<   128 B (8 heads/CTA -> 12 CTAs = 1 single pass!)
        } norm;
    };
    static_assert(sizeof(VerifierGDN1024Shared) <= 65536u, "VerifierGDN1024Shared must fit in 64 KB LDS");

    /**
     * @brief Single-launch 1024-thread (60 CTAs on MI50) persistent cooperative GDN verifier megakernel.
     */
    template <int HcCB, int QkvCB, int OutCB, int ZCB = QkvCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierGDN1024Kernel(GroupedVerifierGDNInvocation inv)
    {
        static_assert(HcCB == 19, "1024-thread fast GDN shards require Q8_0 HC prefix");
        static_assert(fast_cb::kHasFastPath<QkvCB> && fast_cb::kHasFastPath<ZCB> && fast_cb::kHasFastPath<OutCB>,
                      "1024-thread fast GDN shards require fast codebooks");

        __shared__ VerifierGDN1024Shared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int n_v = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        const int n_k = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;

        if (live == 0)
        {
            if (tid == 0)
            {
                const std::size_t head_stride_floats = inv.compact_transaction.geometry.headStrideFloats();
                const gdn::GDNDenseRetentionProgram ret_prog = inv.compact_transaction.geometry.retentionProgram();
                const int tx_rows_cap = inv.compact_transaction.geometry.rowsPerRequest();
                for (int h = bid; h < n_v; h += gdim)
                {
                    gdn1024WriteCompactHeader(
                        inv.compact_transaction.storage,
                        head_stride_floats,
                        inv.compact_transaction.encoding,
                        ret_prog,
                        tx_rows_cap,
                        inv.compact_transaction.generation,
                        inv.compact_transaction.layout,
                        inv.compact_transaction.arithmetic,
                        h,
                        0u,
                        0u);
                }
            }
            return;
        }

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(
            inv.scratch, inv.row_capacity, inv.hc.hidden, inv.hc.low_rank, tail_off);
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int n_qkv = __builtin_amdgcn_readfirstlane(inv.w_qkv.n);
        const int n_z = n_v * 128;

        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phases 1-3: 60x1024 Exact 0-ULP HC Prefix -> mixed_out + mixed_q8/meta
        // =====================================================================
        executeVerifierHCPrefix1024Q8<true, false>(
            inv.hc, hc_sc, live, shared.prefix, barrier_phase);

        // =====================================================================
        // Phase 4: 1024B/Wave Contiguous Q8_0 / Quant QKV + Z (1x LDS Act Stage!)
        //          + 1-Pass 4-Team/CTA Exact a/b!
        // =====================================================================
        {
            const int n_tot = n_qkv + n_z;
            // Matrix-aligned CTA partitioning eliminates boundary-straddling extra chunks (e.g. 37 CTAs QKV + 23 CTAs Z)!
            int c_begin = (bid * n_tot) / gdim;
            int c_end = ((bid + 1) * n_tot) / gdim;
            if (gdim >= 2 && n_qkv > 0 && n_z > 0)
            {
                int q_ctas = (gdim * n_qkv + (n_tot >> 1)) / n_tot;
                if (q_ctas < 1) q_ctas = 1;
                if (q_ctas >= gdim) q_ctas = gdim - 1;
                const int z_ctas = gdim - q_ctas;
                if (bid < q_ctas)
                {
                    c_begin = (bid * n_qkv) / q_ctas;
                    c_end = ((bid + 1) * n_qkv) / q_ctas;
                }
                else
                {
                    const int zb = bid - q_ctas;
                    c_begin = n_qkv + (zb * n_z) / z_ctas;
                    c_end = n_qkv + ((zb + 1) * n_z) / z_ctas;
                }
            }
            constexpr int kMaxChunkQ = (QkvCB == 19) ? kBalancedMaxChunkColsQ8 : kBalancedMaxChunkColsQuant;
            constexpr int kMaxChunkZ = (ZCB == 19) ? kBalancedMaxChunkColsQ8 : kBalancedMaxChunkColsQuant;
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            if (c_begin < c_end)
            {
                const int r_step = stageMaxRows1024(H);
#pragma unroll 1
                for (int r_base = 0; r_base < live; r_base += r_step)
                {
                    const int r_cnt = __builtin_amdgcn_readfirstlane(
                        (live - r_base < r_step) ? (live - r_base) : r_step);
                    std::int8_t *lds_q8 = nullptr;
                    float2 *lds_meta = nullptr;
                    stageActQ8Chunk1024(hc_sc.mixed_q8, hc_sc.mixed_meta, r_base, r_cnt, H, lds_raw, lds_q8, lds_meta);
                    int c_cur = c_begin;
#pragma unroll 1
                    while (c_cur < c_end)
                    {
                        const bool is_q = (c_cur < n_qkv);
                        const int kMaxChunk = is_q ? kMaxChunkQ : kMaxChunkZ;
                        const int m_base = is_q ? 0 : n_qkv;
                        const int m_end = is_q ? n_qkv : n_tot;
                        const int my_n = is_q ? n_qkv : n_z;
                        const int seg_end = (c_end < m_end) ? c_end : m_end;
                        const int seg_len = seg_end - c_cur;
                        const int n_sub = (seg_len + kMaxChunk - 1) / kMaxChunk;
                        const int step = (seg_len + n_sub - 1) / n_sub;
                        const auto up = fast_cb::hoistUniformPlanes(
                            is_q ? inv.w_qkv.quantised : inv.w_z.quantised,
                            static_cast<std::uint32_t>(my_n));
                        const int kp = is_q ? inv.w_qkv.k_partitions : inv.w_z.k_partitions;
                        const DirectRowMajorStore st{is_q ? inv.qkv_out : inv.z_out, my_n};
#pragma unroll 1
                        for (int sc = c_cur; sc < seg_end; sc += step)
                        {
                            const int chunk_n = (seg_end - sc < step) ? (seg_end - sc) : step;
                            if constexpr (QkvCB == ZCB)
                            {
                                denseQuantisedProjStagedChunk1024<QkvCB>(
                                    up, kp, sc - m_base, chunk_n, r_base, r_cnt, H,
                                    lds_q8, lds_meta, decoder, lds_fold, st);
                            }
                            else if (is_q)
                            {
                                denseQuantisedProjStagedChunk1024<QkvCB>(
                                    up, kp, sc - m_base, chunk_n, r_base, r_cnt, H,
                                    lds_q8, lds_meta, decoder, lds_fold, st);
                            }
                            else
                            {
                                denseQuantisedProjStagedChunk1024<ZCB>(
                                    up, kp, sc - m_base, chunk_n, r_base, r_cnt, H,
                                    lds_q8, lds_meta, decoder, lds_fold, st);
                            }
                            if (sc + step < seg_end || seg_end < c_end)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                        c_cur = seg_end;
                    }
                    if (r_base + r_step < live)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            // Fused CTA-local Causal ShortConv1d (k=4) + SiLU + per-row snapshots overlapped 100% CONCURRENTLY
            // with 1-wave64 zero-barrier exact 0-ULP FP32 or Q8_0 `a_out`/`b_out` (`waves 0..1` = Conv, `waves 2..15` = AB)!
            // Eliminates Phase 5, Bar 7, AND the Conv->AB serialization stall completely!
            {
                const int q_c0 = c_begin;
                const int q_c1 = (c_end < n_qkv) ? c_end : n_qkv;
                const bool ab_is_q8 =
                    (inv.w_a.encoding == WeightEncoding::NativeQuantised) &&
                    (inv.w_b.encoding == WeightEncoding::NativeQuantised);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                const bool fast_ab =
                    (((inv.w_a.encoding == WeightEncoding::FP32) &&
                      (inv.w_b.encoding == WeightEncoding::FP32)) ||
                     ab_is_q8) &&
                    (inv.w_a.k == H) && (inv.w_b.k == H);
                if (q_c0 < q_c1)
                {
                    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
#else
                constexpr bool fast_ab = false;
                if (q_c0 < q_c1)
                {
                    __threadfence_block();
                    __syncthreads();
                }
#endif
                auto runLocalConv = [&](int c_lane, int c_stride) __attribute__((always_inline)) {
                    const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
                    const auto *tm = inv.tree_metadata;
                    const bool is_tree = (tm != nullptr && tm->has_tree_metadata != 0u);
                    for (int c = q_c0 + c_lane; c < q_c1; c += c_stride)
                    {
                        const uint4 w4 = fast_cb::loadG4<false>(inv.conv_weight + static_cast<std::size_t>(c) * 4u);
                        const float w0 = __uint_as_float(w4.x);
                        const float w1 = __uint_as_float(w4.y);
                        const float w2 = __uint_as_float(w4.z);
                        const float w3 = __uint_as_float(w4.w);
                        const float bias = inv.conv_bias ? inv.conv_bias[c] : 0.0f;
                        const float *init = inv.conv_state + static_cast<std::size_t>(c) * 3u;
                        const float init0 = init[0], init1 = init[1], init2 = init[2];
                        if (__builtin_expect(!is_tree, 1))
                        {
                            float h0 = init0, h1 = init1, h2 = init2;
                            for (int row = 0; row < live; ++row)
                            {
                                const std::size_t roff = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv) +
                                                         static_cast<std::size_t>(c);
                                const float x = __uint_as_float(fast_cb::loadG32<false>(inv.qkv_out + roff));
                                float sum = 0.0f;
                                sum += h0 * w0;
                                sum += h1 * w1;
                                sum += h2 * w2;
                                sum += x * w3;
                                if (inv.conv_bias)
                                    sum += bias;
                                inv.gdn_recurrence_in[roff] = sum / (1.0f + expf(-sum));
                                float *snap = inv.conv_snapshots +
                                              static_cast<std::size_t>(row) * static_cast<std::size_t>(inv.conv_snapshot_stride) +
                                              static_cast<std::size_t>(c) * 3u;
                                snap[0] = h1;
                                snap[1] = h2;
                                snap[2] = x;
                                h0 = h1;
                                h1 = h2;
                                h2 = x;
                            }
                        }
                        else
                        {
                            for (int row = 0; row < live; ++row)
                            {
                                const int p1 = static_cast<int>(tm->parent_row[row]);
                                const int p2 = (p1 >= 0) ? static_cast<int>(tm->parent_row[p1]) : -1;
                                const int p3 = (p2 >= 0) ? static_cast<int>(tm->parent_row[p2]) : -1;
                                float h0, h1, h2;
                                if (p1 < 0)
                                {
                                    h0 = init0; h1 = init1; h2 = init2;
                                }
                                else if (p2 < 0)
                                {
                                    h0 = init1; h1 = init2;
                                    h2 = __uint_as_float(fast_cb::loadG32<false>(
                                        inv.qkv_out + static_cast<std::size_t>(p1) * static_cast<std::size_t>(n_qkv) + static_cast<std::size_t>(c)));
                                }
                                else if (p3 < 0)
                                {
                                    h0 = init2;
                                    h1 = __uint_as_float(fast_cb::loadG32<false>(
                                        inv.qkv_out + static_cast<std::size_t>(p2) * static_cast<std::size_t>(n_qkv) + static_cast<std::size_t>(c)));
                                    h2 = __uint_as_float(fast_cb::loadG32<false>(
                                        inv.qkv_out + static_cast<std::size_t>(p1) * static_cast<std::size_t>(n_qkv) + static_cast<std::size_t>(c)));
                                }
                                else
                                {
                                    h0 = __uint_as_float(fast_cb::loadG32<false>(
                                        inv.qkv_out + static_cast<std::size_t>(p3) * static_cast<std::size_t>(n_qkv) + static_cast<std::size_t>(c)));
                                    h1 = __uint_as_float(fast_cb::loadG32<false>(
                                        inv.qkv_out + static_cast<std::size_t>(p2) * static_cast<std::size_t>(n_qkv) + static_cast<std::size_t>(c)));
                                    h2 = __uint_as_float(fast_cb::loadG32<false>(
                                        inv.qkv_out + static_cast<std::size_t>(p1) * static_cast<std::size_t>(n_qkv) + static_cast<std::size_t>(c)));
                                }
                                const std::size_t roff = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv) +
                                                         static_cast<std::size_t>(c);
                                const float x = __uint_as_float(fast_cb::loadG32<false>(inv.qkv_out + roff));
                                float sum = 0.0f;
                                sum += h0 * w0;
                                sum += h1 * w1;
                                sum += h2 * w2;
                                sum += x * w3;
                                if (inv.conv_bias)
                                    sum += bias;
                                inv.gdn_recurrence_in[roff] = sum / (1.0f + expf(-sum));
                                float *snap = inv.conv_snapshots +
                                              static_cast<std::size_t>(row) * static_cast<std::size_t>(inv.conv_snapshot_stride) +
                                              static_cast<std::size_t>(c) * 3u;
                                snap[0] = h1;
                                snap[1] = h2;
                                snap[2] = x;
                            }
                        }
                        for (int row = live; row < cap; ++row)
                        {
                            inv.gdn_recurrence_in[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv) +
                                                  static_cast<std::size_t>(c)] = 0.0f;
                        }
                    }
                };

                const int n_ab_cols = 2 * n_v;
                const int total_ab = live * n_ab_cols;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if (__builtin_expect(fast_ab, 1))
                {
                    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                    const int lane = tid & 63;
                    if (wave < 2)
                    {
                        if (q_c0 < q_c1)
                            runLocalConv(tid, 128);
                    }
                    else
                    {
                        // 14 waves/CTA x 60 CTAs = 840 independent wave64s: ALL 192..384 a_out/b_out finish in 1 wave,
                        // 100% overlapped with ShortConv1d on waves 0..1 with ZERO workgroupJoin and exact 0-ULP tree!
                        const int ab_w = wave - 2; // 0..13
                        const int ab_stride = gdim * 14;
                        for (int ti = bid + ab_w * gdim; ti < total_ab; ti += ab_stride)
                        {
                            const int row = ti / n_ab_cols;
                            const int c_ab = ti - row * n_ab_cols;
                            const bool is_a = (c_ab < n_v);
                            const int col = is_a ? c_ab : (c_ab - n_v);
                            if (ab_is_q8)
                            {
                                const int blocks = H >> 5;
                                gdn1024QuantisedQ8ABWave64(
                                    is_a ? inv.w_a : inv.w_b,
                                    row, col, lane, H, n_v,
                                    reinterpret_cast<const int4 *>(hc_sc.mixed_q8) +
                                        static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks) * 2u,
                                    hc_sc.mixed_meta +
                                        static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks),
                                    is_a ? inv.a_out : inv.b_out);
                                continue;
                            }
                            const float *x_g = fast_cb::uniformPtr(
                                inv.hc.mixed_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(H));
                            const float *w_g = fast_cb::uniformPtr(
                                static_cast<const float *>(is_a ? inv.w_a.floating_weights : inv.w_b.floating_weights) +
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(H));
                            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                            const int full_end = H & ~255;
                            int base = 0;
                            for (; base < full_end; base += 256)
                            {
                                s0 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane)) *
                                      __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane));
                                s1 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64)) *
                                      __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 64));
                                s2 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128)) *
                                      __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 128));
                                s3 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192)) *
                                      __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 192));
                            }
                            if (base < H)
                            {
                                if (base + lane < H)
                                    s0 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane)) *
                                          __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane));
                                if (base + lane + 64 < H)
                                    s1 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64)) *
                                          __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 64));
                                if (base + lane + 128 < H)
                                    s2 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128)) *
                                          __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 128));
                                if (base + lane + 192 < H)
                                    s3 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192)) *
                                          __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 192));
                            }
                            float val = (s0 + s2) + (s1 + s3);
#pragma unroll
                            for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                            {
                                const float partner = __shfl_down(val, stride, 64);
                                if (static_cast<unsigned>(lane) < stride)
                                    val += partner;
                            }
                            if (lane == 0)
                            {
                                float *dst = is_a ? inv.a_out : inv.b_out;
                                dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) +
                                    static_cast<std::size_t>(col)] = val;
                            }
                        }
                    }
                }
                else
#endif
                {
                    if (q_c0 < q_c1)
                        runLocalConv(tid, kThreads1024);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int team4 = __builtin_amdgcn_readfirstlane(tid >> 8);
                    const int t256 = tid & 255;
                    float *team_lds = shared.prefix + team4 * 256;
                    for (int base_t = bid * 4; base_t < total_ab; base_t += gdim * 4)
                    {
                        const int ti = base_t + team4;
                        const bool active = (ti < total_ab);
                        const int row = active ? (ti / n_ab_cols) : 0;
                        const int c_ab = active ? (ti - row * n_ab_cols) : 0;
                        const bool is_a = (c_ab < n_v);
                        const int col = is_a ? c_ab : (c_ab - n_v);
                        if (ab_is_q8)
                        {
                            gdn1024QuantisedQ8AB4TeamsTask(
                                is_a ? inv.w_a : inv.w_b,
                                row, col, active, H, n_v,
                                hc_sc.mixed_q8, hc_sc.mixed_meta,
                                is_a ? inv.a_out : inv.b_out,
                                team_lds, t256);
                        }
                        else
                        {
                            floatingProj4TeamsTask1024(
                                is_a ? inv.w_a : inv.w_b,
                                row, col, active, inv.hc.mixed_out,
                                is_a ? inv.a_out : inv.b_out,
                                team_lds, t256);
                        }
                        if (base_t + gdim * 4 < total_ab)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
            }
        }
        gridBarrier1024(hc_sc.bar, grid_size, barrier_phase, true);

        // =====================================================================
        // Phase 6a: 60-CTA (5 chunks/head x 25..26 vi/chunk x 16 lanes/vi)
        //           ValueMajor GDN Recurrence with:
        //           - 100% Zero-Hole Contiguous 1024B/Wave `init_head` Load + `cp0`/Internal `cp` NT Store
        //           - Byte-Preserving 0-ULP Leaf-Store Elimination (`-28.3 MB/step` on M=8/M=16 & trees!)
        //           - Parent-Indexed Prefix-Tree Branch Switching (0 global reads via LDS `cp_slab` + records!)
        // =====================================================================
        {
            const std::uint32_t head_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.headStrideFloats());
            const std::uint32_t cp_offset_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointOffsetFloats());
            const std::uint32_t cp_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointStrideFloats());
            const std::uint32_t rec_offset_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordsOffsetFloats());
            const std::uint32_t rec_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordStrideFloats());
            const gdn::GDNDenseRetentionProgram ret_prog = inv.compact_transaction.geometry.retentionProgram();
            const int tx_rows_cap = inv.compact_transaction.geometry.rowsPerRequest();
            const bool full_snapshots = gdn1024IsFullSnapshotRetention(ret_prog, live, tx_rows_cap);
            const bool retain_rec = !full_snapshots;
            const auto *tm = inv.tree_metadata;
            const bool is_tree = (tm != nullptr && tm->has_tree_metadata != 0u);
            const std::uint16_t leaf_mask =
                (tm != nullptr && tm->is_leaf_mask != 0u)
                    ? tm->is_leaf_mask
                    : static_cast<std::uint16_t>(1u << (live - 1));
            const int key_span = n_k << 7;
            // Full-chip CU utilization across arbitrary n_v & gdim (e.g. 5 chunks/head x 12 heads = 60 CTAs = 100% of MI50!).
            const int raw_cph = (n_v > 0 && gdim >= n_v) ? (gdim / n_v) : 4;
            const int cph = __builtin_amdgcn_readfirstlane((raw_cph < 2) ? 2 : ((raw_cph > 16) ? 16 : raw_cph));
            const int total_chunks = n_v * cph;
            const int group_lane = tid & 15;
            const int local_vi = tid >> 4;
            const int key_begin = group_lane << 3;
            const int segment = group_lane & 3;
            const int quarter = group_lane >> 2;

            for (int chunk_idx = bid; chunk_idx < total_chunks; chunk_idx += gdim)
            {
                const int h = (cph == 5) ? (chunk_idx / 5) : (chunk_idx / cph);
                const int chunk = chunk_idx - h * cph;
                const int vi_begin = (chunk * 128) / cph;
                const int vi_end = ((chunk + 1) * 128) / cph;
                const int vi_cnt = vi_end - vi_begin; // <= 64 (16 lanes/vi <= 1024 threads!)
                const bool rec_active = (local_vi < vi_cnt);
                const int vi = vi_begin + (rec_active ? local_vi : 0);
                int src_h = h + inv.global_v_offset;
                src_h %= n_k;
                if (src_h < 0) src_h += n_k;

                float *compact_head = inv.compact_transaction.storage +
                                      static_cast<std::size_t>(h) * static_cast<std::size_t>(head_stride_f);
                const int total_f4 = vi_cnt * 32; // 32 float4s (128 floats) per vi, 100% contiguous!

                // 100% zero-hole contiguous 1024B/wave `init_head` load + `cp0` NT store + LDS `cp_slab` stage!
                {
                    const float *init_head = inv.compact_transaction.initial_state +
                                             static_cast<std::size_t>(h) * (128u * 128u) +
                                             static_cast<std::size_t>(vi_begin) * 128u;
                    auto *cp0_4 = reinterpret_cast<float4 *>(
                        compact_head + cp_offset_f + static_cast<std::size_t>(vi_begin) * 128u);
                    auto *slab_4 = reinterpret_cast<float4 *>(shared.rec.cp_slab);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    const auto r_init = fast_cb::makeSlcBufferRsrc(init_head);
#endif
                    for (int i = tid; i < total_f4; i += kThreads1024)
                    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        const uint4 vu = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(i) << 4u);
#else
                        const uint4 vu = fast_cb::loadG4<true>(init_head + static_cast<std::size_t>(i) * 4u);
#endif
                        const float4 vf = make_float4(
                            __uint_as_float(vu.x), __uint_as_float(vu.y),
                            __uint_as_float(vu.z), __uint_as_float(vu.w));
                        fast_cb::storeG4NT(cp0_4 + i, vf);
                        slab_4[i] = vf;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }

                float state[8];
                if (rec_active)
                {
                    const float4 s0 = *reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi] + key_begin);
                    const float4 s1 = *reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi] + key_begin + 4);
                    state[0] = s0.x; state[1] = s0.y; state[2] = s0.z; state[3] = s0.w;
                    state[4] = s1.x; state[5] = s1.y; state[6] = s1.z; state[7] = s1.w;
                }
                int last_row = -1;
                std::uint32_t suppressed_cp_mask = 0u;

                for (int r_base = 0; r_base < live; r_base += 8)
                {
                    const int r_cnt = __builtin_amdgcn_readfirstlane((live - r_base < 8) ? (live - r_base) : 8);
                    const int r_slot = tid >> 7; // 0..7 (ALL 8 rows staged simultaneously in 1024 threads!)
                    const int l128 = tid & 127;

                    if (r_slot < r_cnt)
                    {
                        const int row = r_base + r_slot;
                        const float *raw_row = inv.gdn_recurrence_in +
                                               static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv);
                        const std::size_t src_off = static_cast<std::size_t>(src_h) * 128u + static_cast<std::size_t>(l128);
                        const float qv = __uint_as_float(fast_cb::loadG32<false>(raw_row + src_off));
                        const float kv = __uint_as_float(fast_cb::loadG32<false>(raw_row + static_cast<std::size_t>(key_span) + src_off));
                        shared.rec.q_rows[r_slot][l128] = qv;
                        shared.rec.k_rows[row][l128] = kv;
                        if (inv.use_qk_l2norm)
                        {
#pragma clang fp contract(off)
                            float q_sq = qv * qv;
                            float k_sq = kv * kv;
#if defined(__GFX9__)
#pragma unroll
                            for (int off = 32; off > 0; off >>= 1)
                            {
                                q_sq += __shfl_xor(q_sq, off);
                                k_sq += __shfl_xor(k_sq, off);
                            }
                            if ((l128 & 63) == 0)
                            {
                                shared.rec.sg_q[r_slot][l128 >> 6] = q_sq;
                                shared.rec.sg_k[r_slot][l128 >> 6] = k_sq;
                            }
#else
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1)
                            {
                                q_sq += __shfl_xor(q_sq, off, 32);
                                k_sq += __shfl_xor(k_sq, off, 32);
                            }
                            if ((l128 & 31) == 0)
                            {
                                shared.rec.sg_q[r_slot][l128 >> 5] = q_sq;
                                shared.rec.sg_k[r_slot][l128 >> 5] = k_sq;
                            }
#endif
                        }
                        if (l128 < vi_cnt)
                        {
                            shared.rec.v_rows[r_slot][l128] = __uint_as_float(fast_cb::loadG32<false>(
                                raw_row + static_cast<std::size_t>(2 * key_span) +
                                static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi_begin + l128)));
                        }
                        if (l128 == 0)
                        {
                            const float a_raw = inv.a_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) +
                                                          static_cast<std::size_t>(h)];
                            const float x = a_raw + inv.dt_bias[h];
                            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                            shared.rec.decay[row] = expf(inv.A_log[h] * sp);
                            const float b_raw = inv.b_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) +
                                                          static_cast<std::size_t>(h)];
                            shared.rec.beta[r_slot] = 1.0f / (1.0f + expf(-b_raw));
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    if (r_slot < r_cnt)
                    {
                        const int row = r_base + r_slot;
                        float q_inv = rsqrtf(128.0f);
                        float k_inv = 1.0f;
                        if (inv.use_qk_l2norm)
                        {
#pragma clang fp contract(off)
#if defined(__GFX9__)
                            const float q_total = shared.rec.sg_q[r_slot][0] + shared.rec.sg_q[r_slot][1];
                            const float k_total = shared.rec.sg_k[r_slot][0] + shared.rec.sg_k[r_slot][1];
#else
                            const float q_total = (shared.rec.sg_q[r_slot][0] + shared.rec.sg_q[r_slot][1]) +
                                                  (shared.rec.sg_q[r_slot][2] + shared.rec.sg_q[r_slot][3]);
                            const float k_total = (shared.rec.sg_k[r_slot][0] + shared.rec.sg_k[r_slot][1]) +
                                                  (shared.rec.sg_k[r_slot][2] + shared.rec.sg_k[r_slot][3]);
#endif
                            q_inv = rsqrtf(128.0f) / sqrtf(q_total + 1e-6f);
                            k_inv = 1.0f / sqrtf(k_total + 1e-6f);
                        }
                        shared.rec.q_rows[r_slot][l128] *= q_inv;
                        const float kn = inv.use_qk_l2norm
                            ? (shared.rec.k_rows[row][l128] * k_inv) : shared.rec.k_rows[row][l128];
                        if (inv.use_qk_l2norm)
                            shared.rec.k_rows[row][l128] = kn;
                        if (retain_rec && chunk == 0)
                        {
                            float *record_ptr = compact_head + rec_offset_f +
                                                static_cast<std::size_t>(row) * static_cast<std::size_t>(rec_stride_f);
                            record_ptr[l128] = kn;
                            if (l128 == 0)
                                record_ptr[inv.compact_transaction.geometry.recordDecayOffsetFloats()] = shared.rec.decay[row];
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    const std::size_t out_base_off =
                        static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi);
                    const std::uint32_t mat_off =
                        (static_cast<std::uint32_t>(vi) << 7u) + static_cast<std::uint32_t>(key_begin);
#pragma unroll 1
                    for (int r = 0; r < r_cnt; ++r)
                    {
                        const int row = r_base + r;
                        const unsigned completed = static_cast<unsigned>(row + 1);
                        const bool is_leaf = ((leaf_mask >> row) & 1u) != 0u;
                        const bool is_cp_row = ((completed % gdn::GDNDenseCompactGeometry::checkpoint_interval) == 0u);
                        bool write_cp = false;
                        if (__builtin_expect(!is_tree, 1))
                        {
                            if (retain_rec && is_cp_row && is_leaf)
                            {
                                suppressed_cp_mask |= (1u << (completed / gdn::GDNDenseCompactGeometry::checkpoint_interval));
                                write_cp = false;
                            }
                            else
                            {
                                write_cp = full_snapshots || is_cp_row;
                            }
                        }
                        else
                        {
                            if (retain_rec)
                            {
                                suppressed_cp_mask = 0xFFFFFFFEu;
                                write_cp = false;
                            }
                            else
                            {
                                write_cp = !is_leaf;
                            }
                        }

                        if (rec_active)
                        {
                            if (__builtin_expect(is_tree, 0))
                            {
                                const int parent = static_cast<int>(tm->parent_row[row]);
                                if (parent != last_row)
                                {
                                    if (full_snapshots && parent >= 0)
                                    {
                                        const float *p_ptr =
                                            compact_head + cp_offset_f +
                                            static_cast<std::size_t>(parent + 1) * static_cast<std::size_t>(cp_stride_f) +
                                            mat_off;
                                        const uint4 s0u = fast_cb::loadG4<true>(p_ptr);
                                        const uint4 s1u = fast_cb::loadG4<true>(p_ptr + 4);
                                        state[0] = __uint_as_float(s0u.x); state[1] = __uint_as_float(s0u.y);
                                        state[2] = __uint_as_float(s0u.z); state[3] = __uint_as_float(s0u.w);
                                        state[4] = __uint_as_float(s1u.x); state[5] = __uint_as_float(s1u.y);
                                        state[6] = __uint_as_float(s1u.z); state[7] = __uint_as_float(s1u.w);
                                    }
                                    else
                                    {
                                        const float4 s0 = *reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi] + key_begin);
                                        const float4 s1 = *reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi] + key_begin + 4);
                                        state[0] = s0.x; state[1] = s0.y; state[2] = s0.z; state[3] = s0.w;
                                        state[4] = s1.x; state[5] = s1.y; state[6] = s1.z; state[7] = s1.w;
                                        if (parent >= 0)
                                        {
                                            const std::uint16_t amask = tm->ancestor_mask[parent];
                                            for (int a = 0; a <= parent; ++a)
                                            {
                                                if (((amask >> a) & 1u) != 0u)
                                                {
                                                    const float ad = shared.rec.decay[a];
                                                    const float adel = shared.rec.delta_tree[a][local_vi];
                                                    const float4 ak0 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[a] + key_begin);
                                                    const float4 ak1 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[a] + key_begin + 4);
                                                    {
#pragma clang fp contract(off)
                                                        state[0] = fmaf(adel, ak0.x, state[0] * ad);
                                                        state[1] = fmaf(adel, ak0.y, state[1] * ad);
                                                        state[2] = fmaf(adel, ak0.z, state[2] * ad);
                                                        state[3] = fmaf(adel, ak0.w, state[3] * ad);
                                                        state[4] = fmaf(adel, ak1.x, state[4] * ad);
                                                        state[5] = fmaf(adel, ak1.y, state[5] * ad);
                                                        state[6] = fmaf(adel, ak1.z, state[6] * ad);
                                                        state[7] = fmaf(adel, ak1.w, state[7] * ad);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            const float decay = shared.rec.decay[row];
                            const float beta = shared.rec.beta[r];
                            const float4 k4_0 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin);
                            const float4 k4_1 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin + 4);
                            const float4 q4_0 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[r] + key_begin);
                            const float4 q4_1 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[r] + key_begin + 4);
                            const float v_val = shared.rec.v_rows[r][local_vi];
                            {
#pragma clang fp contract(off)
                                state[0] = state[0] * decay;
                                state[1] = state[1] * decay;
                                state[2] = state[2] * decay;
                                state[3] = state[3] * decay;
                                state[4] = state[4] * decay;
                                state[5] = state[5] * decay;
                                state[6] = state[6] * decay;
                                state[7] = state[7] * decay;
                            }
                            const float kv_dot = gdn1024OrderedQuarterFold16(
                                gdn1024OrderedQuarterDot8(state, k4_0, k4_1, segment, quarter));
                            const float delta = (v_val - kv_dot) * beta;
                            if (__builtin_expect(is_tree, 0))
                            {
                                if (group_lane == 0)
                                    shared.rec.delta_tree[row][local_vi] = delta;
#if defined(__HIP_DEVICE_COMPILE__)
                                __builtin_amdgcn_wave_barrier();
#endif
                            }
                            if (retain_rec && group_lane == 0)
                            {
                                float *record_ptr = compact_head + rec_offset_f +
                                                    static_cast<std::size_t>(row) * static_cast<std::size_t>(rec_stride_f);
                                record_ptr[inv.compact_transaction.geometry.recordCorrectionOffsetFloats() +
                                           static_cast<std::size_t>(vi)] = delta;
                            }
                            {
#pragma clang fp contract(off)
                                state[0] = fmaf(delta, k4_0.x, state[0]);
                                state[1] = fmaf(delta, k4_0.y, state[1]);
                                state[2] = fmaf(delta, k4_0.z, state[2]);
                                state[3] = fmaf(delta, k4_0.w, state[3]);
                                state[4] = fmaf(delta, k4_1.x, state[4]);
                                state[5] = fmaf(delta, k4_1.y, state[5]);
                                state[6] = fmaf(delta, k4_1.z, state[6]);
                                state[7] = fmaf(delta, k4_1.w, state[7]);
                            }
                            const float out_val = gdn1024OrderedQuarterFold16(
                                gdn1024OrderedQuarterDot8(state, q4_0, q4_1, segment, quarter));
                            if (group_lane == 0)
                                inv.attn_output[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_z) + out_base_off] = out_val;
                            last_row = row;
                            if (write_cp)
                            {
                                *reinterpret_cast<float4 *>(shared.rec.cp_slab[local_vi] + key_begin) =
                                    make_float4(state[0], state[1], state[2], state[3]);
                                *reinterpret_cast<float4 *>(shared.rec.cp_slab[local_vi] + key_begin + 4) =
                                    make_float4(state[4], state[5], state[6], state[7]);
                            }
                        }
                        if (write_cp)
                        {
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            const std::size_t cp_slot = full_snapshots
                                ? static_cast<std::size_t>(completed)
                                : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                            auto *cp_dst4 = reinterpret_cast<float4 *>(
                                compact_head + cp_offset_f + cp_slot * static_cast<std::size_t>(cp_stride_f) +
                                static_cast<std::size_t>(vi_begin) * 128u);
                            const auto *slab_4 = reinterpret_cast<const float4 *>(shared.rec.cp_slab);
                            for (int i = tid; i < total_f4; i += kThreads1024)
                                fast_cb::storeG4NT(cp_dst4 + i, slab_4[i]);
                            if (__builtin_expect(is_tree, 0))
                            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
                                __threadfence_block();
#endif
                            }
                            if (r + 1 < r_cnt)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }
                    if (r_base + 8 < live)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }

                if (chunk == 0 && tid == 0)
                {
                    gdn1024WriteCompactHeader(
                        inv.compact_transaction.storage,
                        head_stride_f,
                        inv.compact_transaction.encoding,
                        ret_prog,
                        tx_rows_cap,
                        inv.compact_transaction.generation,
                        inv.compact_transaction.layout,
                        inv.compact_transaction.arithmetic,
                        h,
                        static_cast<unsigned>(live),
                        static_cast<unsigned>(live),
                        suppressed_cp_mask);
                }
                if (chunk_idx + gdim < total_chunks)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier1024(hc_sc.bar, grid_size, barrier_phase, bid < total_chunks);
        }

        // =====================================================================
        // Phase 6b: 8-Head/CTA Exact 0-ULP GatedRMSNorm + SingleQ8 (12 CTAs, 1 pass!)
        // =====================================================================
        const std::size_t m_cap = static_cast<std::size_t>(inv.row_capacity);
        auto *raw_scratch = static_cast<std::uint8_t *>(inv.scratch);
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        auto *gdn_out_meta = reinterpret_cast<float2 *>(
            raw_scratch + tail_off + align64(m_cap * static_cast<std::size_t>(n_z) * sizeof(std::int8_t)));
        {
            const int total_heads = live * n_v;
            const int total_groups = (total_heads + 7) >> 3;
            const int hslot = tid >> 7; // 0..7
            const int l128 = tid & 127;
            for (int grp = bid; grp < total_groups; grp += gdim)
            {
                const int task = grp * 8 + hslot;
                const bool active = (task < total_heads);
                std::size_t head_off = 0u;
                float val = 0.0f;
                if (active)
                {
                    const int row = task / n_v;
                    const int h = task - row * n_v;
                    head_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_z) +
                               static_cast<std::size_t>(h) * 128u;
                    val = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(l128)));
                    float sq = device_fp32_contract::multiply(val, val);
#if defined(__GFX9__)
#pragma unroll
                    for (int off = 32; off > 0; off >>= 1)
                        sq = device_fp32_contract::add(sq, __shfl_xor(sq, off));
                    if ((l128 & 63) == 0)
                        shared.norm.sg_sq[hslot][l128 >> 6] = sq;
#else
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        sq = device_fp32_contract::add(sq, __shfl_xor(sq, off, 32));
                    if ((l128 & 31) == 0)
                        shared.norm.sg_sq[hslot][l128 >> 5] = sq;
#endif
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (active)
                {
#if defined(__GFX9__)
                    const float total = shared.norm.sg_sq[hslot][0] + shared.norm.sg_sq[hslot][1];
#else
                    const float w0 = device_fp32_contract::add(shared.norm.sg_sq[hslot][0], shared.norm.sg_sq[hslot][1]);
                    const float w1 = device_fp32_contract::add(shared.norm.sg_sq[hslot][2], shared.norm.sg_sq[hslot][3]);
                    const float total = device_fp32_contract::add(w0, w1);
#endif
                    const float inv_rms = rsqrtf(
                        device_fp32_contract::add(total * (1.0f / 128.0f), inv.ssm_norm_eps));
                    const float gamma_raw = inv.ssm_norm_gamma[l128];
                    const float gamma_eff = inv.ssm_norm_subtract_one ? (1.0f + gamma_raw) : gamma_raw;
                    const float gate_val = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(l128)));
                    float gate_act = gate_val;
                    if (inv.ssm_norm_activation != GatedNormActivation::Identity)
                    {
                        const float denom = 1.0f + expf(-gate_val);
                        const float num = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gate_val : 1.0f;
                        gate_act = num / denom;
                    }
                    const float norm_val = (val * inv_rms) * gamma_eff;
                    const float out_val = norm_val * gate_act;
                    inv.attn_output[head_off + static_cast<std::size_t>(l128)] = out_val;

                    const std::size_t elem_off = head_off + static_cast<std::size_t>(l128);
                    const std::size_t blk_off = elem_off >> 5;
                    gdn1024QuantizeBlock32Fast<(OutCB != 19 && OutCB != 8)>(
                        out_val, gdn_out_q8, gdn_out_meta, elem_off, blk_off);
                }
                if (grp + gdim < total_groups)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier1024(hc_sc.bar, grid_size, barrier_phase, bid < total_groups);
        }

        // =====================================================================
        // Phase 7: 1024B/Wave Contiguous Q8_0 / Quant ssm_out [H, N_z]
        // =====================================================================
        {
            const int c_begin = (bid * H) / gdim;
            const int c_end = ((bid + 1) * H) / gdim;
            const int my_cols = c_end - c_begin;
            if (my_cols > 0)
            {
                const int max_chunk = denseBalancedMaxChunkCols<OutCB>(n_z, inv.w_out.k_partitions);
                const int n_sub = (my_cols + max_chunk - 1) / max_chunk;
                const int step = (my_cols + n_sub - 1) / n_sub;
                const auto up_out = fast_cb::hoistUniformPlanes(inv.w_out.quantised, static_cast<std::uint32_t>(H));
                const DirectRowMajorStore st{inv.attn_proj_out, H};
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
                auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
                const int r_step = stageMaxRows1024(n_z);
#pragma unroll 1
                for (int r_base = 0; r_base < live; r_base += r_step)
                {
                    const int r_cnt = __builtin_amdgcn_readfirstlane(
                        (live - r_base < r_step) ? (live - r_base) : r_step);
                    std::int8_t *lds_q8 = nullptr;
                    float2 *lds_meta = nullptr;
                    stageActQ8Chunk1024(gdn_out_q8, gdn_out_meta, r_base, r_cnt, n_z, lds_raw, lds_q8, lds_meta);
#pragma unroll 1
                    for (int sc = c_begin; sc < c_end; sc += step)
                    {
                        const int chunk_n = (c_end - sc < step) ? (c_end - sc) : step;
                        denseQuantisedProjStagedChunk1024<OutCB>(
                            up_out, inv.w_out.k_partitions, sc, chunk_n, r_base, r_cnt, n_z,
                            lds_q8, lds_meta, decoder, lds_fold, st);
                        if (sc + step < c_end)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    if (r_base + r_step < live)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }
    }

    /**
     * @brief L1I-compact (<= 32 KB), 6-barrier, 1.000x-HBM2 `glc|slc` MI50 GDN megakernel for
     *        linear-chain grouped verification (`M <= 8`, `H = 2560`, `R = 320`, `gdim = 60`,
     *        `down_kb = 16`, `n_z <= 2560`, `Q8_0` HC prefix, `FP32` `w_a/w_b`, `Absent/FP32` injection).
     *
     * Key silicon advances over `groupedVerifierGDN1024Kernel`:
     *   - Uses 3-barrier `executeVerifierHCPrefix1024Compact8<true, false>` (eliminates `P3a_Fold`,
     *     `Bar 3`, `P3c_MixedQ8`, `Bar 5`, and `164 KB` `down_partials`!).
     *   - Uses `denseQuantisedProjCompact8` (`32`-col x `2`-half `glc|slc` `1,024 B` contiguous zero-hole
     *     for `Q8_0` -> eliminates TCP L1D 2x read amplification AND half-empty 35-lane tiles!).
     *   - Replaces 12-CTA LDS `P6b_Norm` with 60-CU zero-LDS single-wave64 exact 2-half `GatedRMSNorm`.
     *   - Strips prefix-tree, `r_base += 8`, `H != 2560`, and non-FP32 `a/b` code so ELF stays `< 32 KB` L1I!
     */
    template <int HcCB, int QkvCB, int OutCB, int ZCB = QkvCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierGDNCompact8Kernel(GroupedVerifierGDNInvocation inv)
    {
        static_assert(HcCB == 19, "Compact8 GDN requires Q8_0 HC prefix");
        static_assert(fast_cb::kHasFastPath<QkvCB> && fast_cb::kHasFastPath<ZCB> && fast_cb::kHasFastPath<OutCB>,
                      "Compact8 GDN requires fast QKV, Z, and ssm_out codebooks");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int kGrid = 60;
        __shared__ VerifierGDN1024Shared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        const int n_k = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int n_v = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        const int n_z = __builtin_amdgcn_readfirstlane(n_v << 7);
        const int n_qkv = __builtin_amdgcn_readfirstlane((n_k << 8) + n_z);

        if (live == 0)
        {
            const std::size_t total = static_cast<std::size_t>(cap) * 2560u;
            for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                 idx < total;
                 idx += static_cast<std::size_t>(kGrid) * kThreads1024)
            {
                inv.attn_proj_out[idx] = 0.0f;
            }
            if (bid < n_v && tid == 0)
            {
                gdn1024WriteCompactHeader(
                    inv.compact_transaction.storage,
                    inv.compact_transaction.geometry.headStrideFloats(),
                    inv.compact_transaction.encoding,
                    inv.compact_transaction.geometry.retentionProgram(),
                    inv.compact_transaction.geometry.rowsPerRequest(),
                    inv.compact_transaction.generation,
                    inv.compact_transaction.layout,
                    inv.compact_transaction.arithmetic,
                    bid, 0u, 0u);
            }
            return;
        }

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, H, R, tail_off);
        std::uint32_t *bar_ptr = hc_sc.bar;
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phases 1-3: 100%-0-ULP Compact8 HC Prefix -> mixed_out + mixed_q8
        //             (FP32 Injection deferred to Phase 6b idle waves 4..7 -> 0 us critical path!)
        // =====================================================================
        executeVerifierHCPrefix1024Compact8<true, false, true>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);

        // =====================================================================
        // Phase 4: Single-Pass 2x8w (120 groups, ZERO seam crossing!) QKV + Z
        //          + Overlapped Linear ShortConv1d + FP32 a/b
        // =====================================================================
        {
            const int n_tot = n_qkv + n_z;
            const int g_qkv = __builtin_amdgcn_readfirstlane((120 * n_qkv + (n_tot >> 1)) / n_tot);
            const int g_z = 120 - g_qkv;
            const int gid0 = bid << 1;
            const int gid1 = gid0 | 1;
            const int q_c0 = (gid0 < g_qkv) ? ((gid0 * n_qkv) / g_qkv) : n_qkv;
            const int q_c1 = (gid0 < g_qkv) ? ((((gid1 + 1 < g_qkv) ? (gid1 + 1) : g_qkv) * n_qkv) / g_qkv) : n_qkv;
            std::int8_t *lds_q8 = nullptr;
            float2 *lds_meta = nullptr;
            {
                constexpr bool kNeedsIQ = (QkvCB == 12 || QkvCB == 13 || ZCB == 12 || ZCB == 13);
                const NativeEmbeddingIQTables empty_iq{};
                rocm_q8_residual::NativeDecoder decoder(kNeedsIQ ? inv.iq_tables : empty_iq);
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
                auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
                stageActQ8Chunk1024(hc_sc.mixed_q8, hc_sc.mixed_meta, 0, live, H, lds_raw, lds_q8, lds_meta);

                const int grp = __builtin_amdgcn_readfirstlane(wave >> 3); // 0..1
                const int my_gid = gid0 | grp;
                const bool is_q = (my_gid < g_qkv);
                const int my_n = is_q ? n_qkv : n_z;
                const int local_g = is_q ? my_gid : (my_gid - g_qkv);
                const int g_den = is_q ? g_qkv : g_z;
                const int c0 = __builtin_amdgcn_readfirstlane((local_g * my_n) / g_den);
                const int c1 = __builtin_amdgcn_readfirstlane(((local_g + 1) * my_n) / g_den);
                const auto up = fast_cb::hoistUniformPlanes(
                    is_q ? inv.w_qkv.quantised : inv.w_z.quantised,
                    static_cast<std::uint32_t>(my_n));
                const int kp = is_q ? inv.w_qkv.k_partitions : inv.w_z.k_partitions;
                const DirectRowMajorStore st{is_q ? inv.qkv_out : inv.z_out, my_n};
                if constexpr (QkvCB == ZCB)
                {
                    denseQuantisedProj2x8Compact8<QkvCB>(
                        up, kp, c0, c1 - c0, live, H, lds_q8, lds_meta, decoder, lds_fold, st);
                }
                else if (is_q)
                {
                    denseQuantisedProj2x8Compact8<QkvCB>(
                        up, kp, c0, c1 - c0, live, H, lds_q8, lds_meta, decoder, lds_fold, st);
                }
                else
                {
                    denseQuantisedProj2x8Compact8<ZCB>(
                        up, kp, c0, c1 - c0, live, H, lds_q8, lds_meta, decoder, lds_fold, st);
                }
            }

            if (q_c0 < q_c1)
            {
                __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            const int n_ab_cols = n_v << 1;
            const int total_ab = live * n_ab_cols;
            if (wave < 2)
            {
                if (q_c0 < q_c1)
                {
                    for (int c = q_c0 + tid; c < q_c1; c += 128)
                    {
                        const uint4 w4 = fast_cb::loadG4<false>(inv.conv_weight + static_cast<std::size_t>(c) * 4u);
                        const float bias = inv.conv_bias ? __uint_as_float(fast_cb::loadG32<false>(inv.conv_bias + c)) : 0.0f;
                        const float *init = inv.conv_state + static_cast<std::size_t>(c) * 3u;
                        float h0 = __uint_as_float(fast_cb::loadG32<false>(init + 0));
                        float h1 = __uint_as_float(fast_cb::loadG32<false>(init + 1));
                        float h2 = __uint_as_float(fast_cb::loadG32<false>(init + 2));
                        float xs[8]{};
#pragma unroll
                        for (int r = 0; r < 8; ++r)
                        {
                            if (r < live)
                                xs[r] = __uint_as_float(fast_cb::loadG32<false>(
                                    inv.qkv_out + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_qkv) +
                                    static_cast<std::size_t>(c)));
                        }
                        asm volatile("" : "+v"(xs[0]), "+v"(xs[1]), "+v"(xs[2]), "+v"(xs[3]),
                                          "+v"(xs[4]), "+v"(xs[5]), "+v"(xs[6]), "+v"(xs[7]));
                        const float w0 = __uint_as_float(w4.x), w1 = __uint_as_float(w4.y);
                        const float w2 = __uint_as_float(w4.z), w3 = __uint_as_float(w4.w);
#pragma unroll
                        for (int row = 0; row < 8; ++row)
                        {
                            if (row >= live)
                                break;
                            const std::size_t roff = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv) +
                                                     static_cast<std::size_t>(c);
                            const float x = xs[row];
                            float sum = 0.0f;
                            sum += h0 * w0;
                            sum += h1 * w1;
                            sum += h2 * w2;
                            sum += x * w3;
                            if (inv.conv_bias)
                                sum += bias;
                            inv.gdn_recurrence_in[roff] = sum / (1.0f + expf(-sum));
                            float *snap = inv.conv_snapshots +
                                          static_cast<std::size_t>(row) * static_cast<std::size_t>(inv.conv_snapshot_stride) +
                                          static_cast<std::size_t>(c) * 3u;
                            snap[0] = h1; snap[1] = h2; snap[2] = x;
                            h0 = h1; h1 = h2; h2 = x;
                        }
                        for (int row = live; row < cap; ++row)
                        {
                            inv.gdn_recurrence_in[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv) +
                                                  static_cast<std::size_t>(c)] = 0.0f;
                        }
                    }
                }
            }
            else
            {
                const int ab_w = wave - 2;
                const int ab_stride = kGrid * 14;
                for (int ti = bid + ab_w * kGrid; ti < total_ab; ti += ab_stride)
                {
                    const int row = ti / n_ab_cols;
                    const int c_ab = ti - row * n_ab_cols;
                    const bool is_a = (c_ab < n_v);
                    const int col = is_a ? c_ab : (c_ab - n_v);
                    const auto &w_op = is_a ? inv.w_a : inv.w_b;
                    if (w_op.encoding == WeightEncoding::NativeQuantised)
                    {
                        gdn1024QuantisedQ8ABWave64(
                            w_op, row, col, lane, H, n_v,
                            reinterpret_cast<const int4 *>(lds_q8) +
                                static_cast<std::size_t>(row) * (80u * 2u),
                            lds_meta + static_cast<std::size_t>(row) * 80u,
                            is_a ? inv.a_out : inv.b_out);
                        continue;
                    }
                    const float *x_g = fast_cb::uniformPtr(inv.hc.mixed_out + static_cast<std::size_t>(row) * 2560u);
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    if (w_op.encoding == WeightEncoding::FP16)
                    {
                        const auto *w_h = fast_cb::uniformPtr(
                            static_cast<const std::uint16_t *>(w_op.floating_weights) +
                            static_cast<std::size_t>(col) * 2560u);
                        const bool rne_act = w_op.fp16_rne_activation;
                        auto ldAB16 = [&](int base, float &x0, float &x1, float &x2, float &x3,
                                          std::uint16_t &w0, std::uint16_t &w1, std::uint16_t &w2, std::uint16_t &w3) __attribute__((always_inline)) {
                            x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane));
                            x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64));
                            x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128));
                            x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192));
                            w0 = fast_cb::loadG16<false>(w_h + base + lane);
                            w1 = fast_cb::loadG16<false>(w_h + base + lane + 64);
                            w2 = fast_cb::loadG16<false>(w_h + base + lane + 128);
                            w3 = fast_cb::loadG16<false>(w_h + base + lane + 192);
                        };
                        auto csAB16 = [&](float x0, float x1, float x2, float x3,
                                          std::uint16_t w0, std::uint16_t w1, std::uint16_t w2, std::uint16_t w3) __attribute__((always_inline)) {
                            asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3),
                                              "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3));
                            if (rne_act)
                            {
                                s0 += __half2float(__float2half_rn(x0)) * __half2float(__ushort_as_half(w0));
                                s1 += __half2float(__float2half_rn(x1)) * __half2float(__ushort_as_half(w1));
                                s2 += __half2float(__float2half_rn(x2)) * __half2float(__ushort_as_half(w2));
                                s3 += __half2float(__float2half_rn(x3)) * __half2float(__ushort_as_half(w3));
                            }
                            else
                            {
                                s0 = fmaf(x0, __half2float(__ushort_as_half(w0)), s0);
                                s1 = fmaf(x1, __half2float(__ushort_as_half(w1)), s1);
                                s2 = fmaf(x2, __half2float(__ushort_as_half(w2)), s2);
                                s3 = fmaf(x3, __half2float(__ushort_as_half(w3)), s3);
                            }
                        };
                        float xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3;
                        std::uint16_t wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
                        ldAB16(0, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
#pragma unroll 1
                        for (int base = 0; base < 2048; base += 512)
                        {
                            ldAB16(base + 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            csAB16(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            ldAB16(base + 512, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            csAB16(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        }
                        ldAB16(2304, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        csAB16(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                        csAB16(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                    }
                    else
                    {
                        const float *w_g = fast_cb::uniformPtr(
                            static_cast<const float *>(w_op.floating_weights) +
                            static_cast<std::size_t>(col) * 2560u);
                        auto ldAB32 = [&](int base, float &x0, float &x1, float &x2, float &x3,
                                          float &w0, float &w1, float &w2, float &w3) __attribute__((always_inline)) {
                            x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane));
                            x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64));
                            x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128));
                            x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192));
                            w0 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane));
                            w1 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 64));
                            w2 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 128));
                            w3 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 192));
                        };
                        auto csAB32 = [&](float x0, float x1, float x2, float x3,
                                          float w0, float w1, float w2, float w3) __attribute__((always_inline)) {
                            asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3),
                                              "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3));
                            s0 += x0 * w0; s1 += x1 * w1; s2 += x2 * w2; s3 += x3 * w3;
                        };
                        float xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3;
                        float wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
                        ldAB32(0, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
#pragma unroll 1
                        for (int base = 0; base < 2048; base += 512)
                        {
                            ldAB32(base + 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            csAB32(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            ldAB32(base + 512, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            csAB32(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        }
                        ldAB32(2304, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        csAB32(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                        csAB32(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                    }
                    float val = (s0 + s2) + (s1 + s3);
#pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                    {
                        const float partner = __shfl_down(val, stride, 64);
                        if (static_cast<unsigned>(lane) < stride)
                            val += partner;
                    }
                    if (lane == 0)
                    {
                        float *dst = is_a ? inv.a_out : inv.b_out;
                        dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) + static_cast<std::size_t>(col)] = val;
                    }
                }
            }
        }
        gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, true);

        // =====================================================================
        // Phase 6a: Linear-Chain 60-CTA ValueMajor Recurrence (`loadBufNt4` init + LSUP!)
        // =====================================================================
        {
            const std::uint32_t head_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.headStrideFloats());
            const std::uint32_t cp_offset_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointOffsetFloats());
            const std::uint32_t cp_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointStrideFloats());
            const std::uint32_t rec_offset_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordsOffsetFloats());
            const std::uint32_t rec_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordStrideFloats());
            const gdn::GDNDenseRetentionProgram ret_prog = inv.compact_transaction.geometry.retentionProgram();
            const int tx_rows_cap = inv.compact_transaction.geometry.rowsPerRequest();
            const bool full_snapshots = gdn1024IsFullSnapshotRetention(ret_prog, live, tx_rows_cap);
            const bool retain_rec = !full_snapshots;
            const int key_span = n_k << 7;
            const int raw_cph = (n_v > 0 && kGrid >= n_v) ? (kGrid / n_v) : 4;
            const int cph = __builtin_amdgcn_readfirstlane((raw_cph < 2) ? 2 : ((raw_cph > 16) ? 16 : raw_cph));
            const int total_chunks = n_v * cph;
            const int group_lane = tid & 15;
            const int local_vi = tid >> 4;
            const int key_begin = group_lane << 3;
            const int segment = group_lane & 3;
            const int quarter = group_lane >> 2;

            for (int chunk_idx = bid; chunk_idx < total_chunks; chunk_idx += kGrid)
            {
                const int h = (cph == 5) ? (chunk_idx / 5) : (chunk_idx / cph);
                const int chunk = chunk_idx - h * cph;
                const int vi_begin = (chunk * 128) / cph;
                const int vi_end = ((chunk + 1) * 128) / cph;
                const int vi_cnt = vi_end - vi_begin;
                const bool rec_active = (local_vi < vi_cnt);
                const int vi = vi_begin + (rec_active ? local_vi : 0);
                int src_h = (h + inv.global_v_offset) % n_k;
                if (src_h < 0) src_h += n_k;

                float *compact_head = inv.compact_transaction.storage +
                                      static_cast<std::size_t>(h) * static_cast<std::size_t>(head_stride_f);
                const std::size_t vi_key_off =
                    static_cast<std::size_t>(vi) * 128u + static_cast<std::size_t>(key_begin);

                // Direct thread-local `loadBufNt4` -> `state[0..7]` + `storeG4NT` to `cp0`
                // (eliminates `cp_slab` LDS round-trip & 1st CTA barrier; overlapped with q/k/v staging!).
                float state[8];
                if (rec_active)
                {
                    const auto r_init = fast_cb::makeSlcBufferRsrc(
                        inv.compact_transaction.initial_state + static_cast<std::size_t>(h) * (128u * 128u));
                    const std::uint32_t boff = static_cast<std::uint32_t>(vi_key_off) << 2u;
                    const uint4 v0 = fast_cb::loadBufSlc4(r_init, boff);
                    const uint4 v1 = fast_cb::loadBufSlc4(r_init, boff + 16u);
                    state[0] = __uint_as_float(v0.x); state[1] = __uint_as_float(v0.y);
                    state[2] = __uint_as_float(v0.z); state[3] = __uint_as_float(v0.w);
                    state[4] = __uint_as_float(v1.x); state[5] = __uint_as_float(v1.y);
                    state[6] = __uint_as_float(v1.z); state[7] = __uint_as_float(v1.w);
                    float *cp0_dst = compact_head + cp_offset_f + vi_key_off;
                    fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp0_dst),
                                       make_float4(state[0], state[1], state[2], state[3]));
                    fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp0_dst + 4),
                                       make_float4(state[4], state[5], state[6], state[7]));
                }

                const int r_slot = tid >> 7;
                const int l128 = tid & 127;
                if (r_slot < live)
                {
                    const float *raw_row = inv.gdn_recurrence_in +
                                           static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(n_qkv);
                    const std::size_t src_off = static_cast<std::size_t>(src_h) * 128u + static_cast<std::size_t>(l128);
                    const float qv = __uint_as_float(fast_cb::loadG32<false>(raw_row + src_off));
                    const float kv = __uint_as_float(fast_cb::loadG32<false>(raw_row + static_cast<std::size_t>(key_span) + src_off));
                    shared.rec.q_rows[r_slot][l128] = qv;
                    shared.rec.k_rows[r_slot][l128] = kv;
                    if (inv.use_qk_l2norm)
                    {
#pragma clang fp contract(off)
                        float q_sq = qv * qv;
                        float k_sq = kv * kv;
                        q_sq += __shfl_xor(q_sq, 32);
                        k_sq += __shfl_xor(k_sq, 32);
                        q_sq += swizzleXorFloat1024<16>(q_sq);
                        k_sq += swizzleXorFloat1024<16>(k_sq);
                        q_sq += swizzleXorFloat1024<8>(q_sq);
                        k_sq += swizzleXorFloat1024<8>(k_sq);
                        q_sq += swizzleXorFloat1024<4>(q_sq);
                        k_sq += swizzleXorFloat1024<4>(k_sq);
                        q_sq += swizzleXorFloat1024<2>(q_sq);
                        k_sq += swizzleXorFloat1024<2>(k_sq);
                        q_sq += swizzleXorFloat1024<1>(q_sq);
                        k_sq += swizzleXorFloat1024<1>(k_sq);
                        if ((l128 & 63) == 0)
                        {
                            shared.rec.sg_q[r_slot][l128 >> 6] = q_sq;
                            shared.rec.sg_k[r_slot][l128 >> 6] = k_sq;
                        }
                    }
                    if (l128 < vi_cnt)
                    {
                        shared.rec.v_rows[r_slot][l128] = __uint_as_float(fast_cb::loadG32<false>(
                            raw_row + static_cast<std::size_t>(2 * key_span) +
                            static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi_begin + l128)));
                    }
                    if (l128 == 0)
                    {
                        const float a_raw = inv.a_out[static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(n_v) + static_cast<std::size_t>(h)];
                        const float x = a_raw + inv.dt_bias[h];
                        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                        shared.rec.decay[r_slot] = expf(inv.A_log[h] * sp);
                        const float b_raw = inv.b_out[static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(n_v) + static_cast<std::size_t>(h)];
                        shared.rec.beta[r_slot] = 1.0f / (1.0f + expf(-b_raw));
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                if (r_slot < live)
                {
                    float q_inv = rsqrtf(128.0f);
                    float k_inv = 1.0f;
                    if (inv.use_qk_l2norm)
                    {
#pragma clang fp contract(off)
                        const float q_total = shared.rec.sg_q[r_slot][0] + shared.rec.sg_q[r_slot][1];
                        const float k_total = shared.rec.sg_k[r_slot][0] + shared.rec.sg_k[r_slot][1];
                        q_inv = rsqrtf(128.0f) / sqrtf(q_total + 1e-6f);
                        k_inv = 1.0f / sqrtf(k_total + 1e-6f);
                    }
                    shared.rec.q_rows[r_slot][l128] *= q_inv;
                    const float kn = inv.use_qk_l2norm ? (shared.rec.k_rows[r_slot][l128] * k_inv) : shared.rec.k_rows[r_slot][l128];
                    if (inv.use_qk_l2norm)
                        shared.rec.k_rows[r_slot][l128] = kn;
                    if (retain_rec && ((r_slot % cph) == chunk))
                    {
                        float *record_ptr = compact_head + rec_offset_f +
                                            static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(rec_stride_f);
                        record_ptr[l128] = kn;
                        if (l128 == 0)
                            record_ptr[inv.compact_transaction.geometry.recordDecayOffsetFloats()] = shared.rec.decay[r_slot];
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                std::uint32_t suppressed_cp_mask = 0u;
                const std::size_t out_base_off = static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi);
#pragma unroll 1
                for (int row = 0; row < live; ++row)
                {
                    const unsigned completed = static_cast<unsigned>(row + 1);
                    const bool is_leaf = (row == live - 1);
                    const bool is_cp_row = ((completed % gdn::GDNDenseCompactGeometry::checkpoint_interval) == 0u);
                    bool write_cp = false;
                    if (retain_rec && is_cp_row && is_leaf)
                    {
                        suppressed_cp_mask |= (1u << (completed / gdn::GDNDenseCompactGeometry::checkpoint_interval));
                        write_cp = false;
                    }
                    else
                    {
                        write_cp = full_snapshots || is_cp_row;
                    }

                    if (rec_active)
                    {
                        const float decay = shared.rec.decay[row];
                        const float beta = shared.rec.beta[row];
                        const float4 k4_0 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin);
                        const float4 k4_1 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin + 4);
                        const float v_val = shared.rec.v_rows[row][local_vi];
                        {
#pragma clang fp contract(off)
                            state[0] = state[0] * decay; state[1] = state[1] * decay;
                            state[2] = state[2] * decay; state[3] = state[3] * decay;
                            state[4] = state[4] * decay; state[5] = state[5] * decay;
                            state[6] = state[6] * decay; state[7] = state[7] * decay;
                        }
                        const float kv_dot = gdn1024OrderedQuarterFold16(
                            gdn1024OrderedQuarterDot8(state, k4_0, k4_1, segment, quarter));
                        const float delta = (v_val - kv_dot) * beta;
                        if (retain_rec && group_lane == 0)
                        {
                            float *record_ptr = compact_head + rec_offset_f +
                                                static_cast<std::size_t>(row) * static_cast<std::size_t>(rec_stride_f);
                            record_ptr[inv.compact_transaction.geometry.recordCorrectionOffsetFloats() +
                                       static_cast<std::size_t>(vi)] = delta;
                        }
                        {
#pragma clang fp contract(off)
                            state[0] = fmaf(delta, k4_0.x, state[0]); state[1] = fmaf(delta, k4_0.y, state[1]);
                            state[2] = fmaf(delta, k4_0.z, state[2]); state[3] = fmaf(delta, k4_0.w, state[3]);
                            state[4] = fmaf(delta, k4_1.x, state[4]); state[5] = fmaf(delta, k4_1.y, state[5]);
                            state[6] = fmaf(delta, k4_1.z, state[6]); state[7] = fmaf(delta, k4_1.w, state[7]);
                        }
                        const float4 q4_0 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[row] + key_begin);
                        const float4 q4_1 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[row] + key_begin + 4);
                        const float out_val = gdn1024OrderedQuarterFold16(
                            gdn1024OrderedQuarterDot8(state, q4_0, q4_1, segment, quarter));
                        if (group_lane == 0)
                            inv.attn_output[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_z) + out_base_off] = out_val;
                        if (write_cp)
                        {
                            const std::size_t cp_slot = full_snapshots
                                ? static_cast<std::size_t>(completed)
                                : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                            float *cp_dst = compact_head + cp_offset_f +
                                            cp_slot * static_cast<std::size_t>(cp_stride_f) + vi_key_off;
                            fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp_dst),
                                               make_float4(state[0], state[1], state[2], state[3]));
                            fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp_dst + 4),
                                               make_float4(state[4], state[5], state[6], state[7]));
                        }
                    }
                }

                if (chunk == 0 && tid == 0)
                {
                    gdn1024WriteCompactHeader(
                        inv.compact_transaction.storage, head_stride_f, inv.compact_transaction.encoding,
                        ret_prog, tx_rows_cap, inv.compact_transaction.generation,
                        inv.compact_transaction.layout, inv.compact_transaction.arithmetic,
                        h, static_cast<unsigned>(live), static_cast<unsigned>(live), suppressed_cp_mask);
                }
                if (chunk_idx + kGrid < total_chunks)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            // Join all waves after the final recurrence chunk before tid==0 zeroes shared.prefix[256]
            // (which aliases shared.rec.q_rows[2][0] and races active recurrence waves at live >= 3).
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid == 0)
                reinterpret_cast<std::uint32_t *>(shared.prefix + 256)[0] = 0u;
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, bid < total_chunks);
        }

        // =====================================================================
        // Phase 6b: 60-CU Zero-LDS Single-Wave64 Exact 0-ULP GatedRMSNorm + SingleQ8
        //           + 100%-Overlapped Deferred 4-Wave FP32 Injection on idle waves 4..7!
        // =====================================================================
        const std::size_t m_cap = static_cast<std::size_t>(cap);
        auto *raw_scratch = static_cast<std::uint8_t *>(inv.scratch);
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        auto *gdn_out_meta = reinterpret_cast<float2 *>(
            raw_scratch + tail_off + align64(m_cap * static_cast<std::size_t>(n_z) * sizeof(std::int8_t)));
        {
            const int total_heads = live * n_v;
            const int wave_gid = wave * kGrid + bid;
            const int total_waves = kGrid * 16;
            bool norm_wrote = (wave_gid < total_heads);
            for (int task = wave_gid; task < total_heads; task += total_waves)
            {
                const int row = task / n_v;
                const int h = task - row * n_v;
                const std::size_t head_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_z) +
                                             static_cast<std::size_t>(h) * 128u;
                const float v0 = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(lane)));
                const float v1 = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(lane + 64)));
                const float g0 = inv.ssm_norm_gamma[lane];
                const float g1 = inv.ssm_norm_gamma[lane + 64];
                const float gv0 = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(lane)));
                const float gv1 = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(lane + 64)));
                float sq0 = device_fp32_contract::multiply(v0, v0);
                float sq1 = device_fp32_contract::multiply(v1, v1);
                sq0 = device_fp32_contract::add(sq0, __shfl_xor(sq0, 32));
                sq1 = device_fp32_contract::add(sq1, __shfl_xor(sq1, 32));
                sq0 = device_fp32_contract::add(sq0, swizzleXorFloat1024<16>(sq0));
                sq1 = device_fp32_contract::add(sq1, swizzleXorFloat1024<16>(sq1));
                sq0 = device_fp32_contract::add(sq0, swizzleXorFloat1024<8>(sq0));
                sq1 = device_fp32_contract::add(sq1, swizzleXorFloat1024<8>(sq1));
                sq0 = device_fp32_contract::add(sq0, swizzleXorFloat1024<4>(sq0));
                sq1 = device_fp32_contract::add(sq1, swizzleXorFloat1024<4>(sq1));
                sq0 = device_fp32_contract::add(sq0, swizzleXorFloat1024<2>(sq0));
                sq1 = device_fp32_contract::add(sq1, swizzleXorFloat1024<2>(sq1));
                sq0 = device_fp32_contract::add(sq0, swizzleXorFloat1024<1>(sq0));
                sq1 = device_fp32_contract::add(sq1, swizzleXorFloat1024<1>(sq1));
                const float total = sq0 + sq1; // Exact 2-wave64 tree sum matching 128-lane GatedRMSNorm bit-for-bit!
                const float inv_rms = rsqrtf(device_fp32_contract::add(total * (1.0f / 128.0f), inv.ssm_norm_eps));
                auto applyHalf = [&](float v, int elem_l, float g_raw, float gv) __attribute__((always_inline)) {
                    const float g_eff = inv.ssm_norm_subtract_one ? (1.0f + g_raw) : g_raw;
                    float ga = gv;
                    if (inv.ssm_norm_activation != GatedNormActivation::Identity)
                    {
                        const float num = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gv : 1.0f;
                        ga = num / (1.0f + expf(-gv));
                    }
                    const float out_v = ((v * inv_rms) * g_eff) * ga;
                    const std::size_t eoff = head_off + static_cast<std::size_t>(elem_l);
                    inv.attn_output[eoff] = out_v;
                    gdn1024QuantizeBlock32Fast<(OutCB != 19 && OutCB != 8)>(
                        out_v, gdn_out_q8, gdn_out_meta, eoff, eoff >> 5);
                };
                applyHalf(v0, lane, g0, gv0);
                applyHalf(v1, lane + 64, g1, gv1);
            }
            runDeferredFP32Injection4Wave1024(inv.hc, live, shared.prefix);
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, norm_wrote);
        }

        // =====================================================================
        // Phase 7: Single-Pass 1x16w Balanced 42..43 col/CTA ssm_out [2560, N_z]
        // =====================================================================
        {
            const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            constexpr bool kNeedsIQOut = (OutCB == 12 || OutCB == 13);
            const NativeEmbeddingIQTables empty_iq{};
            rocm_q8_residual::NativeDecoder decoder(kNeedsIQOut ? inv.iq_tables : empty_iq);
            const auto up_out = fast_cb::hoistUniformPlanes(inv.w_out.quantised, static_cast<std::uint32_t>(H));
            const DirectRowMajorStore st{inv.attn_proj_out, H};
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            std::int8_t *lds_q8 = nullptr;
            float2 *lds_meta = nullptr;
            stageActQ8Chunk1024(gdn_out_q8, gdn_out_meta, 0, live, n_z, lds_raw, lds_q8, lds_meta);
            denseQuantisedProj1x16Compact8<OutCB>(
                up_out, inv.w_out.k_partitions, c0, c1 - c0, live, n_z,
                lds_q8, lds_meta, decoder, lds_fold, st);
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /**
     * @brief Exact `OvlpLd0 + TruePP2` Pass-1 block projection (`H = 2560, kp = 16, 5 blocks/wave`)
     *        supporting `Q8_0 (19)`, `Q6_K (8)`, and `Q5_K (7)` (including non-canonical superblock
     *        phase / code_shift / flat layouts via compact single-block general fallback).
     *
     * Caller stages `lds_q8`/`lds_meta` (and `s_qh_lut` when `CB == 8`) immediately before calling;
     * this helper issues the first weight block + async superblock `mins` before the CTA-uniform
     * `workgroupJoin<LDSOnly>()` so LDS staging and initial HBM2 fetch overlap cleanly.
     */
    template <int CB>
    __device__ __forceinline__ void gdn1024FastPass1(
        const fast_cb::UniformMatrixPlanes &p1_up,
        int b0,
        std::uint32_t col_u,
        int live,
        int wave,
        int lane,
        const int4 *lds_q8_i4,
        const float2 *lds_meta,
        const std::uint32_t *s_qh_lut,
        float *lds_fold) noexcept
    {
        static_assert(CB == 19 || CB == 8 || CB == 7, "gdn1024FastPass1 supports Q8_0 (19), Q6_K (8), and Q5_K (7)");
        const auto r_wp = fast_cb::makeSlcBufferRsrc(p1_up.payload);
        const auto r_ws = fast_cb::makeSlcBufferRsrc(p1_up.scales);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        if constexpr (CB == 19)
        {
            auto ld8 = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(bk) * p1_up.n + col_u;
                w0 = fast_cb::loadBufSlc4(r_wp, lin << 5u);
                w1 = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | 16u);
                const std::uint32_t sw = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                sv = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u)
                                : static_cast<std::uint16_t>(sw & 0xFFFFu);
            };
            uint4 w0A{}, w1A{}, w0B{}, w1B{};
            std::uint16_t sA = 0u, sB = 0u;
            ld8(b0, w0A, w1A, sA);
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#pragma unroll 1
            for (int i = 0; i < 4; i += 2)
            {
                ld8(b0 + i + 1, w0B, w1B, sB);
                gdn1024AccumQ8Fast8(b0 + i, 80, live, lds_q8_i4, lds_meta,
                                    w0A, w1A, __half2float(__ushort_as_half(sA)),
                                    a0, a1, a2, a3, a4, a5, a6, a7);
                ld8(b0 + i + 2, w0A, w1A, sA);
                gdn1024AccumQ8Fast8(b0 + i + 1, 80, live, lds_q8_i4, lds_meta,
                                    w0B, w1B, __half2float(__ushort_as_half(sB)),
                                    a0, a1, a2, a3, a4, a5, a6, a7);
            }
            gdn1024AccumQ8Fast8(b0 + 4, 80, live, lds_q8_i4, lds_meta,
                                w0A, w1A, __half2float(__ushort_as_half(sA)),
                                a0, a1, a2, a3, a4, a5, a6, a7);
        }
        else if constexpr (CB == 8)
        {
            const bool fast_q6 = (p1_up.is_sb != 0u) && (p1_up.code_shift == 0u);
            auto ld6 = [&](int bk, uint4 &p0v, uint2 &p1v, std::uint16_t &cw) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(bk) * p1_up.n + col_u;
                const std::uint32_t off = lin * 24u;
                p0v = fast_cb::loadBufSlc4(r_wp, off);
                p1v = fast_cb::loadBufSlc2(r_wp, off + 16u);
                const std::uint32_t sw = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                cw = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u)
                                : static_cast<std::uint16_t>(sw & 0xFFFFu);
            };
            uint4 w0A{}, w0B{};
            uint2 q6p1A{}, q6p1B{};
            std::uint16_t sA = 0u, sB = 0u, raw_df0 = 0u, raw_df1 = 0u;
            std::uint32_t sb0 = 0u, sb1_m = 0u;
            if (__builtin_expect(fast_q6, 1))
            {
                sb0 = (static_cast<std::uint32_t>(b0) + p1_up.sb_phase) >> 3u;
                sb1_m = (static_cast<std::uint32_t>(b0 + 4) + p1_up.sb_phase) >> 3u;
                const auto r_wm = fast_cb::makeSlcBufferRsrc(p1_up.mins);
                raw_df0 = fast_cb::loadBufSlc16(r_wm, (sb0 * p1_up.n + col_u) << 1u);
                if (sb1_m != sb0)
                    raw_df1 = fast_cb::loadBufSlc16(r_wm, (sb1_m * p1_up.n + col_u) << 1u);
                ld6(b0, w0A, q6p1A, sA);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (__builtin_expect(fast_q6, 1))
            {
                const float df0 = __half2float(__ushort_as_half(raw_df0));
                const float df1 = (sb1_m != sb0) ? __half2float(__ushort_as_half(raw_df1)) : df0;
                auto cs6 = [&](int bk, const uint4 &p0v, const uint2 &p1v, std::uint16_t cw) __attribute__((always_inline)) {
                    const std::int32_t w0 = static_cast<std::int32_t>((p0v.x & 0x0F0F0F0Fu) | s_qh_lut[p1v.x & 0xFFu]);
                    const std::int32_t w1 = static_cast<std::int32_t>((p0v.y & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 8u) & 0xFFu]);
                    const std::int32_t w2 = static_cast<std::int32_t>((p0v.z & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 16u) & 0xFFu]);
                    const std::int32_t w3 = static_cast<std::int32_t>((p0v.w & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 24u) & 0xFFu]);
                    const std::int32_t w4 = static_cast<std::int32_t>(((p0v.x >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[p1v.y & 0xFFu]);
                    const std::int32_t w5 = static_cast<std::int32_t>(((p0v.y >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 8u) & 0xFFu]);
                    const std::int32_t w6 = static_cast<std::int32_t>(((p0v.z >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 16u) & 0xFFu]);
                    const std::int32_t w7 = static_cast<std::int32_t>(((p0v.w >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 24u) & 0xFFu]);
                    const float df = (((static_cast<std::uint32_t>(bk) + p1_up.sb_phase) >> 3u) == sb0) ? df0 : df1;
                    const float s_lo = device_fp32_contract::multiply(
                        df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                    const float s_hi = device_fp32_contract::multiply(
                        df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                    gdn1024AccumQ6KFast8(bk, 80, live, lds_q8_i4, lds_meta,
                                         w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi,
                                         a0, a1, a2, a3, a4, a5, a6, a7);
                };
#pragma unroll 1
                for (int i = 0; i < 4; i += 2)
                {
                    ld6(b0 + i + 1, w0B, q6p1B, sB);
                    cs6(b0 + i, w0A, q6p1A, sA);
                    ld6(b0 + i + 2, w0A, q6p1A, sA);
                    cs6(b0 + i + 1, w0B, q6p1B, sB);
                }
                cs6(b0 + 4, w0A, q6p1A, sA);
            }
            else
            {
                const NativeEmbeddingIQTables empty_iq{};
                rocm_q8_residual::NativeDecoder dec(empty_iq);
                const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                for (int bk = b0; bk < b0 + 5; ++bk)
                {
                    const auto raw = fast_cb::prefetchFastBlock<8, true, 0>(p1_up, static_cast<std::uint32_t>(bk), col_u);
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * p1_up.n + col_u;
                    std::int32_t w[8];
                    float s_lo = 0.0f, s_hi = 0.0f;
                    fast_cb::decodeFastBlock<8, 0>(raw, p1_up, lin, dec, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(bk), dummy);
                    gdn1024AccumQ6KFast8(bk, 80, live, lds_q8_i4, lds_meta,
                                         w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], s_lo, s_hi,
                                         a0, a1, a2, a3, a4, a5, a6, a7);
                }
            }
        }
        else // CB == 7 (Q5_K)
        {
            const bool fast_q5 = (p1_up.is_sb != 0u) && (p1_up.code_shift == 0u);
            auto ld5 = [&](int bk, uint4 &p0v, std::uint32_t &qhv, std::uint16_t &scw) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(bk) * p1_up.n + col_u;
                const std::uint32_t off = lin * 20u;
                p0v = fast_cb::loadBufSlc4(r_wp, off);
                qhv = fast_cb::loadBufSlc32(r_wp, off + 16u);
                // With code_shift == 0, every 12-bit packed scale/min code starts at bit offset 0 or 4
                // of byte `(lin * 12) >> 3`, fitting completely inside a 2-byte `loadBufSlc16` with zero over-read.
                scw = fast_cb::loadBufSlc16(r_ws, (lin * 12u) >> 3u);
            };
            uint4 w0A{}, w0B{};
            std::uint32_t qhA = 0u, qhB = 0u, raw_sb0 = 0u, raw_sb1 = 0u;
            std::uint16_t sA = 0u, sB = 0u;
            std::uint32_t sb0 = 0u, sb1_m = 0u;
            if (__builtin_expect(fast_q5, 1))
            {
                sb0 = (static_cast<std::uint32_t>(b0) + p1_up.sb_phase) >> 3u;
                sb1_m = (static_cast<std::uint32_t>(b0 + 4) + p1_up.sb_phase) >> 3u;
                const auto r_wm = fast_cb::makeSlcBufferRsrc(p1_up.mins);
                raw_sb0 = fast_cb::loadBufSlc32(r_wm, (sb0 * p1_up.n + col_u) << 2u);
                if (sb1_m != sb0)
                    raw_sb1 = fast_cb::loadBufSlc32(r_wm, (sb1_m * p1_up.n + col_u) << 2u);
                ld5(b0, w0A, qhA, sA);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (__builtin_expect(fast_q5, 1))
            {
                const float d0 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw_sb0 & 0xFFFFu)));
                const float dm0 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(raw_sb0 >> 16u)));
                const float d1 = (sb1_m != sb0)
                    ? __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw_sb1 & 0xFFFFu)))
                    : d0;
                const float dm1 = (sb1_m != sb0)
                    ? -__half2float(__ushort_as_half(static_cast<std::uint16_t>(raw_sb1 >> 16u)))
                    : dm0;
                auto cs5 = [&](int bk, const uint4 &p0v, std::uint32_t qhv, std::uint16_t scw) __attribute__((always_inline)) {
                    const std::int32_t w0 = static_cast<std::int32_t>((p0v.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast(qhv & 0xFu));
                    const std::int32_t w1 = static_cast<std::int32_t>((p0v.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 4u) & 0xFu));
                    const std::int32_t w2 = static_cast<std::int32_t>((p0v.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 8u) & 0xFu));
                    const std::int32_t w3 = static_cast<std::int32_t>((p0v.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 12u) & 0xFu));
                    const std::int32_t w4 = static_cast<std::int32_t>(((p0v.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 16u) & 0xFu));
                    const std::int32_t w5 = static_cast<std::int32_t>(((p0v.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 20u) & 0xFu));
                    const std::int32_t w6 = static_cast<std::int32_t>(((p0v.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 24u) & 0xFu));
                    const std::int32_t w7 = static_cast<std::int32_t>(((p0v.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 28u) & 0xFu));
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * p1_up.n + col_u;
                    const std::uint32_t code = (static_cast<std::uint32_t>(scw) >> ((lin & 1u) << 2u)) & 0xFFFu;
                    const bool in0 = (((static_cast<std::uint32_t>(bk) + p1_up.sb_phase) >> 3u) == sb0);
                    const float d = in0 ? d0 : d1;
                    const float dm = in0 ? dm0 : dm1;
                    const float s_lo = __fadd_rn(__half2float(__float2half_rn(d * static_cast<float>(code & 63u))), 0.0f);
                    const float s_min = __fadd_rn(__half2float(__float2half_rn(dm * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                    gdn1024AccumQ5KFast8(bk, 80, live, lds_q8_i4, lds_meta,
                                         w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_min,
                                         a0, a1, a2, a3, a4, a5, a6, a7);
                };
#pragma unroll 1
                for (int i = 0; i < 4; i += 2)
                {
                    ld5(b0 + i + 1, w0B, qhB, sB);
                    cs5(b0 + i, w0A, qhA, sA);
                    ld5(b0 + i + 2, w0A, qhA, sA);
                    cs5(b0 + i + 1, w0B, qhB, sB);
                }
                cs5(b0 + 4, w0A, qhA, sA);
            }
            else
            {
                const NativeEmbeddingIQTables empty_iq{};
                rocm_q8_residual::NativeDecoder dec(empty_iq);
                const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                for (int bk = b0; bk < b0 + 5; ++bk)
                {
                    const auto raw = fast_cb::prefetchFastBlock<7, true, 0>(p1_up, static_cast<std::uint32_t>(bk), col_u);
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * p1_up.n + col_u;
                    std::int32_t w[8];
                    float s_lo = 0.0f, s_min = 0.0f;
                    fast_cb::decodeFastBlock<7, 0>(raw, p1_up, lin, dec, nullptr, nullptr, w, s_lo, s_min, static_cast<std::uint32_t>(bk), dummy);
                    gdn1024AccumQ5KFast8(bk, 80, live, lds_q8_i4, lds_meta,
                                         w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], s_lo, s_min,
                                         a0, a1, a2, a3, a4, a5, a6, a7);
                }
            }
        }

        float *dst = lds_fold + wave * 64 + lane;
        if (0 < live) dst[0 * 1024] = a0;
        if (1 < live) dst[1 * 1024] = a1;
        if (2 < live) dst[2 * 1024] = a2;
        if (3 < live) dst[3 * 1024] = a3;
        if (4 < live) dst[4 * 1024] = a4;
        if (5 < live) dst[5 * 1024] = a5;
        if (6 < live) dst[6 * 1024] = a6;
        if (7 < live) dst[7 * 1024] = a7;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }
#endif

    /**
     * @brief L1I-compact, 0-spill, PRIV=0 MI50 canonical TP=4 GDN megakernel covering all 5 local mixes
     *        (`M <= 8`, `H = 2560`, `R = 320`, `n_k = 4`, `n_v = 12`, `n_qkv = 2560`, `n_z = 1536`,
     *        `kp = 16`, supporting homogeneous `Q8_0`/`Q6_K`, mixed `Q5_K/Q6_K` (`UD-IQ1_M`/`UD-IQ1_S`),
     *        `Q8_0`/`Q6_K`/`Q5_K` `ssm_out`, and `FP32`/`FP16`/`Q8_0` `w_a`/`w_b`).
     *
     * Architecture (0-bit serial-M1 identical across `live = 1..8` and all supported codebook/AB tuples):
     *   - Phases 1-3: `executeVerifierHCPrefix1024Compact8<true, false, true>` (defers FP32 HC injection
     *     to Phase 6a's idle waves `8..11` for 0 us critical-path cost).
     *   - Phase 4 Pass 1: 1-shot `mixed_q8/meta` LDS stage overlapped with first weight block (`OvlpLd0`) and
     *     asynchronous `Q6_K`/`Q5_K` superblock `mins`, dedicated 1 KB `s_qh_lut[256]` (when `Q6_K` active),
     *     true 2-step ping-pong (`TruePP2`), `gdn1024Accum*Fast8` (`r_cnt == 8` cross-row LDS prefetch + compact
     *     `r_cnt < 8` loop for L1I), and compact single-block general fallback for non-canonical layouts.
     *   - Phase 4 Pass 2 (Zero-Bar2, decoupled wave roles): `wave 0` fuses `P1` fold + `ShortConv1d + SiLU + snapshots`
     *     directly in registers (`is_q`) or row-0 `Z1` fold (`!is_q`); `waves 8..11` execute a single hoisted `runAB`
     *     site (`FP16`, `FP32`, or LDS-fed `Q8_0` wave64 with exact ascending `k_partitions` fold); the 11 free waves
     *     `{1..7, 12..15}` run all 16 k-parts of L1D-cached 1-row-per-lane `Z2` (`4..5` cols/CTA, `ZCB`) ->
     *     `s_z2_fold[640]` concurrently with `Conv` and `AB`.
     *   - Phase 6a: Single-barrier `InitQK` (`waves 0..live-1` run exact 2-half single-wave64 `QK L2Norm` + `v_rows` +
     *     `record_ptr` with zero `vmcnt` head-of-line stall behind `initial_state`, while `waves 8..15` issue 256B
     *     coalesced `initial_state` loads into `cp_slab[0..vi_cnt-1]` and `wave 8` computes `decay`/`beta`);
     *     `Rec8` (`waves 0..6`) uses 1-cycle DPP `row_shr:4` quarter fold (1 `ds_swizzle` for `delta`, 0 for `out_val`)
     *     and hoisted `q_rows` LDS loads while idle `waves 8..11` run deferred FP32 injection and `waves 12..15` stream
     *     `cp0` NT stores from `cp_slab[0..25]`; `Bar6a` drains VMEM only on `wave < 7` (`attn_output` writers; `Inj`
     *     and `cp0` stores are never read inside this kernel and drain on kernel completion).
     *   - Phase 6b: 2-wave-per-head `GatedRMSNorm + SingleQ8` on `waves 0..3` (writes exact `meta.y` integer block
     *     sum when `OutCB` is affine, e.g. `Q5_K`).
     *   - Phase 7: Compact `Pipe = 2` `S32` `denseQuantisedProj1x16Compact8<OutCB>`.
     */
    template <int QkvCB, bool ABIsFP16, int ZCB = QkvCB, int OutCB = 19,
              GDNFastABMode ABMode = ABIsFP16 ? GDNFastABMode::FP16 : GDNFastABMode::FP32>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierGDNCompact8FastKernel(GroupedVerifierGDNInvocation inv)
    {
        static_assert(QkvCB == 19 || QkvCB == 8 || QkvCB == 7,
                      "groupedVerifierGDNCompact8FastKernel supports Q8_0 (19), Q6_K (8), and Q5_K (7) QKV");
        static_assert(ZCB == 19 || ZCB == 8,
                      "groupedVerifierGDNCompact8FastKernel supports Q8_0 (19) and Q6_K (8) Z");
        static_assert(OutCB == 19 || OutCB == 8 || OutCB == 7,
                      "groupedVerifierGDNCompact8FastKernel supports Q8_0 (19), Q6_K (8), and Q5_K (7) ssm_out");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int kGrid = 60;
        constexpr int Nk = 4;
        constexpr int Nv = 12;
        constexpr int Nq = 2560;
        constexpr int Nz = 1536;
        __shared__ VerifierGDN1024Shared shared;
        __shared__ std::uint32_t s_qh_lut[(QkvCB == 8 || ZCB == 8) ? 256 : 1];
        __shared__ float s_z2_fold[8 * 16 * 5]; // 2,560 B -> max total LDS = 65,024 B <= 65,536 B!

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        if (__builtin_expect(live == 0, 0))
        {
            // Phase-local volatile AS4 kernarg reads keep `attn_proj_out` and `compact_transaction`
            // strictly out of Phases 1..5 SGPR lifetimes (eliminates prologue SGPR spills).
            auto *proj_out0 = phaseKernargField<
                GroupedVerifierGDNInvocation, float *,
                offsetof(GroupedVerifierGDNInvocation, attn_proj_out)>();
            const std::size_t total = static_cast<std::size_t>(cap) * 2560u;
            for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                 idx < total;
                 idx += static_cast<std::size_t>(kGrid) * kThreads1024)
            {
                proj_out0[idx] = 0.0f;
            }
            if (bid < Nv && tid == 0)
            {
                typedef unsigned char ConstantByte __attribute__((opencl_constant));
                typedef std::uint32_t ConstantU32 __attribute__((opencl_constant));
                const auto *kbytes =
                    ((const ConstantByte *)__builtin_amdgcn_kernarg_segment_ptr()) +
                    offsetof(GroupedVerifierGDNInvocation, compact_transaction);
                alignas(alignof(gdn::GDNDenseCompactTransaction)) std::uint32_t raw_tx[
                    sizeof(gdn::GDNDenseCompactTransaction) / sizeof(std::uint32_t)];
                const auto *kwords = reinterpret_cast<const volatile ConstantU32 *>(kbytes);
                for (std::size_t wi = 0; wi < sizeof(raw_tx) / sizeof(std::uint32_t); ++wi)
                    raw_tx[wi] = kwords[wi];
                const auto &tx0 = *reinterpret_cast<const gdn::GDNDenseCompactTransaction *>(raw_tx);
                gdn1024WriteCompactHeader(
                    tx0.storage,
                    tx0.geometry.headStrideFloats(),
                    tx0.encoding,
                    tx0.geometry.retentionProgram(),
                    tx0.geometry.rowsPerRequest(),
                    tx0.generation,
                    tx0.layout,
                    tx0.arithmetic,
                    bid, 0u, 0u);
            }
            return;
        }

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, H, R, tail_off);
        std::uint32_t *bar_ptr = hc_sc.bar;
        unsigned barrier_phase = 0u;

        // Phases 1-3: Compact8 HC Prefix (FP32 Injection deferred to Phase 6a idle waves 8..11 -> 0 us critical path!)
        executeVerifierHCPrefix1024Compact8<true, false, true>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);

        // Phase 4: OvlpLd0 + TruePP2 Pass 1 + Zero-Bar2 (FusedRegConvW0 || AB || 60-CTA 16w 1-Row Z2) Pass 2
        {
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);
            auto *lds_meta = reinterpret_cast<float2 *>(lds_raw + align64(static_cast<std::size_t>(live) * H));

            const bool is_q = (bid < 40);
            const int p1_c0 = is_q ? (bid << 6) : ((bid - 40) << 6);
            const int p1_n = is_q ? Nq : Nz;
            const auto p1_up = fast_cb::hoistUniformPlanes(
                is_q ? inv.w_qkv.quantised : inv.w_z.quantised, static_cast<std::uint32_t>(p1_n));
            const int b0 = wave * 5;
            const std::uint32_t col_u = static_cast<std::uint32_t>(p1_c0 + lane);

            // 1-shot mixed_q8/meta LDS staging overlapped with Q6_K LUT init + first weight block fetch (OvlpLd0)!
            const int q8_u4 = (live * H) >> 4;
            const int meta_u4 = (live * 80) >> 1;
            uint4 v0{}, v1{}, vm{};
            const auto *sq = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(hc_sc.mixed_q8));
            const auto *sm = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(hc_sc.mixed_meta));
            if (tid < q8_u4) v0 = fast_cb::loadG4<false>(sq + tid);
            if (tid + 1024 < q8_u4) v1 = fast_cb::loadG4<false>(sq + tid + 1024);
            if (tid < meta_u4) vm = fast_cb::loadG4<false>(sm + tid);
            if constexpr (QkvCB == 8 || ZCB == 8)
            {
                if (tid < 256)
                {
                    const std::uint32_t b = static_cast<std::uint32_t>(tid);
                    auto map2 = [](std::uint32_t q) -> std::uint32_t {
                        return ((q & 2u) ? 0x00u : 0xE0u) | ((q & 1u) << 4u);
                    };
                    s_qh_lut[tid] = map2(b & 3u) |
                                    (map2((b >> 2u) & 3u) << 8u) |
                                    (map2((b >> 4u) & 3u) << 16u) |
                                    (map2((b >> 6u) & 3u) << 24u);
                }
            }
            if (tid < q8_u4) reinterpret_cast<uint4 *>(lds_q8)[tid] = v0;
            if (tid + 1024 < q8_u4) reinterpret_cast<uint4 *>(lds_q8)[tid + 1024] = v1;
            if (tid < meta_u4) reinterpret_cast<uint4 *>(lds_meta)[tid] = vm;
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8);

            // Pass 1: OvlpLd0 + workgroupJoin + TruePP2 (`is_q` is CTA-uniform via `blockIdx.x`).
            if constexpr (QkvCB == ZCB)
            {
                gdn1024FastPass1<QkvCB>(
                    p1_up, b0, col_u, live, wave, lane, lds_q8_i4, lds_meta, s_qh_lut, lds_fold);
            }
            else if (is_q)
            {
                gdn1024FastPass1<QkvCB>(
                    p1_up, b0, col_u, live, wave, lane, lds_q8_i4, lds_meta, s_qh_lut, lds_fold);
            }
            else
            {
                gdn1024FastPass1<ZCB>(
                    p1_up, b0, col_u, live, wave, lane, lds_q8_i4, lds_meta, s_qh_lut, lds_fold);
            }

            // Pass 2 (Zero-Bar2): Register-fused P1Fold+Conv on wave 0 (is_q) || P1Fold on waves 0..live-1 (!is_q)
            //                     || w_a/w_b on waves 8..11 || 60-CTA 16-wave 1-row-per-lane Z2 -> s_z2_fold!
            auto runAB = [&](int ti) __attribute__((always_inline)) {
                const int total_ab = live * (Nv << 1);
                if (ti < total_ab)
                {
                    const int row = ti / (Nv << 1);
                    const int c_ab = ti - row * (Nv << 1);
                    const bool is_a = (c_ab < Nv);
                    const int col = is_a ? c_ab : (c_ab - Nv);
                    const auto &w_op = is_a ? inv.w_a : inv.w_b;
                    if constexpr (ABMode == GDNFastABMode::Q8_0)
                    {
                        gdn1024QuantisedQ8ABWave64(
                            w_op, row, col, lane, H, Nv,
                            lds_q8_i4 + static_cast<std::size_t>(row) * (80u * 2u),
                            lds_meta + static_cast<std::size_t>(row) * 80u,
                            is_a ? inv.a_out : inv.b_out);
                        return;
                    }
                    else
                    {
                    const float *x_g = fast_cb::uniformPtr(inv.hc.mixed_out + static_cast<std::size_t>(row) * 2560u);
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    if constexpr (ABMode == GDNFastABMode::FP16)
                    {
                        const auto *w_h = fast_cb::uniformPtr(
                            static_cast<const std::uint16_t *>(w_op.floating_weights) +
                            static_cast<std::size_t>(col) * 2560u);
                        const bool rne_act = w_op.fp16_rne_activation;
                        auto ldAB16 = [&](int base, float &x0, float &x1, float &x2, float &x3,
                                          std::uint16_t &w0, std::uint16_t &w1, std::uint16_t &w2, std::uint16_t &w3) __attribute__((always_inline)) {
                            x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane));
                            x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64));
                            x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128));
                            x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192));
                            w0 = fast_cb::loadG16<false>(w_h + base + lane);
                            w1 = fast_cb::loadG16<false>(w_h + base + lane + 64);
                            w2 = fast_cb::loadG16<false>(w_h + base + lane + 128);
                            w3 = fast_cb::loadG16<false>(w_h + base + lane + 192);
                        };
                        auto csAB16 = [&](float x0, float x1, float x2, float x3,
                                          std::uint16_t w0, std::uint16_t w1, std::uint16_t w2, std::uint16_t w3) __attribute__((always_inline)) {
                            asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3),
                                              "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3));
                            if (rne_act)
                            {
                                s0 += __half2float(__float2half_rn(x0)) * __half2float(__ushort_as_half(w0));
                                s1 += __half2float(__float2half_rn(x1)) * __half2float(__ushort_as_half(w1));
                                s2 += __half2float(__float2half_rn(x2)) * __half2float(__ushort_as_half(w2));
                                s3 += __half2float(__float2half_rn(x3)) * __half2float(__ushort_as_half(w3));
                            }
                            else
                            {
                                s0 = fmaf(x0, __half2float(__ushort_as_half(w0)), s0);
                                s1 = fmaf(x1, __half2float(__ushort_as_half(w1)), s1);
                                s2 = fmaf(x2, __half2float(__ushort_as_half(w2)), s2);
                                s3 = fmaf(x3, __half2float(__ushort_as_half(w3)), s3);
                            }
                        };
                        float xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3;
                        std::uint16_t wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
                        ldAB16(0, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
#pragma unroll 1
                        for (int base = 0; base < 2048; base += 512)
                        {
                            ldAB16(base + 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            csAB16(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            ldAB16(base + 512, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            csAB16(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        }
                        ldAB16(2304, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        csAB16(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                        csAB16(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                    }
                    else
                    {
                        const float *w_g = fast_cb::uniformPtr(
                            static_cast<const float *>(w_op.floating_weights) +
                            static_cast<std::size_t>(col) * 2560u);
                        auto ldAB32 = [&](int base, float &x0, float &x1, float &x2, float &x3,
                                          float &w0, float &w1, float &w2, float &w3) __attribute__((always_inline)) {
                            x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane));
                            x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64));
                            x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128));
                            x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192));
                            w0 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane));
                            w1 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 64));
                            w2 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 128));
                            w3 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 192));
                        };
                        auto csAB32 = [&](float x0, float x1, float x2, float x3,
                                          float w0, float w1, float w2, float w3) __attribute__((always_inline)) {
                            asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3),
                                              "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3));
                            s0 += x0 * w0; s1 += x1 * w1; s2 += x2 * w2; s3 += x3 * w3;
                        };
                        float xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3;
                        float wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
                        ldAB32(0, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
#pragma unroll 1
                        for (int base = 0; base < 2048; base += 512)
                        {
                            ldAB32(base + 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            csAB32(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            ldAB32(base + 512, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            csAB32(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        }
                        ldAB32(2304, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        csAB32(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                        csAB32(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                    }
                    float val = (s0 + s2) + (s1 + s3);
#pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                    {
                        const float partner = __shfl_down(val, stride, 64);
                        if (static_cast<unsigned>(lane) < stride)
                            val += partner;
                    }
                    if (lane == 0)
                    {
                        float *dst = is_a ? inv.a_out : inv.b_out;
                        dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nv) + static_cast<std::size_t>(col)] = val;
                    }
                    }
                }
            };

            if (is_q)
            {
                if (wave == 0)
                {
                    const int c = p1_c0 + lane;
                    const uint4 w4 = fast_cb::loadG4<false>(inv.conv_weight + static_cast<std::size_t>(c) * 4u);
                    const float bias = inv.conv_bias ? __uint_as_float(fast_cb::loadG32<false>(inv.conv_bias + c)) : 0.0f;
                    const float *init = inv.conv_state + static_cast<std::size_t>(c) * 3u;
                    float h0 = __uint_as_float(fast_cb::loadG32<false>(init + 0));
                    float h1 = __uint_as_float(fast_cb::loadG32<false>(init + 1));
                    float h2 = __uint_as_float(fast_cb::loadG32<false>(init + 2));
                    const float w0 = __uint_as_float(w4.x), w1 = __uint_as_float(w4.y);
                    const float w2 = __uint_as_float(w4.z), w3 = __uint_as_float(w4.w);
#pragma unroll 1
                    for (int row = 0; row < live; ++row)
                    {
                        const float *fp = lds_fold + row * 1024 + lane;
                        float x = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; pi += 4)
                        {
                            float fv0 = fp[(pi + 0) * 64], fv1 = fp[(pi + 1) * 64];
                            float fv2 = fp[(pi + 2) * 64], fv3 = fp[(pi + 3) * 64];
                            asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                            x = device_fp32_contract::add(x, fv0);
                            x = device_fp32_contract::add(x, fv1);
                            x = device_fp32_contract::add(x, fv2);
                            x = device_fp32_contract::add(x, fv3);
                        }
                        const std::size_t roff = static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                                                 static_cast<std::size_t>(c);
                        inv.qkv_out[roff] = x;
                        float csum = 0.0f;
                        csum += h0 * w0;
                        csum += h1 * w1;
                        csum += h2 * w2;
                        csum += x * w3;
                        if (inv.conv_bias)
                            csum += bias;
                        inv.gdn_recurrence_in[roff] = csum / (1.0f + expf(-csum));
                        float *snap = inv.conv_snapshots +
                                      static_cast<std::size_t>(row) * static_cast<std::size_t>(inv.conv_snapshot_stride) +
                                      static_cast<std::size_t>(c) * 3u;
                        snap[0] = h1; snap[1] = h2; snap[2] = x;
                        h0 = h1; h1 = h2; h2 = x;
                    }
                    for (int row = live; row < cap; ++row)
                    {
                        inv.gdn_recurrence_in[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                                              static_cast<std::size_t>(c)] = 0.0f;
                    }
                }
            }
            else
            {
                if (wave < live)
                {
                    const float *fp = lds_fold + wave * 1024 + lane;
                    float sum = 0.0f;
#pragma unroll
                    for (int pi = 0; pi < 16; pi += 4)
                    {
                        float fv0 = fp[(pi + 0) * 64], fv1 = fp[(pi + 1) * 64];
                        float fv2 = fp[(pi + 2) * 64], fv3 = fp[(pi + 3) * 64];
                        asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                        sum = device_fp32_contract::add(sum, fv0);
                        sum = device_fp32_contract::add(sum, fv1);
                        sum = device_fp32_contract::add(sum, fv2);
                        sum = device_fp32_contract::add(sum, fv3);
                    }
                    inv.z_out[static_cast<std::size_t>(wave) * static_cast<std::size_t>(Nz) +
                              static_cast<std::size_t>(p1_c0 + lane)] = sum;
                }
            }
            // Single hoisted runAB site eliminates duplicate always_inline expansion & SGPR spills on Q6_K.
            if (wave >= 8 && wave < 12)
                runAB((wave - 8) * kGrid + bid);

            // Decoupled 11-wave ({1..7, 12..15}) L1D-cached 1-row-per-lane Z2 (4..5 cols/CTA, all 16 k-parts):
            // runs concurrently with wave 0 (Conv) and waves 8..11 (w_a/w_b) -> zero serialization!
            const int tc0 = __builtin_amdgcn_readfirstlane(1280 + (bid * 256) / kGrid);
            const int tc1 = __builtin_amdgcn_readfirstlane(1280 + ((bid + 1) * 256) / kGrid);
            const int tnc = tc1 - tc0; // 4 or 5
            const auto up_z = fast_cb::hoistUniformPlanes(inv.w_z.quantised, static_cast<std::uint32_t>(Nz));
            const int r = lane >> 3;
            const int cl = lane & 7;
            const int z_widx = (wave >= 1 && wave <= 7) ? (wave - 1) : ((wave >= 12) ? (wave - 5) : -1);
            if (z_widx >= 0 && cl < tnc && r < live)
#pragma unroll 1
            for (int z_part = z_widx; z_part < 16; z_part += 11)
            {
                const std::uint32_t zcu = static_cast<std::uint32_t>(tc0 + cl);
                const int zb0 = z_part * 5;
                const auto zrwp = fast_cb::makeSlcBufferRsrc(up_z.payload);
                const auto zrws = fast_cb::makeSlcBufferRsrc(up_z.scales);
                float acc = 0.0f;
                if constexpr (ZCB == 19)
                {
                    auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 1536u + zcu;
                        w0 = fast_cb::loadBufL1D4(zrwp, lin << 5u);
                        w1 = fast_cb::loadBufL1D4(zrwp, (lin << 5u) | 16u);
                        const std::uint32_t sw = fast_cb::loadBufL1D32(zrws, (lin & ~1u) << 1u);
                        sv = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u)
                                        : static_cast<std::uint16_t>(sw & 0xFFFFu);
                    };
                    auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                        const int idx = r * 80 + bk;
                        const int4 x0 = lds_q8_i4[idx * 2];
                        const int4 x1 = lds_q8_i4[idx * 2 + 1];
                        int dlo = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0.x), 0);
                        int dhi = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1.x), 0);
                        dlo = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0.y), dlo);
                        dhi = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1.y), dhi);
                        dlo = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0.z), dlo);
                        dhi = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1.z), dhi);
                        dlo = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0.w), dlo);
                        dhi = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1.w), dhi);
                        acc = device_fp32_contract::add(
                            acc, device_native_quantised_contract::singleScaleBlock(
                                     dlo + dhi, __half2float(__ushort_as_half(sv)), lds_meta[idx].x));
                    };
                    uint4 wA0{}, wA1{}, wB0{}, wB1{};
                    std::uint16_t s0_ = 0u, s1_ = 0u;
                    ld(zb0, wA0, wA1, s0_);
#pragma unroll 1
                    for (int i = 0; i < 4; i += 2)
                    {
                        ld(zb0 + i + 1, wB0, wB1, s1_);
                        cs(zb0 + i, wA0, wA1, s0_);
                        ld(zb0 + i + 2, wA0, wA1, s0_);
                        cs(zb0 + i + 1, wB0, wB1, s1_);
                    }
                    cs(zb0 + 4, wA0, wA1, s0_);
                }
                else if (__builtin_expect(up_z.is_sb != 0u && up_z.code_shift == 0u, 1))
                {
                    const std::uint32_t zsb0 = (static_cast<std::uint32_t>(zb0) + up_z.sb_phase) >> 3u;
                    const std::uint32_t zsb1 = (static_cast<std::uint32_t>(zb0 + 4) + up_z.sb_phase) >> 3u;
                    const auto rwm = fast_cb::makeSlcBufferRsrc(up_z.mins);
                    const std::uint16_t raw_zdf0 = fast_cb::loadBufSlc16(rwm, (zsb0 * 1536u + zcu) << 1u);
                    const std::uint16_t raw_zdf1 = (zsb1 != zsb0)
                        ? fast_cb::loadBufSlc16(rwm, (zsb1 * 1536u + zcu) << 1u)
                        : 0u;
                    float zdf0 = 0.0f, zdf1 = 0.0f;
                    auto ldz6 = [&](int bk, uint4 &p0v, uint2 &p1v, std::uint16_t &cw) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 1536u + zcu;
                        const std::uint32_t off = lin * 24u;
                        p0v = fast_cb::loadBufSlc4(zrwp, off);
                        p1v = fast_cb::loadBufSlc2(zrwp, off + 16u);
                        const std::uint32_t sw = fast_cb::loadBufSlc32(zrws, (lin & ~1u) << 1u);
                        cw = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u)
                                        : static_cast<std::uint16_t>(sw & 0xFFFFu);
                    };
                    auto csz6 = [&](int bk, const uint4 &p0v, const uint2 &p1v, std::uint16_t cw) __attribute__((always_inline)) {
                        const std::int32_t w0 = static_cast<std::int32_t>((p0v.x & 0x0F0F0F0Fu) | s_qh_lut[p1v.x & 0xFFu]);
                        const std::int32_t w1 = static_cast<std::int32_t>((p0v.y & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 8u) & 0xFFu]);
                        const std::int32_t w2 = static_cast<std::int32_t>((p0v.z & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 16u) & 0xFFu]);
                        const std::int32_t w3 = static_cast<std::int32_t>((p0v.w & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 24u) & 0xFFu]);
                        const std::int32_t w4 = static_cast<std::int32_t>(((p0v.x >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[p1v.y & 0xFFu]);
                        const std::int32_t w5 = static_cast<std::int32_t>(((p0v.y >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 8u) & 0xFFu]);
                        const std::int32_t w6 = static_cast<std::int32_t>(((p0v.z >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 16u) & 0xFFu]);
                        const std::int32_t w7 = static_cast<std::int32_t>(((p0v.w >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 24u) & 0xFFu]);
                        const float df = (((static_cast<std::uint32_t>(bk) + up_z.sb_phase) >> 3u) == zsb0) ? zdf0 : zdf1;
                        const float s_lo = device_fp32_contract::multiply(
                            df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                        const float s_hi = device_fp32_contract::multiply(
                            df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                        const int idx = r * 80 + bk;
                        const int4 x0 = lds_q8_i4[idx * 2];
                        const int4 x1 = lds_q8_i4[idx * 2 + 1];
                        int dlo = rocm_integer_contract::signedDot4(x0.x, w0, 0);
                        int dhi = rocm_integer_contract::signedDot4(x1.x, w4, 0);
                        dlo = rocm_integer_contract::signedDot4(x0.y, w1, dlo);
                        dhi = rocm_integer_contract::signedDot4(x1.y, w5, dhi);
                        dlo = rocm_integer_contract::signedDot4(x0.z, w2, dlo);
                        dhi = rocm_integer_contract::signedDot4(x1.z, w6, dhi);
                        dlo = rocm_integer_contract::signedDot4(x0.w, w3, dlo);
                        dhi = rocm_integer_contract::signedDot4(x1.w, w7, dhi);
                        acc = device_fp32_contract::add(
                            acc, device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi, lds_meta[idx].x));
                    };
                    uint4 p0A{}, p0B{};
                    uint2 p1A{}, p1B{};
                    std::uint16_t cA = 0u, cB = 0u;
                    ldz6(zb0, p0A, p1A, cA);
                    zdf0 = __half2float(__ushort_as_half(raw_zdf0));
                    zdf1 = (zsb1 != zsb0) ? __half2float(__ushort_as_half(raw_zdf1)) : zdf0;
#pragma unroll 1
                    for (int i = 0; i < 4; i += 2)
                    {
                        ldz6(zb0 + i + 1, p0B, p1B, cB);
                        csz6(zb0 + i, p0A, p1A, cA);
                        ldz6(zb0 + i + 2, p0A, p1A, cA);
                        csz6(zb0 + i + 1, p0B, p1B, cB);
                    }
                    csz6(zb0 + 4, p0A, p1A, cA);
                }
                else
                {
                    const NativeEmbeddingIQTables empty_iq{};
                    rocm_q8_residual::NativeDecoder dec(empty_iq);
                    const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                    for (int bk = zb0; bk < zb0 + 5; ++bk)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<8, true, 0>(up_z, static_cast<std::uint32_t>(bk), zcu);
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 1536u + zcu;
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        fast_cb::decodeFastBlock<8, 0>(raw, up_z, lin, dec, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(bk), dummy);
                        acc = fast_cb::accumulateFastBlockSingleRow<8>(
                            acc, w, s_lo, s_hi,
                            lds_q8_i4[(r * 80 + bk) * 2], lds_q8_i4[(r * 80 + bk) * 2 + 1], lds_meta[r * 80 + bk]);
                    }
                }
                s_z2_fold[r * 80 + z_part * 5 + cl] = acc;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < live * tnc)
            {
                const int rr = tid / tnc;
                const int cl2 = tid - rr * tnc;
                const float *fp = s_z2_fold + rr * 80 + cl2;
                float sum = 0.0f;
#pragma unroll
                for (int pi = 0; pi < 16; pi += 4)
                {
                    float fv0 = fp[(pi + 0) * 5], fv1 = fp[(pi + 1) * 5];
                    float fv2 = fp[(pi + 2) * 5], fv3 = fp[(pi + 3) * 5];
                    asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                    sum = device_fp32_contract::add(sum, fv0);
                    sum = device_fp32_contract::add(sum, fv1);
                    sum = device_fp32_contract::add(sum, fv2);
                    sum = device_fp32_contract::add(sum, fv3);
                }
                inv.z_out[static_cast<std::size_t>(rr) * static_cast<std::size_t>(Nz) +
                          static_cast<std::size_t>(tc0 + cl2)] = sum;
            }
        }
        gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, true);

        // Phase 6a: 60-CTA ValueMajor Recurrence (`cph = 5`) with 256B Coalesced Init/cp1 +
        //           Async cp0 NT stream on idle waves 12..15 + Hidden Deferred FP32 Injection on idle waves 8..11!
        {
            const std::uint32_t head_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.headStrideFloats());
            const std::uint32_t cp_offset_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointOffsetFloats());
            const std::uint32_t cp_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointStrideFloats());
            const std::uint32_t rec_offset_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordsOffsetFloats());
            const std::uint32_t rec_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordStrideFloats());
            const gdn::GDNDenseRetentionProgram ret_prog = inv.compact_transaction.geometry.retentionProgram();
            const int tx_rows_cap = inv.compact_transaction.geometry.rowsPerRequest();
            const bool full_snapshots = gdn1024IsFullSnapshotRetention(ret_prog, live, tx_rows_cap);
            const bool retain_rec = !full_snapshots;
            constexpr int key_span = Nk << 7;
            constexpr int cph = 5;
            const int group_lane = tid & 15;
            const int local_vi = tid >> 4;
            const int key_begin = group_lane << 3;
            const int segment = group_lane & 3;
            const int quarter = group_lane >> 2;
            const int h = bid / cph;
            const int chunk = bid - h * cph;
            const int vi_begin = (chunk * 128) / cph;
            const int vi_end = ((chunk + 1) * 128) / cph;
            const int vi_cnt = vi_end - vi_begin; // 25 or 26
            const bool rec_active = (local_vi < vi_cnt);
            const int vi = vi_begin + (rec_active ? local_vi : 0);
            int src_h = (h + inv.global_v_offset) % Nk;
            if (src_h < 0) src_h += Nk;

            float *compact_head = inv.compact_transaction.storage +
                                  static_cast<std::size_t>(h) * static_cast<std::size_t>(head_stride_f);
            const std::size_t vi_coal0 = static_cast<std::size_t>(vi) * 128u + static_cast<std::size_t>(group_lane << 2);
            const std::size_t vi_coal1 = vi_coal0 + 64u;

            // Single-barrier P6a InitQK:
            //   - waves 0..live-1: L2-hot 2-half single-wave64 exact QK L2-norm + v_rows + record_ptr
            //     (eliminates sg_q/sg_k LDS round-trip, Bar1, and cold initial_state vmcnt head-of-line stall).
            //   - waves 8..15: 256B coalesced initial_state loads -> cp_slab[0..vi_cnt-1]; wave 8 computes
            //     decay/beta for lane < live (L2-hot a_out/b_out issued before cold initial_state loads).
            if (tid == 0)
                reinterpret_cast<std::uint32_t *>(shared.rec.cp_slab[52] + 256)[0] = 0u;
            if (wave < live)
            {
                const int r_slot = wave;
                const float *raw_row = inv.gdn_recurrence_in +
                                       static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(Nq);
                const std::size_t src_off = static_cast<std::size_t>(src_h) * 128u + static_cast<std::size_t>(lane);
                const float q0 = __uint_as_float(fast_cb::loadG32<false>(raw_row + src_off));
                const float q1 = __uint_as_float(fast_cb::loadG32<false>(raw_row + src_off + 64u));
                const float k0 = __uint_as_float(fast_cb::loadG32<false>(raw_row + static_cast<std::size_t>(key_span) + src_off));
                const float k1 = __uint_as_float(fast_cb::loadG32<false>(raw_row + static_cast<std::size_t>(key_span) + src_off + 64u));
                if (lane < vi_cnt)
                {
                    shared.rec.v_rows[r_slot][lane] = __uint_as_float(fast_cb::loadG32<false>(
                        raw_row + static_cast<std::size_t>(2 * key_span) +
                        static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi_begin + lane)));
                }
                float q_inv = rsqrtf(128.0f);
                float k_inv = 1.0f;
                if (inv.use_qk_l2norm)
                {
#pragma clang fp contract(off)
                    float qs0 = q0 * q0, qs1 = q1 * q1;
                    float ks0 = k0 * k0, ks1 = k1 * k1;
                    qs0 += __shfl_xor(qs0, 32); qs1 += __shfl_xor(qs1, 32);
                    ks0 += __shfl_xor(ks0, 32); ks1 += __shfl_xor(ks1, 32);
                    qs0 += swizzleXorFloat1024<16>(qs0); qs1 += swizzleXorFloat1024<16>(qs1);
                    ks0 += swizzleXorFloat1024<16>(ks0); ks1 += swizzleXorFloat1024<16>(ks1);
                    qs0 += swizzleXorFloat1024<8>(qs0);  qs1 += swizzleXorFloat1024<8>(qs1);
                    ks0 += swizzleXorFloat1024<8>(ks0);  ks1 += swizzleXorFloat1024<8>(ks1);
                    qs0 += swizzleXorFloat1024<4>(qs0);  qs1 += swizzleXorFloat1024<4>(qs1);
                    ks0 += swizzleXorFloat1024<4>(ks0);  ks1 += swizzleXorFloat1024<4>(ks1);
                    qs0 += swizzleXorFloat1024<2>(qs0);  qs1 += swizzleXorFloat1024<2>(qs1);
                    ks0 += swizzleXorFloat1024<2>(ks0);  ks1 += swizzleXorFloat1024<2>(ks1);
                    qs0 += swizzleXorFloat1024<1>(qs0);  qs1 += swizzleXorFloat1024<1>(qs1);
                    ks0 += swizzleXorFloat1024<1>(ks0);  ks1 += swizzleXorFloat1024<1>(ks1);
                    const float q_total = qs0 + qs1;
                    const float k_total = ks0 + ks1;
                    q_inv = rsqrtf(128.0f) / sqrtf(q_total + 1e-6f);
                    k_inv = 1.0f / sqrtf(k_total + 1e-6f);
                }
                shared.rec.q_rows[r_slot][lane] = q0 * q_inv;
                shared.rec.q_rows[r_slot][lane + 64] = q1 * q_inv;
                const float kn0 = inv.use_qk_l2norm ? (k0 * k_inv) : k0;
                const float kn1 = inv.use_qk_l2norm ? (k1 * k_inv) : k1;
                shared.rec.k_rows[r_slot][lane] = kn0;
                shared.rec.k_rows[r_slot][lane + 64] = kn1;
                if (retain_rec && ((r_slot % cph) == chunk))
                {
                    float *record_ptr = compact_head + rec_offset_f +
                                        static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(rec_stride_f);
                    record_ptr[lane] = kn0;
                    record_ptr[lane + 64] = kn1;
                }
            }
            else if (wave >= 8)
            {
                const int t512 = ((wave - 8) << 6) | lane;
                const int n_f4 = vi_cnt * 32; // 800 or 832 (<= 1024)
                const auto r_init = fast_cb::makeSlcBufferRsrc(
                    inv.compact_transaction.initial_state +
                    static_cast<std::size_t>(h) * (128u * 128u) +
                    static_cast<std::size_t>(vi_begin) * 128u);
                float a_raw = 0.0f, b_raw = 0.0f, dt_h_v = 0.0f, alog_h_v = 0.0f;
                const bool do_ab = (wave == 8 && lane < live);
                if (do_ab)
                {
                    dt_h_v = __uint_as_float(fast_cb::loadG32<false>(inv.dt_bias + h));
                    alog_h_v = __uint_as_float(fast_cb::loadG32<false>(inv.A_log + h));
                    a_raw = __uint_as_float(fast_cb::loadG32<false>(
                        inv.a_out + static_cast<std::size_t>(lane) * static_cast<std::size_t>(Nv) + static_cast<std::size_t>(h)));
                    b_raw = __uint_as_float(fast_cb::loadG32<false>(
                        inv.b_out + static_cast<std::size_t>(lane) * static_cast<std::size_t>(Nv) + static_cast<std::size_t>(h)));
                }
                const uint4 u0 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512) << 4u);
                uint4 u1{};
                const bool has1 = (t512 + 512 < n_f4);
                if (has1)
                    u1 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512 + 512) << 4u);
                if (do_ab)
                {
                    const float x = a_raw + dt_h_v;
                    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                    const float dec = expf(alog_h_v * sp);
                    shared.rec.decay[lane] = dec;
                    shared.rec.beta[lane] = 1.0f / (1.0f + expf(-b_raw));
                    if (retain_rec && ((lane % cph) == chunk))
                    {
                        float *record_ptr = compact_head + rec_offset_f +
                                            static_cast<std::size_t>(lane) * static_cast<std::size_t>(rec_stride_f);
                        record_ptr[inv.compact_transaction.geometry.recordDecayOffsetFloats()] = dec;
                    }
                }
                auto *slab4 = reinterpret_cast<uint4 *>(shared.rec.cp_slab[0]);
                slab4[t512] = u0;
                if (has1)
                    slab4[t512 + 512] = u1;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            float state[8];
            if (rec_active)
            {
                const float4 *srow = reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi]);
                const float4 r0 = srow[group_lane << 1];
                const float4 r1 = srow[(group_lane << 1) | 1];
                state[0] = r0.x; state[1] = r0.y; state[2] = r0.z; state[3] = r0.w;
                state[4] = r1.x; state[5] = r1.y; state[6] = r1.z; state[7] = r1.w;
            }

            // Concurrent idle-wave execution alongside Rec8 (waves 0..6):
            //   - waves 8..11: Deferred FP32 HC injection (`cp_slab[52..54]`, phaseKernargField -> zero SGPR pressure)
            //   - waves 12..15: 100%-coalesced async `cp0` NT streaming from `cp_slab[0..vi_cnt-1]`
            if (wave >= 8 && wave < 12 && bid < (live << 2))
            {
                auto *inj_out = phaseKernargField<
                    GroupedVerifierGDNInvocation, float *,
                    offsetof(GroupedVerifierGDNInvocation, hc) + offsetof(VerifierHCPrefixArgs, injection_out)>();
                const auto inj_enc = phaseKernargField<
                    GroupedVerifierGDNInvocation, WeightEncoding,
                    offsetof(GroupedVerifierGDNInvocation, hc) +
                    offsetof(VerifierHCPrefixArgs, injection) +
                    offsetof(VerifierMatrixOperand, encoding)>();
                if (inj_out != nullptr && inj_enc == WeightEncoding::FP32)
                {
                    const auto *norm_out = phaseKernargField<
                        GroupedVerifierGDNInvocation, float *,
                        offsetof(GroupedVerifierGDNInvocation, hc) + offsetof(VerifierHCPrefixArgs, normalized_out)>();
                    const auto *inj_w = phaseKernargField<
                        GroupedVerifierGDNInvocation, const void *,
                        offsetof(GroupedVerifierGDNInvocation, hc) +
                        offsetof(VerifierHCPrefixArgs, injection) +
                        offsetof(VerifierMatrixOperand, floating_weights)>();
                    const int w4 = wave - 8;
                    const int t256 = (w4 << 6) | lane;
                    const int r_inj = bid >> 2;
                    const int c_inj = bid & 3;
                    const float *x_g = fast_cb::uniformPtr(norm_out + static_cast<std::size_t>(r_inj) * 10240u);
                    const float *w_g = fast_cb::uniformPtr(
                        static_cast<const float *>(inj_w) + static_cast<std::size_t>(c_inj) * 10240u);
                    float partial = 0.0f;
#pragma unroll 1
                    for (int base = 0; base < 10240; base += 2048)
                    {
                        float xv[8], wv[8];
#pragma unroll
                        for (int p = 0; p < 8; ++p)
                        {
                            const int idx = base + p * 256 + t256;
                            xv[p] = __uint_as_float(fast_cb::loadG32<false>(x_g + idx));
                            wv[p] = __uint_as_float(fast_cb::loadG32<false>(w_g + idx));
                        }
#pragma unroll
                        for (int p = 0; p < 8; ++p)
                            partial += xv[p] * wv[p];
                    }
                    float *lds_inj = shared.rec.cp_slab[52];
                    lds_inj[t256] = partial;
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    unsigned arr = 0u;
                    if (lane == 0)
                        arr = atomicAdd(reinterpret_cast<std::uint32_t *>(lds_inj + 256), 1u);
                    if (__builtin_amdgcn_readfirstlane(arr) == 3u)
                    {
                        float v = (lds_inj[lane] + lds_inj[lane + 128]) + (lds_inj[lane + 64] + lds_inj[lane + 192]);
#pragma unroll
                        for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                        {
                            const float partner = __shfl_down(v, stride, 64);
                            if (static_cast<unsigned>(lane) < stride)
                                v += partner;
                        }
                        if (lane == 0)
                            inj_out[static_cast<std::size_t>(r_inj) * 4u + static_cast<std::size_t>(c_inj)] = v;
                    }
                }
            }
            else if (wave >= 12)
            {
                const int t256 = ((wave - 12) << 6) | lane;
                const int n_f4 = vi_cnt * 32;
                float4 *dst_cp0 = reinterpret_cast<float4 *>(
                    compact_head + cp_offset_f + static_cast<std::size_t>(vi_begin) * 128u);
                const float4 *src_lds = reinterpret_cast<const float4 *>(shared.rec.cp_slab[0]);
                for (int i = t256; i < n_f4; i += 256)
                    fast_cb::storeG4NT(dst_cp0 + i, src_lds[i]);
            }

            std::uint32_t suppressed_cp_mask = 0u;
            const std::size_t out_base_off = static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi);
            if (wave < 7)
            {
#pragma unroll 1
                for (int row = 0; row < live; ++row)
                {
                    const unsigned completed = static_cast<unsigned>(row + 1);
                    const bool is_leaf = (row == live - 1);
                    const bool is_cp_row = ((completed % gdn::GDNDenseCompactGeometry::checkpoint_interval) == 0u);
                    bool write_cp = false;
                    if (retain_rec && is_cp_row && is_leaf)
                    {
                        suppressed_cp_mask |= (1u << (completed / gdn::GDNDenseCompactGeometry::checkpoint_interval));
                        write_cp = false;
                    }
                    else
                    {
                        write_cp = full_snapshots || is_cp_row;
                    }

                    if (rec_active)
                    {
                        const float decay = shared.rec.decay[row];
                        const float beta = shared.rec.beta[row];
                        const float4 k4_0 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin);
                        const float4 k4_1 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin + 4);
                        const float v_val = shared.rec.v_rows[row][local_vi];
                        {
#pragma clang fp contract(off)
                            state[0] = state[0] * decay; state[1] = state[1] * decay;
                            state[2] = state[2] * decay; state[3] = state[3] * decay;
                            state[4] = state[4] * decay; state[5] = state[5] * decay;
                            state[6] = state[6] * decay; state[7] = state[7] * decay;
                        }
                        const float kv_15 = gdn1024OrderedQuarterFold16Lane15Dpp(
                            gdn1024OrderedQuarterDot8(state, k4_0, k4_1, segment, quarter));
                        const float d15 = (v_val - kv_15) * beta;
                        if (retain_rec && group_lane == 15)
                        {
                            float *record_ptr = compact_head + rec_offset_f +
                                                static_cast<std::size_t>(row) * static_cast<std::size_t>(rec_stride_f);
                            record_ptr[inv.compact_transaction.geometry.recordCorrectionOffsetFloats() +
                                       static_cast<std::size_t>(vi)] = d15;
                        }
                        const float delta = __uint_as_float(
                            __builtin_amdgcn_ds_swizzle(__float_as_uint(d15), (15 << 5) | 0x10));
                        // Issue q_rows LDS loads ahead of state update to hide ds_read latency behind 8x FMA.
                        const float4 q4_0 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[row] + key_begin);
                        const float4 q4_1 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[row] + key_begin + 4);
                        {
#pragma clang fp contract(off)
                            state[0] = fmaf(delta, k4_0.x, state[0]); state[1] = fmaf(delta, k4_0.y, state[1]);
                            state[2] = fmaf(delta, k4_0.z, state[2]); state[3] = fmaf(delta, k4_0.w, state[3]);
                            state[4] = fmaf(delta, k4_1.x, state[4]); state[5] = fmaf(delta, k4_1.y, state[5]);
                            state[6] = fmaf(delta, k4_1.z, state[6]); state[7] = fmaf(delta, k4_1.w, state[7]);
                        }
                        const float out_15 = gdn1024OrderedQuarterFold16Lane15Dpp(
                            gdn1024OrderedQuarterDot8(state, q4_0, q4_1, segment, quarter));
                        if (group_lane == 15)
                            inv.attn_output[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nz) + out_base_off] = out_15;
                        if (write_cp)
                        {
                            const std::size_t cp_slot = full_snapshots
                                ? static_cast<std::size_t>(completed)
                                : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                            // Wave-local 256B coalesced NT checkpoint store in `cp_slab[26..51]` (zero hazard with `cp0`!).
                            float4 *srow = reinterpret_cast<float4 *>(shared.rec.cp_slab[26 + local_vi]);
                            srow[group_lane << 1] = make_float4(state[0], state[1], state[2], state[3]);
                            srow[(group_lane << 1) | 1] = make_float4(state[4], state[5], state[6], state[7]);
                            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            float *cp_base = compact_head + cp_offset_f +
                                             cp_slot * static_cast<std::size_t>(cp_stride_f);
                            fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp_base + vi_coal0), srow[group_lane]);
                            fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp_base + vi_coal1), srow[16 + group_lane]);
                        }
                    }
                }
            }

            if (chunk == 0 && tid == 0)
            {
                gdn1024WriteCompactHeader(
                    inv.compact_transaction.storage, head_stride_f, inv.compact_transaction.encoding,
                    ret_prog, tx_rows_cap, inv.compact_transaction.generation,
                    inv.compact_transaction.layout, inv.compact_transaction.arithmetic,
                    h, static_cast<unsigned>(live), static_cast<unsigned>(live), suppressed_cp_mask);
            }
            // Only waves 0..6 write attn_output (consumed by Phase 6b); waves 8..11 (injection_out)
            // and 12..15 (cp0 NT stores) are never read inside this kernel and drain at s_endpgm.
            // gridBarrier1024 always drains lgkmcnt(0) before workgroupJoin, retiring cp_slab LDS reads.
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, wave < 7);
        }

        // Phase 6b: 2-Wave-per-Head (waves 0..3 on 4 distinct SIMDs) GatedRMSNorm + Swizzle SingleQ8
        const std::size_t m_cap = static_cast<std::size_t>(cap);
        auto *raw_scratch = static_cast<std::uint8_t *>(inv.scratch);
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        auto *gdn_out_meta = reinterpret_cast<float2 *>(
            raw_scratch + tail_off + align64(m_cap * static_cast<std::size_t>(Nz) * sizeof(std::int8_t)));
        {
            const int total_heads = live * Nv;
            const int hslot = wave & 1;   // 0 -> bid, 1 -> 60 + bid (total_heads <= 96 <= 120)
            const int half = wave >> 1;   // 0 -> elems 0..63, 1 -> elems 64..127
            const int task = hslot * kGrid + bid;
            const bool norm_wrote = (wave < 4) && (task < total_heads);
            const int elem_l = (half << 6) | lane;
            std::size_t head_off = 0u;
            float v_val = 0.0f, g_raw = 0.0f, gv = 0.0f;
            if (norm_wrote)
            {
                const int row = task / Nv;
                const int h = task - row * Nv;
                head_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(Nz) +
                           static_cast<std::size_t>(h) * 128u;
                v_val = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(elem_l)));
                gv = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(elem_l)));
                g_raw = __uint_as_float(fast_cb::loadG32<false>(inv.ssm_norm_gamma + elem_l));
                float sq = device_fp32_contract::multiply(v_val, v_val);
                sq = device_fp32_contract::add(sq, __shfl_xor(sq, 32));
                sq = device_fp32_contract::add(sq, swizzleXorFloat1024<16>(sq));
                sq = device_fp32_contract::add(sq, swizzleXorFloat1024<8>(sq));
                sq = device_fp32_contract::add(sq, swizzleXorFloat1024<4>(sq));
                sq = device_fp32_contract::add(sq, swizzleXorFloat1024<2>(sq));
                sq = device_fp32_contract::add(sq, swizzleXorFloat1024<1>(sq));
                if (lane == 0)
                    shared.norm.sg_sq[hslot][half] = sq;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (norm_wrote)
            {
                const float total = shared.norm.sg_sq[hslot][0] + shared.norm.sg_sq[hslot][1];
                const float inv_rms = rsqrtf(device_fp32_contract::add(total * (1.0f / 128.0f), inv.ssm_norm_eps));
                const float g_eff = inv.ssm_norm_subtract_one ? (1.0f + g_raw) : g_raw;
                float ga = gv;
                if (inv.ssm_norm_activation != GatedNormActivation::Identity)
                {
                    const float num = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gv : 1.0f;
                    ga = num / (1.0f + expf(-gv));
                }
                const float out_v = ((v_val * inv_rms) * g_eff) * ga;
                const std::size_t eoff = head_off + static_cast<std::size_t>(elem_l);
                inv.attn_output[eoff] = out_v;
                gdn1024QuantizeBlock32Fast<(OutCB != 19 && OutCB != 8)>(out_v, gdn_out_q8, gdn_out_meta, eoff, eoff >> 5);
            }
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, norm_wrote);
        }

        // Phase 7: Compact S32 Single-Pass 1x16w Balanced 42..43 col/CTA ssm_out [2560, 1536]
        {
            const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            const NativeEmbeddingIQTables empty_iq{};
            rocm_q8_residual::NativeDecoder decoder(empty_iq);
            const auto up_out = fast_cb::hoistUniformPlanes(inv.w_out.quantised, static_cast<std::uint32_t>(H));
            const DirectRowMajorStore st{inv.attn_proj_out, H};
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            std::int8_t *lds_q8 = nullptr;
            float2 *lds_meta = nullptr;
            stageActQ8Chunk1024(gdn_out_q8, gdn_out_meta, 0, live, Nz, lds_raw, lds_q8, lds_meta);
            if constexpr (OutCB == 7)
            {
                if (__builtin_expect(up_out.is_sb != 0u && up_out.code_shift == 0u, 1))
                {
                    // All-3-blocks-in-flight Pipe=3 SLC Q5_K ssm_out (1 HBM2 RTT instead of 3 serial RTTs;
                    // exact 0-ULP ascending K-partition fold matching denseQuantisedProj1x16Compact8<7>).
                    constexpr int kBprOut = Nz >> 5;
                    constexpr std::uint32_t kColsOut = static_cast<std::uint32_t>(H);
                    const int chunk_n = c1 - c0;
                    const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + lane);
                    const int b0 = __builtin_amdgcn_readfirstlane(wave * 3);
                    const auto *lq8 = reinterpret_cast<const int4 *>(lds_q8);
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                    if (lane < chunk_n)
                    {
                        const auto r_wp = fast_cb::makeSlcBufferRsrc(up_out.payload);
                        const auto r_ws = fast_cb::makeSlcBufferRsrc(up_out.scales);
                        const auto r_wm = fast_cb::makeSlcBufferRsrc(up_out.mins);
                        const std::uint32_t sb0 = (static_cast<std::uint32_t>(b0) + up_out.sb_phase) >> 3u;
                        const std::uint32_t sb1 = (static_cast<std::uint32_t>(b0 + 2) + up_out.sb_phase) >> 3u;
                        const std::uint32_t rsb0 = fast_cb::loadBufSlc32(r_wm, (sb0 * kColsOut + col_u) << 2u);
                        const std::uint32_t rsb1 = (sb1 != sb0)
                            ? fast_cb::loadBufSlc32(r_wm, (sb1 * kColsOut + col_u) << 2u)
                            : rsb0;
                        auto ld5 = [&](int bk, uint4 &p0v, std::uint32_t &qhv, std::uint16_t &scw) __attribute__((always_inline)) {
                            const std::uint32_t lin = static_cast<std::uint32_t>(bk) * kColsOut + col_u;
                            const std::uint32_t off = lin * 20u;
                            p0v = fast_cb::loadBufSlc4(r_wp, off);
                            qhv = fast_cb::loadBufSlc32(r_wp, off + 16u);
                            scw = fast_cb::loadBufSlc16(r_ws, (lin * 12u) >> 3u);
                        };
                        uint4 pA{}, pB{}, pC{};
                        std::uint32_t qA = 0u, qB = 0u, qC = 0u;
                        std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                        ld5(b0 + 0, pA, qA, sA);
                        ld5(b0 + 1, pB, qB, sB);
                        ld5(b0 + 2, pC, qC, sC);
                        const float d0 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb0 & 0xFFFFu)));
                        const float dm0 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb0 >> 16u)));
                        const float d1 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb1 & 0xFFFFu)));
                        const float dm1 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb1 >> 16u)));
                        auto cs5 = [&](int bk, const uint4 &p0v, std::uint32_t qhv, std::uint16_t scw) __attribute__((always_inline)) {
                            const std::int32_t w0 = static_cast<std::int32_t>((p0v.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast(qhv & 0xFu));
                            const std::int32_t w1 = static_cast<std::int32_t>((p0v.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 4u) & 0xFu));
                            const std::int32_t w2 = static_cast<std::int32_t>((p0v.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 8u) & 0xFu));
                            const std::int32_t w3 = static_cast<std::int32_t>((p0v.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 12u) & 0xFu));
                            const std::int32_t w4 = static_cast<std::int32_t>(((p0v.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 16u) & 0xFu));
                            const std::int32_t w5 = static_cast<std::int32_t>(((p0v.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 20u) & 0xFu));
                            const std::int32_t w6 = static_cast<std::int32_t>(((p0v.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 24u) & 0xFu));
                            const std::int32_t w7 = static_cast<std::int32_t>(((p0v.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 28u) & 0xFu));
                            const std::uint32_t lin = static_cast<std::uint32_t>(bk) * kColsOut + col_u;
                            const std::uint32_t code = (static_cast<std::uint32_t>(scw) >> ((lin & 1u) << 2u)) & 0xFFFu;
                            const bool in0 = (((static_cast<std::uint32_t>(bk) + up_out.sb_phase) >> 3u) == sb0);
                            const float d = in0 ? d0 : d1;
                            const float dm = in0 ? dm0 : dm1;
                            const float s_lo = __fadd_rn(__half2float(__float2half_rn(d * static_cast<float>(code & 63u))), 0.0f);
                            const float s_min = __fadd_rn(__half2float(__float2half_rn(dm * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                            gdn1024AccumQ5KFast8(bk, kBprOut, live, lq8, lds_meta,
                                                 w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_min,
                                                 a0, a1, a2, a3, a4, a5, a6, a7);
                        };
                        cs5(b0 + 0, pA, qA, sA);
                        cs5(b0 + 1, pB, qB, sB);
                        cs5(b0 + 2, pC, qC, sC);
                        float *dst = lds_fold + wave * 64 + lane;
                        if (0 < live) dst[0 * 1024] = a0;
                        if (1 < live) dst[1 * 1024] = a1;
                        if (2 < live) dst[2 * 1024] = a2;
                        if (3 < live) dst[3 * 1024] = a3;
                        if (4 < live) dst[4 * 1024] = a4;
                        if (5 < live) dst[5 * 1024] = a5;
                        if (6 < live) dst[6 * 1024] = a6;
                        if (7 < live) dst[7 * 1024] = a7;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int total_rc = live * chunk_n;
                    if (tid < total_rc)
                    {
                        const int r = tid / chunk_n;
                        const int cl = tid - r * chunk_n;
                        const float *fp = lds_fold + r * 1024 + cl;
                        float s = 0.0f;
#pragma unroll
                        for (int p = 0; p < 16; ++p)
                            s = device_fp32_contract::add(s, fp[p * 64]);
                        st(r, c0 + cl, s);
                    }
                }
                else
                {
                    denseQuantisedProj1x16Compact8<OutCB>(
                        up_out, 16, c0, c1 - c0, live, Nz, lds_q8, lds_meta, decoder, lds_fold, st);
                }
            }
            else
            {
                denseQuantisedProj1x16Compact8<OutCB>(
                    up_out, 16, c0, c1 - c0, live, Nz, lds_q8, lds_meta, decoder, lds_fold, st);
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /** @brief Phase-exclusive static LDS layout for `groupedVerifierGDNCompact16FastKernel` (63,808 B <= 64 KB). */
    union alignas(16) VerifierGDN16Shared
    {
        float prefix[kPrefix1024LdsFloats]; // 61,440 B
        struct
        {
            alignas(16) std::int8_t q8[16 * 40 * 32]; // 20,480 B (16 rows x 40 blocks/K-half)
            alignas(16) float2 meta[16 * 40];         //  5,120 B
            alignas(16) float fold[16 * 8 * 64];      // 32,768 B (overlays z2_fold[16 * 8 * 5])
            alignas(16) float p1_run[16 * 64];        //  4,096 B
            alignas(16) float z2_run[16 * 5];         //    320 B
            alignas(16) std::uint32_t qh_lut[256];    //  1,024 B
        } p4;
        struct
        {
            alignas(16) float q_rows[16][128];        //  8,192 B
            alignas(16) float k_rows[16][128];        //  8,192 B
            alignas(16) float v_rows[16][32];         //  2,048 B (vi_cnt <= 26 <= 32)
            alignas(16) float cp_slab[52][128];       // 26,624 B ([0..25] init/cp0, [26..51] cp store)
            float decay[16];                          //     64 B
            float beta[16];                           //     64 B
        } rec;
        struct
        {
            float sg_sq[4][2];                        //     32 B
        } norm;
        struct
        {
            alignas(16) std::int8_t q8[16 * 48 * 32]; // 24,576 B (all 16 rows x all 48 blocks)
            alignas(16) float2 meta[16 * 48];         //  6,144 B
            alignas(16) float fold[16 * 8 * 44];      // 22,528 B
            alignas(16) float p7_run[16 * 44];        //  2,816 B
            alignas(16) std::uint32_t qh_lut[256];    //  1,024 B
        } p7;
    };
    static_assert(sizeof(VerifierGDN16Shared) <= 65536u, "VerifierGDN16Shared exceeds 64 KB MI50 LDS");

    /**
     * @brief Exact `1.00x`-HBM2 L1D-coalesced K-half block projection (`p_local = wave >> 1`, `r_half = wave & 1`)
     *        for `M <= 16`: adjacent waves `(2k, 2k+1)` fetch the identical weight block concurrently via L1D
     *        (`loadBufSlc*`, L1D-cached / L2-bypass) and reuse it across rows `[0..7]` and `[8..15]` with only 8 accumulator VGPRs/wave.
     *
     * Supports `kNumBlocks == 5` (Phase 4 `QKV`/`Z1`, `bpr_lds = 40`, `kFoldStride = 64`) and
     * `kNumBlocks == 3` (Phase 7 `ssm_out`, `bpr_lds = 48`, `kFoldStride = 44`), across `Q8_0 (19)`,
     * `Q6_K (8)`, and `Q5_K (7)` with full `SuperblockCoded` (`sb_phase`/`code_shift`) and `PerBlockPlanes` parity.
     */
    template <int CB, int kNumBlocks, int kBprLds, int kFoldStride, bool kUseColMask>
    __device__ __forceinline__ void gdn1024FastBlocksL1D(
        const fast_cb::UniformMatrixPlanes &up,
        int b0_g,
        int b0_l,
        std::uint32_t col_u,
        bool col_valid,
        int r_base,
        int r_cnt_half,
        int p_local,
        int lane,
        const int4 *row_q8_i4,
        const float2 *row_meta,
        const std::uint32_t *s_qh_lut,
        float *lds_fold) noexcept
    {
        static_assert(CB == 19 || CB == 8 || CB == 7);
        static_assert(kNumBlocks == 5 || kNumBlocks == 3);
        const bool active = (r_cnt_half > 0) && (!kUseColMask || col_valid);
        const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
        const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        if constexpr (CB == 19)
        {
            auto ld8 = [&](int bk_g, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(bk_g) * up.n + col_u;
                w0 = fast_cb::loadBufSlc4(r_wp, lin << 5u);
                w1 = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | 16u);
                const std::uint32_t sw = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                sv = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u)
                                : static_cast<std::uint16_t>(sw & 0xFFFFu);
            };
            uint4 w0A{}, w1A{}, w0B{}, w1B{};
            std::uint16_t sA = 0u, sB = 0u;
            if (active)
                ld8(b0_g, w0A, w1A, sA);
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (active)
            {
                if constexpr (kNumBlocks == 5)
                {
#pragma unroll 1
                    for (int i = 0; i < 4; i += 2)
                    {
                        ld8(b0_g + i + 1, w0B, w1B, sB);
                        gdn1024AccumQ8Fast8(b0_l + i, kBprLds, r_cnt_half, row_q8_i4, row_meta,
                                            w0A, w1A, __half2float(__ushort_as_half(sA)),
                                            a0, a1, a2, a3, a4, a5, a6, a7);
                        ld8(b0_g + i + 2, w0A, w1A, sA);
                        gdn1024AccumQ8Fast8(b0_l + i + 1, kBprLds, r_cnt_half, row_q8_i4, row_meta,
                                            w0B, w1B, __half2float(__ushort_as_half(sB)),
                                            a0, a1, a2, a3, a4, a5, a6, a7);
                    }
                    gdn1024AccumQ8Fast8(b0_l + 4, kBprLds, r_cnt_half, row_q8_i4, row_meta,
                                        w0A, w1A, __half2float(__ushort_as_half(sA)),
                                        a0, a1, a2, a3, a4, a5, a6, a7);
                }
                else
                {
                    ld8(b0_g + 1, w0B, w1B, sB);
                    gdn1024AccumQ8Fast8(b0_l + 0, kBprLds, r_cnt_half, row_q8_i4, row_meta,
                                        w0A, w1A, __half2float(__ushort_as_half(sA)),
                                        a0, a1, a2, a3, a4, a5, a6, a7);
                    ld8(b0_g + 2, w0A, w1A, sA);
                    gdn1024AccumQ8Fast8(b0_l + 1, kBprLds, r_cnt_half, row_q8_i4, row_meta,
                                        w0B, w1B, __half2float(__ushort_as_half(sB)),
                                        a0, a1, a2, a3, a4, a5, a6, a7);
                    gdn1024AccumQ8Fast8(b0_l + 2, kBprLds, r_cnt_half, row_q8_i4, row_meta,
                                        w0A, w1A, __half2float(__ushort_as_half(sA)),
                                        a0, a1, a2, a3, a4, a5, a6, a7);
                }
            }
        }
        else if constexpr (CB == 8)
        {
            const bool fast_q6 = (up.is_sb != 0u) && (up.code_shift == 0u);
            auto ld6 = [&](int bk_g, uint4 &p0v, uint2 &p1v, std::uint16_t &cw) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(bk_g) * up.n + col_u;
                const std::uint32_t off = lin * 24u;
                p0v = fast_cb::loadBufSlc4(r_wp, off);
                p1v = fast_cb::loadBufSlc2(r_wp, off + 16u);
                const std::uint32_t sw = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                cw = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u)
                                : static_cast<std::uint16_t>(sw & 0xFFFFu);
            };
            uint4 w0A{}, w0B{};
            uint2 q6p1A{}, q6p1B{};
            std::uint16_t sA = 0u, sB = 0u, raw_df0 = 0u, raw_df1 = 0u;
            std::uint32_t sb0 = 0u, sb1_m = 0u;
            if (active && __builtin_expect(fast_q6, 1))
            {
                sb0 = (static_cast<std::uint32_t>(b0_g) + up.sb_phase) >> 3u;
                sb1_m = (static_cast<std::uint32_t>(b0_g + kNumBlocks - 1) + up.sb_phase) >> 3u;
                const auto r_wm = fast_cb::makeSlcBufferRsrc(up.mins);
                raw_df0 = fast_cb::loadBufSlc16(r_wm, (sb0 * up.n + col_u) << 1u);
                if (sb1_m != sb0)
                    raw_df1 = fast_cb::loadBufSlc16(r_wm, (sb1_m * up.n + col_u) << 1u);
                ld6(b0_g, w0A, q6p1A, sA);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (active)
            {
                if (__builtin_expect(fast_q6, 1))
                {
                    const float df0 = __half2float(__ushort_as_half(raw_df0));
                    const float df1 = (sb1_m != sb0) ? __half2float(__ushort_as_half(raw_df1)) : df0;
                    auto cs6 = [&](int i, const uint4 &p0v, const uint2 &p1v, std::uint16_t cw) __attribute__((always_inline)) {
                        const std::int32_t w0 = static_cast<std::int32_t>((p0v.x & 0x0F0F0F0Fu) | s_qh_lut[p1v.x & 0xFFu]);
                        const std::int32_t w1 = static_cast<std::int32_t>((p0v.y & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 8u) & 0xFFu]);
                        const std::int32_t w2 = static_cast<std::int32_t>((p0v.z & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 16u) & 0xFFu]);
                        const std::int32_t w3 = static_cast<std::int32_t>((p0v.w & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 24u) & 0xFFu]);
                        const std::int32_t w4 = static_cast<std::int32_t>(((p0v.x >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[p1v.y & 0xFFu]);
                        const std::int32_t w5 = static_cast<std::int32_t>(((p0v.y >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 8u) & 0xFFu]);
                        const std::int32_t w6 = static_cast<std::int32_t>(((p0v.z >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 16u) & 0xFFu]);
                        const std::int32_t w7 = static_cast<std::int32_t>(((p0v.w >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 24u) & 0xFFu]);
                        const float df = (((static_cast<std::uint32_t>(b0_g + i) + up.sb_phase) >> 3u) == sb0) ? df0 : df1;
                        const float s_lo = device_fp32_contract::multiply(
                            df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                        const float s_hi = device_fp32_contract::multiply(
                            df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                        gdn1024AccumQ6KFast8(b0_l + i, kBprLds, r_cnt_half, row_q8_i4, row_meta,
                                             w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi,
                                             a0, a1, a2, a3, a4, a5, a6, a7);
                    };
#pragma unroll 1
                    for (int i = 0; i < kNumBlocks - 1; i += 2)
                    {
                        ld6(b0_g + i + 1, w0B, q6p1B, sB);
                        cs6(i, w0A, q6p1A, sA);
                        ld6(b0_g + i + 2, w0A, q6p1A, sA);
                        cs6(i + 1, w0B, q6p1B, sB);
                    }
                    cs6(kNumBlocks - 1, w0A, q6p1A, sA);
                }
                else
                {
                    const NativeEmbeddingIQTables empty_iq{};
                    rocm_q8_residual::NativeDecoder dec(empty_iq);
                    const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                    for (int i = 0; i < kNumBlocks; ++i)
                    {
                        const int bk_g = b0_g + i;
                        const auto raw = fast_cb::prefetchFastBlock<8, true, 0>(up, static_cast<std::uint32_t>(bk_g), col_u);
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk_g) * up.n + col_u;
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        fast_cb::decodeFastBlock<8, 0>(raw, up, lin, dec, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(bk_g), dummy);
                        gdn1024AccumQ6KFast8(b0_l + i, kBprLds, r_cnt_half, row_q8_i4, row_meta,
                                             w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], s_lo, s_hi,
                                             a0, a1, a2, a3, a4, a5, a6, a7);
                    }
                }
            }
        }
        else // CB == 7 (Q5_K)
        {
            const bool fast_q5 = (up.is_sb != 0u) && (up.code_shift == 0u);
            auto ld5 = [&](int bk_g, uint4 &p0v, std::uint32_t &qhv, std::uint16_t &scw) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(bk_g) * up.n + col_u;
                const std::uint32_t off = lin * 20u;
                p0v = fast_cb::loadBufSlc4(r_wp, off);
                qhv = fast_cb::loadBufSlc32(r_wp, off + 16u);
                scw = fast_cb::loadBufSlc16(r_ws, (lin * 12u) >> 3u);
            };
            uint4 w0A{}, w0B{};
            std::uint32_t qhA = 0u, qhB = 0u, raw_sb0 = 0u, raw_sb1 = 0u;
            std::uint16_t sA = 0u, sB = 0u;
            std::uint32_t sb0 = 0u, sb1_m = 0u;
            if (active && __builtin_expect(fast_q5, 1))
            {
                sb0 = (static_cast<std::uint32_t>(b0_g) + up.sb_phase) >> 3u;
                sb1_m = (static_cast<std::uint32_t>(b0_g + kNumBlocks - 1) + up.sb_phase) >> 3u;
                const auto r_wm = fast_cb::makeSlcBufferRsrc(up.mins);
                raw_sb0 = fast_cb::loadBufSlc32(r_wm, (sb0 * up.n + col_u) << 2u);
                if (sb1_m != sb0)
                    raw_sb1 = fast_cb::loadBufSlc32(r_wm, (sb1_m * up.n + col_u) << 2u);
                ld5(b0_g, w0A, qhA, sA);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (active)
            {
                if (__builtin_expect(fast_q5, 1))
                {
                    auto cs5 = [&](int i, const uint4 &p0v, std::uint32_t qhv, std::uint16_t scw) __attribute__((always_inline)) {
                        const std::int32_t w0 = static_cast<std::int32_t>((p0v.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast(qhv & 0xFu));
                        const std::int32_t w1 = static_cast<std::int32_t>((p0v.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 4u) & 0xFu));
                        const std::int32_t w2 = static_cast<std::int32_t>((p0v.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 8u) & 0xFu));
                        const std::int32_t w3 = static_cast<std::int32_t>((p0v.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 12u) & 0xFu));
                        const std::int32_t w4 = static_cast<std::int32_t>(((p0v.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 16u) & 0xFu));
                        const std::int32_t w5 = static_cast<std::int32_t>(((p0v.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 20u) & 0xFu));
                        const std::int32_t w6 = static_cast<std::int32_t>(((p0v.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 24u) & 0xFu));
                        const std::int32_t w7 = static_cast<std::int32_t>(((p0v.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 28u) & 0xFu));
                        const int bk_g = b0_g + i;
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk_g) * up.n + col_u;
                        const std::uint32_t code = (static_cast<std::uint32_t>(scw) >> ((lin & 1u) << 2u)) & 0xFFFu;
                        const bool in0 = (((static_cast<std::uint32_t>(bk_g) + up.sb_phase) >> 3u) == sb0);
                        const std::uint32_t sb_raw = (sb1_m != sb0 && !in0) ? raw_sb1 : raw_sb0;
                        const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_raw & 0xFFFFu)));
                        const float dm = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_raw >> 16u)));
                        const float s_lo = __fadd_rn(__half2float(__float2half_rn(d * static_cast<float>(code & 63u))), 0.0f);
                        const float s_min = __fadd_rn(__half2float(__float2half_rn(dm * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                        gdn1024AccumQ5KFast8(b0_l + i, kBprLds, r_cnt_half, row_q8_i4, row_meta,
                                             w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_min,
                                             a0, a1, a2, a3, a4, a5, a6, a7);
                    };
#pragma unroll 1
                    for (int i = 0; i < kNumBlocks - 1; i += 2)
                    {
                        ld5(b0_g + i + 1, w0B, qhB, sB);
                        cs5(i, w0A, qhA, sA);
                        ld5(b0_g + i + 2, w0A, qhA, sA);
                        cs5(i + 1, w0B, qhB, sB);
                    }
                    cs5(kNumBlocks - 1, w0A, qhA, sA);
                }
                else
                {
                    const NativeEmbeddingIQTables empty_iq{};
                    rocm_q8_residual::NativeDecoder dec(empty_iq);
                    const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                    for (int i = 0; i < kNumBlocks; ++i)
                    {
                        const int bk_g = b0_g + i;
                        const auto raw = fast_cb::prefetchFastBlock<7, true, 0>(up, static_cast<std::uint32_t>(bk_g), col_u);
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk_g) * up.n + col_u;
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_min = 0.0f;
                        fast_cb::decodeFastBlock<7, 0>(raw, up, lin, dec, nullptr, nullptr, w, s_lo, s_min, static_cast<std::uint32_t>(bk_g), dummy);
                        gdn1024AccumQ5KFast8(b0_l + i, kBprLds, r_cnt_half, row_q8_i4, row_meta,
                                             w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], s_lo, s_min,
                                             a0, a1, a2, a3, a4, a5, a6, a7);
                    }
                }
            }
        }

        if (active)
        {
            constexpr int kRowStride = 8 * kFoldStride;
            const int dst_lane = kUseColMask ? lane : static_cast<int>(col_u & 63u);
            float *dst = lds_fold + r_base * kRowStride + p_local * kFoldStride + dst_lane;
            if (0 < r_cnt_half) dst[0 * kRowStride] = a0;
            if (1 < r_cnt_half) dst[1 * kRowStride] = a1;
            if (2 < r_cnt_half) dst[2 * kRowStride] = a2;
            if (3 < r_cnt_half) dst[3 * kRowStride] = a3;
            if (4 < r_cnt_half) dst[4 * kRowStride] = a4;
            if (5 < r_cnt_half) dst[5 * kRowStride] = a5;
            if (6 < r_cnt_half) dst[6 * kRowStride] = a6;
            if (7 < r_cnt_half) dst[7 * kRowStride] = a7;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }
#endif

    /**
     * @brief L1I-compact, 0-spill, `1.00x`-HBM2-weight-read MI50 canonical TP=4 `M = 9..16` (`f15` / deep `dyn15`)
     *        GDN megakernel covering all 5 local mixes (`live = 0..16`, `H = 2560`, `R = 320`, `n_k = 4`, `n_v = 12`,
     *        `kp = 16`, `Q8_0`/`Q6_K`/`Q5_K`, `FP32`/`FP16`/`Q8_0` `a/b`, and all `executeVerifierHCPrefix1024Q8`
     *        injection encodings).
     *
     * Eliminates `GDN1024Kernel`'s 2x HBM2 weight reads (`r_step = 8`), serialized FP16 `a/b`, 12-CTA Phase 6b,
     * non-DPP `Rec` fold, and `ss = 183..231` SGPR spills while staying `0-ULP` bit-identical across `live = 0..16`:
     *   - Phases 1-3: Delegates directly to `executeVerifierHCPrefix1024Q8<true, false>` (automatically inherits
     *     `M=9..16` prefix speedups without code duplication or ownership conflict).
     *   - Phase 4: Two K-half passes (`p_half = 0, 1`, `40` blocks × all `live <= 16` rows = `25.6 KB` LDS) where
     *     adjacent waves `(2k, 2k+1)` share the exact same `QKV`/`Z1` weight block via L1D (`1.00x` HBM2!) with
     *     only 8 accumulator VGPRs/wave (`V <= 63, PRIV = 0`), running exact ascending fold into `p1_run`;
     *     `p_half = 1` overlaps LDS-fed `ShortConv1d` (`wave 0`), 1-pass `runAB` (`waves 1..7`, `420 >= 384` tasks,
     *     `FP16`/`FP32`/`Q8_0`), and L1D-paired 8-wave `Z2` (`waves 8..15`).
     *   - Phase 6a: Single-barrier `InitQK` (`waves 0..7` rows `0..7` || `waves 8..15` 256B coalesced `initial_state`
     *     + `wave 8` all `live <= 16` `decay`/`beta`), DPP `row_shr:4` `Rec` (`waves 0..6`) overlapped with async
     *     `cp0` NT streaming (`waves 12..15`) AND hidden `rows 8..15` `InitQK` (`waves 8..11`), `Bar6a` `drain_vm=(wave<7)`.
     *   - Phase 6b: All-60-CTA 2-wave-per-head `GatedRMSNorm + SingleQ8` (`<= 4` heads/CTA on `waves 0..7`).
     *   - Phase 7: Single-shot 16-row LDS stage (`30.7 KB`) + two L1D-coalesced K-half passes (`1.00x` HBM2 `ssm_out`).
     */
    template <int QkvCB, bool ABIsFP16, int ZCB = QkvCB, int OutCB = 19,
              GDNFastABMode ABMode = ABIsFP16 ? GDNFastABMode::FP16 : GDNFastABMode::FP32>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierGDNCompact16FastKernel(GroupedVerifierGDNInvocation inv)
    {
        static_assert(QkvCB == 19 || QkvCB == 8 || QkvCB == 7);
        static_assert(ZCB == 19 || ZCB == 8);
        static_assert(OutCB == 19 || OutCB == 8 || OutCB == 7);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int kGrid = 60;
        constexpr int Nk = 4;
        constexpr int Nv = 12;
        constexpr int Nq = 2560;
        constexpr int Nz = 1536;
        __shared__ VerifierGDN16Shared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        if (__builtin_expect(live == 0, 0))
        {
            auto *proj_out0 = phaseKernargField<
                GroupedVerifierGDNInvocation, float *,
                offsetof(GroupedVerifierGDNInvocation, attn_proj_out)>();
            const std::size_t total = static_cast<std::size_t>(cap) * 2560u;
            for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                 idx < total;
                 idx += static_cast<std::size_t>(kGrid) * kThreads1024)
            {
                proj_out0[idx] = 0.0f;
            }
            if (bid < Nv && tid == 0)
            {
                typedef unsigned char ConstantByte __attribute__((opencl_constant));
                typedef std::uint32_t ConstantU32 __attribute__((opencl_constant));
                const auto *kbytes =
                    ((const ConstantByte *)__builtin_amdgcn_kernarg_segment_ptr()) +
                    offsetof(GroupedVerifierGDNInvocation, compact_transaction);
                alignas(alignof(gdn::GDNDenseCompactTransaction)) std::uint32_t raw_tx[
                    sizeof(gdn::GDNDenseCompactTransaction) / sizeof(std::uint32_t)];
                const auto *kwords = reinterpret_cast<const volatile ConstantU32 *>(kbytes);
                for (std::size_t wi = 0; wi < sizeof(raw_tx) / sizeof(std::uint32_t); ++wi)
                    raw_tx[wi] = kwords[wi];
                const auto &tx0 = *reinterpret_cast<const gdn::GDNDenseCompactTransaction *>(raw_tx);
                gdn1024WriteCompactHeader(
                    tx0.storage, tx0.geometry.headStrideFloats(), tx0.encoding,
                    tx0.geometry.retentionProgram(), tx0.geometry.rowsPerRequest(),
                    tx0.generation, tx0.layout, tx0.arithmetic, bid, 0u, 0u);
            }
            return;
        }

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, H, R, tail_off);
        std::uint32_t *bar_ptr = hc_sc.bar;
        unsigned barrier_phase = 0u;

        // Phases 1-3: Delegate M=9..16 HC prefix directly to shared executeVerifierHCPrefix1024Q8.
        executeVerifierHCPrefix1024Q8<true, false>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);

        // Phase 4: True 1.00x-HBM2 K-half QKV+Z1 + Z2 || LDS-fed ShortConv1d || FP16/FP32/Q8_0 AB
        {
            const bool is_q = (bid < 40);
            const int p1_c0 = __builtin_amdgcn_readfirstlane(is_q ? (bid << 6) : ((bid - 40) << 6));
            const int p1_n = is_q ? Nq : Nz;
            const int p_local = __builtin_amdgcn_readfirstlane(wave >> 1); // 0..7
            const int r_half = __builtin_amdgcn_readfirstlane(wave & 1);   // 0..1
            const int r_base = r_half << 3;
            const int r_cnt_half = (live > r_base) ? ((live - r_base < 8) ? (live - r_base) : 8) : 0;
            const int tc0 = __builtin_amdgcn_readfirstlane(1280 + (bid * 256) / kGrid);
            const int tc1 = __builtin_amdgcn_readfirstlane(1280 + ((bid + 1) * 256) / kGrid);
            const int tnc = tc1 - tc0; // 4 or 5

            if constexpr (QkvCB == 8 || ZCB == 8)
            {
                if (tid < 256)
                {
                    const std::uint32_t b = static_cast<std::uint32_t>(tid);
                    auto map2 = [](std::uint32_t q) -> std::uint32_t {
                        return ((q & 2u) ? 0x00u : 0xE0u) | ((q & 1u) << 4u);
                    };
                    shared.p4.qh_lut[tid] = map2(b & 3u) |
                                            (map2((b >> 2u) & 3u) << 8u) |
                                            (map2((b >> 4u) & 3u) << 16u) |
                                            (map2((b >> 6u) & 3u) << 24u);
                }
            }

            auto runZ2Task = [&](int z_task, int b_half_off) __attribute__((always_inline)) {
                int lane_z = lane;
                asm volatile("" : "+v"(lane_z));
                const int zp_loc = z_task >> 1;
                const int zr_half = z_task & 1;
                const int r = (zr_half << 3) | (lane_z >> 3);
                const int cl = lane_z & 7;
                if (r >= live || cl >= tnc)
                    return;
                const auto up_z = fast_cb::hoistUniformPlanes(inv.w_z.quantised, static_cast<std::uint32_t>(Nz));
                const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(shared.p4.q8);
                const float2 *lds_meta = shared.p4.meta;
                const std::uint32_t zcu = static_cast<std::uint32_t>(tc0 + cl);
                const int zb0_l = zp_loc * 5;
                const int zb0_g = b_half_off + zb0_l;
                const auto zrwp = fast_cb::makeSlcBufferRsrc(up_z.payload);
                const auto zrws = fast_cb::makeSlcBufferRsrc(up_z.scales);
                float acc = 0.0f;
                if constexpr (ZCB == 19)
                {
                    auto ld = [&](int bk_g, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk_g) * 1536u + zcu;
                        w0 = fast_cb::loadBufSlc4(zrwp, lin << 5u);
                        w1 = fast_cb::loadBufSlc4(zrwp, (lin << 5u) | 16u);
                        const std::uint32_t sw = fast_cb::loadBufSlc32(zrws, (lin & ~1u) << 1u);
                        sv = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u)
                                        : static_cast<std::uint16_t>(sw & 0xFFFFu);
                    };
                    auto cs = [&](int bk_l, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                        const int idx = r * 40 + bk_l;
                        const int4 x0 = lds_q8_i4[idx * 2];
                        const int4 x1 = lds_q8_i4[idx * 2 + 1];
                        int dlo = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0.x), 0);
                        int dhi = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1.x), 0);
                        dlo = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0.y), dlo);
                        dhi = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1.y), dhi);
                        dlo = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0.z), dlo);
                        dhi = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1.z), dhi);
                        dlo = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0.w), dlo);
                        dhi = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1.w), dhi);
                        acc = device_fp32_contract::add(
                            acc, device_native_quantised_contract::singleScaleBlock(
                                     dlo + dhi, __half2float(__ushort_as_half(sv)), lds_meta[idx].x));
                    };
                    uint4 wA0{}, wA1{}, wB0{}, wB1{};
                    std::uint16_t s0_ = 0u, s1_ = 0u;
                    ld(zb0_g, wA0, wA1, s0_);
#pragma unroll 1
                    for (int i = 0; i < 4; i += 2)
                    {
                        ld(zb0_g + i + 1, wB0, wB1, s1_);
                        cs(zb0_l + i, wA0, wA1, s0_);
                        ld(zb0_g + i + 2, wA0, wA1, s0_);
                        cs(zb0_l + i + 1, wB0, wB1, s1_);
                    }
                    cs(zb0_l + 4, wA0, wA1, s0_);
                }
                else if (__builtin_expect(up_z.is_sb != 0u && up_z.code_shift == 0u, 1))
                {
                    const std::uint32_t zsb0 = (static_cast<std::uint32_t>(zb0_g) + up_z.sb_phase) >> 3u;
                    const std::uint32_t zsb1 = (static_cast<std::uint32_t>(zb0_g + 4) + up_z.sb_phase) >> 3u;
                    const auto rwm = fast_cb::makeSlcBufferRsrc(up_z.mins);
                    const std::uint16_t raw_zdf0 = fast_cb::loadBufSlc16(rwm, (zsb0 * 1536u + zcu) << 1u);
                    const std::uint16_t raw_zdf1 = (zsb1 != zsb0)
                        ? fast_cb::loadBufSlc16(rwm, (zsb1 * 1536u + zcu) << 1u)
                        : 0u;
                    auto ldz6 = [&](int bk_g, uint4 &p0v, uint2 &p1v, std::uint16_t &cw) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk_g) * 1536u + zcu;
                        const std::uint32_t off = lin * 24u;
                        p0v = fast_cb::loadBufSlc4(zrwp, off);
                        p1v = fast_cb::loadBufSlc2(zrwp, off + 16u);
                        const std::uint32_t sw = fast_cb::loadBufSlc32(zrws, (lin & ~1u) << 1u);
                        cw = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u)
                                        : static_cast<std::uint16_t>(sw & 0xFFFFu);
                    };
                    uint4 p0A{}, p0B{};
                    uint2 p1A{}, p1B{};
                    std::uint16_t cA = 0u, cB = 0u;
                    ldz6(zb0_g, p0A, p1A, cA);
                    const float zdf0 = __half2float(__ushort_as_half(raw_zdf0));
                    const float zdf1 = (zsb1 != zsb0) ? __half2float(__ushort_as_half(raw_zdf1)) : zdf0;
                    auto csz6 = [&](int i, const uint4 &p0v, const uint2 &p1v, std::uint16_t cw) __attribute__((always_inline)) {
                        const std::int32_t w0 = static_cast<std::int32_t>((p0v.x & 0x0F0F0F0Fu) | shared.p4.qh_lut[p1v.x & 0xFFu]);
                        const std::int32_t w1 = static_cast<std::int32_t>((p0v.y & 0x0F0F0F0Fu) | shared.p4.qh_lut[(p1v.x >> 8u) & 0xFFu]);
                        const std::int32_t w2 = static_cast<std::int32_t>((p0v.z & 0x0F0F0F0Fu) | shared.p4.qh_lut[(p1v.x >> 16u) & 0xFFu]);
                        const std::int32_t w3 = static_cast<std::int32_t>((p0v.w & 0x0F0F0F0Fu) | shared.p4.qh_lut[(p1v.x >> 24u) & 0xFFu]);
                        const std::int32_t w4 = static_cast<std::int32_t>(((p0v.x >> 4u) & 0x0F0F0F0Fu) | shared.p4.qh_lut[p1v.y & 0xFFu]);
                        const std::int32_t w5 = static_cast<std::int32_t>(((p0v.y >> 4u) & 0x0F0F0F0Fu) | shared.p4.qh_lut[(p1v.y >> 8u) & 0xFFu]);
                        const std::int32_t w6 = static_cast<std::int32_t>(((p0v.z >> 4u) & 0x0F0F0F0Fu) | shared.p4.qh_lut[(p1v.y >> 16u) & 0xFFu]);
                        const std::int32_t w7 = static_cast<std::int32_t>(((p0v.w >> 4u) & 0x0F0F0F0Fu) | shared.p4.qh_lut[(p1v.y >> 24u) & 0xFFu]);
                        const float df = (((static_cast<std::uint32_t>(zb0_g + i) + up_z.sb_phase) >> 3u) == zsb0) ? zdf0 : zdf1;
                        const float s_lo = device_fp32_contract::multiply(
                            df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                        const float s_hi = device_fp32_contract::multiply(
                            df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                        const int idx = r * 40 + zb0_l + i;
                        const int4 x0 = lds_q8_i4[idx * 2];
                        const int4 x1 = lds_q8_i4[idx * 2 + 1];
                        int dlo = rocm_integer_contract::signedDot4(x0.x, w0, 0);
                        int dhi = rocm_integer_contract::signedDot4(x1.x, w4, 0);
                        dlo = rocm_integer_contract::signedDot4(x0.y, w1, dlo);
                        dhi = rocm_integer_contract::signedDot4(x1.y, w5, dhi);
                        dlo = rocm_integer_contract::signedDot4(x0.z, w2, dlo);
                        dhi = rocm_integer_contract::signedDot4(x1.z, w6, dhi);
                        dlo = rocm_integer_contract::signedDot4(x0.w, w3, dlo);
                        dhi = rocm_integer_contract::signedDot4(x1.w, w7, dhi);
                        acc = device_fp32_contract::add(
                            acc, device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi, lds_meta[idx].x));
                    };
#pragma unroll 1
                    for (int i = 0; i < 4; i += 2)
                    {
                        ldz6(zb0_g + i + 1, p0B, p1B, cB);
                        csz6(i, p0A, p1A, cA);
                        ldz6(zb0_g + i + 2, p0A, p1A, cA);
                        csz6(i + 1, p0B, p1B, cB);
                    }
                    csz6(4, p0A, p1A, cA);
                }
                else
                {
                    const NativeEmbeddingIQTables empty_iq{};
                    rocm_q8_residual::NativeDecoder dec(empty_iq);
                    const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                    for (int i = 0; i < 5; ++i)
                    {
                        const int bk_g = zb0_g + i;
                        const auto raw = fast_cb::prefetchFastBlock<8, true, 0>(up_z, static_cast<std::uint32_t>(bk_g), zcu);
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk_g) * 1536u + zcu;
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        fast_cb::decodeFastBlock<8, 0>(raw, up_z, lin, dec, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(bk_g), dummy);
                        const int idx = r * 40 + zb0_l + i;
                        acc = fast_cb::accumulateFastBlockSingleRow<8>(
                            acc, w, s_lo, s_hi, lds_q8_i4[idx * 2], lds_q8_i4[idx * 2 + 1], lds_meta[idx]);
                    }
                }
                shared.p4.fold[r * 40 + zp_loc * 5 + cl] = acc;
            };

            // Keep K-half loop free of 64-bit VGPR address LICM (prevents prologue VGPR spills on gfx906).
#pragma unroll 1
            for (int p_half = 0; p_half < 2; ++p_half)
            {
                int tid_l = tid;
                asm volatile("" : "+v"(tid_l));
                const int q8_u4 = live * 80;    // 40 blocks * 32B / 16B = 80 uint4/row (<= 1280)
                const int meta_u2 = live * 40;  // 40 float2/row (<= 640 <= 1024)
                const std::uint32_t b_half_off = static_cast<std::uint32_t>(p_half * 40);
                const std::uint32_t u4_half_off = static_cast<std::uint32_t>(p_half * 80);
                const auto r_sq = fast_cb::makeSlcBufferRsrc(hc_sc.mixed_q8);
                const auto r_sm = fast_cb::makeSlcBufferRsrc(hc_sc.mixed_meta);
                uint4 v0{}, v1{};
                uint2 vm{};
                if (tid_l < q8_u4)
                {
                    const std::uint32_t rr = static_cast<std::uint32_t>(tid_l) / 80u;
                    const std::uint32_t qq = static_cast<std::uint32_t>(tid_l) - rr * 80u;
                    v0 = fast_cb::loadBufL1D4(r_sq, (rr * 160u + u4_half_off + qq) << 4u);
                }
                if (tid_l + 1024 < q8_u4)
                {
                    const std::uint32_t idx1 = static_cast<std::uint32_t>(tid_l + 1024);
                    const std::uint32_t rr = idx1 / 80u;
                    const std::uint32_t qq = idx1 - rr * 80u;
                    v1 = fast_cb::loadBufL1D4(r_sq, (rr * 160u + u4_half_off + qq) << 4u);
                }
                if (tid_l < meta_u2)
                {
                    const std::uint32_t rr = static_cast<std::uint32_t>(tid_l) / 40u;
                    const std::uint32_t qq = static_cast<std::uint32_t>(tid_l) - rr * 40u;
                    vm = fast_cb::loadBufL1D2(r_sm, (rr * 80u + b_half_off + qq) << 3u);
                }
                if (tid_l < q8_u4) reinterpret_cast<uint4 *>(shared.p4.q8)[tid_l] = v0;
                if (tid_l + 1024 < q8_u4) reinterpret_cast<uint4 *>(shared.p4.q8)[tid_l + 1024] = v1;
                if (tid_l < meta_u2) reinterpret_cast<uint2 *>(shared.p4.meta)[tid_l] = vm;

                const auto p1_up = fast_cb::hoistUniformPlanes(
                    is_q ? inv.w_qkv.quantised : inv.w_z.quantised, static_cast<std::uint32_t>(p1_n));
                const std::uint32_t col_u = static_cast<std::uint32_t>(p1_c0 + (tid_l & 63));
                const int b0_l = p_local * 5;
                const int b0_g = static_cast<int>(b_half_off) + b0_l;
                const int4 *rq8 = reinterpret_cast<const int4 *>(shared.p4.q8) + r_base * (40 * 2);
                const float2 *rmt = shared.p4.meta + r_base * 40;
                if constexpr (QkvCB == ZCB)
                {
                    gdn1024FastBlocksL1D<QkvCB, 5, 40, 64, false>(
                        p1_up, b0_g, b0_l, col_u, true, r_base, r_cnt_half, p_local, 0,
                        rq8, rmt, shared.p4.qh_lut, shared.p4.fold);
                }
                else if (is_q)
                {
                    gdn1024FastBlocksL1D<QkvCB, 5, 40, 64, false>(
                        p1_up, b0_g, b0_l, col_u, true, r_base, r_cnt_half, p_local, 0,
                        rq8, rmt, shared.p4.qh_lut, shared.p4.fold);
                }
                else
                {
                    gdn1024FastBlocksL1D<ZCB, 5, 40, 64, false>(
                        p1_up, b0_g, b0_l, col_u, true, r_base, r_cnt_half, p_local, 0,
                        rq8, rmt, shared.p4.qh_lut, shared.p4.fold);
                }

                // Exact ascending 8-part fold across all 16 waves in parallel (1 wave/row, 0 bank conflicts).
                if (wave < live)
                {
                    int lf = lane;
                    asm volatile("" : "+v"(lf));
                    const float *fp = shared.p4.fold + wave * 512 + lf;
                    float sum = (p_half == 0) ? 0.0f : shared.p4.p1_run[wave * 64 + lf];
#pragma unroll
                    for (int pi = 0; pi < 8; pi += 4)
                    {
                        float fv0 = fp[(pi + 0) * 64], fv1 = fp[(pi + 1) * 64];
                        float fv2 = fp[(pi + 2) * 64], fv3 = fp[(pi + 3) * 64];
                        asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                        sum = device_fp32_contract::add(sum, fv0);
                        sum = device_fp32_contract::add(sum, fv1);
                        sum = device_fp32_contract::add(sum, fv2);
                        sum = device_fp32_contract::add(sum, fv3);
                    }
                    shared.p4.p1_run[wave * 64 + lf] = sum;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (p_half == 1)
                    break;

                // All 16 waves finish Z2 K-half 0 in 1 task/wave while p_half==0 activations are hot in LDS.
                runZ2Task(wave, 0);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                {
                    int lz = lane;
                    asm volatile("" : "+v"(lz));
                    if (wave < live && lz < tnc)
                    {
                        const float *fp = shared.p4.fold + wave * 40 + lz;
                        float sum = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 8; pi += 4)
                        {
                            float fv0 = fp[(pi + 0) * 5], fv1 = fp[(pi + 1) * 5];
                            float fv2 = fp[(pi + 2) * 5], fv3 = fp[(pi + 3) * 5];
                            asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                            sum = device_fp32_contract::add(sum, fv0);
                            sum = device_fp32_contract::add(sum, fv1);
                            sum = device_fp32_contract::add(sum, fv2);
                            sum = device_fp32_contract::add(sum, fv3);
                        }
                        shared.p4.z2_run[wave * 5 + lz] = sum;
                    }
                }
                // Next iteration writes only shared.p4.{q8,meta} (done being read before workgroupJoin above)
                // and executes gdn1024FastBlocksL1D's internal workgroupJoin before writing shared.p4.fold.
            }

            // Store completed QKV / Z1 outputs outside the p_half loop (phase-local kernarg loads -> 0 LICM spills).
            if (wave < live)
            {
                auto *qkv_p = phaseKernargField<
                    GroupedVerifierGDNInvocation, float *,
                    offsetof(GroupedVerifierGDNInvocation, qkv_out)>();
                auto *z_p = phaseKernargField<
                    GroupedVerifierGDNInvocation, float *,
                    offsetof(GroupedVerifierGDNInvocation, z_out)>();
                float *out_p = is_q ? qkv_p : z_p;
                out_p[static_cast<std::size_t>(wave) * static_cast<std::size_t>(p1_n) +
                      static_cast<std::size_t>(p1_c0 + lane)] = shared.p4.p1_run[wave * 64 + lane];
            }

            // 3-way overlap on K-half 1 (outside p_half loop):
            //   wave 0 (is_q):  LDS-fed ShortConv1d + SiLU + snapshots
            //   waves 1..7:     1-pass AB (7 * 60 = 420 >= 16 * 24 = 384 tasks -> at most 1 task/wave!)
            //   waves 8..15:    L1D-paired 8-wave Z2 (2 passes: z_task 0..7 then 8..15; adjacent pairs share zp_loc!)
            if (is_q && wave == 0)
            {
                const auto *cw_p = phaseKernargField<
                    GroupedVerifierGDNInvocation, const float *,
                    offsetof(GroupedVerifierGDNInvocation, conv_weight)>();
                const auto *cb_p = phaseKernargField<
                    GroupedVerifierGDNInvocation, const float *,
                    offsetof(GroupedVerifierGDNInvocation, conv_bias)>();
                const auto *cs_p = phaseKernargField<
                    GroupedVerifierGDNInvocation, const float *,
                    offsetof(GroupedVerifierGDNInvocation, conv_state)>();
                auto *csnap_p = phaseKernargField<
                    GroupedVerifierGDNInvocation, float *,
                    offsetof(GroupedVerifierGDNInvocation, conv_snapshots)>();
                auto *rin_p = phaseKernargField<
                    GroupedVerifierGDNInvocation, float *,
                    offsetof(GroupedVerifierGDNInvocation, gdn_recurrence_in)>();
                const int snap_stride = phaseKernargField<
                    GroupedVerifierGDNInvocation, int,
                    offsetof(GroupedVerifierGDNInvocation, conv_snapshot_stride)>();
                const int c = p1_c0 + lane;
                const uint4 w4 = fast_cb::loadG4<false>(cw_p + static_cast<std::size_t>(c) * 4u);
                const float bias = cb_p ? __uint_as_float(fast_cb::loadG32<false>(cb_p + c)) : 0.0f;
                const float *init = cs_p + static_cast<std::size_t>(c) * 3u;
                float h0 = __uint_as_float(fast_cb::loadG32<false>(init + 0));
                float h1 = __uint_as_float(fast_cb::loadG32<false>(init + 1));
                float h2 = __uint_as_float(fast_cb::loadG32<false>(init + 2));
                const float w0 = __uint_as_float(w4.x), w1 = __uint_as_float(w4.y);
                const float w2 = __uint_as_float(w4.z), w3 = __uint_as_float(w4.w);
#pragma unroll 1
                for (int row = 0; row < live; ++row)
                {
                    const float x = shared.p4.p1_run[row * 64 + lane];
                    const std::size_t roff = static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                                             static_cast<std::size_t>(c);
                    float csum = 0.0f;
                    csum += h0 * w0;
                    csum += h1 * w1;
                    csum += h2 * w2;
                    csum += x * w3;
                    if (cb_p)
                        csum += bias;
                    rin_p[roff] = csum / (1.0f + expf(-csum));
                    float *snap = csnap_p +
                                  static_cast<std::size_t>(row) * static_cast<std::size_t>(snap_stride) +
                                  static_cast<std::size_t>(c) * 3u;
                    snap[0] = h1; snap[1] = h2; snap[2] = x;
                    h0 = h1; h1 = h2; h2 = x;
                }
                for (int row = live; row < cap; ++row)
                {
                    rin_p[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                          static_cast<std::size_t>(c)] = 0.0f;
                }
            }
            else if (wave >= 1 && wave < 8)
            {
                const int total_ab = live * (Nv << 1); // <= 16 * 24 = 384 <= 7 * 60 = 420
                const int ti = (wave - 1) * kGrid + bid;
                if (ti < total_ab)
                {
                    auto *a_p = phaseKernargField<
                        GroupedVerifierGDNInvocation, float *,
                        offsetof(GroupedVerifierGDNInvocation, a_out)>();
                    auto *b_p = phaseKernargField<
                        GroupedVerifierGDNInvocation, float *,
                        offsetof(GroupedVerifierGDNInvocation, b_out)>();
                    const int row = ti / (Nv << 1);
                    const int c_ab = ti - row * (Nv << 1);
                    const bool is_a = (c_ab < Nv);
                    const int col = is_a ? c_ab : (c_ab - Nv);
                    const auto &w_op = is_a ? inv.w_a : inv.w_b;
                    if constexpr (ABMode == GDNFastABMode::Q8_0)
                    {
                        gdn1024QuantisedQ8ABWave64(
                            w_op, row, col, lane, H, Nv,
                            reinterpret_cast<const int4 *>(hc_sc.mixed_q8) + static_cast<std::size_t>(row) * 160u,
                            hc_sc.mixed_meta + static_cast<std::size_t>(row) * 80u,
                            is_a ? a_p : b_p);
                    }
                    else
                    {
                        const float *x_g = fast_cb::uniformPtr(
                            inv.hc.mixed_out + static_cast<std::size_t>(row) * 2560u);
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        if constexpr (ABMode == GDNFastABMode::FP16)
                        {
                            const auto *w_h = fast_cb::uniformPtr(
                                static_cast<const std::uint16_t *>(w_op.floating_weights) +
                                static_cast<std::size_t>(col) * 2560u);
                            const bool rne_act = w_op.fp16_rne_activation;
#pragma unroll 1
                            for (int base = 0; base < 2560; base += 256)
                            {
                                float x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane));
                                float x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64));
                                float x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128));
                                float x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192));
                                std::uint16_t w0 = fast_cb::loadG16<false>(w_h + base + lane);
                                std::uint16_t w1 = fast_cb::loadG16<false>(w_h + base + lane + 64);
                                std::uint16_t w2 = fast_cb::loadG16<false>(w_h + base + lane + 128);
                                std::uint16_t w3 = fast_cb::loadG16<false>(w_h + base + lane + 192);
                                if (rne_act)
                                {
                                    s0 += __half2float(__float2half_rn(x0)) * __half2float(__ushort_as_half(w0));
                                    s1 += __half2float(__float2half_rn(x1)) * __half2float(__ushort_as_half(w1));
                                    s2 += __half2float(__float2half_rn(x2)) * __half2float(__ushort_as_half(w2));
                                    s3 += __half2float(__float2half_rn(x3)) * __half2float(__ushort_as_half(w3));
                                }
                                else
                                {
                                    s0 = fmaf(x0, __half2float(__ushort_as_half(w0)), s0);
                                    s1 = fmaf(x1, __half2float(__ushort_as_half(w1)), s1);
                                    s2 = fmaf(x2, __half2float(__ushort_as_half(w2)), s2);
                                    s3 = fmaf(x3, __half2float(__ushort_as_half(w3)), s3);
                                }
                            }
                        }
                        else
                        {
                            const float *w_g = fast_cb::uniformPtr(
                                static_cast<const float *>(w_op.floating_weights) +
                                static_cast<std::size_t>(col) * 2560u);
#pragma unroll 1
                            for (int base = 0; base < 2560; base += 256)
                            {
                                float x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane));
                                float x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64));
                                float x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128));
                                float x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192));
                                float w0 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane));
                                float w1 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 64));
                                float w2 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 128));
                                float w3 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 192));
                                asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3),
                                                  "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3));
                                s0 += x0 * w0;
                                s1 += x1 * w1;
                                s2 += x2 * w2;
                                s3 += x3 * w3;
                            }
                        }
                        float val = (s0 + s2) + (s1 + s3);
#pragma unroll
                        for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                        {
                            const float partner = __shfl_down(val, stride, 64);
                            if (static_cast<unsigned>(lane) < stride)
                                val += partner;
                        }
                        if (lane == 0)
                        {
                            float *dst = is_a ? a_p : b_p;
                            dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nv) +
                                static_cast<std::size_t>(col)] = val;
                        }
                    }
                }
            }
            else if (wave >= 8)
            {
#pragma unroll 1
                for (int z_task = wave - 8; z_task < 16; z_task += 8)
                    runZ2Task(z_task, 40);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (wave < live && lane < tnc)
            {
                auto *z_p = phaseKernargField<
                    GroupedVerifierGDNInvocation, float *,
                    offsetof(GroupedVerifierGDNInvocation, z_out)>();
                const float *fp = shared.p4.fold + wave * 40 + lane;
                float sum = shared.p4.z2_run[wave * 5 + lane];
#pragma unroll
                for (int pi = 0; pi < 8; pi += 4)
                {
                    float fv0 = fp[(pi + 0) * 5], fv1 = fp[(pi + 1) * 5];
                    float fv2 = fp[(pi + 2) * 5], fv3 = fp[(pi + 3) * 5];
                    asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                    sum = device_fp32_contract::add(sum, fv0);
                    sum = device_fp32_contract::add(sum, fv1);
                    sum = device_fp32_contract::add(sum, fv2);
                    sum = device_fp32_contract::add(sum, fv3);
                }
                z_p[static_cast<std::size_t>(wave) * static_cast<std::size_t>(Nz) +
                    static_cast<std::size_t>(tc0 + lane)] = sum;
            }
        }
        gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, true);

        // Phase 6a: 60-CTA Rec16 with single-barrier InitQK (rows 0..7) + hidden InitQK (rows 8..15 on waves 8..11)
        //           + hidden cp0 NT streaming (waves 12..15) + 1-cycle DPP row_shr:4 quarter fold (waves 0..6)
        {
            const std::uint32_t head_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.headStrideFloats());
            const std::uint32_t cp_offset_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointOffsetFloats());
            const std::uint32_t cp_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointStrideFloats());
            const std::uint32_t rec_offset_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordsOffsetFloats());
            const std::uint32_t rec_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordStrideFloats());
            const gdn::GDNDenseRetentionProgram ret_prog = inv.compact_transaction.geometry.retentionProgram();
            const int tx_rows_cap = inv.compact_transaction.geometry.rowsPerRequest();
            const bool full_snapshots = gdn1024IsFullSnapshotRetention(ret_prog, live, tx_rows_cap);
            const bool retain_rec = !full_snapshots;
            constexpr int key_span = Nk << 7;
            constexpr int cph = 5;
            const int group_lane = tid & 15;
            const int local_vi = tid >> 4;
            const int key_begin = group_lane << 3;
            const int segment = group_lane & 3;
            const int quarter = group_lane >> 2;
            const int h = bid / cph;
            const int chunk = bid - h * cph;
            const int vi_begin = (chunk * 128) / cph;
            const int vi_end = ((chunk + 1) * 128) / cph;
            const int vi_cnt = vi_end - vi_begin; // 25 or 26
            const bool rec_active = (local_vi < vi_cnt);
            const int vi = vi_begin + (rec_active ? local_vi : 0);
            int src_h = (h + inv.global_v_offset) % Nk;
            if (src_h < 0) src_h += Nk;
            float *compact_head = inv.compact_transaction.storage +
                                  static_cast<std::size_t>(h) * static_cast<std::size_t>(head_stride_f);
            const std::size_t vi_coal0 = static_cast<std::size_t>(vi) * 128u + static_cast<std::size_t>(group_lane << 2);
            const std::size_t vi_coal1 = vi_coal0 + 64u;

            auto stageQKRow = [&](int row) __attribute__((always_inline)) {
                const float *raw_row = inv.gdn_recurrence_in +
                                       static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq);
                const std::size_t src_off = static_cast<std::size_t>(src_h) * 128u + static_cast<std::size_t>(lane);
                const float q0 = __uint_as_float(fast_cb::loadG32<false>(raw_row + src_off));
                const float q1 = __uint_as_float(fast_cb::loadG32<false>(raw_row + src_off + 64u));
                const float k0 = __uint_as_float(fast_cb::loadG32<false>(raw_row + static_cast<std::size_t>(key_span) + src_off));
                const float k1 = __uint_as_float(fast_cb::loadG32<false>(raw_row + static_cast<std::size_t>(key_span) + src_off + 64u));
                if (lane < vi_cnt)
                {
                    shared.rec.v_rows[row][lane] = __uint_as_float(fast_cb::loadG32<false>(
                        raw_row + static_cast<std::size_t>(2 * key_span) +
                        static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi_begin + lane)));
                }
                float q_inv = rsqrtf(128.0f);
                float k_inv = 1.0f;
                if (inv.use_qk_l2norm)
                {
#pragma clang fp contract(off)
                    float qs0 = q0 * q0, qs1 = q1 * q1;
                    float ks0 = k0 * k0, ks1 = k1 * k1;
                    qs0 += __shfl_xor(qs0, 32); qs1 += __shfl_xor(qs1, 32);
                    ks0 += __shfl_xor(ks0, 32); ks1 += __shfl_xor(ks1, 32);
                    qs0 += swizzleXorFloat1024<16>(qs0); qs1 += swizzleXorFloat1024<16>(qs1);
                    ks0 += swizzleXorFloat1024<16>(ks0); ks1 += swizzleXorFloat1024<16>(ks1);
                    qs0 += swizzleXorFloat1024<8>(qs0);  qs1 += swizzleXorFloat1024<8>(qs1);
                    ks0 += swizzleXorFloat1024<8>(ks0);  ks1 += swizzleXorFloat1024<8>(ks1);
                    qs0 += swizzleXorFloat1024<4>(qs0);  qs1 += swizzleXorFloat1024<4>(qs1);
                    ks0 += swizzleXorFloat1024<4>(ks0);  ks1 += swizzleXorFloat1024<4>(ks1);
                    qs0 += swizzleXorFloat1024<2>(qs0);  qs1 += swizzleXorFloat1024<2>(qs1);
                    ks0 += swizzleXorFloat1024<2>(ks0);  ks1 += swizzleXorFloat1024<2>(ks1);
                    qs0 += swizzleXorFloat1024<1>(qs0);  qs1 += swizzleXorFloat1024<1>(qs1);
                    ks0 += swizzleXorFloat1024<1>(ks0);  ks1 += swizzleXorFloat1024<1>(ks1);
                    q_inv = rsqrtf(128.0f) / sqrtf((qs0 + qs1) + 1e-6f);
                    k_inv = 1.0f / sqrtf((ks0 + ks1) + 1e-6f);
                }
                shared.rec.q_rows[row][lane] = q0 * q_inv;
                shared.rec.q_rows[row][lane + 64] = q1 * q_inv;
                const float kn0 = inv.use_qk_l2norm ? (k0 * k_inv) : k0;
                const float kn1 = inv.use_qk_l2norm ? (k1 * k_inv) : k1;
                shared.rec.k_rows[row][lane] = kn0;
                shared.rec.k_rows[row][lane + 64] = kn1;
                if (retain_rec && ((row % cph) == chunk))
                {
                    float *record_ptr = compact_head + rec_offset_f +
                                        static_cast<std::size_t>(row) * static_cast<std::size_t>(rec_stride_f);
                    record_ptr[lane] = kn0;
                    record_ptr[lane + 64] = kn1;
                }
            };

            if (wave < 8 && wave < live)
            {
                stageQKRow(wave);
            }
            else if (wave >= 8)
            {
                const int t512 = ((wave - 8) << 6) | lane;
                const int n_f4 = vi_cnt * 32;
                const auto r_init = fast_cb::makeSlcBufferRsrc(
                    inv.compact_transaction.initial_state +
                    static_cast<std::size_t>(h) * (128u * 128u) +
                    static_cast<std::size_t>(vi_begin) * 128u);
                float a_raw = 0.0f, b_raw = 0.0f, dt_h_v = 0.0f, alog_h_v = 0.0f;
                const bool do_ab = (wave == 8 && lane < live);
                if (do_ab)
                {
                    dt_h_v = __uint_as_float(fast_cb::loadG32<false>(inv.dt_bias + h));
                    alog_h_v = __uint_as_float(fast_cb::loadG32<false>(inv.A_log + h));
                    a_raw = __uint_as_float(fast_cb::loadG32<false>(
                        inv.a_out + static_cast<std::size_t>(lane) * static_cast<std::size_t>(Nv) + static_cast<std::size_t>(h)));
                    b_raw = __uint_as_float(fast_cb::loadG32<false>(
                        inv.b_out + static_cast<std::size_t>(lane) * static_cast<std::size_t>(Nv) + static_cast<std::size_t>(h)));
                }
                const uint4 u0 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512) << 4u);
                uint4 u1{};
                const bool has1 = (t512 + 512 < n_f4);
                if (has1)
                    u1 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512 + 512) << 4u);
                if (do_ab)
                {
                    const float x = a_raw + dt_h_v;
                    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                    const float dec = expf(alog_h_v * sp);
                    shared.rec.decay[lane] = dec;
                    shared.rec.beta[lane] = 1.0f / (1.0f + expf(-b_raw));
                    if (retain_rec && ((lane % cph) == chunk))
                    {
                        float *record_ptr = compact_head + rec_offset_f +
                                            static_cast<std::size_t>(lane) * static_cast<std::size_t>(rec_stride_f);
                        record_ptr[inv.compact_transaction.geometry.recordDecayOffsetFloats()] = dec;
                    }
                }
                auto *slab4 = reinterpret_cast<uint4 *>(shared.rec.cp_slab[0]);
                slab4[t512] = u0;
                if (has1)
                    slab4[t512 + 512] = u1;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            float state[8];
            if (rec_active)
            {
                const float4 *srow = reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi]);
                const float4 r0 = srow[group_lane << 1];
                const float4 r1 = srow[(group_lane << 1) | 1];
                state[0] = r0.x; state[1] = r0.y; state[2] = r0.z; state[3] = r0.w;
                state[4] = r1.x; state[5] = r1.y; state[6] = r1.z; state[7] = r1.w;
            }

            std::uint32_t suppressed_cp_mask = 0u;
            const std::size_t out_base_off = static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi);
            auto runRecRange = [&](int r_start, int r_end) __attribute__((always_inline)) {
#pragma unroll 1
                for (int row = r_start; row < r_end; ++row)
                {
                    const unsigned completed = static_cast<unsigned>(row + 1);
                    const bool is_leaf = (row == live - 1);
                    const bool is_cp_row = ((completed % gdn::GDNDenseCompactGeometry::checkpoint_interval) == 0u);
                    bool write_cp = false;
                    if (retain_rec && is_cp_row && is_leaf)
                    {
                        suppressed_cp_mask |= (1u << (completed / gdn::GDNDenseCompactGeometry::checkpoint_interval));
                        write_cp = false;
                    }
                    else
                    {
                        write_cp = full_snapshots || is_cp_row;
                    }
                    if (rec_active)
                    {
                        const float decay = shared.rec.decay[row];
                        const float beta = shared.rec.beta[row];
                        const float4 k4_0 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin);
                        const float4 k4_1 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin + 4);
                        const float v_val = shared.rec.v_rows[row][local_vi];
                        {
#pragma clang fp contract(off)
                            state[0] = state[0] * decay; state[1] = state[1] * decay;
                            state[2] = state[2] * decay; state[3] = state[3] * decay;
                            state[4] = state[4] * decay; state[5] = state[5] * decay;
                            state[6] = state[6] * decay; state[7] = state[7] * decay;
                        }
                        const float kv_15 = gdn1024OrderedQuarterFold16Lane15Dpp(
                            gdn1024OrderedQuarterDot8(state, k4_0, k4_1, segment, quarter));
                        const float d15 = (v_val - kv_15) * beta;
                        if (retain_rec && group_lane == 15)
                        {
                            float *record_ptr = compact_head + rec_offset_f +
                                                static_cast<std::size_t>(row) * static_cast<std::size_t>(rec_stride_f);
                            record_ptr[inv.compact_transaction.geometry.recordCorrectionOffsetFloats() +
                                       static_cast<std::size_t>(vi)] = d15;
                        }
                        const float delta = __uint_as_float(
                            __builtin_amdgcn_ds_swizzle(__float_as_uint(d15), (15 << 5) | 0x10));
                        const float4 q4_0 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[row] + key_begin);
                        const float4 q4_1 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[row] + key_begin + 4);
                        {
#pragma clang fp contract(off)
                            state[0] = fmaf(delta, k4_0.x, state[0]); state[1] = fmaf(delta, k4_0.y, state[1]);
                            state[2] = fmaf(delta, k4_0.z, state[2]); state[3] = fmaf(delta, k4_0.w, state[3]);
                            state[4] = fmaf(delta, k4_1.x, state[4]); state[5] = fmaf(delta, k4_1.y, state[5]);
                            state[6] = fmaf(delta, k4_1.z, state[6]); state[7] = fmaf(delta, k4_1.w, state[7]);
                        }
                        const float out_15 = gdn1024OrderedQuarterFold16Lane15Dpp(
                            gdn1024OrderedQuarterDot8(state, q4_0, q4_1, segment, quarter));
                        if (group_lane == 15)
                            inv.attn_output[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nz) + out_base_off] = out_15;
                        if (write_cp)
                        {
                            const std::size_t cp_slot = full_snapshots
                                ? static_cast<std::size_t>(completed)
                                : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                            float4 *srow = reinterpret_cast<float4 *>(shared.rec.cp_slab[26 + local_vi]);
                            srow[group_lane << 1] = make_float4(state[0], state[1], state[2], state[3]);
                            srow[(group_lane << 1) | 1] = make_float4(state[4], state[5], state[6], state[7]);
                            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            float *cp_base = compact_head + cp_offset_f +
                                             cp_slot * static_cast<std::size_t>(cp_stride_f);
                            fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp_base + vi_coal0), srow[group_lane]);
                            fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp_base + vi_coal1), srow[16 + group_lane]);
                        }
                    }
                }
            };

            // Hide rows 8..15 InitQK (waves 8..11) + cp0 NT stream (waves 12..15) inside Rec rows 0..7 (waves 0..6);
            // single loop body keeps only one inlined copy of runRecRange for compact L1I footprint.
            const int r_mid = (live < 8) ? live : 8;
#pragma unroll 1
            for (int seg = 0; seg < 2; ++seg)
            {
                if (wave < 7)
                {
                    runRecRange((seg == 0) ? 0 : 8, (seg == 0) ? r_mid : live);
                }
                else if (seg == 0 && wave >= 8 && wave < 12)
                {
                    const int w4 = wave - 8;
                    if (8 + w4 < live) stageQKRow(8 + w4);
                    if (12 + w4 < live) stageQKRow(12 + w4);
                }
                else if (seg == 0 && wave >= 12)
                {
                    const int t256 = ((wave - 12) << 6) | lane;
                    const int n_f4 = vi_cnt * 32;
                    float4 *dst_cp0 = reinterpret_cast<float4 *>(
                        compact_head + cp_offset_f + static_cast<std::size_t>(vi_begin) * 128u);
                    const float4 *src_lds = reinterpret_cast<const float4 *>(shared.rec.cp_slab[0]);
                    for (int i = t256; i < n_f4; i += 256)
                        fast_cb::storeG4NT(dst_cp0 + i, src_lds[i]);
                }
                if (seg == 0)
                {
                    if (live <= 8)
                        break;
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }

            if (chunk == 0 && tid == 0)
            {
                gdn1024WriteCompactHeader(
                    inv.compact_transaction.storage, head_stride_f, inv.compact_transaction.encoding,
                    ret_prog, tx_rows_cap, inv.compact_transaction.generation,
                    inv.compact_transaction.layout, inv.compact_transaction.arithmetic,
                    h, static_cast<unsigned>(live), static_cast<unsigned>(live), suppressed_cp_mask);
            }
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, wave < 7);
        }

        // Phase 6b: All-60-CTA 2-Wave-per-Head GatedRMSNorm + SingleQ8 (<= 4 heads/CTA on waves 0..7, 1 pass!)
        const std::size_t m_cap = static_cast<std::size_t>(cap);
        auto *raw_scratch = static_cast<std::uint8_t *>(inv.scratch);
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        auto *gdn_out_meta = reinterpret_cast<float2 *>(
            raw_scratch + tail_off + align64(m_cap * static_cast<std::size_t>(Nz) * sizeof(std::int8_t)));
        {
            const int total_heads = live * Nv; // <= 192 <= 240 (4 * 60)
            const int hslot = wave & 3;        // 0..3 -> hslot * 60 + bid
            const int half = wave >> 2;        // 0 -> elems 0..63, 1 -> elems 64..127
            const int task = hslot * kGrid + bid;
            const bool norm_wrote = (wave < 8) && (task < total_heads);
            const int elem_l = (half << 6) | lane;
            std::size_t head_off = 0u;
            float v_val = 0.0f, g_raw = 0.0f, gv = 0.0f;
            if (norm_wrote)
            {
                const int row = task / Nv;
                const int h = task - row * Nv;
                head_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(Nz) +
                           static_cast<std::size_t>(h) * 128u;
                v_val = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(elem_l)));
                gv = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(elem_l)));
                g_raw = __uint_as_float(fast_cb::loadG32<false>(inv.ssm_norm_gamma + elem_l));
                float sq = device_fp32_contract::multiply(v_val, v_val);
                sq = device_fp32_contract::add(sq, __shfl_xor(sq, 32));
                sq = device_fp32_contract::add(sq, swizzleXorFloat1024<16>(sq));
                sq = device_fp32_contract::add(sq, swizzleXorFloat1024<8>(sq));
                sq = device_fp32_contract::add(sq, swizzleXorFloat1024<4>(sq));
                sq = device_fp32_contract::add(sq, swizzleXorFloat1024<2>(sq));
                sq = device_fp32_contract::add(sq, swizzleXorFloat1024<1>(sq));
                if (lane == 0)
                    shared.norm.sg_sq[hslot][half] = sq;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (norm_wrote)
            {
                const float total = shared.norm.sg_sq[hslot][0] + shared.norm.sg_sq[hslot][1];
                const float inv_rms = rsqrtf(device_fp32_contract::add(total * (1.0f / 128.0f), inv.ssm_norm_eps));
                const float g_eff = inv.ssm_norm_subtract_one ? (1.0f + g_raw) : g_raw;
                float ga = gv;
                if (inv.ssm_norm_activation != GatedNormActivation::Identity)
                {
                    const float num = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gv : 1.0f;
                    ga = num / (1.0f + expf(-gv));
                }
                const float out_v = ((v_val * inv_rms) * g_eff) * ga;
                const std::size_t eoff = head_off + static_cast<std::size_t>(elem_l);
                inv.attn_output[eoff] = out_v;
                gdn1024QuantizeBlock32Fast<(OutCB != 19 && OutCB != 8)>(out_v, gdn_out_q8, gdn_out_meta, eoff, eoff >> 5);
            }
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, norm_wrote);
        }

        // Phase 7: Single-shot 16-row LDS stage (30.7 KB) + 1.00x-HBM2 L1D-coalesced K-half ssm_out [2560, 1536]
        {
            const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            const int my_cols = c1 - c0; // 42 or 43 (<= 44)
            const bool col_valid = (lane < my_cols);
            const int q8_u4 = (live * Nz) >> 4;   // <= 1536 (1..2 uint4/thread)
            const int meta_u2 = live * 48;        // <= 768 <= 1024 (1 uint2/thread)
            const auto *sq = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(gdn_out_q8));
            const auto *sm = reinterpret_cast<const uint2 *>(fast_cb::uniformPtr(gdn_out_meta));
            uint4 v0{}, v1{};
            uint2 vm{};
            if (tid < q8_u4) v0 = fast_cb::loadG4<false>(sq + tid);
            if (tid + 1024 < q8_u4) v1 = fast_cb::loadG4<false>(sq + tid + 1024);
            if (tid < meta_u2) vm = fast_cb::loadG2<false>(sm + tid);
            if constexpr (OutCB == 8)
            {
                if (tid < 256)
                {
                    const std::uint32_t b = static_cast<std::uint32_t>(tid);
                    auto map2 = [](std::uint32_t q) -> std::uint32_t {
                        return ((q & 2u) ? 0x00u : 0xE0u) | ((q & 1u) << 4u);
                    };
                    shared.p7.qh_lut[tid] = map2(b & 3u) |
                                            (map2((b >> 2u) & 3u) << 8u) |
                                            (map2((b >> 4u) & 3u) << 16u) |
                                            (map2((b >> 6u) & 3u) << 24u);
                }
            }
            if (tid < q8_u4) reinterpret_cast<uint4 *>(shared.p7.q8)[tid] = v0;
            if (tid + 1024 < q8_u4) reinterpret_cast<uint4 *>(shared.p7.q8)[tid + 1024] = v1;
            if (tid < meta_u2) reinterpret_cast<uint2 *>(shared.p7.meta)[tid] = vm;

            const int p_local = __builtin_amdgcn_readfirstlane(wave >> 1);
            const int r_half = __builtin_amdgcn_readfirstlane(wave & 1);
            const int r_base = r_half << 3;
            const int r_cnt_half = (live > r_base) ? ((live - r_base < 8) ? (live - r_base) : 8) : 0;
#pragma unroll 1
            for (int p_half = 0; p_half < 2; ++p_half)
            {
                int lane_7 = lane;
                asm volatile("" : "+v"(lane_7));
                const bool cv7 = (lane_7 < my_cols);
                const auto up_out = fast_cb::hoistUniformPlanes(inv.w_out.quantised, static_cast<std::uint32_t>(H));
                const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + (cv7 ? lane_7 : 0));
                const auto *rq8 = reinterpret_cast<const int4 *>(shared.p7.q8) + r_base * (48 * 2);
                const float2 *rmt = shared.p7.meta + r_base * 48;
                const int b0 = (p_half * 8 + p_local) * 3;
                gdn1024FastBlocksL1D<OutCB, 3, 48, 44, true>(
                    up_out, b0, b0, col_u, cv7, r_base, r_cnt_half, p_local, lane_7,
                    rq8, rmt, shared.p7.qh_lut, shared.p7.fold);
                if (wave < live && cv7)
                {
                    const float *fp = shared.p7.fold + wave * (8 * 44) + lane_7;
                    float sum = (p_half == 0) ? 0.0f : shared.p7.p7_run[wave * 44 + lane_7];
#pragma unroll
                    for (int pi = 0; pi < 8; pi += 4)
                    {
                        float fv0 = fp[(pi + 0) * 44], fv1 = fp[(pi + 1) * 44];
                        float fv2 = fp[(pi + 2) * 44], fv3 = fp[(pi + 3) * 44];
                        asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                        sum = device_fp32_contract::add(sum, fv0);
                        sum = device_fp32_contract::add(sum, fv1);
                        sum = device_fp32_contract::add(sum, fv2);
                        sum = device_fp32_contract::add(sum, fv3);
                    }
                    shared.p7.p7_run[wave * 44 + lane_7] = sum;
                }
            }
            if (wave < live && col_valid)
            {
                auto *proj_p = phaseKernargField<
                    GroupedVerifierGDNInvocation, float *,
                    offsetof(GroupedVerifierGDNInvocation, attn_proj_out)>();
                proj_p[static_cast<std::size_t>(wave) * static_cast<std::size_t>(H) +
                       static_cast<std::size_t>(c0 + lane)] = shared.p7.p7_run[wave * 44 + lane];
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

} // namespace llaminar2::rocm::grouped_verifier_gdn::detail
