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
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDNQSAScalarK.cuh"
#include "kernels/rocm/qwen4exp/ROCmInlinePeerPushP4Small.cuh"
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

    /**
     * @brief Exact ordered 128-element quarter dot + ascending 0..3 quarter fold delivered at `gl == 7`
     *        for `8 lanes/vi` (`state[16]`, 2 segments/quarter, 4 waves/CTA = 1.0 wave/SIMD on MI50).
     *
     * Segment 0 (`gl & 1 == 0`) accumulates quarter elements `0..15` from `0.0f`, broadcasts via 1-cycle
     * DPP `quad_perm [0,0,2,2]` (`0xA0`) to segment 1 (`gl & 1 == 1`), which continues `16..31`. The 4
     * quarter sums at `gl = 1, 3, 5, 7` fold in exact ascending order via 3x DPP `row_shr:2` (`0x112`)
     * within each 8-lane `local_vi` group (lanes `0..7` and `8..15` of each 16-lane DPP row never cross).
     * Bit-identical (0-ULP, preserving IEEE `-0.0f`) to `gdn1024OrderedQuarterDot8` + `Fold16Lane15Dpp`.
     */
    __device__ __forceinline__ float gdn1024OrderedQuarterDot16Lane7Dpp(
        const float (&state)[16],
        const float4 (&vv)[4],
        int seg) noexcept
    {
#pragma clang fp contract(off)
        float a0 = 0.0f;
        if (seg == 0)
        {
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                a0 = fmaf(state[i * 4 + 0], vv[i].x, a0);
                a0 = fmaf(state[i * 4 + 1], vv[i].y, a0);
                a0 = fmaf(state[i * 4 + 2], vv[i].z, a0);
                a0 = fmaf(state[i * 4 + 3], vv[i].w, a0);
            }
        }
        float a1 = __uint_as_float(static_cast<unsigned>(
            __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(a0)), 0xA0, 0xF, 0xF, true)));
        if (seg == 1)
        {
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                a1 = fmaf(state[i * 4 + 0], vv[i].x, a1);
                a1 = fmaf(state[i * 4 + 1], vv[i].y, a1);
                a1 = fmaf(state[i * 4 + 2], vv[i].z, a1);
                a1 = fmaf(state[i * 4 + 3], vv[i].w, a1);
            }
        }
        const auto shr2 = [](float v) __attribute__((always_inline)) -> float {
            return __uint_as_float(static_cast<unsigned>(
                __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(v)), 0x112, 0xF, 0xF, true)));
        };
        const float t0 = shr2(a1);
        float zero = 0.0f;
        __asm__ volatile("" : "+v"(zero));
        float acc = (zero + t0) + a1; // gl=3: (0.0f + q0) + q1
        acc = shr2(acc) + a1;         // gl=5: ((0.0f + q0) + q1) + q2
        acc = shr2(acc) + a1;         // gl=7: (((0.0f + q0) + q1) + q2) + q3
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

    /**
     * @brief Exact 0-bit-identical GFX9 wave64 `Q8_0` `a_out`/`b_out` projection reading transposed
     *        `q8_T[B][kM][32B]` and `sc_T[B][kM]` directly from L2-hot global scratch (zero LDS).
     */
    template <int kM>
    __device__ __forceinline__ void gdn1024QuantisedQ8ABWave64Transposed(
        const VerifierMatrixOperand &w_op,
        int row,
        int col,
        int lane,
        int hidden,
        int n_cols,
        const std::int8_t *q8_T,
        const float *sc_T,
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
        const auto rq8 = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(q8_T));
        const auto rsc = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(sc_T));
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
                    const std::uint32_t t_idx = static_cast<std::uint32_t>(b * kM + row);
                    const uint4 x0 = fast_cb::loadBufL1D4(rq8, t_idx << 5u);
                    const uint4 x1 = fast_cb::loadBufL1D4(rq8, (t_idx << 5u) | 16u);
                    const float as = __uint_as_float(fast_cb::loadBufL1D32(rsc, t_idx << 2u));
                    int dlo = rocm_integer_contract::signedDot4(static_cast<int>(x0.x), static_cast<int>(w0.x), 0);
                    int dhi = rocm_integer_contract::signedDot4(static_cast<int>(x1.x), static_cast<int>(w1.x), 0);
                    dlo = rocm_integer_contract::signedDot4(static_cast<int>(x0.y), static_cast<int>(w0.y), dlo);
                    dhi = rocm_integer_contract::signedDot4(static_cast<int>(x1.y), static_cast<int>(w1.y), dhi);
                    dlo = rocm_integer_contract::signedDot4(static_cast<int>(x0.z), static_cast<int>(w0.z), dlo);
                    dhi = rocm_integer_contract::signedDot4(static_cast<int>(x1.z), static_cast<int>(w1.z), dhi);
                    dlo = rocm_integer_contract::signedDot4(static_cast<int>(x0.w), static_cast<int>(w0.w), dlo);
                    dhi = rocm_integer_contract::signedDot4(static_cast<int>(x1.w), static_cast<int>(w1.w), dhi);
                    part = device_fp32_contract::add(
                        part, device_native_quantised_contract::singleScaleBlock(
                                  dlo + dhi, __half2float(__ushort_as_half(sv)), as));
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
        auto *words = reinterpret_cast<float __attribute__((address_space(1))) *>(
                          reinterpret_cast<std::uintptr_t>(storage)) +
                      static_cast<std::size_t>(head_idx) * head_stride_floats;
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
            if (tid == 0 && inv.compact_transaction.storage != nullptr)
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
                            const bool conv_in_place = (inv.conv_snapshots == nullptr);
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
                                if (!conv_in_place)
                                {
                                    float *snap = inv.conv_snapshots +
                                                  static_cast<std::size_t>(row) * static_cast<std::size_t>(inv.conv_snapshot_stride) +
                                                  static_cast<std::size_t>(c) * 3u;
                                    snap[0] = h1;
                                    snap[1] = h2;
                                    snap[2] = x;
                                }
                                h0 = h1;
                                h1 = h2;
                                h2 = x;
                            }
                            if (conv_in_place && inv.conv_state_mut != nullptr)
                            {
                                inv.conv_state_mut[static_cast<std::size_t>(c) * 3u + 0u] = h0;
                                inv.conv_state_mut[static_cast<std::size_t>(c) * 3u + 1u] = h1;
                                inv.conv_state_mut[static_cast<std::size_t>(c) * 3u + 2u] = h2;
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
            const bool rec_in_place = (inv.compact_transaction.storage == nullptr);
            const std::uint32_t head_stride_f = rec_in_place ? 0u : static_cast<std::uint32_t>(inv.compact_transaction.geometry.headStrideFloats());
            const std::uint32_t cp_offset_f = rec_in_place ? 0u : static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointOffsetFloats());
            const std::uint32_t cp_stride_f = rec_in_place ? 0u : static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointStrideFloats());
            const std::uint32_t rec_offset_f = rec_in_place ? 0u : static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordsOffsetFloats());
            const std::uint32_t rec_stride_f = rec_in_place ? 0u : static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordStrideFloats());
            const gdn::GDNDenseRetentionProgram ret_prog = inv.compact_transaction.geometry.retentionProgram();
            const int tx_rows_cap = inv.compact_transaction.geometry.rowsPerRequest();
            const bool full_snapshots = !rec_in_place && gdn1024IsFullSnapshotRetention(ret_prog, live, tx_rows_cap);
            const bool retain_rec = !rec_in_place && !full_snapshots;
            const auto *tm = inv.tree_metadata;
            const bool is_tree = (!rec_in_place && tm != nullptr && tm->has_tree_metadata != 0u);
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
                const int h = __builtin_amdgcn_readfirstlane((cph == 5) ? (chunk_idx / 5) : (chunk_idx / cph));
                const int chunk = __builtin_amdgcn_readfirstlane(chunk_idx - h * cph);
                const int vi_begin = __builtin_amdgcn_readfirstlane((chunk * 128) / cph);
                const int vi_end = __builtin_amdgcn_readfirstlane(((chunk + 1) * 128) / cph);
                const int vi_cnt = __builtin_amdgcn_readfirstlane(vi_end - vi_begin); // <= 64 (16 lanes/vi <= 1024 threads!)
                const bool rec_active = (local_vi < vi_cnt);
                const int vi = vi_begin + (rec_active ? local_vi : 0);
                int src_h = h + inv.global_v_offset;
                src_h %= n_k;
                if (src_h < 0) src_h += n_k;

                float *compact_head = rec_in_place
                    ? nullptr
                    : (inv.compact_transaction.storage +
                       static_cast<std::size_t>(h) * static_cast<std::size_t>(head_stride_f));
                const int total_f4 = vi_cnt * 32; // 32 float4s (128 floats) per vi, 100% contiguous!

                // 100% zero-hole contiguous 1024B/wave `init_head` load + `cp0` NT store + LDS `cp_slab` stage!
                {
                    const float *init_head = (rec_in_place ? inv.rec_state_mut : inv.compact_transaction.initial_state) +
                                             static_cast<std::size_t>(h) * (128u * 128u) +
                                             static_cast<std::size_t>(vi_begin) * 128u;
                    auto *cp0_4 = rec_in_place
                        ? nullptr
                        : reinterpret_cast<float4 *>(
                              compact_head + cp_offset_f + static_cast<std::size_t>(vi_begin) * 128u);
                    auto *slab_4 = reinterpret_cast<float4 *>(shared.rec.cp_slab);
                    for (int i = tid; i < total_f4; i += kThreads1024)
                    {
                        const uint4 vu = fast_cb::loadG4<true>(init_head + static_cast<std::size_t>(i) * 4u);
                        const float4 vf = make_float4(
                            __uint_as_float(vu.x), __uint_as_float(vu.y),
                            __uint_as_float(vu.z), __uint_as_float(vu.w));
                        if (!rec_in_place)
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
                        if (!rec_in_place)
                        {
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

                if (rec_in_place)
                {
                    if (rec_active)
                    {
                        *reinterpret_cast<float4 *>(shared.rec.cp_slab[local_vi] + key_begin) =
                            make_float4(state[0], state[1], state[2], state[3]);
                        *reinterpret_cast<float4 *>(shared.rec.cp_slab[local_vi] + key_begin + 4) =
                            make_float4(state[4], state[5], state[6], state[7]);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    auto *rec_dst4 = reinterpret_cast<float4 *>(
                        inv.rec_state_mut + static_cast<std::size_t>(h) * (128u * 128u) +
                        static_cast<std::size_t>(vi_begin) * 128u);
                    const auto *slab_4 = reinterpret_cast<const float4 *>(shared.rec.cp_slab);
                    for (int i = tid; i < total_f4; i += kThreads1024)
                        fast_cb::storeG4NT(rec_dst4 + i, slab_4[i]);
                }
                else if (chunk == 0 && tid == 0)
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
        constexpr int kGrid = 56;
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
            constexpr int kGroups = 2 * kGrid;
            const int g_qkv = __builtin_amdgcn_readfirstlane((kGroups * n_qkv + (n_tot >> 1)) / n_tot);
            const int g_z = kGroups - g_qkv;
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

    /**
     * @brief L1I-compact, 0-spill, PRIV=0 MI50 canonical TP=4 Scalar-K$ GDN megakernel covering all 5 local mixes
     *        (`row_capacity == 8`, `live = 0..8`, `H = 2560`, `R = 320`, `n_k = 4`, `n_v = 12`,
     *        `n_qkv = 2560`, `n_z = 1536`, `kp = 16`, supporting `Q8_0`/`Q6_K`/`Q5_K` and `FP32`/`FP16`/`Q8_0` AB).
     *
     * Architecture (0-ULP serial-M1 identical across `live = 0..8` and all codebook/AB tuples):
     *   - Phases 1-3: `executeVerifierHCPrefix1024ScalarK<8, QkvCB == 7>` (zero-LDS part-aligned Scalar-K$ HC_Down,
     *     transposed `mixed_q8_T`, deferred FP32 injection hidden in Phase 6a idle waves `8..11`).
     *   - Phase 4 Pass 1: Zero-LDS-Act `scalarKProj64Exact<CB, 8, 5>` (`s_load_dwordx16` + `v_dot4 v,s,v,v`).
     *   - Phase 4 Pass 2: 3-way overlap (`ShortConv1d` wave 0 || `AB` waves 1..4 || transposed-act `Z2` waves 5..15).
     *   - Phase 6a..7: `Rec8` (with hidden `cp0` NT + FP32 injection), `GatedRMSNorm` + transposed SingleQ8, and
     *     zero-LDS-Act `scalarKProj64Exact<OutCB, 8, 3>` `ssm_out`.
     */
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /** @brief Phase-exclusive static LDS layout for `groupedVerifierGDNCompact8FastKernel` (60 KB, zero-bank-conflict Rec8). */
    union alignas(16) VerifierGDN8FastShared
    {
        float prefix[kPrefix1024LdsFloats]; // 61,440 B
        struct
        {
            alignas(16) float q_rows[8][160];   //  5,120 B (20-float stride/gl -> zero 4-way ds_read_b128 conflicts!)
            alignas(16) float k_rows[8][160];   //  5,120 B
            alignas(16) float v_rows[8][32];    //  1,024 B
            alignas(16) float cp_slab[67][128]; // 34,304 B ([0..31] init/cp0, [32..63] cp store, [64..66] deferred inj)
            float decay[8];                     //     32 B
            float beta[8];                      //     32 B
        } rec;
    };
    static_assert(sizeof(VerifierGDN8FastShared) <= 65536u, "VerifierGDN8FastShared exceeds 64 KB MI50 LDS");
#endif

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
        constexpr int kGrid = 56;
        constexpr int Nk = 4;
        constexpr int Nv = 12;
        constexpr int Nq = 2560;
        constexpr int Nz = 1536;
        __shared__ VerifierGDN8FastShared shared;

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
        // Scratch is padded to 8 rows in groupedVerifierGDNScratchBytes() for ExactRows [2..8]
        // so transposed Scalar-K$ mixed_q8/mixed_meta strides stay fixed at 8 while I/O buffers use `cap`.
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, 8, H, R, tail_off);
        std::uint32_t *bar_ptr = hc_sc.bar;
        unsigned barrier_phase = 0u;

        // Phases 1-3: Proven 2L/col Pipe=4 Compact8 HC Prefix (idle-CTA HC_Down preload, FP32 Injection deferred
        // to Phase 6a idle waves 8..11 -> 0 us!) + Transposed Phase-3c mixed_q8_T emitter + s_dcache_inv!
        executeVerifierHCPrefix1024Compact8<false, false, true, false>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);
        emitMixedQ8TransposedExact<8, QkvCB == 7>(inv.hc.mixed_out, hc_sc, live, barrier_phase);

        // Phase 4: Zero-LDS-Act Single-Pass Scalar-K$ Pass 1 (QKV + Z1)
        //          + Balanced Pass 2 (CTAs 0..27: Conv1d || AB; CTAs 28..59: 32-CTA Per-Wave LDS Z2 + Conv1d)
        {
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *s_fold = reinterpret_cast<float *>(lds_raw);                    // 8 * 16 * 64 = 32,768 B (Pass 1)
            auto *s_qh_lut = reinterpret_cast<std::uint32_t *>(lds_raw + 54272u); // 256 * 4     =  1,024 B (persists)
            auto *p1_run = reinterpret_cast<float *>(lds_raw + 56320u);           // 8 * 64      =  2,048 B (persists)
            const auto *mixed_sc_T = reinterpret_cast<const float *>(hc_sc.mixed_meta);
            const auto *mixed_sm_T = mixed_sc_T + 80u * 8u;

            const bool is_q = (bid < 40);
            const int p1_c0 = __builtin_amdgcn_readfirstlane(is_q ? (bid << 6) : ((bid - 40) << 6));
            const int p1_n = is_q ? Nq : Nz;
            const auto p1_up = fast_cb::hoistUniformPlanes(
                is_q ? inv.w_qkv.quantised : inv.w_z.quantised, static_cast<std::uint32_t>(p1_n));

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
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            auto storeP1 = [&](int row, int col, float val) __attribute__((always_inline)) {
                if (is_q)
                {
                    inv.qkv_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                                static_cast<std::size_t>(col)] = val;
                    p1_run[row * 64 + (col - p1_c0)] = val;
                }
                else
                {
                    inv.z_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nz) +
                              static_cast<std::size_t>(col)] = val;
                }
            };
            if constexpr (QkvCB == ZCB)
            {
                scalarKProj64Exact<QkvCB, 8, 5>(
                    p1_up, 0u, p1_c0, 64, live, hc_sc.mixed_q8, mixed_sc_T, mixed_sm_T, s_qh_lut, s_fold, storeP1);
            }
            else if (is_q)
            {
                scalarKProj64Exact<QkvCB, 8, 5>(
                    p1_up, static_cast<std::uint32_t>(Nq), p1_c0, 64, live,
                    hc_sc.mixed_q8, mixed_sc_T, mixed_sm_T, s_qh_lut, s_fold, storeP1);
            }
            else
            {
                scalarKProj64Exact<ZCB, 8, 5>(
                    p1_up, static_cast<std::uint32_t>(Nz), p1_c0, 64, live,
                    hc_sc.mixed_q8, mixed_sc_T, mixed_sm_T, s_qh_lut, s_fold, storeP1);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            // Row-parallel 0-ULP ShortConv1d (all input rows already resident in LDS `p1_run` -> zero cross-row dependency!).
            auto runConv1dRows = [&](int r_start, int r_stride, bool do_zero_tail) __attribute__((always_inline)) {
                const bool has_live_work = (r_start < live);
                const bool has_tail_work = do_zero_tail && (live < cap);
                if (!has_live_work && !has_tail_work)
                    return;
                const int c = p1_c0 + lane;
                if (has_live_work)
                {
                    const uint4 w4 = fast_cb::loadG4<false>(inv.conv_weight + static_cast<std::size_t>(c) * 4u);
                    const float bias = inv.conv_bias ? __uint_as_float(fast_cb::loadG32<false>(inv.conv_bias + c)) : 0.0f;
                    const float w0 = __uint_as_float(w4.x), w1 = __uint_as_float(w4.y);
                    const float w2 = __uint_as_float(w4.z), w3 = __uint_as_float(w4.w);
                    const float *init = inv.conv_state + static_cast<std::size_t>(c) * 3u;
                    const float i0 = (r_start < 1) ? __uint_as_float(fast_cb::loadG32<false>(init + 0)) : 0.0f;
                    const float i1 = (r_start < 2) ? __uint_as_float(fast_cb::loadG32<false>(init + 1)) : 0.0f;
                    const float i2 = (r_start < 3) ? __uint_as_float(fast_cb::loadG32<false>(init + 2)) : 0.0f;
#pragma unroll 1
                    for (int row = r_start; row < live; row += r_stride)
                    {
                        const float h0 = (row >= 3) ? p1_run[(row - 3) * 64 + lane]
                                                    : ((row == 0) ? i0 : ((row == 1) ? i1 : i2));
                        const float h1 = (row >= 2) ? p1_run[(row - 2) * 64 + lane] : ((row == 0) ? i1 : i2);
                        const float h2 = (row >= 1) ? p1_run[(row - 1) * 64 + lane] : i2;
                        const float x = p1_run[row * 64 + lane];
                        const std::size_t roff = static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                                                 static_cast<std::size_t>(c);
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
                    }
                }
                if (has_tail_work)
                {
                    for (int row = live; row < cap; ++row)
                    {
                        inv.gdn_recurrence_in[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                                              static_cast<std::size_t>(c)] = 0.0f;
                    }
                }
            };

            // Pass 2:
            //   - CTAs 0..23 (24 CTAs, all is_q): waves 1..8 (8*24 = 192 == 8*24 exact) run ALL w_a/w_b
            //     || waves 0 & 9..15 run 8-wave parallel ShortConv1d!
            //   - CTAs 24..55 (32 CTAs): ALL 16 waves run 64/64-lane per-wave LDS Z[1024..1279] then Z[1280..1535],
            //     and CTAs 24..39 run 1-row/wave parallel ShortConv1d on idle waves in the 2nd callback.
            if (bid < 24)
            {
                if (wave == 0 || wave >= 9)
                {
                    const int cslot = (wave == 0) ? 0 : (wave - 8);
                    runConv1dRows(cslot, 8, cslot == 0);
                }
                else
                {
                    const int total_ab = live * (Nv << 1); // <= 8 * 24 = 192 == 8 * 24
                    const int ti = (wave - 1) * 24 + bid;
                    if (ti < total_ab)
                    {
                        const int row = ti / (Nv << 1);
                        const int c_ab = ti - row * (Nv << 1);
                        const bool is_a = (c_ab < Nv);
                        const int col = is_a ? c_ab : (c_ab - Nv);
                        const auto &w_op = is_a ? inv.w_a : inv.w_b;
                        if constexpr (ABMode == GDNFastABMode::Q8_0)
                        {
                            gdn1024QuantisedQ8ABWave64Transposed<8>(
                                w_op, row, col, lane, H, Nv,
                                hc_sc.mixed_q8, mixed_sc_T,
                                is_a ? inv.a_out : inv.b_out);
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
                }
            }
            else
            {
                tailLDS32ProjExact<ZCB, 8, Nz>(
                    inv.w_z.quantised, 1024, bid - 24, live,
                    hc_sc.mixed_q8, mixed_sc_T, s_qh_lut, lds_raw, inv.z_out, [](int) {});
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                tailLDS32ProjExact<ZCB, 8, Nz>(
                    inv.w_z.quantised, 1280, bid - 24, live,
                    hc_sc.mixed_q8, mixed_sc_T, s_qh_lut, lds_raw, inv.z_out,
                    [&](int w) __attribute__((always_inline)) {
                        if (is_q)
                        {
                            const int slot = (w == 0) ? 0 : (w - 1); // 0..14 (<= 1 row/wave for live <= 8!)
                            runConv1dRows(slot, 15, slot == 0);
                        }
                    });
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
            constexpr int cph = 4;
            if (bid < Nv * cph)
            {
            const int gl = tid & 7;        // 0..7 within each 8-lane local_vi group
            const int seg = gl & 1;        // 0: elems 0..15 of quarter, 1: elems 16..31 of quarter
            const int local_vi = tid >> 3; // 0..31 -> waves 0..3 (4 waves = 1.0 wave/SIMD!)
            const int key_begin = gl << 4;
            const int qk_begin = gl * 20;  // 20-float bank-disjoint stride -> 0 bank conflicts on ds_read_b128!
            const int h = bid / cph;
            const int chunk = bid - h * cph;
            const int vi_begin = (chunk * 128) / cph;
            const int vi_end = ((chunk + 1) * 128) / cph;
            const int vi_cnt = vi_end - vi_begin; // 32 exact
            const bool rec_active = (local_vi < vi_cnt);
            const int vi = vi_begin + (rec_active ? local_vi : 0);
            int src_h = (h + inv.global_v_offset) % Nk;
            if (src_h < 0) src_h += Nk;

            float *compact_head = inv.compact_transaction.storage +
                                  static_cast<std::size_t>(h) * static_cast<std::size_t>(head_stride_f);
            const std::size_t vi_coal0 = static_cast<std::size_t>(vi) * 128u + static_cast<std::size_t>(gl << 2);

            // Single-barrier P6a InitQK:
            //   - waves 0..live-1: L2-hot 2-half single-wave64 exact QK L2-norm + v_rows + record_ptr
            //     (eliminates sg_q/sg_k LDS round-trip, Bar1, and cold initial_state vmcnt head-of-line stall).
            //   - waves 8..15: 256B coalesced initial_state loads -> cp_slab[0..vi_cnt-1]; wave 8 computes
            //     decay/beta for lane < live (L2-hot a_out/b_out issued before cold initial_state loads).
            if (tid == 0)
                reinterpret_cast<std::uint32_t *>(shared.rec.cp_slab[64] + 256)[0] = 0u;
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
                const int qk_idx0 = ((lane >> 4) * 20) + (lane & 15);
                shared.rec.q_rows[r_slot][qk_idx0] = q0 * q_inv;
                shared.rec.q_rows[r_slot][qk_idx0 + 80] = q1 * q_inv;
                const float kn0 = inv.use_qk_l2norm ? (k0 * k_inv) : k0;
                const float kn1 = inv.use_qk_l2norm ? (k1 * k_inv) : k1;
                shared.rec.k_rows[r_slot][qk_idx0] = kn0;
                shared.rec.k_rows[r_slot][qk_idx0 + 80] = kn1;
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

            float state[16];
            if (wave < 4 && rec_active)
            {
                const float4 *srow = reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi] + key_begin);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const float4 r4 = srow[i];
                    state[i * 4 + 0] = r4.x; state[i * 4 + 1] = r4.y;
                    state[i * 4 + 2] = r4.z; state[i * 4 + 3] = r4.w;
                }
            }

            // Concurrent idle-wave execution alongside Rec8 (waves 0..3):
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
                    auto ld4 = [&](int base,
                                   float &x0, float &x1, float &x2, float &x3,
                                   float &w0, float &w1, float &w2, float &w3) __attribute__((always_inline)) {
                        x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + 0 * 256 + t256));
                        w0 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + 0 * 256 + t256));
                        x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + 1 * 256 + t256));
                        w1 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + 1 * 256 + t256));
                        x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + 2 * 256 + t256));
                        w2 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + 2 * 256 + t256));
                        x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + 3 * 256 + t256));
                        w3 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + 3 * 256 + t256));
                    };
                    float partial = 0.0f;
                    float xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3;
                    float xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3;
                    ld4(0, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
#pragma unroll 1
                    for (int base = 0; base < 8192; base += 2048)
                    {
                        ld4(base + 1024, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        partial += xa0 * wa0; partial += xa1 * wa1; partial += xa2 * wa2; partial += xa3 * wa3;
                        ld4(base + 2048, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                        partial += xb0 * wb0; partial += xb1 * wb1; partial += xb2 * wb2; partial += xb3 * wb3;
                    }
                    ld4(9216, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                    partial += xa0 * wa0; partial += xa1 * wa1; partial += xa2 * wa2; partial += xa3 * wa3;
                    partial += xb0 * wb0; partial += xb1 * wb1; partial += xb2 * wb2; partial += xb3 * wb3;
                    float *lds_inj = shared.rec.cp_slab[64];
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
            if (wave < 4)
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
                        float4 kv[4];
                        const float4 *kp = reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + qk_begin);
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            kv[i] = kp[i];
                        const float v_val = shared.rec.v_rows[row][local_vi];
                        {
#pragma clang fp contract(off)
#pragma unroll
                            for (int i = 0; i < 16; ++i)
                                state[i] = state[i] * decay;
                        }
                        const float kv_7 = gdn1024OrderedQuarterDot16Lane7Dpp(state, kv, seg);
                        const float d7 = (v_val - kv_7) * beta;
                        if (retain_rec && gl == 7)
                        {
                            float *record_ptr = compact_head + rec_offset_f +
                                                static_cast<std::size_t>(row) * static_cast<std::size_t>(rec_stride_f);
                            record_ptr[inv.compact_transaction.geometry.recordCorrectionOffsetFloats() +
                                       static_cast<std::size_t>(vi)] = d7;
                        }
                        // Broadcast lane 7 of each 8-lane group via bit-mode ds_swizzle (and=0x18, or=0x07).
                        const float delta = __uint_as_float(
                            __builtin_amdgcn_ds_swizzle(__float_as_uint(d7), (7 << 5) | 0x18));
                        {
#pragma clang fp contract(off)
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                state[i * 4 + 0] = fmaf(delta, kv[i].x, state[i * 4 + 0]);
                                state[i * 4 + 1] = fmaf(delta, kv[i].y, state[i * 4 + 1]);
                                state[i * 4 + 2] = fmaf(delta, kv[i].z, state[i * 4 + 2]);
                                state[i * 4 + 3] = fmaf(delta, kv[i].w, state[i * 4 + 3]);
                                __builtin_amdgcn_sched_barrier(0);
                                kv[i] = reinterpret_cast<const float4 *>(shared.rec.q_rows[row] + qk_begin)[i];
                            }
                        }
                        const float out_7 = gdn1024OrderedQuarterDot16Lane7Dpp(state, kv, seg);
                        if (gl == 7)
                            inv.attn_output[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nz) + out_base_off] = out_7;
                        if (write_cp)
                        {
                            const std::size_t cp_slot = full_snapshots
                                ? static_cast<std::size_t>(completed)
                                : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                            // Wave-local 128B coalesced NT checkpoint store in `cp_slab[32..63]` (zero hazard with `cp0`!).
                            float4 *srow = reinterpret_cast<float4 *>(shared.rec.cp_slab[32 + local_vi]);
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                srow[(gl << 2) + i] = make_float4(
                                    state[i * 4 + 0], state[i * 4 + 1], state[i * 4 + 2], state[i * 4 + 3]);
                            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            float *cp_base = compact_head + cp_offset_f +
                                             cp_slot * static_cast<std::size_t>(cp_stride_f);
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                fast_cb::storeG4NT(
                                    reinterpret_cast<float4 *>(cp_base + vi_coal0 + static_cast<std::size_t>(i) * 32u),
                                    srow[i * 8 + gl]);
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
            }
            // Only waves 0..3 on active CTAs write attn_output (consumed by Phase 6b); waves 8..11 (injection_out)
            // and 12..15 (cp0 NT stores) are never read inside this kernel and drain at s_endpgm.
            // gridBarrier1024 always drains lgkmcnt(0) before workgroupJoin, retiring cp_slab LDS reads.
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, (bid < Nv * cph) && (wave < 4));
        }

        // Phase 6b: 1-Wave-per-Head GatedRMSNorm + Transposed SingleQ8 (ZERO CTA barrier, ZERO LDS!)
        //           || parallel OutCB==8 Q6_K LUT init on idle waves 4..7 (eliminates Phase 7 CTA barrier!)
        constexpr std::size_t m_cap = 8u;
        auto *raw_scratch = static_cast<std::uint8_t *>(inv.scratch);
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        auto *gdn_out_sc = reinterpret_cast<float *>(
            raw_scratch + tail_off + align64(m_cap * static_cast<std::size_t>(Nz) * sizeof(std::int8_t)));
        auto *gdn_out_sm = gdn_out_sc + 48u * 8u;
        auto *s_out_lut = reinterpret_cast<std::uint32_t *>(reinterpret_cast<std::uint8_t *>(shared.prefix) + 32768u);
        {
            const int total_heads = live * Nv; // <= 96 <= 120 (2 * 60)
            const int task = wave * kGrid + bid;
            const bool norm_wrote = (wave < 2) && (task < total_heads);
            if (norm_wrote)
            {
                const int norm_row = task / Nv;
                const int norm_h = task - norm_row * Nv;
                const std::size_t head_off = static_cast<std::size_t>(norm_row) * static_cast<std::size_t>(Nz) +
                                             static_cast<std::size_t>(norm_h) * 128u;
                const float v0 = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(lane)));
                const float v1 = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(lane + 64)));
                const float gv0 = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(lane)));
                const float gv1 = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(lane + 64)));
                const float gr0 = __uint_as_float(fast_cb::loadG32<false>(inv.ssm_norm_gamma + lane));
                const float gr1 = __uint_as_float(fast_cb::loadG32<false>(inv.ssm_norm_gamma + lane + 64));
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
                const float total = sq0 + sq1;
                const float inv_rms = rsqrtf(device_fp32_contract::add(total * (1.0f / 128.0f), inv.ssm_norm_eps));
                const float ge0 = inv.ssm_norm_subtract_one ? (1.0f + gr0) : gr0;
                const float ge1 = inv.ssm_norm_subtract_one ? (1.0f + gr1) : gr1;
                float ga0 = gv0, ga1 = gv1;
                if (inv.ssm_norm_activation != GatedNormActivation::Identity)
                {
                    const float n0 = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gv0 : 1.0f;
                    const float n1 = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gv1 : 1.0f;
                    ga0 = n0 / (1.0f + expf(-gv0));
                    ga1 = n1 / (1.0f + expf(-gv1));
                }
                const float out0 = ((v0 * inv_rms) * ge0) * ga0;
                const float out1 = ((v1 * inv_rms) * ge1) * ga1;
                inv.attn_output[head_off + static_cast<std::size_t>(lane)] = out0;
                inv.attn_output[head_off + static_cast<std::size_t>(lane + 64)] = out1;
                const int bk0 = (norm_h << 2) + (lane >> 5);
                quantizeBlock32TransposedExact<8, OutCB == 7>(
                    out0, gdn_out_q8, gdn_out_sc, gdn_out_sm, bk0, norm_row, lane & 31);
                quantizeBlock32TransposedExact<8, OutCB == 7>(
                    out1, gdn_out_q8, gdn_out_sc, gdn_out_sm, bk0 + 2, norm_row, lane & 31);
            }
            else if constexpr (OutCB == 8)
            {
                if (wave >= 4 && wave < 8)
                {
                    const std::uint32_t b = static_cast<std::uint32_t>(tid - 256);
                    auto map2 = [](std::uint32_t q) -> std::uint32_t {
                        return ((q & 2u) ? 0x00u : 0xE0u) | ((q & 1u) << 4u);
                    };
                    s_out_lut[b] = map2(b & 3u) |
                                   (map2((b >> 2u) & 3u) << 8u) |
                                   (map2((b >> 4u) & 3u) << 16u) |
                                   (map2((b >> 6u) & 3u) << 24u);
                }
            }
            gridBarrier1024<true, true>(bar_ptr, kGrid, barrier_phase, norm_wrote);
        }

        // Phase 7: Zero-LDS-Act Scalar-K$ Single-Pass ssm_out [2560, 1536] (42..43 cols/CTA, 0 spills!)
        {
            const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            typedef unsigned char ConstantByte __attribute__((opencl_constant));
            typedef std::uint32_t ConstantU32 __attribute__((opencl_constant));
            alignas(alignof(DeviceNativeQuantisedMatrixDesc)) std::uint32_t raw_wo[
                sizeof(DeviceNativeQuantisedMatrixDesc) / sizeof(std::uint32_t)];
            const auto *kwo = reinterpret_cast<const volatile ConstantU32 *>(
                ((const ConstantByte *)__builtin_amdgcn_kernarg_segment_ptr()) +
                offsetof(GroupedVerifierGDNInvocation, w_out) +
                offsetof(VerifierMatrixOperand, quantised));
#pragma unroll
            for (std::size_t wi = 0; wi < sizeof(raw_wo) / sizeof(std::uint32_t); ++wi)
                raw_wo[wi] = kwo[wi];
            const auto up_out = fast_cb::hoistUniformPlanes(
                *reinterpret_cast<const DeviceNativeQuantisedMatrixDesc *>(raw_wo), static_cast<std::uint32_t>(H));
            auto *s_fold = reinterpret_cast<float *>(shared.prefix);
            scalarKProj64Exact<OutCB, 8, 3>(
                up_out, static_cast<std::uint32_t>(H), c0, c1 - c0, live,
                gdn_out_q8, gdn_out_sc, gdn_out_sm, s_out_lut, s_fold,
                [&](int row, int col, float val) __attribute__((always_inline)) {
                    auto *proj_p = phaseKernargField<
                        GroupedVerifierGDNInvocation, float *,
                        offsetof(GroupedVerifierGDNInvocation, attn_proj_out)>();
                    proj_p[static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                           static_cast<std::size_t>(col)] = val;
                });
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    /**
     * @brief L1I-compact, 0-spill, PRIV=0 MI50 canonical TP=4 Scalar-K$ GDN megakernel for Qwen4-35B-A3B
     *        (`row_capacity in [2..8]`, `live = 0..8`, `H = 2048`, `R = 256`, `n_k = 4`, `n_v = 8`,
     *        `n_qkv = 2048`, `n_z = 1024`, `kp = 16`, supporting `Q8_0`/`Q6_K` and `FP32`/`FP16`/`Q8_0` AB).
     *
     * Architecture (0-ULP serial-M1 identical across `live = 0..8`):
     *   - Phases 1-3: `executeVerifierHCPrefix1024Q8<false, false, true>` (native `H=2048, R=256`,
     *     handles `Absent`/`FP32`/`Q8_0` injection) + `emitMixedQ8TransposedExact<8, false, 64>`.
     *   - Phase 4 (SINGLE-PASS 56-CTA): CTAs `0..31` = `QKV` (`2048` cols, `scalarKProj64Exact<QkvCB, 8, 4>`),
     *     CTAs `32..47` = `Z` (`1024` cols, `scalarKProj64Exact<ZCB, 8, 4>`), CTAs `48..55` (`8 * 16 = 128`
     *     waves == `8 * 2*Nv` exact!) = ALL `w_a`/`w_b` IN PARALLEL with `QKV+Z` -> ZERO Pass-2 `Z2`!
     *     Then CTAs `0..31` immediately execute row-parallel `ShortConv1d` from LDS `p1_run`.
     *   - Phase 6a: 56-CTA (`Nv=8 x cph=7`) `Rec8` with coalesced `cp0` NT streaming.
     *   - Phase 6b + 7: 1-wave/head `GatedRMSNorm` + transposed SingleQ8 + `scalarKProj64Exact<OutCB, 8, 2>` `ssm_out`.
     */
    template <int QkvCB, bool ABIsFP16, int ZCB = QkvCB, int OutCB = 19,
              GDNFastABMode ABMode = ABIsFP16 ? GDNFastABMode::FP16 : GDNFastABMode::FP32,
              int Nv = 8, int Nk = 4>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierGDNCompact8Fast2048Kernel(GroupedVerifierGDNInvocation inv)
    {
        static_assert(QkvCB == 19 || QkvCB == 8,
                      "groupedVerifierGDNCompact8Fast2048Kernel supports Q8_0 (19) and Q6_K (8) QKV");
        static_assert(ZCB == 19 || ZCB == 8,
                      "groupedVerifierGDNCompact8Fast2048Kernel supports Q8_0 (19) and Q6_K (8) Z");
        static_assert(OutCB == 19 || OutCB == 8,
                      "groupedVerifierGDNCompact8Fast2048Kernel supports Q8_0 (19) and Q6_K (8) ssm_out");
        static_assert((Nv == 8 && Nk == 4) || (Nv == 32 && Nk == 16),
                      "groupedVerifierGDNCompact8Fast2048Kernel supports TP=4 (8,4) and 1xMI50 (32,16)");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2048;
        constexpr int R = 256;
        constexpr int kGrid = 56;
        constexpr int Nz = Nv * 128;
        constexpr int Nq = Nk * 256 + Nz;
        constexpr int kOutBpw = (Nz >> 5) >> 4; // 2 for TP=4 (Nz=1024), 8 for 1xMI50 (Nz=4096)
        __shared__ VerifierGDN8FastShared shared;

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
            const std::size_t total = static_cast<std::size_t>(cap) * 2048u;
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
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, 8, H, R, tail_off);
        std::uint32_t *bar_ptr = hc_sc.bar;
        unsigned barrier_phase = 0u;

        // Phases 1-3: Native H=2048 R=256 Q8 HC Prefix (handles Absent/FP32/Q8_0 injection) + transposed mixed_q8_T!
        executeVerifierHCPrefix1024Q8<false, false, true>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);
        emitMixedQ8TransposedExact<8, false, 64>(inv.hc.mixed_out, hc_sc, live, barrier_phase);

        // Phase 4 (SINGLE-PASS 56-CTA):
        //   CTAs  0..31: QKV (2048 cols) + row-parallel ShortConv1d from LDS p1_run
        //   CTAs 32..47: Z   (1024 cols)
        //   CTAs 48..55: ALL w_a/w_b (8 CTAs x 16 waves = 128 == 8 * 16 exact!) in parallel with QKV+Z!
        {
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *s_fold = reinterpret_cast<float *>(lds_raw);                    // 8 * 16 * 64 = 32,768 B
            auto *s_qh_lut = reinterpret_cast<std::uint32_t *>(lds_raw + 54272u); // 256 * 4     =  1,024 B
            auto *p1_run = reinterpret_cast<float *>(lds_raw + 56320u);           // 8 * 64      =  2,048 B
            const auto *mixed_sc_T = reinterpret_cast<const float *>(hc_sc.mixed_meta);

            constexpr int kQCtas = Nq >> 6; // 32 for TP=4, 128 for 1xMI50
            constexpr int kZCtas = Nz >> 6; // 16 for TP=4,  64 for 1xMI50
            constexpr int kP1Tiles = kQCtas + kZCtas;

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
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            auto runP4Tile = [&](int tile) __attribute__((always_inline)) {
                const bool is_q = (tile < kQCtas);
                const int p1_c0 = __builtin_amdgcn_readfirstlane(is_q ? (tile << 6) : ((tile - kQCtas) << 6));
                const int p1_n = is_q ? Nq : Nz;
                const auto p1_up = fast_cb::hoistUniformPlanes(
                    is_q ? inv.w_qkv.quantised : inv.w_z.quantised, static_cast<std::uint32_t>(p1_n));

                auto storeP1 = [&](int row, int col, float val) __attribute__((always_inline)) {
                    if (is_q)
                    {
                        inv.qkv_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                                    static_cast<std::size_t>(col)] = val;
                        p1_run[row * 64 + (col - p1_c0)] = val;
                    }
                    else
                    {
                        inv.z_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nz) +
                                  static_cast<std::size_t>(col)] = val;
                    }
                };
                if constexpr (QkvCB == ZCB)
                {
                    scalarKProj64Exact<QkvCB, 8, 4>(
                        p1_up, 0u, p1_c0, 64, live, hc_sc.mixed_q8, mixed_sc_T, nullptr, s_qh_lut, s_fold, storeP1);
                }
                else if (is_q)
                {
                    scalarKProj64Exact<QkvCB, 8, 4>(
                        p1_up, static_cast<std::uint32_t>(Nq), p1_c0, 64, live,
                        hc_sc.mixed_q8, mixed_sc_T, nullptr, s_qh_lut, s_fold, storeP1);
                }
                else
                {
                    scalarKProj64Exact<ZCB, 8, 4>(
                        p1_up, static_cast<std::uint32_t>(Nz), p1_c0, 64, live,
                        hc_sc.mixed_q8, mixed_sc_T, nullptr, s_qh_lut, s_fold, storeP1);
                }

                if (is_q)
                {
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int c = p1_c0 + lane;
                    if (wave < live)
                    {
                        const int row = wave;
                        const uint4 w4 = fast_cb::loadG4<false>(inv.conv_weight + static_cast<std::size_t>(c) * 4u);
                        const float bias = inv.conv_bias ? __uint_as_float(fast_cb::loadG32<false>(inv.conv_bias + c)) : 0.0f;
                        const float w0 = __uint_as_float(w4.x), w1 = __uint_as_float(w4.y);
                        const float w2 = __uint_as_float(w4.z), w3 = __uint_as_float(w4.w);
                        const float *init = inv.conv_state + static_cast<std::size_t>(c) * 3u;
                        const float i0 = (row < 1) ? __uint_as_float(fast_cb::loadG32<false>(init + 0)) : 0.0f;
                        const float i1 = (row < 2) ? __uint_as_float(fast_cb::loadG32<false>(init + 1)) : 0.0f;
                        const float i2 = (row < 3) ? __uint_as_float(fast_cb::loadG32<false>(init + 2)) : 0.0f;
                        const float h0 = (row >= 3) ? p1_run[(row - 3) * 64 + lane]
                                                    : ((row == 0) ? i0 : ((row == 1) ? i1 : i2));
                        const float h1 = (row >= 2) ? p1_run[(row - 2) * 64 + lane] : ((row == 0) ? i1 : i2);
                        const float h2 = (row >= 1) ? p1_run[(row - 1) * 64 + lane] : i2;
                        const float x = p1_run[row * 64 + lane];
                        const std::size_t roff = static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                                                 static_cast<std::size_t>(c);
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
                    }
                    else if (wave == 8 && live < cap)
                    {
                        for (int row = live; row < cap; ++row)
                        {
                            inv.gdn_recurrence_in[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                                                  static_cast<std::size_t>(c)] = 0.0f;
                        }
                    }
                }
            };

            auto runABTask = [&](int ti) __attribute__((always_inline)) {
                constexpr int kAbShift = (Nv == 8) ? 4 : 6;
                constexpr int kAbMask = (Nv << 1) - 1;
                const int row = ti >> kAbShift;
                const int c_ab = ti & kAbMask;
                const bool is_a = (c_ab < Nv);
                const int col = is_a ? c_ab : (c_ab - Nv);
                const auto &w_op = is_a ? inv.w_a : inv.w_b;
                if constexpr (ABMode == GDNFastABMode::Q8_0)
                {
                    gdn1024QuantisedQ8ABWave64Transposed<8>(
                        w_op, row, col, lane, H, Nv,
                        hc_sc.mixed_q8, mixed_sc_T,
                        is_a ? inv.a_out : inv.b_out);
                }
                else
                {
                    const float *x_g = fast_cb::uniformPtr(inv.hc.mixed_out + static_cast<std::size_t>(row) * 2048u);
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    if constexpr (ABMode == GDNFastABMode::FP16)
                    {
                        const auto *w_h = fast_cb::uniformPtr(
                            static_cast<const std::uint16_t *>(w_op.floating_weights) +
                            static_cast<std::size_t>(col) * 2048u);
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
                        for (int base = 0; base < 1536; base += 512)
                        {
                            ldAB16(base + 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            csAB16(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            ldAB16(base + 512, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            csAB16(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        }
                        ldAB16(1792, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        csAB16(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                        csAB16(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                    }
                    else
                    {
                        const float *w_g = fast_cb::uniformPtr(
                            static_cast<const float *>(w_op.floating_weights) +
                            static_cast<std::size_t>(col) * 2048u);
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
                        for (int base = 0; base < 1536; base += 512)
                        {
                            ldAB32(base + 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            csAB32(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            ldAB32(base + 512, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            csAB32(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        }
                        ldAB32(1792, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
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
            };

            if constexpr (Nv == 8)
            {
                if (bid < 48)
                {
                    runP4Tile(bid);
                }
                else
                {
                    const int total_ab = live * 16;
                    const int ti = (bid - 48) * 16 + wave;
                    if (ti < total_ab)
                        runABTask(ti);
                }
            }
            else
            {
#pragma unroll 1
                for (int tile = bid; tile < kP1Tiles; tile += kGrid)
                {
                    runP4Tile(tile);
                    if (tile + kGrid < kP1Tiles)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                const int total_ab = live * (Nv << 1); // <= 8 * 64 = 512 <= 56 * 16 = 896 (1 wave/CTA!)
                const int ti = bid * 16 + wave;
                if (ti < total_ab)
                    runABTask(ti);
            }
        }
        gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, true);

        // Phase 6a: ValueMajor Rec8 + coalesced `cp0` NT stream (56-CTA cph=7 for TP=4, 128-chunk cph=4 for 1xMI50)
        {
            constexpr int key_span = Nk << 7;
            constexpr int cph = (Nv == 8) ? 7 : 4;
            constexpr int kTotalRecChunks = Nv * cph; // 56 for TP=4, 128 for 1xMI50
            constexpr int kRecWaves = (cph == 7) ? 3 : 4;
            auto runRecChunk8 = [&](int rec_idx) __attribute__((always_inline)) {
            int tid_r = static_cast<int>(threadIdx.x);
            if constexpr (kTotalRecChunks > kGrid)
                asm volatile("" : "+v"(tid_r));
            const int wave_r = __builtin_amdgcn_readfirstlane(tid_r >> 6);
            const int lane_r = tid_r & 63;
            const int gl = tid_r & 7;
            const int seg = gl & 1;
            const int local_vi = tid_r >> 3;
            const int key_begin = gl << 4;
            const int qk_begin = gl * 20;
            typedef unsigned char ConstantByte __attribute__((opencl_constant));
            typedef std::uint32_t ConstantU32 __attribute__((opencl_constant));
            alignas(alignof(gdn::GDNDenseCompactTransaction)) std::uint32_t raw_tx[
                sizeof(gdn::GDNDenseCompactTransaction) / sizeof(std::uint32_t)];
            const auto *kwords = reinterpret_cast<const volatile ConstantU32 *>(
                ((const ConstantByte *)__builtin_amdgcn_kernarg_segment_ptr()) +
                offsetof(GroupedVerifierGDNInvocation, compact_transaction));
#pragma unroll
            for (std::size_t wi = 0; wi < sizeof(raw_tx) / sizeof(std::uint32_t); ++wi)
                raw_tx[wi] = kwords[wi];
            const auto &tx = *reinterpret_cast<const gdn::GDNDenseCompactTransaction *>(raw_tx);
            const std::uint32_t head_stride_f = static_cast<std::uint32_t>(tx.geometry.headStrideFloats());
            const std::uint32_t cp_offset_f = static_cast<std::uint32_t>(tx.geometry.checkpointOffsetFloats());
            const std::uint32_t cp_stride_f = static_cast<std::uint32_t>(tx.geometry.checkpointStrideFloats());
            const std::uint32_t rec_offset_f = static_cast<std::uint32_t>(tx.geometry.recordsOffsetFloats());
            const std::uint32_t rec_stride_f = static_cast<std::uint32_t>(tx.geometry.recordStrideFloats());
            const gdn::GDNDenseRetentionProgram ret_prog = tx.geometry.retentionProgram();
            const int tx_rows_cap = tx.geometry.rowsPerRequest();
            const bool full_snapshots = gdn1024IsFullSnapshotRetention(ret_prog, live, tx_rows_cap);
            const bool retain_rec = !full_snapshots;
            const int h = __builtin_amdgcn_readfirstlane(rec_idx / cph);
            const int chunk = __builtin_amdgcn_readfirstlane(rec_idx - h * cph);
            const int vi_begin = __builtin_amdgcn_readfirstlane((chunk * 128) / cph);
            const int vi_end = __builtin_amdgcn_readfirstlane(((chunk + 1) * 128) / cph);
            const int vi_cnt = __builtin_amdgcn_readfirstlane(vi_end - vi_begin); // 18..19 (cph=7) or 32 (cph=4)
            const bool rec_active = (local_vi < vi_cnt);
            const int vi = vi_begin + (rec_active ? local_vi : 0);
            int src_h = __builtin_amdgcn_readfirstlane((h + inv.global_v_offset) % Nk);
            if (src_h < 0) src_h += Nk;
            
            float *compact_head = tx.storage +
                                  static_cast<std::size_t>(h) * static_cast<std::size_t>(head_stride_f);
            const std::size_t vi_coal0 = static_cast<std::size_t>(vi) * 128u + static_cast<std::size_t>(gl << 2);

            if (wave_r < live)
            {
                const int r_slot = wave_r;
                const float *raw_row = inv.gdn_recurrence_in +
                                       static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(Nq);
                const std::size_t src_off = static_cast<std::size_t>(src_h) * 128u + static_cast<std::size_t>(lane_r);
                const float q0 = __uint_as_float(fast_cb::loadG32<false>(raw_row + src_off));
                const float q1 = __uint_as_float(fast_cb::loadG32<false>(raw_row + src_off + 64u));
                const float k0 = __uint_as_float(fast_cb::loadG32<false>(raw_row + static_cast<std::size_t>(key_span) + src_off));
                const float k1 = __uint_as_float(fast_cb::loadG32<false>(raw_row + static_cast<std::size_t>(key_span) + src_off + 64u));
                if (lane_r < vi_cnt)
                {
                    shared.rec.v_rows[r_slot][lane_r] = __uint_as_float(fast_cb::loadG32<false>(
                        raw_row + static_cast<std::size_t>(2 * key_span) +
                        static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi_begin + lane_r)));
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
                const int qk_idx0 = ((lane_r >> 4) * 20) + (lane_r & 15);
                shared.rec.q_rows[r_slot][qk_idx0] = q0 * q_inv;
                shared.rec.q_rows[r_slot][qk_idx0 + 80] = q1 * q_inv;
                const float kn0 = inv.use_qk_l2norm ? (k0 * k_inv) : k0;
                const float kn1 = inv.use_qk_l2norm ? (k1 * k_inv) : k1;
                shared.rec.k_rows[r_slot][qk_idx0] = kn0;
                shared.rec.k_rows[r_slot][qk_idx0 + 80] = kn1;
                if (retain_rec && ((r_slot % cph) == chunk))
                {
                    float *record_ptr = compact_head + rec_offset_f +
                                        static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(rec_stride_f);
                    record_ptr[lane_r] = kn0;
                    record_ptr[lane_r + 64] = kn1;
                }
            }
            else if (wave_r >= 8)
            {
                const int t512 = ((wave_r - 8) << 6) | lane_r;
                const int n_f4 = vi_cnt * 32; // 576 or 608 (<= 1024)
                const auto r_init = fast_cb::makeSlcBufferRsrc(
                    tx.initial_state +
                    static_cast<std::size_t>(h) * (128u * 128u) +
                    static_cast<std::size_t>(vi_begin) * 128u);
                float a_raw = 0.0f, b_raw = 0.0f, dt_h_v = 0.0f, alog_h_v = 0.0f;
                const bool do_ab = (wave_r == 8 && lane_r < live);
                if (do_ab)
                {
                    dt_h_v = __uint_as_float(fast_cb::loadG32<false>(inv.dt_bias + h));
                    alog_h_v = __uint_as_float(fast_cb::loadG32<false>(inv.A_log + h));
                    a_raw = __uint_as_float(fast_cb::loadG32<false>(
                        inv.a_out + static_cast<std::size_t>(lane_r) * static_cast<std::size_t>(Nv) + static_cast<std::size_t>(h)));
                    b_raw = __uint_as_float(fast_cb::loadG32<false>(
                        inv.b_out + static_cast<std::size_t>(lane_r) * static_cast<std::size_t>(Nv) + static_cast<std::size_t>(h)));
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
                    shared.rec.decay[lane_r] = dec;
                    shared.rec.beta[lane_r] = 1.0f / (1.0f + expf(-b_raw));
                    if (retain_rec && ((lane_r % cph) == chunk))
                    {
                        float *record_ptr = compact_head + rec_offset_f +
                                            static_cast<std::size_t>(lane_r) * static_cast<std::size_t>(rec_stride_f);
                        record_ptr[tx.geometry.recordDecayOffsetFloats()] = dec;
                    }
                }
                auto *slab4 = reinterpret_cast<uint4 *>(shared.rec.cp_slab[0]);
                slab4[t512] = u0;
                if (has1)
                    slab4[t512 + 512] = u1;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            float state[16];
            if (wave_r < kRecWaves && rec_active)
            {
                const float4 *srow = reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi] + key_begin);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const float4 r4 = srow[i];
                    state[i * 4 + 0] = r4.x; state[i * 4 + 1] = r4.y;
                    state[i * 4 + 2] = r4.z; state[i * 4 + 3] = r4.w;
                }
            }
            else if (wave_r >= 12)
            {
                const int t256 = ((wave_r - 12) << 6) | lane_r;
                const int n_f4 = vi_cnt * 32;
                float4 *dst_cp0 = reinterpret_cast<float4 *>(
                    compact_head + cp_offset_f + static_cast<std::size_t>(vi_begin) * 128u);
                const float4 *src_lds = reinterpret_cast<const float4 *>(shared.rec.cp_slab[0]);
                for (int i = t256; i < n_f4; i += 256)
                    fast_cb::storeG4NT(dst_cp0 + i, src_lds[i]);
            }

            std::uint32_t suppressed_cp_mask = 0u;
            const std::size_t out_base_off = static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi);
            if (wave_r < kRecWaves)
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
                        float4 kv[4];
                        const float4 *kp = reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + qk_begin);
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            kv[i] = kp[i];
                        const float v_val = shared.rec.v_rows[row][local_vi];
                        {
#pragma clang fp contract(off)
#pragma unroll
                            for (int i = 0; i < 16; ++i)
                                state[i] = state[i] * decay;
                        }
                        const float kv_7 = gdn1024OrderedQuarterDot16Lane7Dpp(state, kv, seg);
                        const float d7 = (v_val - kv_7) * beta;
                        if (retain_rec && gl == 7)
                        {
                            float *record_ptr = compact_head + rec_offset_f +
                                                static_cast<std::size_t>(row) * static_cast<std::size_t>(rec_stride_f);
                            record_ptr[tx.geometry.recordCorrectionOffsetFloats() +
                                       static_cast<std::size_t>(vi)] = d7;
                        }
                        const float delta = __uint_as_float(
                            __builtin_amdgcn_ds_swizzle(__float_as_uint(d7), (7 << 5) | 0x18));
                        {
#pragma clang fp contract(off)
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                state[i * 4 + 0] = fmaf(delta, kv[i].x, state[i * 4 + 0]);
                                state[i * 4 + 1] = fmaf(delta, kv[i].y, state[i * 4 + 1]);
                                state[i * 4 + 2] = fmaf(delta, kv[i].z, state[i * 4 + 2]);
                                state[i * 4 + 3] = fmaf(delta, kv[i].w, state[i * 4 + 3]);
                                __builtin_amdgcn_sched_barrier(0);
                                kv[i] = reinterpret_cast<const float4 *>(shared.rec.q_rows[row] + qk_begin)[i];
                            }
                        }
                        const float out_7 = gdn1024OrderedQuarterDot16Lane7Dpp(state, kv, seg);
                        if (gl == 7)
                            inv.attn_output[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nz) + out_base_off] = out_7;
                        if (write_cp)
                        {
                            const std::size_t cp_slot = full_snapshots
                                ? static_cast<std::size_t>(completed)
                                : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                            float4 *srow = reinterpret_cast<float4 *>(shared.rec.cp_slab[32 + local_vi]);
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                srow[(gl << 2) + i] = make_float4(
                                    state[i * 4 + 0], state[i * 4 + 1], state[i * 4 + 2], state[i * 4 + 3]);
                            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            float *cp_base = compact_head + cp_offset_f +
                                             cp_slot * static_cast<std::size_t>(cp_stride_f);
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                fast_cb::storeG4NT(
                                    reinterpret_cast<float4 *>(cp_base + vi_coal0 + static_cast<std::size_t>(i) * 32u),
                                    srow[i * 8 + gl]);
                        }
                    }
                }
            }

            if (chunk == 0 && tid_r == 0)
            {
                gdn1024WriteCompactHeader(
                    tx.storage, head_stride_f, tx.encoding,
                    ret_prog, tx_rows_cap, tx.generation,
                    tx.layout, tx.arithmetic,
                    h, static_cast<unsigned>(live), static_cast<unsigned>(live), suppressed_cp_mask);
            }
            }; // runRecChunk8
            if constexpr (kTotalRecChunks <= kGrid)
            {
                runRecChunk8(bid);
            }
            else
            {
#pragma unroll 1
                for (int rec_idx = bid; rec_idx < kTotalRecChunks; rec_idx += kGrid)
                {
                    runRecChunk8(rec_idx);
                    if (rec_idx + kGrid < kTotalRecChunks)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, wave < kRecWaves);
        }

        // Phase 6b: 1-Wave-per-Head GatedRMSNorm + Transposed SingleQ8 (<= 2 waves for Nv=8, <= 5 waves for Nv=32)
        constexpr std::size_t m_cap = 8u;
        auto *raw_scratch = static_cast<std::uint8_t *>(inv.scratch);
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        auto *gdn_out_sc = reinterpret_cast<float *>(
            raw_scratch + tail_off + align64(m_cap * static_cast<std::size_t>(Nz) * sizeof(std::int8_t)));
        auto *s_out_lut = reinterpret_cast<std::uint32_t *>(reinterpret_cast<std::uint8_t *>(shared.prefix) + 32768u);
        {
            constexpr int kNormMaxWaves = (Nv == 8) ? 2 : 5;
            constexpr int kNormShift = (Nv == 8) ? 3 : 5;
            constexpr int kNormMask = Nv - 1;
            const int total_heads = live * Nv;
            const int task = wave * kGrid + bid;
            const bool norm_wrote = (wave < kNormMaxWaves) && (task < total_heads);
            if (norm_wrote)
            {
                const int norm_row = task >> kNormShift;
                const int norm_h = task & kNormMask;
                const std::size_t head_off = static_cast<std::size_t>(norm_row) * static_cast<std::size_t>(Nz) +
                                             static_cast<std::size_t>(norm_h) * 128u;
                const float v0 = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(lane)));
                const float v1 = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(lane + 64)));
                const float gv0 = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(lane)));
                const float gv1 = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(lane + 64)));
                const float gr0 = __uint_as_float(fast_cb::loadG32<false>(inv.ssm_norm_gamma + lane));
                const float gr1 = __uint_as_float(fast_cb::loadG32<false>(inv.ssm_norm_gamma + lane + 64));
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
                const float total = sq0 + sq1;
                const float inv_rms = rsqrtf(device_fp32_contract::add(total * (1.0f / 128.0f), inv.ssm_norm_eps));
                const float ge0 = inv.ssm_norm_subtract_one ? (1.0f + gr0) : gr0;
                const float ge1 = inv.ssm_norm_subtract_one ? (1.0f + gr1) : gr1;
                float ga0 = gv0, ga1 = gv1;
                if (inv.ssm_norm_activation != GatedNormActivation::Identity)
                {
                    const float n0 = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gv0 : 1.0f;
                    const float n1 = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gv1 : 1.0f;
                    ga0 = n0 / (1.0f + expf(-gv0));
                    ga1 = n1 / (1.0f + expf(-gv1));
                }
                const float out0 = ((v0 * inv_rms) * ge0) * ga0;
                const float out1 = ((v1 * inv_rms) * ge1) * ga1;
                inv.attn_output[head_off + static_cast<std::size_t>(lane)] = out0;
                inv.attn_output[head_off + static_cast<std::size_t>(lane + 64)] = out1;
                const int bk0 = (norm_h << 2) + (lane >> 5);
                quantizeBlock32TransposedExact<8, false>(
                    out0, gdn_out_q8, gdn_out_sc, nullptr, bk0, norm_row, lane & 31);
                quantizeBlock32TransposedExact<8, false>(
                    out1, gdn_out_q8, gdn_out_sc, nullptr, bk0 + 2, norm_row, lane & 31);
            }
            else if constexpr (OutCB == 8)
            {
                if (wave >= 8 && wave < 12)
                {
                    const std::uint32_t b = static_cast<std::uint32_t>(tid - 512);
                    auto map2 = [](std::uint32_t q) -> std::uint32_t {
                        return ((q & 2u) ? 0x00u : 0xE0u) | ((q & 1u) << 4u);
                    };
                    s_out_lut[b] = map2(b & 3u) |
                                   (map2((b >> 2u) & 3u) << 8u) |
                                   (map2((b >> 4u) & 3u) << 16u) |
                                   (map2((b >> 6u) & 3u) << 24u);
                }
            }
            gridBarrier1024<true, true>(bar_ptr, kGrid, barrier_phase, norm_wrote);
        }

        // Phase 7: Zero-LDS-Act Scalar-K$ Single-Pass ssm_out [2048, Nz] (36..37 cols/CTA, 0 spills!)
        {
            const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            typedef unsigned char ConstantByte __attribute__((opencl_constant));
            typedef std::uint32_t ConstantU32 __attribute__((opencl_constant));
            alignas(alignof(DeviceNativeQuantisedMatrixDesc)) std::uint32_t raw_wo[
                sizeof(DeviceNativeQuantisedMatrixDesc) / sizeof(std::uint32_t)];
            const auto *kwo = reinterpret_cast<const volatile ConstantU32 *>(
                ((const ConstantByte *)__builtin_amdgcn_kernarg_segment_ptr()) +
                offsetof(GroupedVerifierGDNInvocation, w_out) +
                offsetof(VerifierMatrixOperand, quantised));
#pragma unroll
            for (std::size_t wi = 0; wi < sizeof(raw_wo) / sizeof(std::uint32_t); ++wi)
                raw_wo[wi] = kwo[wi];
            const auto up_out = fast_cb::hoistUniformPlanes(
                *reinterpret_cast<const DeviceNativeQuantisedMatrixDesc *>(raw_wo), static_cast<std::uint32_t>(H));
            auto *s_fold = reinterpret_cast<float *>(shared.prefix);
            scalarKProj64Exact<OutCB, 8, kOutBpw>(
                up_out, static_cast<std::uint32_t>(H), c0, c1 - c0, live,
                gdn_out_q8, gdn_out_sc, nullptr, s_out_lut, s_fold,
                [&](int row, int col, float val) __attribute__((always_inline)) {
                    auto *proj_p = phaseKernargField<
                        GroupedVerifierGDNInvocation, float *,
                        offsetof(GroupedVerifierGDNInvocation, attn_proj_out)>();
                    proj_p[static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                           static_cast<std::size_t>(col)] = val;
                });
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /** @brief Phase-exclusive static LDS layout for `groupedVerifierGDNCompact16FastKernel` (<= 64 KB). */
    union alignas(16) VerifierGDN16Shared
    {
        float prefix[kPrefix1024LdsFloats]; // 61,440 B
        struct
        {
            union
            {
                alignas(16) float fold[16 * 15 * 64];     // 61,440 B (Pass 1 1-bar 15-slot Fold16!)
                alignas(16) std::uint8_t tail_buf[54272]; // 54,272 B (Pass 2 per-wave LDS Z2)
            };
            alignas(16) std::uint32_t qh_lut[256];        //  1,024 B (ends 62,464 B <= 65,536 B)
        } p4;
        struct
        {
            alignas(16) float q_rows[16][160];        // 10,240 B (20-float bank-disjoint stride -> 0 bank conflicts!)
            alignas(16) float k_rows[16][160];        // 10,240 B
            alignas(16) float v_rows[16][32];         //  2,048 B (vi_cnt <= 26 <= 32)
            alignas(16) float cp_slab[64][128];       // 32,768 B ([0..31] init/cp0, [32..63] cp store)
            float decay[16];                          //     64 B
            float beta[16];                           //     64 B
        } rec;
        struct
        {
            float sg_sq[4][2];                        //     32 B
        } norm;
        struct
        {
            alignas(16) float fold[16 * 15 * 48];     // 46,080 B (1-bar 15-slot Fold16, kStride=48)
            alignas(16) std::uint32_t qh_lut[256];    //  1,024 B (ends 47,104 B <= 65,536 B)
        } p7;
    };
    static_assert(sizeof(VerifierGDN16Shared) <= 65536u, "VerifierGDN16Shared exceeds 64 KB MI50 LDS");

#endif

    /**
     * @brief L1I-compact, 0-spill, `1.00x`-HBM2-weight-read MI50 canonical TP=4 Scalar-K$ `M = 1..16` (`f15`/`dyn15`)
     *        GDN megakernel covering all 5 local mixes (`row_capacity == 16`, `live = 0..16`, `H = 2560`, `R = 320`,
     *        `n_k = 4`, `n_v = 12`, `kp = 16`, `Q8_0`/`Q6_K`/`Q5_K`, `FP32`/`FP16`/`Q8_0` `a/b`, and `Absent` or
     *        deferred `FP32 [4, 10240]` HC injection).
     *
     * Architecture (0-ULP serial-M1 identical across `live = 0..16`):
     *   - Phases 1-3: `executeVerifierHCPrefix1024ScalarK<16, QkvCB == 7>` (zero-LDS part-aligned Scalar-K$ HC_Down,
     *     transposed `mixed_q8_T`, deferred FP32 injection hidden inside `Rec16` idle waves -> `0.00 us`!).
     *   - Phase 4: Zero-LDS-Act single-pass `scalarKProj64Exact<CB, 16, 5>` (`s_load_dwordx16` + `v_dot4 v,s,v,v`)
     *     followed by 3-way Pass 2 overlap (`ShortConv1d` wave 0 || 1-pass `AB` waves 1..7 || transposed `Z2` waves 8..15).
     *   - Phase 6a: `Rec16` with hidden rows `8..15` `InitQK` (`seg 0` waves 8..11) + `cp0` NT (`seg 0` waves 12..15)
     *     + hidden deferred FP32 injection (`seg 1` waves 8..15, or `seg 0` waves 8..11 when `live <= 8`).
     *   - Phase 6b..7: All-60-CTA `GatedRMSNorm` + transposed SingleQ8 + single-pass `scalarKProj64Exact<OutCB, 16, 3>`.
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
        constexpr int kGrid = 56;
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
                if (tx0.storage != nullptr)
                {
                    gdn1024WriteCompactHeader(
                        tx0.storage, tx0.geometry.headStrideFloats(), tx0.encoding,
                        tx0.geometry.retentionProgram(), tx0.geometry.rowsPerRequest(),
                        tx0.generation, tx0.layout, tx0.arithmetic, bid, 0u, 0u);
                }
            }
            return;
        }

        std::size_t tail_off = 0;
        // Scratch is padded to 16 rows in groupedVerifierGDNScratchBytes() for ExactRows [9..16].
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, 16, H, R, tail_off);
        std::uint32_t *bar_ptr = hc_sc.bar;
        unsigned barrier_phase = 0u;

        // Phases 1-3: Silicon-tuned P1_Fast + Prod P2 (FP32/Q8 injection hidden in waves 12..15) +
        //             2-block/wave P3a_Fast + L1D P3b + Transposed Phase-3c mixed_q8_T emitter + s_dcache_inv!
        executeGDNQSAPrefix1024Fast<16, false, 0>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);
        emitMixedQ8TransposedExact<16, QkvCB == 7>(inv.hc.mixed_out, hc_sc, live, barrier_phase);

        // Phase 4: Zero-LDS-Act Single-Pass Scalar-K$ Pass 1 (QKV + Z1)
        //          + Balanced Pass 2 (CTAs 0..27: Conv1d || AB; CTAs 28..59: 32-CTA Per-Wave LDS Z2 + Conv1d)
        {
            const bool is_q = (bid < 40);
            const int p1_c0 = __builtin_amdgcn_readfirstlane(is_q ? (bid << 6) : ((bid - 40) << 6));
            const int p1_n = is_q ? Nq : Nz;
            const auto *mixed_sc_T = reinterpret_cast<const float *>(hc_sc.mixed_meta);
            const auto *mixed_sm_T = mixed_sc_T + 80u * 16u;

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
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            {
                const auto p1_up = fast_cb::hoistUniformPlanes(
                    is_q ? inv.w_qkv.quantised : inv.w_z.quantised, static_cast<std::uint32_t>(p1_n));
                auto storeP1 = [&](int row, int col, float val) __attribute__((always_inline)) {
                    if (is_q)
                    {
                        auto *qkv_p = phaseKernargField<
                            GroupedVerifierGDNInvocation, float *,
                            offsetof(GroupedVerifierGDNInvocation, qkv_out)>();
                        qkv_p[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                              static_cast<std::size_t>(col)] = val;
                    }
                    else
                    {
                        auto *z_p = phaseKernargField<
                            GroupedVerifierGDNInvocation, float *,
                            offsetof(GroupedVerifierGDNInvocation, z_out)>();
                        z_p[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nz) +
                            static_cast<std::size_t>(col)] = val;
                    }
                };
                if constexpr (QkvCB == ZCB)
                {
                    scalarKProj64Exact<QkvCB, 16, 5>(
                        p1_up, 0u, p1_c0, 64, live,
                        hc_sc.mixed_q8, mixed_sc_T, mixed_sm_T, shared.p4.qh_lut, shared.p4.fold, storeP1);
                }
                else if (is_q)
                {
                    scalarKProj64Exact<QkvCB, 16, 5>(
                        p1_up, static_cast<std::uint32_t>(Nq), p1_c0, 64, live,
                        hc_sc.mixed_q8, mixed_sc_T, mixed_sm_T, shared.p4.qh_lut, shared.p4.fold, storeP1);
                }
                else
                {
                    scalarKProj64Exact<ZCB, 16, 5>(
                        p1_up, static_cast<std::uint32_t>(Nz), p1_c0, 64, live,
                        hc_sc.mixed_q8, mixed_sc_T, mixed_sm_T, shared.p4.qh_lut, shared.p4.fold, storeP1);
                }
                // Drain intra-CTA qkv_out writes to shared CU L1D/L2 before Pass-2 ShortConv1d reads them.
                __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            // Row-parallel 0-ULP ShortConv1d (reads same-CU L1D/L2-hot `qkv_out`, freeing 4 KB LDS for 1-bar Fold16!).
            auto runConv1dRows = [&](int r_start, int r_stride, bool do_zero_tail) __attribute__((always_inline)) {
                const bool has_live_work = (r_start < live);
                const bool has_tail_work = do_zero_tail && (live < cap);
                if (!has_live_work && !has_tail_work)
                    return;
                auto *rin_p = phaseKernargField<
                    GroupedVerifierGDNInvocation, float *,
                    offsetof(GroupedVerifierGDNInvocation, gdn_recurrence_in)>();
                const int c = p1_c0 + lane;
                if (has_live_work)
                {
                    const auto *qkv_p = phaseKernargField<
                        GroupedVerifierGDNInvocation, const float *,
                        offsetof(GroupedVerifierGDNInvocation, qkv_out)>();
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
                    const int snap_stride = phaseKernargField<
                        GroupedVerifierGDNInvocation, int,
                        offsetof(GroupedVerifierGDNInvocation, conv_snapshot_stride)>();
                    const uint4 w4 = fast_cb::loadG4<false>(cw_p + static_cast<std::size_t>(c) * 4u);
                    const float bias = cb_p ? __uint_as_float(fast_cb::loadG32<false>(cb_p + c)) : 0.0f;
                    const float w0 = __uint_as_float(w4.x), w1 = __uint_as_float(w4.y);
                    const float w2 = __uint_as_float(w4.z), w3 = __uint_as_float(w4.w);
                    const float *init = cs_p + static_cast<std::size_t>(c) * 3u;
                    const float i0 = (r_start < 1) ? __uint_as_float(fast_cb::loadG32<false>(init + 0)) : 0.0f;
                    const float i1 = (r_start < 2) ? __uint_as_float(fast_cb::loadG32<false>(init + 1)) : 0.0f;
                    const float i2 = (r_start < 3) ? __uint_as_float(fast_cb::loadG32<false>(init + 2)) : 0.0f;
                    const float *qkv_c = qkv_p + static_cast<std::size_t>(c);
#pragma unroll 1
                    for (int row = r_start; row < live; row += r_stride)
                    {
                        const float h0 = (row >= 3) ? __uint_as_float(fast_cb::loadG32<false>(qkv_c + static_cast<std::size_t>(row - 3) * static_cast<std::size_t>(Nq)))
                                                    : ((row == 0) ? i0 : ((row == 1) ? i1 : i2));
                        const float h1 = (row >= 2) ? __uint_as_float(fast_cb::loadG32<false>(qkv_c + static_cast<std::size_t>(row - 2) * static_cast<std::size_t>(Nq)))
                                                    : ((row == 0) ? i1 : i2);
                        const float h2 = (row >= 1) ? __uint_as_float(fast_cb::loadG32<false>(qkv_c + static_cast<std::size_t>(row - 1) * static_cast<std::size_t>(Nq)))
                                                    : i2;
                        const float x = __uint_as_float(fast_cb::loadG32<false>(qkv_c + static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq)));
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
                    }
                }
                if (has_tail_work)
                {
                    for (int row = live; row < cap; ++row)
                    {
                        rin_p[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                              static_cast<std::size_t>(c)] = 0.0f;
                    }
                }
            };

            // Pass 2:
            //   - CTAs 0..23 (24 CTAs, all is_q): waves 1..8 x 2 passes (2*8*24 = 384 == 16*24 exact) run ALL w_a/w_b
            //     || waves 0 & 9..15 run 8-wave parallel ShortConv1d!
            //   - CTAs 24..55 (32 CTAs): ALL 16 waves run 64/64-lane per-wave LDS Z[1024..1279] then Z[1280..1535],
            //     and CTAs 24..39 run 14-wave parallel ShortConv1d on idle waves in the 2nd callback.
            if (bid < 24)
            {
                if (wave == 0 || wave >= 9)
                {
                    const int cslot = (wave == 0) ? 0 : (wave - 8); // 0..7 (8 waves -> <= 2 rows/wave!)
                    runConv1dRows(cslot, 8, cslot == 0);
                }
                else
                {
                    const int total_ab = live * (Nv << 1); // <= 16 * 24 = 384 == 2 * 8 * 24
#pragma unroll 1
                    for (int ab_pass = 0; ab_pass < 2; ++ab_pass)
                    {
                    const int ti = ((wave - 1) + ab_pass * 8) * 24 + bid;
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
                            gdn1024QuantisedQ8ABWave64Transposed<16>(
                                w_op, row, col, lane, H, Nv,
                                hc_sc.mixed_q8, mixed_sc_T,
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
                                float *dst = is_a ? a_p : b_p;
                                dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nv) +
                                    static_cast<std::size_t>(col)] = val;
                            }
                        }
                    }
                    }
                }
            }
            else
            {
                auto *z_p = phaseKernargField<
                    GroupedVerifierGDNInvocation, float *,
                    offsetof(GroupedVerifierGDNInvocation, z_out)>();
                tailLDS32ProjExact<ZCB, 16, Nz>(
                    inv.w_z.quantised, 1024, bid - 24, live,
                    hc_sc.mixed_q8, mixed_sc_T, shared.p4.qh_lut, shared.p4.tail_buf, z_p, [](int) {});
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                tailLDS32ProjExact<ZCB, 16, Nz>(
                    inv.w_z.quantised, 1280, bid - 24, live,
                    hc_sc.mixed_q8, mixed_sc_T, shared.p4.qh_lut, shared.p4.tail_buf, z_p,
                    [&](int w) __attribute__((always_inline)) {
                        if (is_q)
                        {
                            const int slot = (w == 0) ? 0 : (w - 2); // 0..13 (14 waves: <= 2 rows/wave!)
                            runConv1dRows(slot, 14, slot == 0);
                        }
                    });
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
            constexpr int cph = 4;
            if (bid < Nv * cph)
            {
            const int gl = tid & 7;        // 0..7 within each 8-lane local_vi group
            const int seg = gl & 1;        // 0: elems 0..15 of quarter, 1: elems 16..31 of quarter
            const int local_vi = tid >> 3; // 0..31 -> waves 0..3 (4 waves = 1.0 wave/SIMD!)
            const int key_begin = gl << 4;
            const int qk_begin = gl * 20;  // 20-float bank-disjoint stride -> 0 bank conflicts on ds_read_b128!
            const int h = bid / cph;
            const int chunk = bid - h * cph;
            const int vi_begin = (chunk * 128) / cph;
            const int vi_end = ((chunk + 1) * 128) / cph;
            const int vi_cnt = vi_end - vi_begin; // 32 exact
            const bool rec_active = (local_vi < vi_cnt);
            const int vi = vi_begin + (rec_active ? local_vi : 0);
            int src_h = (h + inv.global_v_offset) % Nk;
            if (src_h < 0) src_h += Nk;
            float *compact_head = inv.compact_transaction.storage +
                                  static_cast<std::size_t>(h) * static_cast<std::size_t>(head_stride_f);
            const std::size_t vi_coal0 = static_cast<std::size_t>(vi) * 128u + static_cast<std::size_t>(gl << 2);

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
                const int qk_idx0 = ((lane >> 4) * 20) + (lane & 15);
                shared.rec.q_rows[row][qk_idx0] = q0 * q_inv;
                shared.rec.q_rows[row][qk_idx0 + 80] = q1 * q_inv;
                const float kn0 = inv.use_qk_l2norm ? (k0 * k_inv) : k0;
                const float kn1 = inv.use_qk_l2norm ? (k1 * k_inv) : k1;
                shared.rec.k_rows[row][qk_idx0] = kn0;
                shared.rec.k_rows[row][qk_idx0 + 80] = kn1;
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

            float state[16];
            if (wave < 4 && rec_active)
            {
                const float4 *srow = reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi] + key_begin);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const float4 r4 = srow[i];
                    state[i * 4 + 0] = r4.x; state[i * 4 + 1] = r4.y;
                    state[i * 4 + 2] = r4.z; state[i * 4 + 3] = r4.w;
                }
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
                        float4 kv[4];
                        const float4 *kp = reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + qk_begin);
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            kv[i] = kp[i];
                        const float v_val = shared.rec.v_rows[row][local_vi];
                        {
#pragma clang fp contract(off)
#pragma unroll
                            for (int i = 0; i < 16; ++i)
                                state[i] = state[i] * decay;
                        }
                        const float kv_7 = gdn1024OrderedQuarterDot16Lane7Dpp(state, kv, seg);
                        const float d7 = (v_val - kv_7) * beta;
                        if (retain_rec && gl == 7)
                        {
                            float *record_ptr = compact_head + rec_offset_f +
                                                static_cast<std::size_t>(row) * static_cast<std::size_t>(rec_stride_f);
                            record_ptr[inv.compact_transaction.geometry.recordCorrectionOffsetFloats() +
                                       static_cast<std::size_t>(vi)] = d7;
                        }
                        const float delta = __uint_as_float(
                            __builtin_amdgcn_ds_swizzle(__float_as_uint(d7), (7 << 5) | 0x18));
                        {
#pragma clang fp contract(off)
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                state[i * 4 + 0] = fmaf(delta, kv[i].x, state[i * 4 + 0]);
                                state[i * 4 + 1] = fmaf(delta, kv[i].y, state[i * 4 + 1]);
                                state[i * 4 + 2] = fmaf(delta, kv[i].z, state[i * 4 + 2]);
                                state[i * 4 + 3] = fmaf(delta, kv[i].w, state[i * 4 + 3]);
                                __builtin_amdgcn_sched_barrier(0);
                                kv[i] = reinterpret_cast<const float4 *>(shared.rec.q_rows[row] + qk_begin)[i];
                            }
                        }
                        const float out_7 = gdn1024OrderedQuarterDot16Lane7Dpp(state, kv, seg);
                        if (gl == 7)
                            inv.attn_output[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nz) + out_base_off] = out_7;
                        if (write_cp)
                        {
                            float4 *srow = reinterpret_cast<float4 *>(shared.rec.cp_slab[32 + local_vi]);
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                srow[(gl << 2) + i] = make_float4(
                                    state[i * 4 + 0], state[i * 4 + 1], state[i * 4 + 2], state[i * 4 + 3]);
                            const bool defer_cp1 = (!full_snapshots && live > 8 && row == 7);
                            if (!defer_cp1)
                            {
                                const std::size_t cp_slot = full_snapshots
                                    ? static_cast<std::size_t>(completed)
                                    : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                                float *cp_base = compact_head + cp_offset_f +
                                                 cp_slot * static_cast<std::size_t>(cp_stride_f);
#pragma unroll
                                for (int i = 0; i < 4; ++i)
                                    fast_cb::storeG4NT(
                                        reinterpret_cast<float4 *>(cp_base + vi_coal0 + static_cast<std::size_t>(i) * 32u),
                                        srow[i * 8 + gl]);
                            }
                        }
                    }
                }
            };

            // Hide rows 8..15 InitQK (1 row/wave on waves 4..11) + cp0 NT stream (waves 12..15) inside Rec rows 0..7
            // (waves 0..3 = 1.0 wave/SIMD); single loop body keeps one inlined copy of runRecRange for compact L1I.
            // HC injection already ran for free in P2 idle waves 12..15!
            const int r_mid = (live < 8) ? live : 8;
#pragma unroll 1
            for (int seg_idx = 0; seg_idx < 2; ++seg_idx)
            {
                if (wave < 4)
                {
                    runRecRange((seg_idx == 0) ? 0 : 8, (seg_idx == 0) ? r_mid : live);
                }
                else if (seg_idx == 0 && wave >= 4 && wave < 12)
                {
                    const int r_hi = 4 + wave; // waves 4..11 -> rows 8..15 (1 row/wave!)
                    if (r_hi < live)
                        stageQKRow(r_hi);
                }
                else if (wave >= 12 && (seg_idx == 0 || (!full_snapshots && live > 8)))
                {
                    const int t256 = ((wave - 12) << 6) | lane;
                    const int n_f4 = vi_cnt * 32;
                    const std::size_t slot_off = (seg_idx == 0) ? 0u : static_cast<std::size_t>(cp_stride_f);
                    float4 *dst_cp = reinterpret_cast<float4 *>(
                        compact_head + cp_offset_f + slot_off + static_cast<std::size_t>(vi_begin) * 128u);
                    const float4 *src_lds = reinterpret_cast<const float4 *>(shared.rec.cp_slab[(seg_idx == 0) ? 0 : 32]);
                    for (int i = t256; i < n_f4; i += 256)
                        fast_cb::storeG4NT(dst_cp + i, src_lds[i]);
                }
                if (seg_idx == 0)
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
            }
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, (bid < Nv * cph) && ((wave < 4) || (wave >= 12)));
        }

        // Phase 6b: All-60-CTA 1-Wave-per-Head GatedRMSNorm + Transposed SingleQ8 (ZERO CTA barrier, ZERO LDS!)
        //           || parallel OutCB==8 Q6_K LUT init on idle waves 4..7 (eliminates Phase 7 CTA barrier!)
        constexpr std::size_t m_cap = 16u;
        auto *raw_scratch = static_cast<std::uint8_t *>(inv.scratch);
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        auto *gdn_out_sc = reinterpret_cast<float *>(
            raw_scratch + tail_off + align64(m_cap * static_cast<std::size_t>(Nz) * sizeof(std::int8_t)));
        auto *gdn_out_sm = gdn_out_sc + 48u * 16u;
        {
            const int total_heads = live * Nv; // <= 192 <= 240 (4 * 60)
            const int task = wave * kGrid + bid;
            const bool norm_wrote = (wave < 4) && (task < total_heads);
            if (norm_wrote)
            {
                const int norm_row = task / Nv;
                const int norm_h = task - norm_row * Nv;
                const std::size_t head_off = static_cast<std::size_t>(norm_row) * static_cast<std::size_t>(Nz) +
                                             static_cast<std::size_t>(norm_h) * 128u;
                const float v0 = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(lane)));
                const float v1 = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(lane + 64)));
                const float gv0 = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(lane)));
                const float gv1 = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(lane + 64)));
                const float gr0 = __uint_as_float(fast_cb::loadG32<false>(inv.ssm_norm_gamma + lane));
                const float gr1 = __uint_as_float(fast_cb::loadG32<false>(inv.ssm_norm_gamma + lane + 64));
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
                const float total = sq0 + sq1;
                const float inv_rms = rsqrtf(device_fp32_contract::add(total * (1.0f / 128.0f), inv.ssm_norm_eps));
                const float ge0 = inv.ssm_norm_subtract_one ? (1.0f + gr0) : gr0;
                const float ge1 = inv.ssm_norm_subtract_one ? (1.0f + gr1) : gr1;
                float ga0 = gv0, ga1 = gv1;
                if (inv.ssm_norm_activation != GatedNormActivation::Identity)
                {
                    const float n0 = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gv0 : 1.0f;
                    const float n1 = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gv1 : 1.0f;
                    ga0 = n0 / (1.0f + expf(-gv0));
                    ga1 = n1 / (1.0f + expf(-gv1));
                }
                const float out0 = ((v0 * inv_rms) * ge0) * ga0;
                const float out1 = ((v1 * inv_rms) * ge1) * ga1;
                inv.attn_output[head_off + static_cast<std::size_t>(lane)] = out0;
                inv.attn_output[head_off + static_cast<std::size_t>(lane + 64)] = out1;
                const int bk0 = (norm_h << 2) + (lane >> 5);
                quantizeBlock32TransposedExact<16, OutCB == 7>(
                    out0, gdn_out_q8, gdn_out_sc, gdn_out_sm, bk0, norm_row, lane & 31);
                quantizeBlock32TransposedExact<16, OutCB == 7>(
                    out1, gdn_out_q8, gdn_out_sc, gdn_out_sm, bk0 + 2, norm_row, lane & 31);
            }
            else if constexpr (OutCB == 8)
            {
                if (wave >= 4 && wave < 8)
                {
                    const std::uint32_t b = static_cast<std::uint32_t>(tid - 256);
                    auto map2 = [](std::uint32_t q) -> std::uint32_t {
                        return ((q & 2u) ? 0x00u : 0xE0u) | ((q & 1u) << 4u);
                    };
                    shared.p7.qh_lut[b] = map2(b & 3u) |
                                          (map2((b >> 2u) & 3u) << 8u) |
                                          (map2((b >> 4u) & 3u) << 16u) |
                                          (map2((b >> 6u) & 3u) << 24u);
                }
            }
            gridBarrier1024<true, true>(bar_ptr, kGrid, barrier_phase, norm_wrote);
        }

        // Phase 7: Zero-LDS-Act Single-Pass Scalar-K$ ssm_out [2560, 1536] (42..43 cols/CTA, 0 spills!)
        {
            const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            typedef unsigned char ConstantByte __attribute__((opencl_constant));
            typedef std::uint32_t ConstantU32 __attribute__((opencl_constant));
            alignas(alignof(DeviceNativeQuantisedMatrixDesc)) std::uint32_t raw_wo[
                sizeof(DeviceNativeQuantisedMatrixDesc) / sizeof(std::uint32_t)];
            const auto *kwo = reinterpret_cast<const volatile ConstantU32 *>(
                ((const ConstantByte *)__builtin_amdgcn_kernarg_segment_ptr()) +
                offsetof(GroupedVerifierGDNInvocation, w_out) +
                offsetof(VerifierMatrixOperand, quantised));
#pragma unroll
            for (std::size_t wi = 0; wi < sizeof(raw_wo) / sizeof(std::uint32_t); ++wi)
                raw_wo[wi] = kwo[wi];
            const auto up_out = fast_cb::hoistUniformPlanes(
                *reinterpret_cast<const DeviceNativeQuantisedMatrixDesc *>(raw_wo), static_cast<std::uint32_t>(H));
            scalarKProj64Exact<OutCB, 16, 3>(
                up_out, static_cast<std::uint32_t>(H), c0, c1 - c0, live,
                gdn_out_q8, gdn_out_sc, gdn_out_sm, shared.p7.qh_lut, shared.p7.fold,
                [&](int row, int col, float val) __attribute__((always_inline)) {
                    auto *proj_p = phaseKernargField<
                        GroupedVerifierGDNInvocation, float *,
                        offsetof(GroupedVerifierGDNInvocation, attn_proj_out)>();
                    proj_p[static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                           static_cast<std::size_t>(col)] = val;
                });
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /** @brief Compact phase-exclusive static LDS layout for `groupedVerifierGDNCompact1FastKernel` (27.8 KB). */
    union alignas(16) VerifierGDN1Shared
    {
        float prefix[3200]; // 12,800 B (disjoint non-aliasing H=2048 M1 HC prefix LDS)
        struct
        {
            alignas(16) std::uint8_t lds_q8[4096]; //    0..4095 (4,096 B: covers Nz <= 4096)
            alignas(16) float lds_sc[128];         // 4096..4607 (  512 B)
            alignas(16) float lds_sm[128];         // 4608..5119 (  512 B)
            alignas(16) std::uint32_t qh_lut[256]; // 5120..6143 (1,024 B)
            alignas(16) float fold[16 * 64];       // 6144..10239 (4,096 B)
            int loop_tile;
        } p4;
        struct
        {
            alignas(16) float q_row[160];          //    640 B (20-float bank-disjoint stride -> 0 bank conflicts!)
            alignas(16) float k_row[160];          //    640 B
            alignas(16) float v_row[64];           //    256 B (covers 64-row in-place Rec1 on 1xMI50)
            alignas(16) float cp_slab[64][128];    // 32,768 B ([0..31] init/cp0, [32..63] cp1; or [0..63] in-place)
            float decay;
            float beta;
            int loop_rec;
        } rec;
        struct
        {
            alignas(16) float q_row[2][160];       //  1,280 B (1-pass uniform 56-CTA Nv=32 in-place spans <= 2 heads)
            alignas(16) float k_row[2][160];       //  1,280 B
            alignas(16) float v_row[76];           //    304 B (73..74 rows/CTA)
            alignas(16) float cp_slab[76][128];    // 38,912 B (total 41,808 B <= 65,536 B!)
            float decay[2];
            float beta[2];
        } rec56;
    };
    static_assert(sizeof(VerifierGDN1Shared) <= 65536u, "VerifierGDN1Shared exceeds 64 KB LDS");
#endif

    /**
     * @brief L1I-compact (< 32 KB), 0-spill (`VS=0, SS=0, PRIV=0`) MI50 canonical TP=4 M=1 (`off` mode)
     *        GDN megakernel covering all Switch #1 mixes (`row_capacity == 1`, `live in {0, 1}`, `H = 2560`,
     *        `R = 320`, `n_k = 4`, `n_v = 12`, `kp = 16`, `Q8_0`/`Q6_K`/`Q5_K`, `FP32`/`FP16`/`Q8_0` `a/b`).
     *
     * Eliminates 3 grid barriers, global `mixed_q8` traffic, `s_dcache_inv`, and LDS staging overhead via:
     *   - Phases 1-3: 3-barrier `executeM1HCPrefix1024` (P1 4-CTA norm -> P2 15-wave Split-P HC_Down ->
     *     zero-Bar-3a in-CTA 20 KB fold + 4-wave Pipe=3 HC_Up + ResidualRead -> L2-hot 10 KB `mixed_out`).
     *   - Phase 4 Pass 1: In-CTA `0.3 us` `mixed_out -> lds_q8` + `Pipe=3` LDS-broadcast `QKV`/`Z1` with
     *     register-direct fused `ShortConv1d` inside `QKV` `storeP1` (zero `qkv_out` read-back!).
     *   - Phase 4 Pass 2: 40-lane 1-shot `Z2` (CTAs `0..31`, reads `lds_q8` in-place!) || 24-CTA `AB`
     *     (CTAs `32..55`) || 4-CTA deferred `FP32` HC injection (CTAs `56..59`, `0.00 us`!).
     *   - Phase 6a..7: 1-row `Rec1` (`InPlaceQV` + `cp0` NT) + 12-CTA `GatedRMSNorm` + `Pipe=3` `ssm_out`.
     */
    template <int QkvCB, bool ABIsFP16, int ZCB = QkvCB, int OutCB = 19,
              GDNFastABMode ABMode = ABIsFP16 ? GDNFastABMode::FP16 : GDNFastABMode::FP32,
              int H = 2560, int R = 320, int Nv = 12, int Nk = 4>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierGDNCompact1FastKernel(GroupedVerifierGDNInvocation inv)
    {
        static_assert(QkvCB == 19 || QkvCB == 8 || QkvCB == 7);
        static_assert(ZCB == 19 || ZCB == 8);
        static_assert(OutCB == 19 || OutCB == 8 || OutCB == 7);
        static_assert((H == 2560 && R == 320 && Nv == 12 && Nk == 4) ||
                      (H == 2048 && R == 256 && Nv == 8 && Nk == 4) ||
                      (H == 2048 && R == 256 && Nv == 32 && Nk == 16),
                      "Compact1 GDN supports (2560,320,12,4), (2048,256,8,4), and (2048,256,32,16)");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int kGrid = 56;
        constexpr int Nz = Nv * 128;
        constexpr int Nq = Nk * 256 + Nz;
        constexpr int kHBlks = H >> 5;
        constexpr int kQkvBpw = H >> 9;
        constexpr int kOutBpw = (Nz >> 5) >> 4;
        __shared__ VerifierGDN1Shared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        using Inv = GroupedVerifierGDNInvocation;
        auto asG1 = [](float *p) __attribute__((always_inline)) -> float __attribute__((address_space(1))) * {
            return reinterpret_cast<float __attribute__((address_space(1))) *>(reinterpret_cast<std::uintptr_t>(p));
        };
        if (__builtin_expect(live == 0, 0))
        {
            const std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
            if (idx < static_cast<std::size_t>(H))
                asG1(phaseKernargField<Inv, float *, offsetof(Inv, attn_proj_out)>())[idx] = 0.0f;
            if (bid < Nv && tid == 0)
            {
                typedef unsigned char ConstantByte __attribute__((opencl_constant));
                typedef std::uint32_t ConstantU32 __attribute__((opencl_constant));
                alignas(alignof(gdn::GDNDenseCompactTransaction)) std::uint32_t raw_tx[
                    sizeof(gdn::GDNDenseCompactTransaction) / sizeof(std::uint32_t)];
                const auto *kwords = reinterpret_cast<const volatile ConstantU32 *>(
                    ((const ConstantByte *)__builtin_amdgcn_kernarg_segment_ptr()) +
                    offsetof(Inv, compact_transaction));
                for (std::size_t wi = 0; wi < sizeof(raw_tx) / sizeof(std::uint32_t); ++wi)
                    raw_tx[wi] = kwords[wi];
                const auto &tx0 = *reinterpret_cast<const gdn::GDNDenseCompactTransaction *>(raw_tx);
                if (tx0.storage != nullptr)
                {
                    gdn1024WriteCompactHeader(
                        tx0.storage, tx0.geometry.headStrideFloats(), tx0.encoding,
                        tx0.geometry.retentionProgram(), tx0.geometry.rowsPerRequest(),
                        tx0.generation, tx0.layout, tx0.arithmetic, bid, 0u, 0u);
                }
            }
            return;
        }

        auto loadKernDesc = [](std::size_t byte_off) __attribute__((always_inline)) -> DeviceNativeQuantisedMatrixDesc {
            typedef unsigned char ConstantByte __attribute__((opencl_constant));
            typedef std::uint32_t ConstantU32 __attribute__((opencl_constant));
            alignas(alignof(DeviceNativeQuantisedMatrixDesc)) std::uint32_t raw[
                sizeof(DeviceNativeQuantisedMatrixDesc) / sizeof(std::uint32_t)];
            const auto *kw = reinterpret_cast<const volatile ConstantU32 *>(
                ((const ConstantByte *)__builtin_amdgcn_kernarg_segment_ptr()) + byte_off);
#pragma unroll
            for (std::size_t wi = 0; wi < sizeof(raw) / sizeof(std::uint32_t); ++wi)
                raw[wi] = kw[wi];
            return *reinterpret_cast<const DeviceNativeQuantisedMatrixDesc *>(raw);
        };

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, 1, H, R, tail_off);
        std::uint32_t *bar_ptr = hc_sc.bar;
        unsigned barrier_phase = 0u;

        // Phases 1-3: 3-barrier M=1 HC Prefix (leaves mixed_out L2-hot, ZERO s_dcache_inv!)
        executeM1HCPrefix1024<H, R>(inv.hc, hc_sc, shared.prefix, barrier_phase);

        // Phase 4: In-CTA 0.3 us MixedQ8 -> Pass 1 Pipe=3 QKV(+fused ShortConv1d)/Z1 -> (Pass 2 on H=2560, single-pass on H=2048!)
        {
            const float *mixed_p = phaseKernargField<
                Inv, float *, offsetof(Inv, hc) + offsetof(VerifierHCPrefixArgs, mixed_out)>();
            stageMixedQ8M1ToLds<QkvCB == 7, H>(mixed_p, shared.p4.lds_q8, shared.p4.lds_sc, shared.p4.lds_sm, tid);
            if constexpr (QkvCB == 8 || ZCB == 8)
            {
                if (tid >= 640 && tid < 896)
                {
                    const std::uint32_t b = static_cast<std::uint32_t>(tid - 640);
                    auto map2 = [](std::uint32_t q) -> std::uint32_t {
                        return ((q & 2u) ? 0x00u : 0xE0u) | ((q & 1u) << 4u);
                    };
                    shared.p4.qh_lut[b] = map2(b & 3u) |
                                          (map2((b >> 2u) & 3u) << 8u) |
                                          (map2((b >> 4u) & 3u) << 16u) |
                                          (map2((b >> 6u) & 3u) << 24u);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(shared.p4.lds_q8);
            constexpr int kQCtas = Nq >> 6; // 40 for 2560, 32 for 2048 TP4, 128 for 2048 1xMI50
            constexpr int kZCtas = Nz >> 6; // 24 for 2560, 16 for 2048 TP4, 64 for 2048 1xMI50
            auto runP1Tile = [&](int tile_u) __attribute__((always_inline)) {
                const bool is_q = (tile_u < kQCtas);
                const int p1_c0 = __builtin_amdgcn_readfirstlane(is_q ? (tile_u << 6) : ((tile_u - kQCtas) << 6));
                const std::uint32_t p1_n = is_q ? static_cast<std::uint32_t>(Nq) : static_cast<std::uint32_t>(Nz);
                const auto p1_desc = loadKernDesc(
                    is_q ? (offsetof(Inv, w_qkv) + offsetof(VerifierMatrixOperand, quantised))
                         : (offsetof(Inv, w_z) + offsetof(VerifierMatrixOperand, quantised)));
                const auto p1_up = fast_cb::hoistUniformPlanes(p1_desc, p1_n);

                auto storeP1 = [&](int col, float val) __attribute__((always_inline)) {
                    if (is_q)
                    {
                        asG1(phaseKernargField<Inv, float *, offsetof(Inv, qkv_out)>())[col] = val;
                        // Register-direct fused M=1 ShortConv1d (0-ULP bit-identical, zero qkv_out read-back!)
                        const float *cw = phaseKernargField<Inv, const float *, offsetof(Inv, conv_weight)>();
                        const float *cb = phaseKernargField<Inv, const float *, offsetof(Inv, conv_bias)>();
                        const float *cs = phaseKernargField<Inv, const float *, offsetof(Inv, conv_state)>();
                        const uint4 w4 = fast_cb::loadG4<false>(cw + static_cast<std::size_t>(col) * 4u);
                        const float bias = cb ? __uint_as_float(fast_cb::loadG32<false>(cb + col)) : 0.0f;
                        const float *init = cs + static_cast<std::size_t>(col) * 3u;
                        const float i0 = __uint_as_float(fast_cb::loadG32<false>(init + 0));
                        const float i1 = __uint_as_float(fast_cb::loadG32<false>(init + 1));
                        const float i2 = __uint_as_float(fast_cb::loadG32<false>(init + 2));
                        float csum = 0.0f;
                        csum += i0 * __uint_as_float(w4.x);
                        csum += i1 * __uint_as_float(w4.y);
                        csum += i2 * __uint_as_float(w4.z);
                        csum += val * __uint_as_float(w4.w);
                        if (cb)
                            csum += bias;
                        asG1(phaseKernargField<Inv, float *, offsetof(Inv, gdn_recurrence_in)>())[col] = csum / (1.0f + expf(-csum));
                        float *conv_dst = phaseKernargField<Inv, float *, offsetof(Inv, conv_snapshots)>();
                        if (!conv_dst)
                            conv_dst = phaseKernargField<Inv, float *, offsetof(Inv, conv_state_mut)>();
                        auto *snap = asG1(conv_dst) + static_cast<std::size_t>(col) * 3u;
                        snap[0] = i1; snap[1] = i2; snap[2] = val;
                    }
                    else
                    {
                        asG1(phaseKernargField<Inv, float *, offsetof(Inv, z_out)>())[col] = val;
                    }
                };

                constexpr int kGdnAux = (Nv == 8) ? 2 : 0;
                if constexpr (QkvCB == ZCB)
                {
                    ldsBroadcastProj64M1Exact<QkvCB, kQkvBpw, kGdnAux>(
                        p1_up, 0u, p1_c0, 64, lds_q8_i4, shared.p4.lds_sc, shared.p4.lds_sm,
                        shared.p4.qh_lut, shared.p4.fold, storeP1);
                }
                else if (is_q)
                {
                    ldsBroadcastProj64M1Exact<QkvCB, kQkvBpw, kGdnAux>(
                        p1_up, static_cast<std::uint32_t>(Nq), p1_c0, 64, lds_q8_i4, shared.p4.lds_sc, shared.p4.lds_sm,
                        shared.p4.qh_lut, shared.p4.fold, storeP1);
                }
                else
                {
                    ldsBroadcastProj64M1Exact<ZCB, kQkvBpw, kGdnAux>(
                        p1_up, static_cast<std::uint32_t>(Nz), p1_c0, 64, lds_q8_i4, shared.p4.lds_sc, shared.p4.lds_sm,
                        shared.p4.qh_lut, shared.p4.fold, storeP1);
                }
            };

            if constexpr (Nv == 32)
            {
                // Passes 0..2: 3 full waves of 56 CTAs covering all 128 QKV tiles + first 40 Z tiles (z[0..2559]).
#pragma unroll 1
                for (int pass = 0; pass < 3; ++pass)
                {
                    runP1Tile(bid + pass * kGrid);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                // Pass 3: 48 CTAs (0..47) finish remaining 1,536 Z cols (32 cols/CTA) CONCURRENTLY with
                //         4 CTAs (48..51) full 16-wave AB (64 cols) || 4 CTAs (52..55) FP32 Inj!
                if (bid < 48)
                {
                    const int z_rem0 = __builtin_amdgcn_readfirstlane(2560 + (bid << 5));
                    const auto wz_up = fast_cb::hoistUniformPlanes(
                        loadKernDesc(offsetof(Inv, w_z) + offsetof(VerifierMatrixOperand, quantised)),
                        static_cast<std::uint32_t>(Nz));
                    ldsBroadcastProj64M1Exact<ZCB, kQkvBpw>(
                        wz_up, static_cast<std::uint32_t>(Nz), z_rem0, 32,
                        lds_q8_i4, shared.p4.lds_sc, shared.p4.lds_sm, shared.p4.qh_lut, shared.p4.fold,
                        [&](int col, float val) __attribute__((always_inline)) {
                            asG1(phaseKernargField<Inv, float *, offsetof(Inv, z_out)>())[col] = val;
                        });
                }
            }
            else if (H == 2560 || bid < (kQCtas + kZCtas))
            {
                runP1Tile(bid);
                if constexpr (H == 2560)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            // Pass 2 on H=2560 (32-CTA Z2 || 20-CTA AB || 4-CTA Inj); on H=2048 TP4 runs in Pass 1; on 1xMI50 (Nv=32) runs concurrently in Pass 3!
            if constexpr (H == 2560)
            {
            if (bid < 32)
            {
                const auto wz_desc = loadKernDesc(offsetof(Inv, w_z) + offsetof(VerifierMatrixOperand, quantised));
                float *z_out_p = phaseKernargField<Inv, float *, offsetof(Inv, z_out)>();
                tailLDS32ProjM1Exact<ZCB, Nz>(
                    wz_desc, 1024, bid, lds_q8_i4, shared.p4.lds_sc,
                    shared.p4.qh_lut, shared.p4.fold, z_out_p);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                tailLDS32ProjM1Exact<ZCB, Nz>(
                    wz_desc, 1280, bid, lds_q8_i4, shared.p4.lds_sc,
                    shared.p4.qh_lut, shared.p4.fold, z_out_p);
            }
            }
            const bool do_ab = (H == 2560) ? (bid >= 32 && bid < 52) : (bid >= 48 && bid < 52);
            const bool do_inj = (bid >= 52);
            if (do_ab)
            {
                const int c_ab = (H == 2560)
                    ? ((wave == 0) ? (bid - 32) : ((wave == 1 && bid < 36) ? (20 + (bid - 32)) : -1))
                    : ((Nv == 32)
                           ? ((bid - 48) * 16 + wave)
                           : ((wave < 4) ? ((bid - 48) * 4 + wave) : -1));
                if (c_ab >= 0)
                {
                    const bool is_a = (c_ab < Nv);
                    const int col = is_a ? c_ab : (c_ab - Nv);
                    const std::size_t op_off = is_a ? offsetof(Inv, w_a) : offsetof(Inv, w_b);
                    auto *dst = asG1(is_a
                        ? phaseKernargField<Inv, float *, offsetof(Inv, a_out)>()
                        : phaseKernargField<Inv, float *, offsetof(Inv, b_out)>());
                    if constexpr (ABMode == GDNFastABMode::Q8_0)
                    {
                        const int kp_in = is_a
                            ? phaseKernargField<Inv, int, offsetof(Inv, w_a) + offsetof(VerifierMatrixOperand, k_partitions)>()
                            : phaseKernargField<Inv, int, offsetof(Inv, w_b) + offsetof(VerifierMatrixOperand, k_partitions)>();
                        const int kb = (kp_in > 0) ? ((kp_in > kHBlks) ? kHBlks : kp_in) : 1;
                        const int stride = (kHBlks + kb - 1) / kb;
                        const auto up = fast_cb::hoistUniformPlanes(
                            loadKernDesc(op_off + offsetof(VerifierMatrixOperand, quantised)),
                            static_cast<std::uint32_t>(Nv));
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
                                const int b_end = (b_begin + stride < kHBlks) ? (b_begin + stride) : kHBlks;
#pragma unroll 1
                                for (int b = b_begin; b < b_end; ++b)
                                {
                                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                    const uint4 w0 = fast_cb::loadBufL1D4(rwp, lin << 5u);
                                    const uint4 w1 = fast_cb::loadBufL1D4(rwp, (lin << 5u) | 16u);
                                    const std::uint16_t sv = fast_cb::loadBufL1D16(rws, lin << 1u);
                                    const int4 x0 = lds_q8_i4[b << 1];
                                    const int4 x1 = lds_q8_i4[(b << 1) | 1];
                                    const float as = shared.p4.lds_sc[b];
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
                                                  dlo + dhi, __half2float(__ushort_as_half(sv)), as));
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
                            dst[col] = running;
                    }
                    else
                    {
                        const float *x_g = fast_cb::uniformPtr(
                            phaseKernargField<Inv, float *, offsetof(Inv, hc) + offsetof(VerifierHCPrefixArgs, mixed_out)>());
                        const void *fw = is_a
                            ? phaseKernargField<Inv, const void *, offsetof(Inv, w_a) + offsetof(VerifierMatrixOperand, floating_weights)>()
                            : phaseKernargField<Inv, const void *, offsetof(Inv, w_b) + offsetof(VerifierMatrixOperand, floating_weights)>();
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        if constexpr (ABMode == GDNFastABMode::FP16)
                        {
                            const auto *w_h = fast_cb::uniformPtr(
                                static_cast<const std::uint16_t *>(fw) + static_cast<std::size_t>(col) * static_cast<std::size_t>(H));
                            const bool rne_act = is_a
                                ? phaseKernargField<Inv, bool, offsetof(Inv, w_a) + offsetof(VerifierMatrixOperand, fp16_rne_activation)>()
                                : phaseKernargField<Inv, bool, offsetof(Inv, w_b) + offsetof(VerifierMatrixOperand, fp16_rne_activation)>();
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
                            for (int base = 0; base < (H - 512); base += 512)
                            {
                                ldAB16(base + 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                                csAB16(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                                ldAB16(base + 512, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                                csAB16(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            }
                            ldAB16(H - 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            csAB16(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            csAB16(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        }
                        else
                        {
                            const float *w_g = fast_cb::uniformPtr(
                                static_cast<const float *>(fw) + static_cast<std::size_t>(col) * static_cast<std::size_t>(H));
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
                            for (int base = 0; base < (H - 512); base += 512)
                            {
                                ldAB32(base + 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                                csAB32(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                                ldAB32(base + 512, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                                csAB32(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            }
                            ldAB32(H - 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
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
                            dst[col] = val;
                    }
                }
            }
            else if (do_inj)
            {
                auto *inj_out = phaseKernargField<
                    Inv, float *, offsetof(Inv, hc) + offsetof(VerifierHCPrefixArgs, injection_out)>();
                const auto inj_enc = phaseKernargField<
                    Inv, WeightEncoding,
                    offsetof(Inv, hc) + offsetof(VerifierHCPrefixArgs, injection) + offsetof(VerifierMatrixOperand, encoding)>();
                if (inj_out != nullptr && inj_enc == WeightEncoding::FP32)
                {
                    VerifierHCPrefixArgs hc_inj{};
                    hc_inj.injection_out = inj_out;
                    hc_inj.injection.encoding = inj_enc;
                    hc_inj.normalized_out = phaseKernargField<
                        Inv, float *, offsetof(Inv, hc) + offsetof(VerifierHCPrefixArgs, normalized_out)>();
                    hc_inj.injection.floating_weights = phaseKernargField<
                        Inv, const void *,
                        offsetof(Inv, hc) + offsetof(VerifierHCPrefixArgs, injection) + offsetof(VerifierMatrixOperand, floating_weights)>();
                    runDeferredFP32InjectionM1Cta<H>(hc_inj, bid - 52, shared.p4.fold);
                }
            }
        }
        gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, true);

        // Phase 6a: 1-Row ValueMajor Recurrence (`cph = 4` for Nv=12/32, `cph = 7` for Nv=8) + Async cp0 NT stream
        {
            constexpr int key_span = Nk << 7;
            constexpr int cph = (Nv == 8) ? 7 : 4;
            constexpr int kTotalRecChunks = Nv * cph; // 48 (2560), 56 (2048 TP4), 128 (2048 1xMI50)
            auto runRecChunk = [&](int rec_idx_u, bool wide64_inplace) __attribute__((always_inline)) {
            typedef unsigned char ConstantByte __attribute__((opencl_constant));
            typedef std::uint32_t ConstantU32 __attribute__((opencl_constant));
            alignas(alignof(gdn::GDNDenseCompactTransaction)) std::uint32_t raw_tx[
                sizeof(gdn::GDNDenseCompactTransaction) / sizeof(std::uint32_t)];
            const auto *kwords = reinterpret_cast<const volatile ConstantU32 *>(
                ((const ConstantByte *)__builtin_amdgcn_kernarg_segment_ptr()) +
                offsetof(Inv, compact_transaction));
#pragma unroll
            for (std::size_t wi = 0; wi < sizeof(raw_tx) / sizeof(std::uint32_t); ++wi)
                raw_tx[wi] = kwords[wi];
            const auto &tx = *reinterpret_cast<const gdn::GDNDenseCompactTransaction *>(raw_tx);

            const bool in_place_rec = (tx.storage == nullptr);
            float *rec_mut_base = in_place_rec
                ? phaseKernargField<Inv, float *, offsetof(Inv, rec_state_mut)>()
                : nullptr;
            const std::uint32_t head_stride_f = static_cast<std::uint32_t>(tx.geometry.headStrideFloats());
            const std::uint32_t cp_offset_f = static_cast<std::uint32_t>(tx.geometry.checkpointOffsetFloats());
            const std::uint32_t cp_stride_f = static_cast<std::uint32_t>(tx.geometry.checkpointStrideFloats());
            const std::uint32_t rec_offset_f = static_cast<std::uint32_t>(tx.geometry.recordsOffsetFloats());
            const gdn::GDNDenseRetentionProgram ret_prog = tx.geometry.retentionProgram();
            const int tx_rows_cap = tx.geometry.rowsPerRequest();
            const bool full_snapshots = !in_place_rec && gdn1024IsFullSnapshotRetention(ret_prog, 1, tx_rows_cap);
            const bool retain_rec = !in_place_rec && !full_snapshots;
            int tid_r = static_cast<int>(threadIdx.x);
            if constexpr (kTotalRecChunks > kGrid)
                asm volatile("" : "+v"(tid_r));
            const int wave_r = __builtin_amdgcn_readfirstlane(tid_r >> 6);
            const int lane_r = tid_r & 63;
            const int h = wide64_inplace ? (rec_idx_u >> 1) : ((cph == 4) ? (rec_idx_u >> 2) : (rec_idx_u / cph));
            const int chunk = wide64_inplace ? (rec_idx_u & 1) : ((cph == 4) ? (rec_idx_u & 3) : (rec_idx_u - h * cph));
            const int vi_begin = wide64_inplace ? (chunk << 6) : ((cph == 4) ? (chunk << 5) : ((chunk * 128) / cph));
            const int vi_end = wide64_inplace ? ((chunk + 1) << 6) : ((cph == 4) ? ((chunk + 1) << 5) : (((chunk + 1) * 128) / cph));
            const int vi_cnt = wide64_inplace ? 64 : ((cph == 4) ? 32 : (vi_end - vi_begin));
            int src_h = (h + phaseKernargField<Inv, int, offsetof(Inv, global_v_offset)>()) % Nk;
            if (src_h < 0)
                src_h += Nk;
            float *compact_head = tx.storage + static_cast<std::size_t>(h) * head_stride_f;
            const float *gdn_in = phaseKernargField<Inv, float *, offsetof(Inv, gdn_recurrence_in)>();

            if (wave_r == 0)
            {
                const float *q_ptr = gdn_in + static_cast<std::size_t>(src_h) * 128u;
                const float *k_ptr = q_ptr + static_cast<std::size_t>(key_span);
                const float q0 = __uint_as_float(fast_cb::loadG32<false>(q_ptr + lane_r));
                const float q1 = __uint_as_float(fast_cb::loadG32<false>(q_ptr + lane_r + 64));
                const float k0 = __uint_as_float(fast_cb::loadG32<false>(k_ptr + lane_r));
                const float k1 = __uint_as_float(fast_cb::loadG32<false>(k_ptr + lane_r + 64));
                const bool use_l2 = phaseKernargField<Inv, bool, offsetof(Inv, use_qk_l2norm)>();
                float q_inv = rsqrtf(128.0f);
                float k_inv = 1.0f;
                if (use_l2)
                {
#pragma clang fp contract(off)
                    float qs0 = q0 * q0, qs1 = q1 * q1;
                    float ks0 = k0 * k0, ks1 = k1 * k1;
                    qs0 += __shfl_xor(qs0, 32); qs1 += __shfl_xor(qs1, 32);
                    ks0 += __shfl_xor(ks0, 32); ks1 += __shfl_xor(ks1, 32);
                    qs0 += swizzleXorFloat1024<16>(qs0); qs1 += swizzleXorFloat1024<16>(qs1);
                    ks0 += swizzleXorFloat1024<16>(ks0); ks1 += swizzleXorFloat1024<16>(ks1);
                    qs0 += swizzleXorFloat1024<8>(qs0); qs1 += swizzleXorFloat1024<8>(qs1);
                    ks0 += swizzleXorFloat1024<8>(ks0); ks1 += swizzleXorFloat1024<8>(ks1);
                    qs0 += swizzleXorFloat1024<4>(qs0); qs1 += swizzleXorFloat1024<4>(qs1);
                    ks0 += swizzleXorFloat1024<4>(ks0); ks1 += swizzleXorFloat1024<4>(ks1);
                    qs0 += swizzleXorFloat1024<2>(qs0); qs1 += swizzleXorFloat1024<2>(qs1);
                    ks0 += swizzleXorFloat1024<2>(ks0); ks1 += swizzleXorFloat1024<2>(ks1);
                    qs0 += swizzleXorFloat1024<1>(qs0); qs1 += swizzleXorFloat1024<1>(qs1);
                    ks0 += swizzleXorFloat1024<1>(ks0); ks1 += swizzleXorFloat1024<1>(ks1);
                    q_inv = rsqrtf(128.0f) / sqrtf((qs0 + qs1) + 1e-6f);
                    k_inv = 1.0f / sqrtf((ks0 + ks1) + 1e-6f);
                }
                const int qk_idx0 = ((lane_r >> 4) * 20) + (lane_r & 15);
                shared.rec.q_row[qk_idx0] = q0 * q_inv;
                shared.rec.q_row[qk_idx0 + 80] = q1 * q_inv;
                const float kn0 = use_l2 ? (k0 * k_inv) : k0;
                const float kn1 = use_l2 ? (k1 * k_inv) : k1;
                shared.rec.k_row[qk_idx0] = kn0;
                shared.rec.k_row[qk_idx0 + 80] = kn1;
                if (retain_rec && chunk == 0)
                {
                    auto *record_ptr = asG1(compact_head + rec_offset_f);
                    record_ptr[lane_r] = kn0;
                    record_ptr[lane_r + 64] = kn1;
                }
            }
            else if (wave_r == 1)
            {
                if (lane_r < vi_cnt)
                {
                    shared.rec.v_row[lane_r] = __uint_as_float(fast_cb::loadG32<false>(
                        gdn_in + static_cast<std::size_t>(key_span * 2) +
                        static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi_begin + lane_r)));
                }
                if (lane_r == 0)
                {
                    const float dt_h_v = __uint_as_float(fast_cb::loadG32<false>(
                        phaseKernargField<Inv, const float *, offsetof(Inv, dt_bias)>() + h));
                    const float alog_h_v = __uint_as_float(fast_cb::loadG32<false>(
                        phaseKernargField<Inv, const float *, offsetof(Inv, A_log)>() + h));
                    const float a_raw = __uint_as_float(fast_cb::loadG32<false>(
                        phaseKernargField<Inv, float *, offsetof(Inv, a_out)>() + h));
                    const float b_raw = __uint_as_float(fast_cb::loadG32<false>(
                        phaseKernargField<Inv, float *, offsetof(Inv, b_out)>() + h));
                    const float x = a_raw + dt_h_v;
                    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                    const float dec = expf(alog_h_v * sp);
                    shared.rec.decay = dec;
                    shared.rec.beta = 1.0f / (1.0f + expf(-b_raw));
                    if (retain_rec && chunk == 0)
                        asG1(compact_head)[rec_offset_f + tx.geometry.recordDecayOffsetFloats()] = dec;
                }
            }
            else if (wave_r >= 8)
            {
                const int t512 = ((wave_r - 8) << 6) | lane_r;
                const int n_f4 = vi_cnt * 32;
                const float *init_base = in_place_rec ? rec_mut_base : tx.initial_state;
                const auto r_init = fast_cb::makeSlcBufferRsrc(
                    init_base +
                    static_cast<std::size_t>(h) * (128u * 128u) +
                    static_cast<std::size_t>(vi_begin) * 128u);
                auto *slab4 = reinterpret_cast<uint4 *>(shared.rec.cp_slab[0]);
                if (wide64_inplace)
                {
                    // 64 rows * 32 uint4/row = 2,048 uint4 = 4 loads/thread across 512 threads!
                    const uint4 u0 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512) << 4u);
                    const uint4 u1 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512 + 512) << 4u);
                    const uint4 u2 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512 + 1024) << 4u);
                    const uint4 u3 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512 + 1536) << 4u);
                    slab4[t512] = u0;
                    slab4[t512 + 512] = u1;
                    slab4[t512 + 1024] = u2;
                    slab4[t512 + 1536] = u3;
                }
                else
                {
                    const uint4 u0 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512) << 4u);
                    uint4 u1{};
                    const bool has1 = (t512 + 512 < n_f4);
                    if (has1)
                        u1 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512 + 512) << 4u);
                    slab4[t512] = u0;
                    if (has1)
                        slab4[t512 + 512] = u1;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            std::uint32_t suppressed_cp_mask = 0u;
            const int rec_waves = wide64_inplace ? 8 : 4;
            if (wave_r < rec_waves)
            {
                const int gl = tid_r & 7;
                const int seg = gl & 1;
                const int local_vi = tid_r >> 3;
                const int key_begin = gl << 4;
                const int qk_begin = gl * 20;
                const bool rec_active = (local_vi < vi_cnt);
                const int vi = vi_begin + (rec_active ? local_vi : 0);
                const std::size_t vi_coal0 = static_cast<std::size_t>(vi) * 128u + static_cast<std::size_t>(gl << 2);
                constexpr unsigned completed = 1u;
                const bool is_cp_row = ((completed % gdn::GDNDenseCompactGeometry::checkpoint_interval) == 0u);
                bool write_cp = false;
                if (retain_rec && is_cp_row)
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
                    float state[16];
                    const float4 *srow = reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi] + key_begin);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        const float4 r4 = srow[i];
                        state[i * 4 + 0] = r4.x; state[i * 4 + 1] = r4.y;
                        state[i * 4 + 2] = r4.z; state[i * 4 + 3] = r4.w;
                    }
                    const float decay = shared.rec.decay;
                    const float beta = shared.rec.beta;
                    const float4 *kp = reinterpret_cast<const float4 *>(shared.rec.k_row + qk_begin);
                    const float v_val = shared.rec.v_row[local_vi];
                    {
#pragma clang fp contract(off)
#pragma unroll
                        for (int i = 0; i < 16; ++i)
                            state[i] = state[i] * decay;
                    }
                    float kv_7 = 0.0f;
                    if constexpr (kTotalRecChunks > kGrid)
                    {
#pragma clang fp contract(off)
                        float a0 = 0.0f;
                        if (seg == 0)
                        {
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                const float4 k4 = kp[i];
                                a0 = fmaf(state[i * 4 + 0], k4.x, a0);
                                a0 = fmaf(state[i * 4 + 1], k4.y, a0);
                                a0 = fmaf(state[i * 4 + 2], k4.z, a0);
                                a0 = fmaf(state[i * 4 + 3], k4.w, a0);
                            }
                        }
                        float a1 = __uint_as_float(static_cast<unsigned>(
                            __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(a0)), 0xA0, 0xF, 0xF, true)));
                        if (seg == 1)
                        {
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                const float4 k4 = kp[i];
                                a1 = fmaf(state[i * 4 + 0], k4.x, a1);
                                a1 = fmaf(state[i * 4 + 1], k4.y, a1);
                                a1 = fmaf(state[i * 4 + 2], k4.z, a1);
                                a1 = fmaf(state[i * 4 + 3], k4.w, a1);
                            }
                        }
                        const auto shr2 = [](float v) __attribute__((always_inline)) -> float {
                            return __uint_as_float(static_cast<unsigned>(
                                __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(v)), 0x112, 0xF, 0xF, true)));
                        };
                        const float t0 = shr2(a1);
                        float zero = 0.0f;
                        __asm__ volatile("" : "+v"(zero));
                        float acc = (zero + t0) + a1;
                        acc = shr2(acc) + a1;
                        acc = shr2(acc) + a1;
                        kv_7 = acc;
                    }
                    else
                    {
                        float4 kv[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            kv[i] = kp[i];
                        kv_7 = gdn1024OrderedQuarterDot16Lane7Dpp(state, kv, seg);
                    }
                    const float d7 = (v_val - kv_7) * beta;
                    if (retain_rec && gl == 7)
                    {
                        asG1(compact_head)[rec_offset_f +
                                           tx.geometry.recordCorrectionOffsetFloats() +
                                           static_cast<std::size_t>(vi)] = d7;
                    }
                    const float delta = __uint_as_float(
                        __builtin_amdgcn_ds_swizzle(__float_as_uint(d7), (7 << 5) | 0x18));
                    float out_7 = 0.0f;
                    if constexpr (kTotalRecChunks > kGrid)
                    {
#pragma clang fp contract(off)
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                        {
                            const float4 k4 = kp[i];
                            state[i * 4 + 0] = fmaf(delta, k4.x, state[i * 4 + 0]);
                            state[i * 4 + 1] = fmaf(delta, k4.y, state[i * 4 + 1]);
                            state[i * 4 + 2] = fmaf(delta, k4.z, state[i * 4 + 2]);
                            state[i * 4 + 3] = fmaf(delta, k4.w, state[i * 4 + 3]);
                        }
                        const float4 *qp = reinterpret_cast<const float4 *>(shared.rec.q_row + qk_begin);
                        float a0 = 0.0f;
                        if (seg == 0)
                        {
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                const float4 q4 = qp[i];
                                a0 = fmaf(state[i * 4 + 0], q4.x, a0);
                                a0 = fmaf(state[i * 4 + 1], q4.y, a0);
                                a0 = fmaf(state[i * 4 + 2], q4.z, a0);
                                a0 = fmaf(state[i * 4 + 3], q4.w, a0);
                            }
                        }
                        float a1 = __uint_as_float(static_cast<unsigned>(
                            __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(a0)), 0xA0, 0xF, 0xF, true)));
                        if (seg == 1)
                        {
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                const float4 q4 = qp[i];
                                a1 = fmaf(state[i * 4 + 0], q4.x, a1);
                                a1 = fmaf(state[i * 4 + 1], q4.y, a1);
                                a1 = fmaf(state[i * 4 + 2], q4.z, a1);
                                a1 = fmaf(state[i * 4 + 3], q4.w, a1);
                            }
                        }
                        const auto shr2 = [](float v) __attribute__((always_inline)) -> float {
                            return __uint_as_float(static_cast<unsigned>(
                                __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(v)), 0x112, 0xF, 0xF, true)));
                        };
                        const float t0 = shr2(a1);
                        float zero = 0.0f;
                        __asm__ volatile("" : "+v"(zero));
                        float acc = (zero + t0) + a1;
                        acc = shr2(acc) + a1;
                        acc = shr2(acc) + a1;
                        out_7 = acc;
                    }
                    else
                    {
                        float4 kv[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            kv[i] = kp[i];
                        {
#pragma clang fp contract(off)
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                state[i * 4 + 0] = fmaf(delta, kv[i].x, state[i * 4 + 0]);
                                state[i * 4 + 1] = fmaf(delta, kv[i].y, state[i * 4 + 1]);
                                state[i * 4 + 2] = fmaf(delta, kv[i].z, state[i * 4 + 2]);
                                state[i * 4 + 3] = fmaf(delta, kv[i].w, state[i * 4 + 3]);
                                __builtin_amdgcn_sched_barrier(0);
                                kv[i] = reinterpret_cast<const float4 *>(shared.rec.q_row + qk_begin)[i];
                            }
                        }
                        out_7 = gdn1024OrderedQuarterDot16Lane7Dpp(state, kv, seg);
                    }
                    if (gl == 7)
                    {
                        if constexpr (Nv == 8)
                        {
                            constexpr std::size_t kTailOff = hcPrefixScratchBytes(1, H, R);
                            auto *raw_attn_g1 = asG1(reinterpret_cast<float *>(
                                static_cast<std::uint8_t *>(
                                    phaseKernargField<Inv, void *, offsetof(Inv, scratch)>()) +
                                kTailOff));
                            raw_attn_g1[static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi)] = out_7;
                        }
                        else
                        {
                            asG1(phaseKernargField<Inv, float *, offsetof(Inv, attn_output)>())[
                                static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi)] = out_7;
                        }
                    }
                    if (in_place_rec || write_cp)
                    {
                        const std::size_t cp_slot = full_snapshots
                            ? 1u
                            : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                        // In wide64_inplace, each lane's own row cp_slab[local_vi] is exclusively owned by its 8-lane
                        // group (within the same wave -> already done reading cp_slab[local_vi] before computing state!).
                        float4 *csrow = reinterpret_cast<float4 *>(
                            shared.rec.cp_slab[wide64_inplace ? local_vi : (32 + local_vi)]);
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            csrow[(gl << 2) + i] = make_float4(
                                state[i * 4 + 0], state[i * 4 + 1], state[i * 4 + 2], state[i * 4 + 3]);
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        float *cp_base = in_place_rec
                            ? (rec_mut_base + static_cast<std::size_t>(h) * (128u * 128u))
                            : (compact_head + cp_offset_f + cp_slot * static_cast<std::size_t>(cp_stride_f));
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            fast_cb::storeG4NT(
                                reinterpret_cast<float4 *>(cp_base + vi_coal0 + static_cast<std::size_t>(i) * 32u),
                                csrow[i * 8 + gl]);
                    }
                }
            }
            else if (!in_place_rec && wave_r >= 12)
            {
                const int t256 = ((wave_r - 12) << 6) | lane_r;
                float4 *dst_cp0 = reinterpret_cast<float4 *>(
                    compact_head + cp_offset_f + static_cast<std::size_t>(vi_begin) * 128u);
                const float4 *src_lds = reinterpret_cast<const float4 *>(shared.rec.cp_slab[0]);
                if constexpr (cph == 4)
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        fast_cb::storeG4NT(dst_cp0 + t256 + j * 256, src_lds[t256 + j * 256]);
                }
                else
                {
                    const int n_f4 = vi_cnt * 32;
                    for (int i = t256; i < n_f4; i += 256)
                        fast_cb::storeG4NT(dst_cp0 + i, src_lds[i]);
                }
            }

            if (!in_place_rec && chunk == 0 && tid_r == 0)
            {
                gdn1024WriteCompactHeader(
                    tx.storage, head_stride_f, tx.encoding,
                    ret_prog, tx_rows_cap, tx.generation,
                    tx.layout, tx.arithmetic,
                    h, 1u, 1u, suppressed_cp_mask);
            }
            };
            if constexpr (kTotalRecChunks > kGrid)
            {
                const bool is_inplace_fast =
                    (phaseKernargField<Inv, float *, offsetof(Inv, compact_transaction) + offsetof(gdn::GDNDenseCompactTransaction, storage)>() == nullptr);
                if (__builtin_expect(is_inplace_fast, 1))
                {
                    // 1-pass uniform 56-CTA in-place recurrence for Nv=32 (4,096 rows / 56 = 73..74 rows/CTA, <= 2 heads/CTA)!
                    const int g0 = __builtin_amdgcn_readfirstlane((bid * (Nv * 128)) / kGrid);
                    const int g1 = __builtin_amdgcn_readfirstlane(((bid + 1) * (Nv * 128)) / kGrid);
                    const int g_cnt = __builtin_amdgcn_readfirstlane(g1 - g0); // 73 or 74 <= 76
                    const int h0 = __builtin_amdgcn_readfirstlane(g0 >> 7);
                    const int h1 = __builtin_amdgcn_readfirstlane((g1 - 1) >> 7);
                    const bool has_h1 = (h1 != h0);
                    const float *gdn_in = phaseKernargField<Inv, float *, offsetof(Inv, gdn_recurrence_in)>();
                    float *rec_mut_base = phaseKernargField<Inv, float *, offsetof(Inv, rec_state_mut)>();

                    auto stageHeadQK = [&](int slot, int h_idx) __attribute__((always_inline)) {
                        int src_h = (h_idx + phaseKernargField<Inv, int, offsetof(Inv, global_v_offset)>()) % Nk;
                        if (src_h < 0) src_h += Nk;
                        const float *q_ptr = gdn_in + static_cast<std::size_t>(src_h) * 128u;
                        const float *k_ptr = q_ptr + static_cast<std::size_t>(key_span);
                        const float q0 = __uint_as_float(fast_cb::loadG32<false>(q_ptr + lane));
                        const float q1 = __uint_as_float(fast_cb::loadG32<false>(q_ptr + lane + 64));
                        const float k0 = __uint_as_float(fast_cb::loadG32<false>(k_ptr + lane));
                        const float k1 = __uint_as_float(fast_cb::loadG32<false>(k_ptr + lane + 64));
                        const bool use_l2 = phaseKernargField<Inv, bool, offsetof(Inv, use_qk_l2norm)>();
                        float q_inv = rsqrtf(128.0f);
                        float k_inv = 1.0f;
                        if (use_l2)
                        {
#pragma clang fp contract(off)
                            float qs0 = q0 * q0, qs1 = q1 * q1;
                            float ks0 = k0 * k0, ks1 = k1 * k1;
                            qs0 += __shfl_xor(qs0, 32); qs1 += __shfl_xor(qs1, 32);
                            ks0 += __shfl_xor(ks0, 32); ks1 += __shfl_xor(ks1, 32);
                            qs0 += swizzleXorFloat1024<16>(qs0); qs1 += swizzleXorFloat1024<16>(qs1);
                            ks0 += swizzleXorFloat1024<16>(ks0); ks1 += swizzleXorFloat1024<16>(ks1);
                            qs0 += swizzleXorFloat1024<8>(qs0); qs1 += swizzleXorFloat1024<8>(qs1);
                            ks0 += swizzleXorFloat1024<8>(ks0); ks1 += swizzleXorFloat1024<8>(ks1);
                            qs0 += swizzleXorFloat1024<4>(qs0); qs1 += swizzleXorFloat1024<4>(qs1);
                            ks0 += swizzleXorFloat1024<4>(ks0); ks1 += swizzleXorFloat1024<4>(ks1);
                            qs0 += swizzleXorFloat1024<2>(qs0); qs1 += swizzleXorFloat1024<2>(qs1);
                            ks0 += swizzleXorFloat1024<2>(ks0); ks1 += swizzleXorFloat1024<2>(ks1);
                            qs0 += swizzleXorFloat1024<1>(qs0); qs1 += swizzleXorFloat1024<1>(qs1);
                            ks0 += swizzleXorFloat1024<1>(ks0); ks1 += swizzleXorFloat1024<1>(ks1);
                            q_inv = rsqrtf(128.0f) / sqrtf((qs0 + qs1) + 1e-6f);
                            k_inv = 1.0f / sqrtf((ks0 + ks1) + 1e-6f);
                        }
                        const int qk_idx0 = ((lane >> 4) * 20) + (lane & 15);
                        shared.rec56.q_row[slot][qk_idx0] = q0 * q_inv;
                        shared.rec56.q_row[slot][qk_idx0 + 80] = q1 * q_inv;
                        shared.rec56.k_row[slot][qk_idx0] = use_l2 ? (k0 * k_inv) : k0;
                        shared.rec56.k_row[slot][qk_idx0 + 80] = use_l2 ? (k1 * k_inv) : k1;
                    };

                    if (wave == 0)
                    {
                        stageHeadQK(0, h0);
                    }
                    else if (wave == 2 && has_h1)
                    {
                        stageHeadQK(1, h1);
                    }
                    else if (wave == 1)
                    {
                        const float *v_base = gdn_in + static_cast<std::size_t>(key_span * 2) + static_cast<std::size_t>(g0);
                        shared.rec56.v_row[lane] = __uint_as_float(fast_cb::loadG32<false>(v_base + lane));
                        if (lane + 64 < g_cnt)
                            shared.rec56.v_row[lane + 64] = __uint_as_float(fast_cb::loadG32<false>(v_base + lane + 64));
                        if (lane < (has_h1 ? 2 : 1))
                        {
                            const int hi_idx = (lane == 0) ? h0 : h1;
                            const float dt_h_v = __uint_as_float(fast_cb::loadG32<false>(
                                phaseKernargField<Inv, const float *, offsetof(Inv, dt_bias)>() + hi_idx));
                            const float alog_h_v = __uint_as_float(fast_cb::loadG32<false>(
                                phaseKernargField<Inv, const float *, offsetof(Inv, A_log)>() + hi_idx));
                            const float a_raw = __uint_as_float(fast_cb::loadG32<false>(
                                phaseKernargField<Inv, float *, offsetof(Inv, a_out)>() + hi_idx));
                            const float b_raw = __uint_as_float(fast_cb::loadG32<false>(
                                phaseKernargField<Inv, float *, offsetof(Inv, b_out)>() + hi_idx));
                            const float x = a_raw + dt_h_v;
                            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                            shared.rec56.decay[lane] = expf(alog_h_v * sp);
                            shared.rec56.beta[lane] = 1.0f / (1.0f + expf(-b_raw));
                        }
                    }
                    else if (wave >= 8)
                    {
                        const int t512 = ((wave - 8) << 6) | lane;
                        const int n_f4 = g_cnt * 32; // 2,336 or 2,368
                        const auto r_init = fast_cb::makeSlcBufferRsrc(
                            rec_mut_base + static_cast<std::size_t>(g0) * 128u);
                        auto *slab4 = reinterpret_cast<uint4 *>(shared.rec56.cp_slab[0]);
                        const uint4 u0 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512) << 4u);
                        const uint4 u1 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512 + 512) << 4u);
                        const uint4 u2 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512 + 1024) << 4u);
                        const uint4 u3 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512 + 1536) << 4u);
                        const bool has4 = (t512 + 2048 < n_f4);
                        uint4 u4{};
                        if (has4)
                            u4 = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(t512 + 2048) << 4u);
                        slab4[t512] = u0;
                        slab4[t512 + 512] = u1;
                        slab4[t512 + 1024] = u2;
                        slab4[t512 + 1536] = u3;
                        if (has4)
                            slab4[t512 + 2048] = u4;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    if (wave < 10)
                    {
                        const int gl = tid & 7;
                        const int seg = gl & 1;
                        const int local_vi = tid >> 3;
                        const int key_begin = gl << 4;
                        const int qk_begin = gl * 20;
                        if (local_vi < g_cnt)
                        {
                            const int g = g0 + local_vi;
                            const int h_slot = ((g >> 7) != h0) ? 1 : 0;
                            float state[16];
                            const float4 *srow = reinterpret_cast<const float4 *>(shared.rec56.cp_slab[local_vi] + key_begin);
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                const float4 r4 = srow[i];
                                state[i * 4 + 0] = r4.x; state[i * 4 + 1] = r4.y;
                                state[i * 4 + 2] = r4.z; state[i * 4 + 3] = r4.w;
                            }
                            const float decay = shared.rec56.decay[h_slot];
                            const float beta = shared.rec56.beta[h_slot];
                            const float4 *kp = reinterpret_cast<const float4 *>(shared.rec56.k_row[h_slot] + qk_begin);
                            const float v_val = shared.rec56.v_row[local_vi];
                            {
#pragma clang fp contract(off)
#pragma unroll
                                for (int i = 0; i < 16; ++i)
                                    state[i] = state[i] * decay;
                            }
                            float kv_7 = 0.0f;
                            {
#pragma clang fp contract(off)
                                float a0 = 0.0f;
                                if (seg == 0)
                                {
#pragma unroll
                                    for (int i = 0; i < 4; ++i)
                                    {
                                        const float4 k4 = kp[i];
                                        a0 = fmaf(state[i * 4 + 0], k4.x, a0);
                                        a0 = fmaf(state[i * 4 + 1], k4.y, a0);
                                        a0 = fmaf(state[i * 4 + 2], k4.z, a0);
                                        a0 = fmaf(state[i * 4 + 3], k4.w, a0);
                                    }
                                }
                                float a1 = __uint_as_float(static_cast<unsigned>(
                                    __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(a0)), 0xA0, 0xF, 0xF, true)));
                                if (seg == 1)
                                {
#pragma unroll
                                    for (int i = 0; i < 4; ++i)
                                    {
                                        const float4 k4 = kp[i];
                                        a1 = fmaf(state[i * 4 + 0], k4.x, a1);
                                        a1 = fmaf(state[i * 4 + 1], k4.y, a1);
                                        a1 = fmaf(state[i * 4 + 2], k4.z, a1);
                                        a1 = fmaf(state[i * 4 + 3], k4.w, a1);
                                    }
                                }
                                const auto shr2 = [](float v) __attribute__((always_inline)) -> float {
                                    return __uint_as_float(static_cast<unsigned>(
                                        __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(v)), 0x112, 0xF, 0xF, true)));
                                };
                                const float t0 = shr2(a1);
                                float zero = 0.0f;
                                __asm__ volatile("" : "+v"(zero));
                                float acc = (zero + t0) + a1;
                                acc = shr2(acc) + a1;
                                acc = shr2(acc) + a1;
                                kv_7 = acc;
                            }
                            const float d7 = (v_val - kv_7) * beta;
                            const float delta = __uint_as_float(
                                __builtin_amdgcn_ds_swizzle(__float_as_uint(d7), (7 << 5) | 0x18));
                            float out_7 = 0.0f;
                            {
#pragma clang fp contract(off)
#pragma unroll
                                for (int i = 0; i < 4; ++i)
                                {
                                    const float4 k4 = kp[i];
                                    state[i * 4 + 0] = fmaf(delta, k4.x, state[i * 4 + 0]);
                                    state[i * 4 + 1] = fmaf(delta, k4.y, state[i * 4 + 1]);
                                    state[i * 4 + 2] = fmaf(delta, k4.z, state[i * 4 + 2]);
                                    state[i * 4 + 3] = fmaf(delta, k4.w, state[i * 4 + 3]);
                                }
                                const float4 *qp = reinterpret_cast<const float4 *>(shared.rec56.q_row[h_slot] + qk_begin);
                                float a0 = 0.0f;
                                if (seg == 0)
                                {
#pragma unroll
                                    for (int i = 0; i < 4; ++i)
                                    {
                                        const float4 q4 = qp[i];
                                        a0 = fmaf(state[i * 4 + 0], q4.x, a0);
                                        a0 = fmaf(state[i * 4 + 1], q4.y, a0);
                                        a0 = fmaf(state[i * 4 + 2], q4.z, a0);
                                        a0 = fmaf(state[i * 4 + 3], q4.w, a0);
                                    }
                                }
                                float a1 = __uint_as_float(static_cast<unsigned>(
                                    __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(a0)), 0xA0, 0xF, 0xF, true)));
                                if (seg == 1)
                                {
#pragma unroll
                                    for (int i = 0; i < 4; ++i)
                                    {
                                        const float4 q4 = qp[i];
                                        a1 = fmaf(state[i * 4 + 0], q4.x, a1);
                                        a1 = fmaf(state[i * 4 + 1], q4.y, a1);
                                        a1 = fmaf(state[i * 4 + 2], q4.z, a1);
                                        a1 = fmaf(state[i * 4 + 3], q4.w, a1);
                                    }
                                }
                                const auto shr2 = [](float v) __attribute__((always_inline)) -> float {
                                    return __uint_as_float(static_cast<unsigned>(
                                        __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(v)), 0x112, 0xF, 0xF, true)));
                                };
                                const float t0 = shr2(a1);
                                float zero = 0.0f;
                                __asm__ volatile("" : "+v"(zero));
                                float acc = (zero + t0) + a1;
                                acc = shr2(acc) + a1;
                                acc = shr2(acc) + a1;
                                out_7 = acc;
                            }
                            if (gl == 7)
                            {
                                asG1(phaseKernargField<Inv, float *, offsetof(Inv, attn_output)>())[g] = out_7;
                            }
                            float4 *csrow = reinterpret_cast<float4 *>(shared.rec56.cp_slab[local_vi]);
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                csrow[(gl << 2) + i] = make_float4(
                                    state[i * 4 + 0], state[i * 4 + 1], state[i * 4 + 2], state[i * 4 + 3]);
                            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            const std::size_t g_coal0 = static_cast<std::size_t>(g) * 128u + static_cast<std::size_t>(gl << 2);
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                fast_cb::storeG4NT(
                                    reinterpret_cast<float4 *>(rec_mut_base + g_coal0 + static_cast<std::size_t>(i) * 32u),
                                    csrow[i * 8 + gl]);
                        }
                    }
                    gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, wave < 10);
                }
                else
                {
                    if (tid == 0)
                        shared.rec.loop_rec = bid;
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#pragma unroll 1
                    while (true)
                    {
                        const int cur_rec = __builtin_amdgcn_readfirstlane(shared.rec.loop_rec);
                        if (cur_rec >= kTotalRecChunks)
                            break;
                        runRecChunk(cur_rec, false);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (tid == 0)
                            shared.rec.loop_rec = cur_rec + kGrid;
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, (wave < 4) || (wave >= 12));
                }
            }
            else
            {
                if (bid < kTotalRecChunks)
                    runRecChunk(bid, false);
                const bool has_compact_storage =
                    (phaseKernargField<Inv, float *,
                        offsetof(Inv, compact_transaction) + offsetof(gdn::GDNDenseCompactTransaction, storage)>() != nullptr);
                gridBarrier1024<false>(
                    bar_ptr, kGrid, barrier_phase,
                    (bid < kTotalRecChunks) && ((wave < 4) || (has_compact_storage && wave >= 12)));
            }
        }

        // Phase 6b + 7:
        //   - Nv == 8 (4xMI50, Nz=1024): In-CTA 8-wave GatedRMSNorm reading immutable raw_attn at tail_off
        //     -> lds_q8/sc directly while bid==0 writes disjoint attn_output (ZERO Bar #5, ZERO in-place race!)
        //   - Nv != 8: Nv-CTA 1-wave GatedRMSNorm -> gdn_out_q8 -> Bar #5 -> LDS stage
        auto *raw_scratch = hc_sc.raw;
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        auto *gdn_out_sc = reinterpret_cast<float *>(raw_scratch + tail_off + static_cast<std::size_t>(Nz));
        auto *gdn_out_sm = gdn_out_sc + static_cast<std::size_t>(Nz >> 5);
        if constexpr (Nv == 8)
        {
            if (wave < 8)
            {
                const auto *raw_attn_p = reinterpret_cast<const float *>(raw_scratch + tail_off);
                auto *attn_g1 = asG1(phaseKernargField<Inv, float *, offsetof(Inv, attn_output)>());
                const auto *z_p = phaseKernargField<Inv, float *, offsetof(Inv, z_out)>();
                const auto *gam_p = phaseKernargField<Inv, const float *, offsetof(Inv, ssm_norm_gamma)>();
                const float eps = phaseKernargField<Inv, float, offsetof(Inv, ssm_norm_eps)>();
                const bool sub1 = phaseKernargField<Inv, bool, offsetof(Inv, ssm_norm_subtract_one)>();
                const auto act = phaseKernargField<Inv, GatedNormActivation, offsetof(Inv, ssm_norm_activation)>();
                const std::size_t head_off = static_cast<std::size_t>(wave) * 128u;
                const float v0 = __uint_as_float(fast_cb::loadG32<false>(raw_attn_p + head_off + static_cast<std::size_t>(lane)));
                const float v1 = __uint_as_float(fast_cb::loadG32<false>(raw_attn_p + head_off + static_cast<std::size_t>(lane + 64)));
                const float gv0 = __uint_as_float(fast_cb::loadG32<false>(z_p + head_off + static_cast<std::size_t>(lane)));
                const float gv1 = __uint_as_float(fast_cb::loadG32<false>(z_p + head_off + static_cast<std::size_t>(lane + 64)));
                const float gr0 = __uint_as_float(fast_cb::loadG32<false>(gam_p + lane));
                const float gr1 = __uint_as_float(fast_cb::loadG32<false>(gam_p + lane + 64));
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
                const float inv_rms = rsqrtf(device_fp32_contract::add((sq0 + sq1) * (1.0f / 128.0f), eps));
                const float ge0 = sub1 ? (1.0f + gr0) : gr0;
                const float ge1 = sub1 ? (1.0f + gr1) : gr1;
                float ga0 = gv0, ga1 = gv1;
                if (act != GatedNormActivation::Identity)
                {
                    const float n0 = (act == GatedNormActivation::SiLU) ? gv0 : 1.0f;
                    const float n1 = (act == GatedNormActivation::SiLU) ? gv1 : 1.0f;
                    ga0 = n0 / (1.0f + expf(-gv0));
                    ga1 = n1 / (1.0f + expf(-gv1));
                }
                const float out0 = ((v0 * inv_rms) * ge0) * ga0;
                const float out1 = ((v1 * inv_rms) * ge1) * ga1;
                if (bid == 0)
                {
                    attn_g1[head_off + static_cast<std::size_t>(lane)] = out0;
                    attn_g1[head_off + static_cast<std::size_t>(lane + 64)] = out1;
                }
                const int bk0 = (wave << 2) + (lane >> 5);
                auto *lds_q8_s8 = reinterpret_cast<std::int8_t *>(shared.p4.lds_q8);
                quantizeBlock32TransposedExact<1, OutCB == 7>(
                    out0, lds_q8_s8, shared.p4.lds_sc, shared.p4.lds_sm, bk0, 0, lane & 31);
                quantizeBlock32TransposedExact<1, OutCB == 7>(
                    out1, lds_q8_s8, shared.p4.lds_sc, shared.p4.lds_sm, bk0 + 2, 0, lane & 31);
            }
            else if constexpr (OutCB == 8)
            {
                if (wave >= 8 && wave < 12)
                {
                    const std::uint32_t b = static_cast<std::uint32_t>(tid - 512);
                    auto map2 = [](std::uint32_t q) -> std::uint32_t {
                        return ((q & 2u) ? 0x00u : 0xE0u) | ((q & 1u) << 4u);
                    };
                    shared.p4.qh_lut[b] = map2(b & 3u) |
                                          (map2((b >> 2u) & 3u) << 8u) |
                                          (map2((b >> 4u) & 3u) << 16u) |
                                          (map2((b >> 6u) & 3u) << 24u);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        else
        {
            const bool norm_wrote = (bid < Nv && wave == 0);
            if (norm_wrote)
            {
                auto *attn_p = phaseKernargField<Inv, float *, offsetof(Inv, attn_output)>();
                auto *attn_g1 = asG1(attn_p);
                const auto *z_p = phaseKernargField<Inv, float *, offsetof(Inv, z_out)>();
                const auto *gam_p = phaseKernargField<Inv, const float *, offsetof(Inv, ssm_norm_gamma)>();
                const float eps = phaseKernargField<Inv, float, offsetof(Inv, ssm_norm_eps)>();
                const bool sub1 = phaseKernargField<Inv, bool, offsetof(Inv, ssm_norm_subtract_one)>();
                const auto act = phaseKernargField<Inv, GatedNormActivation, offsetof(Inv, ssm_norm_activation)>();
                const std::size_t head_off = static_cast<std::size_t>(bid) * 128u;
                const float v0 = __uint_as_float(fast_cb::loadG32<false>(attn_p + head_off + static_cast<std::size_t>(lane)));
                const float v1 = __uint_as_float(fast_cb::loadG32<false>(attn_p + head_off + static_cast<std::size_t>(lane + 64)));
                const float gv0 = __uint_as_float(fast_cb::loadG32<false>(z_p + head_off + static_cast<std::size_t>(lane)));
                const float gv1 = __uint_as_float(fast_cb::loadG32<false>(z_p + head_off + static_cast<std::size_t>(lane + 64)));
                const float gr0 = __uint_as_float(fast_cb::loadG32<false>(gam_p + lane));
                const float gr1 = __uint_as_float(fast_cb::loadG32<false>(gam_p + lane + 64));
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
                const float inv_rms = rsqrtf(device_fp32_contract::add((sq0 + sq1) * (1.0f / 128.0f), eps));
                const float ge0 = sub1 ? (1.0f + gr0) : gr0;
                const float ge1 = sub1 ? (1.0f + gr1) : gr1;
                float ga0 = gv0, ga1 = gv1;
                if (act != GatedNormActivation::Identity)
                {
                    const float n0 = (act == GatedNormActivation::SiLU) ? gv0 : 1.0f;
                    const float n1 = (act == GatedNormActivation::SiLU) ? gv1 : 1.0f;
                    ga0 = n0 / (1.0f + expf(-gv0));
                    ga1 = n1 / (1.0f + expf(-gv1));
                }
                const float out0 = ((v0 * inv_rms) * ge0) * ga0;
                const float out1 = ((v1 * inv_rms) * ge1) * ga1;
                attn_g1[head_off + static_cast<std::size_t>(lane)] = out0;
                attn_g1[head_off + static_cast<std::size_t>(lane + 64)] = out1;
                const int bk0 = (bid << 2) + (lane >> 5);
                quantizeBlock32TransposedExact<1, OutCB == 7>(
                    out0, gdn_out_q8, gdn_out_sc, gdn_out_sm, bk0, 0, lane & 31);
                quantizeBlock32TransposedExact<1, OutCB == 7>(
                    out1, gdn_out_q8, gdn_out_sc, gdn_out_sm, bk0 + 2, 0, lane & 31);
            }
            else if constexpr (OutCB == 8)
            {
                if (wave >= 4 && wave < 8)
                {
                    const std::uint32_t b = static_cast<std::uint32_t>(tid - 256);
                    auto map2 = [](std::uint32_t q) -> std::uint32_t {
                        return ((q & 2u) ? 0x00u : 0xE0u) | ((q & 1u) << 4u);
                    };
                    shared.p4.qh_lut[b] = map2(b & 3u) |
                                          (map2((b >> 2u) & 3u) << 8u) |
                                          (map2((b >> 4u) & 3u) << 16u) |
                                          (map2((b >> 6u) & 3u) << 24u);
                }
            }
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, norm_wrote);

            if (tid < (Nz >> 4))
                reinterpret_cast<uint4 *>(shared.p4.lds_q8)[tid] =
                    fast_cb::loadG4<false>(reinterpret_cast<const uint4 *>(gdn_out_q8) + tid);
            if (tid < (Nz >> 5))
                shared.p4.lds_sc[tid] = __uint_as_float(fast_cb::loadG32<false>(gdn_out_sc + tid));
            if constexpr (OutCB == 7)
            {
                if (tid < (Nz >> 5))
                    shared.p4.lds_sm[tid] = __uint_as_float(fast_cb::loadG32<false>(gdn_out_sm + tid));
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // Phase 7: Pipe=3 LDS-broadcast ssm_out [H, Nz] (SS = 0!)
        {

            const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            const auto up_out = fast_cb::hoistUniformPlanes(
                loadKernDesc(offsetof(Inv, w_out) + offsetof(VerifierMatrixOperand, quantised)),
                static_cast<std::uint32_t>(H));
            constexpr int kOutAux = (Nv == 8) ? 2 : 0;
            ldsBroadcastProj64M1Exact<OutCB, kOutBpw, kOutAux>(
                up_out, static_cast<std::uint32_t>(H), c0, c1 - c0,
                reinterpret_cast<const int4 *>(shared.p4.lds_q8),
                shared.p4.lds_sc, shared.p4.lds_sm, shared.p4.qh_lut, shared.p4.fold,
                [&](int col, float val) __attribute__((always_inline)) {
                    asG1(phaseKernargField<Inv, float *, offsetof(Inv, attn_proj_out)>())[col] = val;
                });
        }
        if (inv.inline_out_peer_push_enabled)
        {
            auto *lds_pp = reinterpret_cast<std::uint8_t *>(shared.p4.fold);
            if (inline_pp::rocmRetireLastCTA(
                    bar_ptr + inline_pp::kRetireCounterWordOffset,
                    reinterpret_cast<std::uint32_t *>(lds_pp + inline_pp::kRetireLdsFlagByteOffset),
                    static_cast<unsigned>(kGrid), tid))
            {
                auto *out_ptr = phaseKernargField<Inv, float *, offsetof(Inv, attn_proj_out)>();
                inline_pp::rocmInlinePeerPushP4Small<true, static_cast<std::size_t>(H)>(
                    inv.inline_out_peer_push, out_ptr, out_ptr, lds_pp);
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

} // namespace llaminar2::rocm::grouped_verifier_gdn::detail
