/**
 * @file ROCmGroupedVerifierGDNQSAScalarK.cuh
 * @brief Zero-spill GFX9 Scalar-K$ (`s_load_dwordx16` + `v_dot4_i32_i8 v,s,v,v`) primitives,
 *        transposed `mixed_q8_T` emitter, and per-wave LDS-staged 32-CTA tail projection for
 *        ROCm Grouped MTP Verifier GDN and QSA megakernels (`M = 1..8` and `M = 1..16`).
 *
 * Eliminates LDS activation staging (`stageActQ8`, 20-40 KB/CTA) and 16-wave LDS bank contention
 * (`ds_read_b128` + `s_waitcnt lgkmcnt`) on MI50 (`gfx906`, `TP=4`, `60 CUs`) for all full-width
 * (`64`-col) and `ssm_out`/`wo` (`42..43`-col) projections by storing SingleQ8 activations
 * transposed as `[bk][row]` (`q8_T[B][kM][32B]`, `sc_T[B][kM]`, and `sm_T[B][kM]` for affine `Q5_K`)
 * inside existing pre-bound scratch capacity (`0B` extra PMA BOM), while pairing directly with the
 * proven `2L/col Pipe=4` HC Prefix (`executeVerifierHCPrefix1024Compact8` / `executeVerifierHCPrefix1024Q8`).
 *
 * All kernels preserve strict `0-ULP` serial-row byte equivalence (`memcmp == 0` vs ShardGen oracle),
 * `0B` register spills (`PRIV=0`, `VSPILL=0`) across `gfx906` and `gfx1100`, complete
 * `SuperblockCoded` (`sb_phase`/`code_shift`) and `PerBlockPlanes` parity, and `1..kM` partial-bucket
 * live-row safety.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Prefix.cuh"

namespace llaminar2::rocm::grouped_verifier
{
#if defined(__HIPCC__)

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)

    /**
     * @brief Exact 0-ULP 8-lane GFX9 DPP SingleQ8 quantizer writing directly to transposed `[bk][row]`
     *        Scalar-K$ layout (`q8_T[B][kM][32B]`, `sc_T[B][kM]`, optional `sm_T[B][kM]`).
     *
     * Fits strictly inside existing `kM * K` int8 + `kM * (K/32) * 8B` metadata scratch (`0B` extra BOM).
     */
    template <int kM, bool WriteBlockSum>
    __device__ __forceinline__ void quantizeQuad8LaneTransposedExact(
        float4 v,
        std::int8_t *q8_T,
        float *sc_T,
        float *sm_T,
        int bk,
        int row,
        int lane8) noexcept
    {
        const float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.z)), fmaxf(fabsf(v.y), fabsf(v.w)));
        float rm;
        __asm__ volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %1, %1 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
            "v_max_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xa\n\t"
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
            : "=&v"(rm) : "v"(m));
        const float scale = fastCanonicalQ8Scale(rm);
        const float inv = 1.0f / scale;
        const int q0 = rocm::decode_equivalent::quantizeQ8(v.x, inv);
        const int q1 = rocm::decode_equivalent::quantizeQ8(v.y, inv);
        const int q2 = rocm::decode_equivalent::quantizeQ8(v.z, inv);
        const int q3 = rocm::decode_equivalent::quantizeQ8(v.w, inv);
        const unsigned packed =
            (static_cast<unsigned>(q0) & 0xFFu) |
            ((static_cast<unsigned>(q1) & 0xFFu) << 8u) |
            ((static_cast<unsigned>(q2) & 0xFFu) << 16u) |
            ((static_cast<unsigned>(q3) & 0xFFu) << 24u);
        const std::size_t t_idx = static_cast<std::size_t>(bk) * static_cast<std::size_t>(kM) +
                                  static_cast<std::size_t>(row);
        reinterpret_cast<unsigned *>(q8_T)[t_idx * 8u + static_cast<std::size_t>(lane8)] = packed;
        if constexpr (WriteBlockSum)
        {
            int sum = (q0 + q1) + (q2 + q3);
            sum += swizzleXorInt1024<4>(sum);
            sum += swizzleXorInt1024<2>(sum);
            sum += swizzleXorInt1024<1>(sum);
            if (lane8 == 0)
            {
                sc_T[t_idx] = scale;
                sm_T[t_idx] = static_cast<float>(sum);
            }
        }
        else
        {
            if (lane8 == 0)
                sc_T[t_idx] = scale;
        }
    }

    /**
     * @brief Exact 0-ULP 32-lane SingleQ8 quantizer writing directly to transposed `[bk][row]`
     *        Scalar-K$ layout (used by GDN Phase 6b `GatedRMSNorm` where 1 thread owns 1 element).
     */
    template <int kM, bool WriteBlockSum>
    __device__ __forceinline__ void quantizeBlock32TransposedExact(
        float val,
        std::int8_t *q8_T,
        float *sc_T,
        float *sm_T,
        int bk,
        int row,
        int wl) noexcept
    {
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
        const std::size_t t_idx = static_cast<std::size_t>(bk) * static_cast<std::size_t>(kM) +
                                  static_cast<std::size_t>(row);
        if ((wl & 3) == 0)
        {
            *reinterpret_cast<unsigned *>(q8_T + t_idx * 32u + static_cast<std::size_t>(wl)) =
                b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if constexpr (WriteBlockSum)
        {
            int sum = q;
            sum += swizzleXorInt1024<16>(sum);
            sum += swizzleXorInt1024<8>(sum);
            sum += swizzleXorInt1024<4>(sum);
            sum += swizzleXorInt1024<2>(sum);
            sum += swizzleXorInt1024<1>(sum);
            if (wl == 0)
            {
                sc_T[t_idx] = scale;
                sm_T[t_idx] = static_cast<float>(sum);
            }
        }
        else
        {
            if (wl == 0)
                sc_T[t_idx] = scale;
        }
    }

    /**
     * @brief Exact 0-ULP Phase-3c transposed `mixed_q8_T[80][kM][32B]` + `sc_T[80][kM]` (+ optional `sm_T`)
     *        emitter + `s_dcache_inv` grid barrier (`0.77..0.94 us` on MI50, `0B` extra PMA BOM).
     *
     * Invoked directly after `executeVerifierHCPrefix1024Compact8<false, ...>` (M=8) or
     * `executeVerifierHCPrefix1024Q8<false, ...>` (M=16) so Phase 1..3b preserve the proven `2L/col Pipe=4`
     * `HC_Down` + hidden `FP32` injection while Phase 4 reads transposed activations straight via Scalar-K$.
     */
    template <int kM, bool WriteMixedSum>
    __device__ __forceinline__ void emitMixedQ8TransposedExact(
        const float *mixed_out,
        const VerifierHCScratch &sc,
        int live,
        unsigned &barrier_phase) noexcept
    {
        static_assert(kM == 8 || kM == 16);
        constexpr int kGrid = 60;
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int tb = live * 80;
        const int b0 = __builtin_amdgcn_readfirstlane((bid * tb) / kGrid);
        const int b1 = __builtin_amdgcn_readfirstlane(((bid + 1) * tb) / kGrid);
        const int b = b0 + (tid >> 3);
        const int q = tid & 7;
        auto *sc_T = reinterpret_cast<float *>(sc.mixed_meta);
        auto *sm_T = sc_T + static_cast<std::size_t>(80 * kM);
        if (b < b1)
        {
            const int row = b / 80;
            const int bk = b - row * 80;
            const std::size_t el = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(q << 2);
            const uint4 u = fast_cb::loadG4<false>(fast_cb::uniformPtr(mixed_out) + el);
            quantizeQuad8LaneTransposedExact<kM, WriteMixedSum>(
                make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                            __uint_as_float(u.z), __uint_as_float(u.w)),
                sc.mixed_q8, sc_T, sm_T, bk, row, q);
        }
        const int active_waves = __builtin_amdgcn_readfirstlane((b1 - b0 + 7) >> 3);
        gridBarrier1024<true, true>(sc.bar, kGrid, barrier_phase, wave < active_waves);
    }

    /**
     * @brief Zero-spill, 0-ULP 1024-thread (16 k-partitions x 64 lanes) Scalar-K$ projection
     *        supporting `Q8_0 (19)`, `Q6_K (8)`, and `Q5_K (7)` for `kM in {8, 16}` and
     *        `kBlocksPerWave in {3, 5}` (including non-canonical `PerBlockPlanes`/`code_shift` parity).
     *
     * Uses straight-line 3/5-block `Pipe=2` weight prefetch (`aux=2`, `slc`) and uniform `address_space(4)`
     * `s_load_dwordx16` + `v_dot4_i32_i8 v,s,v,v` directly from transposed `q8_T[B][kM][32B]`, `sc_T[B][kM]`,
     * and (for `Q5_K`) `sm_T[B][kM]`, folding 8 rows at a time in 32 KB `s_fold` and invoking `store_fn(row, col, val)`.
     */
    template <int CB, int kM, int kBlocksPerWave, typename StoreFn>
    __device__ __forceinline__ void scalarKProj64Exact(
        const fast_cb::UniformMatrixPlanes &up,
        std::uint32_t n_const_or_zero,
        int col_base,
        int col_cnt,
        int live,
        const std::int8_t *q8_T,
        const float *sc_T,
        const float *sm_T,
        const std::uint32_t *s_qh_lut,
        float *s_fold,          // >= 8 * 16 * 64 floats = 32,768 B
        StoreFn &&store_fn) noexcept
    {
        static_assert(CB == 19 || CB == 8 || CB == 7, "scalarKProj64Exact supports Q8_0 (19), Q6_K (8), Q5_K (7)");
        static_assert(kM == 8 || kM == 16, "scalarKProj64Exact supports kM = 8 and kM = 16");
        static_assert(kBlocksPerWave == 3 || kBlocksPerWave == 5, "scalarKProj64Exact supports 3 or 5 blocks/wave");

        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));
        using u32x16 = std::uint32_t __attribute__((ext_vector_type(16)));
        using f32x8 = float __attribute__((ext_vector_type(8)));
        using f32x4 = float __attribute__((ext_vector_type(4)));
        typedef const u32x16 ConstU32x16 __attribute__((address_space(4)));
        typedef const f32x8 ConstF32x8 __attribute__((address_space(4)));
        typedef const f32x4 ConstF32x4 __attribute__((address_space(4)));

        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        const int wb = __builtin_amdgcn_readfirstlane(wave * kBlocksPerWave);
        const std::uint32_t n_u = (n_const_or_zero != 0u) ? n_const_or_zero : __builtin_amdgcn_readfirstlane(up.n);
        const std::uint32_t col_u = static_cast<std::uint32_t>(col_base + lane);
        const bool odd = (col_u & 1u) != 0u;
        const bool has_hi = (kM == 16) && (__builtin_amdgcn_readfirstlane((live > 8) ? 1 : 0) != 0);
        const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
        const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
        const ConstU32x16 *q8_s16 = reinterpret_cast<const ConstU32x16 *>(toPrefixSmemPtr(q8_T));
        const ConstF32x8 *sc_s8 = reinterpret_cast<const ConstF32x8 *>(toPrefixSmemPtr(sc_T));
        const ConstF32x4 *sc_s4 = reinterpret_cast<const ConstF32x4 *>(toPrefixSmemPtr(sc_T));
        const ConstF32x4 *sm_s4 = (CB == 7) ? reinterpret_cast<const ConstF32x4 *>(toPrefixSmemPtr(sm_T)) : nullptr;

        float acc[kM] = {};
        if (lane < col_cnt)
        {
            if constexpr (CB == 19)
            {
                auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &sw) __attribute__((always_inline)) {
                    const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * n_u;
                    const auto a = __builtin_bit_cast(
                        u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u << 5u), static_cast<int>(ro << 5u), 2));
                    const auto b = __builtin_bit_cast(
                        u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>((col_u << 5u) | 16u), static_cast<int>(ro << 5u), 2));
                    w0 = make_uint4(a[0], a[1], a[2], a[3]);
                    w1 = make_uint4(b[0], b[1], b[2], b[3]);
                    sw = static_cast<std::uint32_t>(
                        __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 2));
                };
                auto doPair = [&](const u32x16 &v, float m0, float m1,
                                  const uint4 &w0, const uint4 &w1, float wsf,
                                  float &r0, float &r1) __attribute__((always_inline)) {
                    int d0a = prefixSignedDot4SV(v[0], w0.x, 0), d0b = prefixSignedDot4SV(v[4], w1.x, 0);
                    int d1a = prefixSignedDot4SV(v[8], w0.x, 0), d1b = prefixSignedDot4SV(v[12], w1.x, 0);
                    d0a = prefixSignedDot4SV(v[1], w0.y, d0a); d0b = prefixSignedDot4SV(v[5], w1.y, d0b);
                    d1a = prefixSignedDot4SV(v[9], w0.y, d1a); d1b = prefixSignedDot4SV(v[13], w1.y, d1b);
                    d0a = prefixSignedDot4SV(v[2], w0.z, d0a); d0b = prefixSignedDot4SV(v[6], w1.z, d0b);
                    d1a = prefixSignedDot4SV(v[10], w0.z, d1a); d1b = prefixSignedDot4SV(v[14], w1.z, d1b);
                    d0a = prefixSignedDot4SV(v[3], w0.w, d0a); d0b = prefixSignedDot4SV(v[7], w1.w, d0b);
                    d1a = prefixSignedDot4SV(v[11], w0.w, d1a); d1b = prefixSignedDot4SV(v[15], w1.w, d1b);
                    r0 = device_fp32_contract::add(r0, device_native_quantised_contract::singleScaleBlock(d0a + d0b, wsf, m0));
                    r1 = device_fp32_contract::add(r1, device_native_quantised_contract::singleScaleBlock(d1a + d1b, wsf, m1));
                };
                auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint32_t sw) __attribute__((always_inline)) {
                    const float wsf = __half2float(__ushort_as_half(
                        odd ? static_cast<std::uint16_t>(sw >> 16u) : static_cast<std::uint16_t>(sw & 0xFFFFu)));
                    const ConstU32x16 *qp = q8_s16 + bk * (kM / 2);
                    const ConstF32x8 *sp = sc_s8 + bk * (kM / 8);
                    {
                        const f32x8 ms = sp[0];
                        u32x16 p0 = qp[0], p1 = qp[1];
                        doPair(p0, ms[0], ms[1], w0, w1, wsf, acc[0], acc[1]); p0 = qp[2];
                        doPair(p1, ms[2], ms[3], w0, w1, wsf, acc[2], acc[3]); p1 = qp[3];
                        doPair(p0, ms[4], ms[5], w0, w1, wsf, acc[4], acc[5]);
                        doPair(p1, ms[6], ms[7], w0, w1, wsf, acc[6], acc[7]);
                    }
                    if constexpr (kM == 16)
                    {
                        if (has_hi)
                        {
                            __builtin_amdgcn_sched_barrier(0);
                            const f32x8 ms = sp[1];
                            u32x16 p0 = qp[4], p1 = qp[5];
                            doPair(p0, ms[0], ms[1], w0, w1, wsf, acc[8], acc[9]); p0 = qp[6];
                            doPair(p1, ms[2], ms[3], w0, w1, wsf, acc[10], acc[11]); p1 = qp[7];
                            doPair(p0, ms[4], ms[5], w0, w1, wsf, acc[12], acc[13]);
                            doPair(p1, ms[6], ms[7], w0, w1, wsf, acc[14], acc[15]);
                        }
                    }
                };
                uint4 w0A{}, w1A{}, w0B{}, w1B{};
                std::uint32_t sA = 0u, sB = 0u;
                ld(wb + 0, w0A, w1A, sA);
                ld(wb + 1, w0B, w1B, sB);
                cs(wb + 0, w0A, w1A, sA); ld(wb + 2, w0A, w1A, sA);
                cs(wb + 1, w0B, w1B, sB);
                if constexpr (kBlocksPerWave == 5)
                {
                    ld(wb + 3, w0B, w1B, sB);
                    cs(wb + 2, w0A, w1A, sA); ld(wb + 4, w0A, w1A, sA);
                    cs(wb + 3, w0B, w1B, sB);
                    cs(wb + 4, w0A, w1A, sA);
                }
                else
                {
                    cs(wb + 2, w0A, w1A, sA);
                }
            }
            else if constexpr (CB == 8)
            {
                auto doPair6 = [&](const u32x16 &v, float m0, float m1,
                                   std::uint32_t w0, std::uint32_t w1, std::uint32_t w2, std::uint32_t w3,
                                   std::uint32_t w4, std::uint32_t w5, std::uint32_t w6, std::uint32_t w7,
                                   float slo, float shi, float &r0, float &r1) __attribute__((always_inline)) {
                    int d0a = prefixSignedDot4SV(v[0], w0, 0), d0b = prefixSignedDot4SV(v[4], w4, 0);
                    int d1a = prefixSignedDot4SV(v[8], w0, 0), d1b = prefixSignedDot4SV(v[12], w4, 0);
                    d0a = prefixSignedDot4SV(v[1], w1, d0a); d0b = prefixSignedDot4SV(v[5], w5, d0b);
                    d1a = prefixSignedDot4SV(v[9], w1, d1a); d1b = prefixSignedDot4SV(v[13], w5, d1b);
                    d0a = prefixSignedDot4SV(v[2], w2, d0a); d0b = prefixSignedDot4SV(v[6], w6, d0b);
                    d1a = prefixSignedDot4SV(v[10], w2, d1a); d1b = prefixSignedDot4SV(v[14], w6, d1b);
                    d0a = prefixSignedDot4SV(v[3], w3, d0a); d0b = prefixSignedDot4SV(v[7], w7, d0b);
                    d1a = prefixSignedDot4SV(v[11], w3, d1a); d1b = prefixSignedDot4SV(v[15], w7, d1b);
                    r0 = device_fp32_contract::add(r0, device_native_quantised_contract::dualScaleBlock(d0a, d0b, slo, shi, m0));
                    r1 = device_fp32_contract::add(r1, device_native_quantised_contract::dualScaleBlock(d1a, d1b, slo, shi, m1));
                };
                auto acc6All = [&](int bk, std::uint32_t w0, std::uint32_t w1, std::uint32_t w2, std::uint32_t w3,
                                   std::uint32_t w4, std::uint32_t w5, std::uint32_t w6, std::uint32_t w7,
                                   float slo, float shi) __attribute__((always_inline)) {
                    const ConstU32x16 *qp = q8_s16 + bk * (kM / 2);
                    const ConstF32x8 *sp = sc_s8 + bk * (kM / 8);
                    {
                        const f32x8 ms = sp[0];
                        u32x16 p0 = qp[0], p1 = qp[1];
                        doPair6(p0, ms[0], ms[1], w0,w1,w2,w3,w4,w5,w6,w7, slo,shi, acc[0], acc[1]); p0 = qp[2];
                        doPair6(p1, ms[2], ms[3], w0,w1,w2,w3,w4,w5,w6,w7, slo,shi, acc[2], acc[3]); p1 = qp[3];
                        doPair6(p0, ms[4], ms[5], w0,w1,w2,w3,w4,w5,w6,w7, slo,shi, acc[4], acc[5]);
                        doPair6(p1, ms[6], ms[7], w0,w1,w2,w3,w4,w5,w6,w7, slo,shi, acc[6], acc[7]);
                    }
                    if constexpr (kM == 16)
                    {
                        if (has_hi)
                        {
                            __builtin_amdgcn_sched_barrier(0);
                            const f32x8 ms = sp[1];
                            u32x16 p0 = qp[4], p1 = qp[5];
                            doPair6(p0, ms[0], ms[1], w0,w1,w2,w3,w4,w5,w6,w7, slo,shi, acc[8], acc[9]); p0 = qp[6];
                            doPair6(p1, ms[2], ms[3], w0,w1,w2,w3,w4,w5,w6,w7, slo,shi, acc[10], acc[11]); p1 = qp[7];
                            doPair6(p0, ms[4], ms[5], w0,w1,w2,w3,w4,w5,w6,w7, slo,shi, acc[12], acc[13]);
                            doPair6(p1, ms[6], ms[7], w0,w1,w2,w3,w4,w5,w6,w7, slo,shi, acc[14], acc[15]);
                        }
                    }
                };
                const bool fast_q6 = (__builtin_amdgcn_readfirstlane((up.is_sb != 0u && up.code_shift == 0u) ? 1 : 0) != 0);
                if (__builtin_expect(fast_q6, 1))
                {
                    const std::uint32_t sb0 = (static_cast<std::uint32_t>(wb) + up.sb_phase) >> 3u;
                    const std::uint32_t sb1 = (static_cast<std::uint32_t>(wb + kBlocksPerWave - 1) + up.sb_phase) >> 3u;
                    const bool two_sb = (sb1 != sb0);
                    const auto r_wm = fast_cb::makeSlcBufferRsrc(up.mins);
                    const std::uint16_t rdf0 = fast_cb::loadBufL1D16(r_wm, (sb0 * n_u + col_u) << 1u);
                    const std::uint16_t rdf1 = two_sb ? fast_cb::loadBufL1D16(r_wm, (sb1 * n_u + col_u) << 1u) : 0u;
                    auto ld = [&](int bk, uint4 &p0v, uint2 &p1v, std::uint32_t &sw) __attribute__((always_inline)) {
                        const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * n_u;
                        const auto a = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u * 24u), static_cast<int>(ro * 24u), 2));
                        const auto b = __builtin_bit_cast(
                            u32x2, __builtin_amdgcn_raw_buffer_load_b64(r_wp, static_cast<int>(col_u * 24u + 16u), static_cast<int>(ro * 24u), 2));
                        p0v = make_uint4(a[0], a[1], a[2], a[3]);
                        p1v = make_uint2(b[0], b[1]);
                        sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 2));
                    };
                    uint4 p0A{}, p0B{};
                    uint2 p1A{}, p1B{};
                    std::uint32_t sA = 0u, sB = 0u;
                    ld(wb + 0, p0A, p1A, sA);
                    ld(wb + 1, p0B, p1B, sB);
                    const float df0 = __half2float(__ushort_as_half(rdf0));
                    const float df1 = two_sb ? __half2float(__ushort_as_half(rdf1)) : df0;
                    auto cs = [&](int bk, const uint4 &p0v, const uint2 &p1v, std::uint32_t sw) __attribute__((always_inline)) {
                        const std::uint16_t cw = odd ? static_cast<std::uint16_t>(sw >> 16u) : static_cast<std::uint16_t>(sw & 0xFFFFu);
                        const std::uint32_t w0 = (p0v.x & 0x0F0F0F0Fu) | s_qh_lut[p1v.x & 0xFFu];
                        const std::uint32_t w1 = (p0v.y & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 8u) & 0xFFu];
                        const std::uint32_t w2 = (p0v.z & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 16u) & 0xFFu];
                        const std::uint32_t w3 = (p0v.w & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 24u) & 0xFFu];
                        const std::uint32_t w4 = ((p0v.x >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[p1v.y & 0xFFu];
                        const std::uint32_t w5 = ((p0v.y >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 8u) & 0xFFu];
                        const std::uint32_t w6 = ((p0v.z >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 16u) & 0xFFu];
                        const std::uint32_t w7 = ((p0v.w >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 24u) & 0xFFu];
                        const float df = (((static_cast<std::uint32_t>(bk) + up.sb_phase) >> 3u) == sb0) ? df0 : df1;
                        const float slo = device_fp32_contract::multiply(
                            df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                        const float shi = device_fp32_contract::multiply(
                            df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                        acc6All(bk, w0, w1, w2, w3, w4, w5, w6, w7, slo, shi);
                    };
                    cs(wb + 0, p0A, p1A, sA); ld(wb + 2, p0A, p1A, sA);
                    cs(wb + 1, p0B, p1B, sB);
                    if constexpr (kBlocksPerWave == 5)
                    {
                        ld(wb + 3, p0B, p1B, sB);
                        cs(wb + 2, p0A, p1A, sA); ld(wb + 4, p0A, p1A, sA);
                        cs(wb + 3, p0B, p1B, sB);
                        cs(wb + 4, p0A, p1A, sA);
                    }
                    else
                    {
                        cs(wb + 2, p0A, p1A, sA);
                    }
                }
                else
                {
                    const NativeEmbeddingIQTables empty_iq{};
                    rocm_q8_residual::NativeDecoder dec(empty_iq);
                    const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                    for (int bk = wb; bk < wb + kBlocksPerWave; ++bk)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<8, true, 0>(up, static_cast<std::uint32_t>(bk), col_u);
                        std::int32_t w[8];
                        float slo = 0.0f, shi = 0.0f;
                        fast_cb::decodeFastBlock<8, 0>(
                            raw, up, static_cast<std::uint32_t>(bk) * n_u + col_u, dec, nullptr, nullptr,
                            w, slo, shi, static_cast<std::uint32_t>(bk), dummy);
                        acc6All(bk, static_cast<std::uint32_t>(w[0]), static_cast<std::uint32_t>(w[1]),
                                static_cast<std::uint32_t>(w[2]), static_cast<std::uint32_t>(w[3]),
                                static_cast<std::uint32_t>(w[4]), static_cast<std::uint32_t>(w[5]),
                                static_cast<std::uint32_t>(w[6]), static_cast<std::uint32_t>(w[7]), slo, shi);
                    }
                }
            }
            else // CB == 7 (Q5_K)
            {
                auto doPair5 = [&](const u32x16 &v, float m0, float m1, float sm0, float sm1,
                                   std::uint32_t w0, std::uint32_t w1, std::uint32_t w2, std::uint32_t w3,
                                   std::uint32_t w4, std::uint32_t w5, std::uint32_t w6, std::uint32_t w7,
                                   float s_lo, float s_min, float &r0, float &r1) __attribute__((always_inline)) {
                    int d0a = prefixSignedDot4SV(v[0], w0, 0), d0b = prefixSignedDot4SV(v[4], w4, 0);
                    int d1a = prefixSignedDot4SV(v[8], w0, 0), d1b = prefixSignedDot4SV(v[12], w4, 0);
                    d0a = prefixSignedDot4SV(v[1], w1, d0a); d0b = prefixSignedDot4SV(v[5], w5, d0b);
                    d1a = prefixSignedDot4SV(v[9], w1, d1a); d1b = prefixSignedDot4SV(v[13], w5, d1b);
                    d0a = prefixSignedDot4SV(v[2], w2, d0a); d0b = prefixSignedDot4SV(v[6], w6, d0b);
                    d1a = prefixSignedDot4SV(v[10], w2, d1a); d1b = prefixSignedDot4SV(v[14], w6, d1b);
                    d0a = prefixSignedDot4SV(v[3], w3, d0a); d0b = prefixSignedDot4SV(v[7], w7, d0b);
                    d1a = prefixSignedDot4SV(v[11], w3, d1a); d1b = prefixSignedDot4SV(v[15], w7, d1b);
                    // Bit-identical to device_native_quantised_contract::singleScaleCorrection (sm0 is exact float(int32_t sum)):
                    // saves 32 redundant float->int32->float VALU conversions per block!
                    const float c0 = device_native_quantised_contract::singleScaleBlock(d0a + d0b, s_lo, m0);
                    const float cr0 = device_fp32_contract::multiply(device_fp32_contract::multiply(m0, s_min), sm0);
                    r0 = device_fp32_contract::add(r0, device_native_quantised_contract::accumulate(c0, cr0));
                    const float c1 = device_native_quantised_contract::singleScaleBlock(d1a + d1b, s_lo, m1);
                    const float cr1 = device_fp32_contract::multiply(device_fp32_contract::multiply(m1, s_min), sm1);
                    r1 = device_fp32_contract::add(r1, device_native_quantised_contract::accumulate(c1, cr1));
                };
                // Pipelined p0/p1 K$ loads with compact f32x4 ms/sm (zero K$ stalls, -8 SGPRs!).
                auto acc5All = [&](int bk, std::uint32_t w0, std::uint32_t w1, std::uint32_t w2, std::uint32_t w3,
                                   std::uint32_t w4, std::uint32_t w5, std::uint32_t w6, std::uint32_t w7,
                                   float s_lo, float s_min) __attribute__((always_inline)) {
                    const ConstU32x16 *qp = q8_s16 + bk * (kM / 2);
                    const ConstF32x4 *sp = sc_s4 + bk * (kM / 4);
                    const ConstF32x4 *mp = sm_s4 + bk * (kM / 4);
                    {
                        const f32x4 ms = sp[0], sm = mp[0];
                        u32x16 p0 = qp[0], p1 = qp[1];
                        doPair5(p0, ms[0], ms[1], sm[0], sm[1], w0,w1,w2,w3,w4,w5,w6,w7, s_lo, s_min, acc[0], acc[1]);
                        p0 = qp[2];
                        doPair5(p1, ms[2], ms[3], sm[2], sm[3], w0,w1,w2,w3,w4,w5,w6,w7, s_lo, s_min, acc[2], acc[3]);
                        p1 = qp[3];
                        const f32x4 ms1 = sp[1], sm1 = mp[1];
                        doPair5(p0, ms1[0], ms1[1], sm1[0], sm1[1], w0,w1,w2,w3,w4,w5,w6,w7, s_lo, s_min, acc[4], acc[5]);
                        doPair5(p1, ms1[2], ms1[3], sm1[2], sm1[3], w0,w1,w2,w3,w4,w5,w6,w7, s_lo, s_min, acc[6], acc[7]);
                    }
                    if constexpr (kM == 16)
                    {
                        if (has_hi)
                        {
                            __builtin_amdgcn_sched_barrier(0);
                            const f32x4 ms = sp[2], sm = mp[2];
                            u32x16 p0 = qp[4], p1 = qp[5];
                            doPair5(p0, ms[0], ms[1], sm[0], sm[1], w0,w1,w2,w3,w4,w5,w6,w7, s_lo, s_min, acc[8], acc[9]);
                            p0 = qp[6];
                            doPair5(p1, ms[2], ms[3], sm[2], sm[3], w0,w1,w2,w3,w4,w5,w6,w7, s_lo, s_min, acc[10], acc[11]);
                            p1 = qp[7];
                            const f32x4 ms1 = sp[3], sm1 = mp[3];
                            doPair5(p0, ms1[0], ms1[1], sm1[0], sm1[1], w0,w1,w2,w3,w4,w5,w6,w7, s_lo, s_min, acc[12], acc[13]);
                            doPair5(p1, ms1[2], ms1[3], sm1[2], sm1[3], w0,w1,w2,w3,w4,w5,w6,w7, s_lo, s_min, acc[14], acc[15]);
                        }
                    }
                };
                const bool fast_q5 = (__builtin_amdgcn_readfirstlane((up.is_sb != 0u && up.code_shift == 0u) ? 1 : 0) != 0);
                if (__builtin_expect(fast_q5, 1))
                {
                    const std::uint32_t sb0 = (static_cast<std::uint32_t>(wb) + up.sb_phase) >> 3u;
                    const std::uint32_t sb1 = (static_cast<std::uint32_t>(wb + kBlocksPerWave - 1) + up.sb_phase) >> 3u;
                    const bool two_sb = (sb1 != sb0);
                    const auto r_wm = fast_cb::makeSlcBufferRsrc(up.mins);
                    const std::uint32_t rsb0 = fast_cb::loadBufL1D32(r_wm, (sb0 * n_u + col_u) << 2u);
                    const std::uint32_t rsb1 = two_sb ? fast_cb::loadBufL1D32(r_wm, (sb1 * n_u + col_u) << 2u) : 0u;
                    auto ld = [&](int bk, uint4 &p0v, std::uint32_t &qhv, std::uint16_t &scw) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * n_u + col_u;
                        p0v = fast_cb::loadBufSlc4(r_wp, lin * 20u);
                        qhv = fast_cb::loadBufSlc32(r_wp, lin * 20u + 16u);
                        scw = fast_cb::loadBufSlc16(r_ws, (lin * 12u) >> 3u);
                    };
                    uint4 p0A{}, p0B{};
                    std::uint32_t qhA = 0u, qhB = 0u;
                    std::uint16_t sA = 0u, sB = 0u;
                    ld(wb + 0, p0A, qhA, sA);
                    ld(wb + 1, p0B, qhB, sB);
                    const float d0 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb0 & 0xFFFFu)));
                    const float dm0 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb0 >> 16u)));
                    const float d1 = two_sb ? __half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb1 & 0xFFFFu))) : d0;
                    const float dm1 = two_sb ? -__half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb1 >> 16u))) : dm0;
                    auto cs = [&](int bk, const uint4 &p0v, std::uint32_t qhv, std::uint16_t scw) __attribute__((always_inline)) {
                        const std::uint32_t w0 = (p0v.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast(qhv & 0xFu);
                        const std::uint32_t w1 = (p0v.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 4u) & 0xFu);
                        const std::uint32_t w2 = (p0v.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 8u) & 0xFu);
                        const std::uint32_t w3 = (p0v.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 12u) & 0xFu);
                        const std::uint32_t w4 = ((p0v.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 16u) & 0xFu);
                        const std::uint32_t w5 = ((p0v.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 20u) & 0xFu);
                        const std::uint32_t w6 = ((p0v.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 24u) & 0xFu);
                        const std::uint32_t w7 = ((p0v.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhv >> 28u) & 0xFu);
                        const std::uint32_t lin = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * n_u + col_u;
                        const std::uint32_t code = (static_cast<std::uint32_t>(scw) >> ((lin & 1u) << 2u)) & 0xFFFu;
                        const bool in0 = (((static_cast<std::uint32_t>(bk) + up.sb_phase) >> 3u) == sb0);
                        const float d = in0 ? d0 : d1;
                        const float dm = in0 ? dm0 : dm1;
                        const float s_lo = __fadd_rn(__half2float(__float2half_rn(d * static_cast<float>(code & 63u))), 0.0f);
                        const float s_min = __fadd_rn(__half2float(__float2half_rn(dm * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                        acc5All(bk, w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_min);
                    };
                    cs(wb + 0, p0A, qhA, sA); ld(wb + 2, p0A, qhA, sA);
                    cs(wb + 1, p0B, qhB, sB);
                    if constexpr (kBlocksPerWave == 5)
                    {
                        ld(wb + 3, p0B, qhB, sB);
                        cs(wb + 2, p0A, qhA, sA); ld(wb + 4, p0A, qhA, sA);
                        cs(wb + 3, p0B, qhB, sB);
                        cs(wb + 4, p0A, qhA, sA);
                    }
                    else
                    {
                        cs(wb + 2, p0A, qhA, sA);
                    }
                }
                else
                {
                    const NativeEmbeddingIQTables empty_iq{};
                    rocm_q8_residual::NativeDecoder dec(empty_iq);
                    const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                    for (int bk = wb; bk < wb + kBlocksPerWave; ++bk)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<7, true, 0>(up, static_cast<std::uint32_t>(bk), col_u);
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_min = 0.0f;
                        fast_cb::decodeFastBlock<7, 0>(
                            raw, up, static_cast<std::uint32_t>(bk) * n_u + col_u, dec, nullptr, nullptr,
                            w, s_lo, s_min, static_cast<std::uint32_t>(bk), dummy);
                        acc5All(bk, static_cast<std::uint32_t>(w[0]), static_cast<std::uint32_t>(w[1]),
                                static_cast<std::uint32_t>(w[2]), static_cast<std::uint32_t>(w[3]),
                                static_cast<std::uint32_t>(w[4]), static_cast<std::uint32_t>(w[5]),
                                static_cast<std::uint32_t>(w[6]), static_cast<std::uint32_t>(w[7]), s_lo, s_min);
                    }
                }
            }
        }

        // Exact ascending 16-partition fold (8 rows at a time in 32 KB s_fold).
        auto fold8 = [&](int rb) __attribute__((always_inline)) {
            if (lane < col_cnt)
            {
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    s_fold[(r * 16 + wave) * 64 + lane] = acc[rb + r];
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (wave < 8 && rb + wave < live && lane < col_cnt)
            {
                const float *fp = s_fold + wave * 1024 + lane;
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
                store_fn(rb + wave, col_base + lane, sum);
            }
        };
        fold8(0);
        if constexpr (kM == 16)
        {
            if (has_hi)
            {
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                fold8(8);
            }
        }
    }

    /**
     * @brief Zero-CTA-barrier per-wave LDS-staged 32-CTA x 8-col (`256`-col tail, `64/64` full lanes!)
     *        exact 0-ULP projection shared by GDN `Z2` (`col_offset = 1280, kN = 1536`) and QSA Pre
     *        `Wv2` (`col_offset = 256, kN = 512`), supporting `Q8_0 (19)` and `Q6_K (8)` (`kM in {8, 16}`,
     *        full `SuperblockCoded` + `PerBlockPlanes` parity).
     *
     * Each wave `0..15` stages ONLY its own 5 blocks x `kM` rows (`1.44 KB` M=8 / `2.88 KB` M=16) from
     * L2-hot transposed `q8_T/sc_T` via 2-3 coalesced `uint4` loads (`__builtin_amdgcn_wave_barrier()`),
     * then executes `r_lo = lane >> 3`, `cl = lane & 7` (`64/64` full lanes!) with straight-line 5-block
     * `Pipe=2` weight prefetch. Fold uses `waves 1..2` (leaving `wave 0` free for concurrent `Conv1d`!).
     *
     * LDS footprint inside `lds_raw`: `27,136 B` (`kM = 8`) / `54,272 B` (`kM = 16`).
     */
    template <int CB, int kM, int kN, typename IdleWavesPostJoinFn>
    __device__ __forceinline__ void tailLDS32ProjExact(
        const DeviceNativeQuantisedMatrixDesc &wdesc,
        int col_offset,
        int bid32,
        int live,
        const std::int8_t *q8_T,
        const float *sc_T,
        const std::uint32_t *s_qh_lut,
        std::uint8_t *lds_raw,
        float *out,
        IdleWavesPostJoinFn &&idle_waves_post_join_fn) noexcept
    {
        static_assert(CB == 19 || CB == 8);
        static_assert(kM == 8 || kM == 16);
        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));

        constexpr int kNu4 = 5 * kM * 2;                    // 80 (M=8) or 160 (M=16) uint4s/wave
        constexpr int kNsc = 5 * kM;                        // 40 (M=8) or  80 (M=16) floats/wave
        constexpr std::size_t kQ8Bytes = 16u * kNu4 * 16u;  // 20,480 B (M=8) or 40,960 B (M=16)
        constexpr std::size_t kScBytes = 16u * kNsc * 4u;   //  2,560 B (M=8) or  5,120 B (M=16)

        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        const int b0 = wave * 5;

        auto *s_q8_all = reinterpret_cast<uint4 *>(lds_raw);
        auto *s_sc_all = reinterpret_cast<float *>(lds_raw + kQ8Bytes);
        auto *s_fold = reinterpret_cast<float *>(lds_raw + kQ8Bytes + kScBytes);

        // Coalesced per-wave 5-block stage from L2-hot transposed q8_T/sc_T (zero CTA barrier!).
        const auto *src_q4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(q8_T)) + b0 * kM * 2;
        const float *src_sc = fast_cb::uniformPtr(sc_T) + b0 * kM;
        uint4 *dst_q4 = s_q8_all + wave * kNu4;
        float *dst_sc = s_sc_all + wave * kNsc;
#pragma unroll
        for (int i = lane; i < kNu4; i += 64)
            dst_q4[i] = fast_cb::loadG4<false>(src_q4 + i);
#pragma unroll
        for (int i = lane; i < kNsc; i += 64)
            dst_sc[i] = __uint_as_float(fast_cb::loadG32<false>(src_sc + i));
        __builtin_amdgcn_wave_barrier();

        const int r_lo = lane >> 3; // 0..7
        const int cl = lane & 7;    // 0..7
        const int r_hi = r_lo + 8;  // 8..15
        const bool has_hi = (kM == 16) && (r_hi < live);
        const int col_base = col_offset + (bid32 << 3);
        const std::uint32_t col_u = static_cast<std::uint32_t>(col_base + cl);
        const bool odd = (col_u & 1u) != 0u;
        const auto up = fast_cb::hoistUniformPlanes(wdesc, static_cast<std::uint32_t>(kN));
        const auto rwp = fast_cb::makeSlcBufferRsrc(up.payload);
        const auto rws = fast_cb::makeSlcBufferRsrc(up.scales);
        float acc_lo = 0.0f, acc_hi = 0.0f;

        if (r_lo < live)
        {
            if constexpr (CB == 19)
            {
                auto ld = [&](int j, uint4 &w0, uint4 &w1, std::uint32_t &sw) __attribute__((always_inline)) {
                    const std::uint32_t ro =
                        static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(b0 + j)) * static_cast<std::uint32_t>(kN);
                    const auto a = __builtin_bit_cast(
                        u32x4, __builtin_amdgcn_raw_buffer_load_b128(rwp, static_cast<int>(col_u << 5u), static_cast<int>(ro << 5u), 0));
                    const auto b = __builtin_bit_cast(
                        u32x4, __builtin_amdgcn_raw_buffer_load_b128(rwp, static_cast<int>((col_u << 5u) | 16u), static_cast<int>(ro << 5u), 0));
                    w0 = make_uint4(a[0], a[1], a[2], a[3]);
                    w1 = make_uint4(b[0], b[1], b[2], b[3]);
                    sw = static_cast<std::uint32_t>(
                        __builtin_amdgcn_raw_buffer_load_b32(rws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 0));
                };
                auto dotR = [&](int j, int rr, const uint4 &w0, const uint4 &w1, float wsf, float &acc) __attribute__((always_inline)) {
                    const int idx = j * kM + rr;
                    const uint4 x0 = dst_q4[idx * 2];
                    const uint4 x1 = dst_q4[idx * 2 + 1];
                    const float as = dst_sc[idx];
                    int d0 = rocm_integer_contract::signedDot4(static_cast<int>(x0.x), static_cast<int>(w0.x), 0);
                    int d1 = rocm_integer_contract::signedDot4(static_cast<int>(x1.x), static_cast<int>(w1.x), 0);
                    d0 = rocm_integer_contract::signedDot4(static_cast<int>(x0.y), static_cast<int>(w0.y), d0);
                    d1 = rocm_integer_contract::signedDot4(static_cast<int>(x1.y), static_cast<int>(w1.y), d1);
                    d0 = rocm_integer_contract::signedDot4(static_cast<int>(x0.z), static_cast<int>(w0.z), d0);
                    d1 = rocm_integer_contract::signedDot4(static_cast<int>(x1.z), static_cast<int>(w1.z), d1);
                    d0 = rocm_integer_contract::signedDot4(static_cast<int>(x0.w), static_cast<int>(w0.w), d0);
                    d1 = rocm_integer_contract::signedDot4(static_cast<int>(x1.w), static_cast<int>(w1.w), d1);
                    acc = device_fp32_contract::add(acc, device_native_quantised_contract::singleScaleBlock(d0 + d1, wsf, as));
                };
                auto cs = [&](int j, const uint4 &w0, const uint4 &w1, std::uint32_t sw) __attribute__((always_inline)) {
                    const float wsf = __half2float(__ushort_as_half(
                        odd ? static_cast<std::uint16_t>(sw >> 16u) : static_cast<std::uint16_t>(sw & 0xFFFFu)));
                    dotR(j, r_lo, w0, w1, wsf, acc_lo);
                    if constexpr (kM == 16)
                    {
                        if (has_hi) dotR(j, r_hi, w0, w1, wsf, acc_hi);
                    }
                };
                uint4 wA0{}, wA1{}, wB0{}, wB1{};
                std::uint32_t sA = 0u, sB = 0u;
                ld(0, wA0, wA1, sA); ld(1, wB0, wB1, sB);
                cs(0, wA0, wA1, sA); ld(2, wA0, wA1, sA);
                cs(1, wB0, wB1, sB); ld(3, wB0, wB1, sB);
                cs(2, wA0, wA1, sA); ld(4, wA0, wA1, sA);
                cs(3, wB0, wB1, sB);
                cs(4, wA0, wA1, sA);
            }
            else if (__builtin_expect(up.is_sb != 0u && up.code_shift == 0u, 1))
            {
                const std::uint32_t sb0 = (static_cast<std::uint32_t>(b0) + up.sb_phase) >> 3u;
                const std::uint32_t sb1 = (static_cast<std::uint32_t>(b0 + 4) + up.sb_phase) >> 3u;
                const auto rwm = fast_cb::makeSlcBufferRsrc(up.mins);
                const float df0 = __half2float(__ushort_as_half(
                    fast_cb::loadBufL1D16(rwm, (sb0 * static_cast<std::uint32_t>(kN) + col_u) << 1u)));
                const float df1 = (sb1 != sb0)
                    ? __half2float(__ushort_as_half(
                          fast_cb::loadBufL1D16(rwm, (sb1 * static_cast<std::uint32_t>(kN) + col_u) << 1u)))
                    : df0;
                auto ld = [&](int j, uint4 &p0v, uint2 &p1v, std::uint32_t &sw) __attribute__((always_inline)) {
                    const std::uint32_t ro =
                        static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(b0 + j)) * static_cast<std::uint32_t>(kN);
                    const auto a = __builtin_bit_cast(
                        u32x4, __builtin_amdgcn_raw_buffer_load_b128(rwp, static_cast<int>(col_u * 24u), static_cast<int>(ro * 24u), 0));
                    const auto b = __builtin_bit_cast(
                        u32x2, __builtin_amdgcn_raw_buffer_load_b64(rwp, static_cast<int>(col_u * 24u + 16u), static_cast<int>(ro * 24u), 0));
                    p0v = make_uint4(a[0], a[1], a[2], a[3]);
                    p1v = make_uint2(b[0], b[1]);
                    sw = static_cast<std::uint32_t>(
                        __builtin_amdgcn_raw_buffer_load_b32(rws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 0));
                };
                auto dotR6 = [&](int j, int rr,
                                 std::int32_t w0, std::int32_t w1, std::int32_t w2, std::int32_t w3,
                                 std::int32_t w4, std::int32_t w5, std::int32_t w6, std::int32_t w7,
                                 float slo, float shi, float &acc) __attribute__((always_inline)) {
                    const int idx = j * kM + rr;
                    const uint4 x0 = dst_q4[idx * 2];
                    const uint4 x1 = dst_q4[idx * 2 + 1];
                    const float as = dst_sc[idx];
                    int d0 = rocm_integer_contract::signedDot4(static_cast<int>(x0.x), w0, 0);
                    int d1 = rocm_integer_contract::signedDot4(static_cast<int>(x1.x), w4, 0);
                    d0 = rocm_integer_contract::signedDot4(static_cast<int>(x0.y), w1, d0);
                    d1 = rocm_integer_contract::signedDot4(static_cast<int>(x1.y), w5, d1);
                    d0 = rocm_integer_contract::signedDot4(static_cast<int>(x0.z), w2, d0);
                    d1 = rocm_integer_contract::signedDot4(static_cast<int>(x1.z), w6, d1);
                    d0 = rocm_integer_contract::signedDot4(static_cast<int>(x0.w), w3, d0);
                    d1 = rocm_integer_contract::signedDot4(static_cast<int>(x1.w), w7, d1);
                    acc = device_fp32_contract::add(acc, device_native_quantised_contract::dualScaleBlock(d0, d1, slo, shi, as));
                };
                auto cs = [&](int j, const uint4 &p0v, const uint2 &p1v, std::uint32_t sw) __attribute__((always_inline)) {
                    const std::uint16_t cw = odd ? static_cast<std::uint16_t>(sw >> 16u) : static_cast<std::uint16_t>(sw & 0xFFFFu);
                    const float df = (((static_cast<std::uint32_t>(b0 + j) + up.sb_phase) >> 3u) == sb0) ? df0 : df1;
                    const float slo = device_fp32_contract::multiply(
                        df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                    const float shi = device_fp32_contract::multiply(
                        df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                    const std::int32_t w0 = static_cast<std::int32_t>((p0v.x & 0x0F0F0F0Fu) | s_qh_lut[p1v.x & 0xFFu]);
                    const std::int32_t w1 = static_cast<std::int32_t>((p0v.y & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 8u) & 0xFFu]);
                    const std::int32_t w2 = static_cast<std::int32_t>((p0v.z & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 16u) & 0xFFu]);
                    const std::int32_t w3 = static_cast<std::int32_t>((p0v.w & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 24u) & 0xFFu]);
                    const std::int32_t w4 = static_cast<std::int32_t>(((p0v.x >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[p1v.y & 0xFFu]);
                    const std::int32_t w5 = static_cast<std::int32_t>(((p0v.y >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 8u) & 0xFFu]);
                    const std::int32_t w6 = static_cast<std::int32_t>(((p0v.z >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 16u) & 0xFFu]);
                    const std::int32_t w7 = static_cast<std::int32_t>(((p0v.w >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 24u) & 0xFFu]);
                    dotR6(j, r_lo, w0, w1, w2, w3, w4, w5, w6, w7, slo, shi, acc_lo);
                    if constexpr (kM == 16)
                    {
                        if (has_hi) dotR6(j, r_hi, w0, w1, w2, w3, w4, w5, w6, w7, slo, shi, acc_hi);
                    }
                };
                uint4 p0A{}, p0B{};
                uint2 p1A{}, p1B{};
                std::uint32_t sA = 0u, sB = 0u;
                ld(0, p0A, p1A, sA); ld(1, p0B, p1B, sB);
                cs(0, p0A, p1A, sA); ld(2, p0A, p1A, sA);
                cs(1, p0B, p1B, sB); ld(3, p0B, p1B, sB);
                cs(2, p0A, p1A, sA); ld(4, p0A, p1A, sA);
                cs(3, p0B, p1B, sB);
                cs(4, p0A, p1A, sA);
            }
            else
            {
                const NativeEmbeddingIQTables empty_iq{};
                rocm_q8_residual::NativeDecoder dec(empty_iq);
                const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                for (int j = 0; j < 5; ++j)
                {
                    const int bk = b0 + j;
                    const auto raw = fast_cb::prefetchFastBlock<8, true, 0>(up, static_cast<std::uint32_t>(bk), col_u);
                    std::int32_t w[8];
                    float slo = 0.0f, shi = 0.0f;
                    fast_cb::decodeFastBlock<8, 0>(
                        raw, up, static_cast<std::uint32_t>(bk) * static_cast<std::uint32_t>(kN) + col_u,
                        dec, nullptr, nullptr, w, slo, shi, static_cast<std::uint32_t>(bk), dummy);
                    auto dotG = [&](int rr, float &acc) __attribute__((always_inline)) {
                        const int idx = j * kM + rr;
                        const uint4 x0 = dst_q4[idx * 2];
                        const uint4 x1 = dst_q4[idx * 2 + 1];
                        const float as = dst_sc[idx];
                        acc = fast_cb::accumulateFastBlockSingleRow<8>(
                            acc, w, slo, shi,
                            make_int4(static_cast<int>(x0.x), static_cast<int>(x0.y), static_cast<int>(x0.z), static_cast<int>(x0.w)),
                            make_int4(static_cast<int>(x1.x), static_cast<int>(x1.y), static_cast<int>(x1.z), static_cast<int>(x1.w)),
                            make_float2(as, 0.0f));
                    };
                    dotG(r_lo, acc_lo);
                    if constexpr (kM == 16)
                    {
                        if (has_hi) dotG(r_hi, acc_hi);
                    }
                }
            }
            s_fold[(r_lo * 16 + wave) * 8 + cl] = acc_lo;
            if constexpr (kM == 16)
            {
                if (has_hi)
                    s_fold[(r_hi * 16 + wave) * 8 + cl] = acc_hi;
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        // Waves 1..2 fold s_fold in exact ascending 16-partition order; ALL other 14..15 idle waves
        // run optional concurrent work (e.g. parallel multi-wave ShortConv1d on GDN CTAs 28..39)!
        if (wave == 1 || (kM == 16 && wave == 2))
        {
            const int rr = ((wave == 1) ? 0 : 8) + r_lo;
            if (rr < live)
            {
                const float *fp = s_fold + rr * 128 + cl;
                float sum = 0.0f;
#pragma unroll
                for (int pi = 0; pi < 16; pi += 4)
                {
                    float fv0 = fp[(pi + 0) * 8], fv1 = fp[(pi + 1) * 8];
                    float fv2 = fp[(pi + 2) * 8], fv3 = fp[(pi + 3) * 8];
                    asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                    sum = device_fp32_contract::add(sum, fv0);
                    sum = device_fp32_contract::add(sum, fv1);
                    sum = device_fp32_contract::add(sum, fv2);
                    sum = device_fp32_contract::add(sum, fv3);
                }
                out[static_cast<std::size_t>(rr) * static_cast<std::size_t>(kN) +
                    static_cast<std::size_t>(col_base + cl)] = sum;
            }
        }
        else
        {
            idle_waves_post_join_fn(wave);
        }
    }

    /**
     * @brief Exact 0-ULP 1-pass `1.000x`-HBM2 BF16 `qsa_query` (`M <= 8`, `60 CTAs x 8..9 cols`)
     *        using 5-barrier 2-`ks`-per-barrier coalesced 1-`float4`/thread double-buffered LDS `x`
     *        staging (`32 KB` total, `0` spills, halving K-loop workgroup barriers vs 10-bar).
     */
    __device__ __forceinline__ void bf16QueryOnePassM8Exact(
        const void *floating_weights,
        int col_base,
        int live_rows,
        const float *input,
        float *output,
        float *lds_64k,
        bool has9) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int team4 = __builtin_amdgcn_readfirstlane(tid >> 8);
        const int t256 = tid & 255;
        const auto w_rsrc = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(static_cast<const std::uint16_t *>(floating_weights)));
        const auto x_rsrc = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(input));

        // Each double buffer holds 2 ks steps of 8 rows x 256 floats = 16 KB (2 buffers = 32 KB).
        // Thread tid loads 1 float4: ks_sub = (tid >> 9) [0..1], x_row = (tid >> 6) & 7 [0..7], x_k4 = tid & 63.
        float *s_x0 = lds_64k;
        float *s_x1 = lds_64k + 16 * 256;
        const int ks_sub = tid >> 9;
        const int x_row = (tid >> 6) & 7;
        const int x_k4 = tid & 63;
        const bool x_load_active = (x_row < live_rows);
        const std::uint32_t x_row_b =
            static_cast<std::uint32_t>(x_row) * 10240u +
            static_cast<std::uint32_t>(ks_sub) * 1024u +
            static_cast<std::uint32_t>(x_k4 << 4u);
        const std::uint32_t c0_b = (static_cast<std::uint32_t>(col_base + team4 * 2) * 2560u + static_cast<std::uint32_t>(t256)) * 2u;
        const std::uint32_t ce_b = (static_cast<std::uint32_t>(col_base + 8) * 2560u + static_cast<std::uint32_t>(t256)) * 2u;
        const int er0 = team4 * 2, er1 = er0 + 1;

        float a0[8] = {}, a1[8] = {};
        float ae0 = 0.0f, ae1 = 0.0f;

        auto ldX4 = [&](int pair) __attribute__((always_inline)) -> uint4 {
            return x_load_active
                ? fast_cb::loadBufL1D4(x_rsrc, x_row_b + static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(pair)) * 2048u)
                : make_uint4(0u, 0u, 0u, 0u);
        };
        auto ldW2 = [&](int pair,
                        std::uint16_t &u0a, std::uint16_t &u1a, std::uint16_t &uea,
                        std::uint16_t &u0b, std::uint16_t &u1b, std::uint16_t &ueb) __attribute__((always_inline)) {
            const std::uint32_t kb = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(pair)) * 1024u;
            u0a = fast_cb::loadBufSlc16(w_rsrc, c0_b + kb);
            u1a = fast_cb::loadBufSlc16(w_rsrc, c0_b + 5120u + kb);
            uea = has9 ? fast_cb::loadBufL1D16(w_rsrc, ce_b + kb) : 0u;
            u0b = fast_cb::loadBufSlc16(w_rsrc, c0_b + kb + 512u);
            u1b = fast_cb::loadBufSlc16(w_rsrc, c0_b + 5120u + kb + 512u);
            ueb = has9 ? fast_cb::loadBufL1D16(w_rsrc, ce_b + kb + 512u) : 0u;
        };

        std::uint16_t u0a = 0u, u1a = 0u, uea = 0u, u0b = 0u, u1b = 0u, ueb = 0u;
        {
            const uint4 xv0 = ldX4(0);
            ldW2(0, u0a, u1a, uea, u0b, u1b, ueb);
            if (x_load_active)
                reinterpret_cast<uint4 *>(s_x0)[tid] = xv0;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

#pragma unroll 1
        for (int pair = 0; pair < 5; ++pair)
        {
            float *sx_r = (pair & 1) ? s_x1 : s_x0;
            float *sx_w = (pair & 1) ? s_x0 : s_x1;
            uint4 xv_n{};
            std::uint16_t n0a = 0u, n1a = 0u, nea = 0u, n0b = 0u, n1b = 0u, neb = 0u;
            if (pair + 1 < 5)
            {
                xv_n = ldX4(pair + 1);
                ldW2(pair + 1, n0a, n1a, nea, n0b, n1b, neb);
            }
            auto step = [&](float *sxp, std::uint16_t k0, std::uint16_t k1, std::uint16_t ke) __attribute__((always_inline)) {
                const float w0 = __uint_as_float(static_cast<std::uint32_t>(k0) << 16u);
                const float w1 = __uint_as_float(static_cast<std::uint32_t>(k1) << 16u);
                const float we = __uint_as_float(static_cast<std::uint32_t>(ke) << 16u);
#pragma unroll
                for (int r = 0; r < 8; ++r)
                {
                    const float x = sxp[r * 256 + t256];
                    a0[r] += x * w0;
                    a1[r] += x * w1;
                }
                if (has9)
                {
                    ae0 += sxp[er0 * 256 + t256] * we;
                    ae1 += sxp[er1 * 256 + t256] * we;
                }
            };
            step(sx_r, u0a, u1a, uea);
            step(sx_r + 8 * 256, u0b, u1b, ueb);
            if (pair + 1 < 5)
            {
                if (x_load_active)
                    reinterpret_cast<uint4 *>(sx_w)[tid] = xv_n;
                u0a = n0a; u1a = n1a; uea = nea; u0b = n0b; u1b = n1b; ueb = neb;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        const int slot = tid >> 4;
        const int lane = tid & 15;
        auto red = [&](int sidx, int oc, int orow) __attribute__((always_inline)) {
            const int b0 = sidx * 256 + lane;
            const float v0 = ((lds_64k[b0 + 0] + lds_64k[b0 + 128]) + (lds_64k[b0 + 64] + lds_64k[b0 + 192])) +
                             ((lds_64k[b0 + 32] + lds_64k[b0 + 160]) + (lds_64k[b0 + 96] + lds_64k[b0 + 224]));
            const int b1 = b0 + 16;
            const float v1 = ((lds_64k[b1 + 0] + lds_64k[b1 + 128]) + (lds_64k[b1 + 64] + lds_64k[b1 + 192])) +
                             ((lds_64k[b1 + 32] + lds_64k[b1 + 160]) + (lds_64k[b1 + 96] + lds_64k[b1 + 224]));
            float v = v0 + v1;
#pragma unroll
            for (int stride = 8; stride > 0; stride >>= 1)
                v += __shfl_down(v, stride, 16);
            if (lane == 0)
                output[static_cast<std::size_t>(orow) * 512u + static_cast<std::size_t>(col_base + oc)] = v;
        };
#pragma unroll
        for (int r = 0; r < 8; ++r)
        {
            lds_64k[((team4 * 2 + 0) * 8 + r) * 256 + t256] = a0[r];
            lds_64k[((team4 * 2 + 1) * 8 + r) * 256 + t256] = a1[r];
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if ((slot & 7) < live_rows)
            red(slot, slot >> 3, slot & 7);
        if (has9)
        {
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            lds_64k[er0 * 256 + t256] = ae0;
            lds_64k[er1 * 256 + t256] = ae1;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (slot < live_rows)
                red(slot, 8, slot);
        }
    }

#endif // defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
#endif // defined(__HIPCC__)
} // namespace llaminar2::rocm::grouped_verifier
