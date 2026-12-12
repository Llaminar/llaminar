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

    template <int N, typename Fn, int... Is>
    __device__ __forceinline__ void scalarKUnrollImpl(Fn &&fn, std::integer_sequence<int, Is...>) noexcept
    {
        (fn(std::integral_constant<int, Is>{}), ...);
    }

    template <int N, typename Fn>
    __device__ __forceinline__ void scalarKUnroll(Fn &&fn) noexcept
    {
        scalarKUnrollImpl<N>(static_cast<Fn &&>(fn), std::make_integer_sequence<int, N>{});
    }

    /**
     * @brief Zero-spill, 0-ULP 1024-thread (16 k-partitions x 64 lanes) Scalar-K$ projection
     *        supporting `Q8_0 (19)`, `Q6_K (8)`, and `Q5_K (7)` for `kM in {8, 16}` and
     *        `kBlocksPerWave in {3, 5}` (including non-canonical `PerBlockPlanes`/`code_shift` parity).
     *
     * Uses continuous cross-block pipelined `s_load_dwordx16` (`P[2]`) + `sc_T`/`sm_T` prefetch paired
     * with `Pipe=2` weight prefetch (`aux=2`, `slc`) and uniform SGPR `soffset` on all 3 codebooks.
     * For `kM == 16`, issues the next-step `s_load` *after* the first `v_dot4` of the current step
     * (eliminating `gfx906` out-of-order SMEM `s_waitcnt lgkmcnt(0)` stalls), uses block-hoisted `f32x8`
     * `MS[2]` (`Q8_0`/`Q6_K`), and folds all 16 rows in ONE single `workgroupJoin` via 15-slot self-owned
     * `s_fold` (`16 * 15 * kStride * 4 B`: `61,440 B` for `kBPW == 5`, `42,240 B` for `kBPW == 3`).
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
        float *s_fold,          // kM==8: >= 32,768 B; kM==16: >= 16 * 15 * (kBPW==3 ? 44 : 64) * 4 B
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
        const ConstF32x4 *sc_s4 = reinterpret_cast<const ConstF32x4 *>(toPrefixSmemPtr(sc_T));
        const ConstF32x4 *sm_s4 = (CB == 7) ? reinterpret_cast<const ConstF32x4 *>(toPrefixSmemPtr(sm_T)) : nullptr;
        const ConstF32x8 *sc_s8 = reinterpret_cast<const ConstF32x8 *>(toPrefixSmemPtr(sc_T));

        float acc[kM] = {};
        if (lane < col_cnt)
        {
            const bool use_fast = (CB == 19) ||
                (__builtin_amdgcn_readfirstlane((up.is_sb != 0u && up.code_shift == 0u) ? 1 : 0) != 0);
            if (__builtin_expect(use_fast, 1))
            {
                constexpr bool kSingleMS = (CB == 7);
                const ConstU32x16 *q8_w = q8_s16 + wb * (kM / 2);
                const ConstF32x4 *sc_w = sc_s4 + wb * (kM / 4);
                const ConstF32x4 *sm_w = (CB == 7) ? (sm_s4 + wb * (kM / 4)) : nullptr;
                const ConstF32x8 *sc_w8 = sc_s8 + wb * (kM / 8);

                const std::uint32_t sb0 = (CB != 19) ? ((static_cast<std::uint32_t>(wb) + up.sb_phase) >> 3u) : 0u;
                const std::uint32_t sb1 = (CB != 19) ? ((static_cast<std::uint32_t>(wb + kBlocksPerWave - 1) + up.sb_phase) >> 3u) : 0u;
                const bool two_sb = (CB != 19) && (sb1 != sb0);
                float df0 = 0.0f, df1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
                if constexpr (CB == 8)
                {
                    const auto r_wm = fast_cb::makeSlcBufferRsrc(up.mins);
                    const std::uint16_t rdf0 = fast_cb::loadBufL1D16(r_wm, (sb0 * n_u + col_u) << 1u);
                    const std::uint16_t rdf1 = two_sb ? fast_cb::loadBufL1D16(r_wm, (sb1 * n_u + col_u) << 1u) : 0u;
                    df0 = __half2float(__ushort_as_half(rdf0));
                    df1 = two_sb ? __half2float(__ushort_as_half(rdf1)) : df0;
                }
                else if constexpr (CB == 7)
                {
                    const auto r_wm = fast_cb::makeSlcBufferRsrc(up.mins);
                    const std::uint32_t rsb0 = fast_cb::loadBufL1D32(r_wm, (sb0 * n_u + col_u) << 2u);
                    const std::uint32_t rsb1 = two_sb ? fast_cb::loadBufL1D32(r_wm, (sb1 * n_u + col_u) << 2u) : 0u;
                    df0 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb0 & 0xFFFFu)));
                    dm0 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb0 >> 16u)));
                    df1 = two_sb ? __half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb1 & 0xFFFFu))) : df0;
                    dm1 = two_sb ? -__half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb1 >> 16u))) : dm0;
                }

                struct RawW { uint4 a; uint4 b; std::uint32_t sw; };
                auto ldW = [&](int bk) __attribute__((always_inline)) -> RawW {
                    RawW r{};
                    const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(wb + bk)) * n_u;
                    if constexpr (CB == 19)
                    {
                        const auto v0 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u << 5u), static_cast<int>(ro << 5u), 2));
                        const auto v1 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>((col_u << 5u) | 16u), static_cast<int>(ro << 5u), 2));
                        r.a = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                        r.b = make_uint4(v1[0], v1[1], v1[2], v1[3]);
                        r.sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 2));
                    }
                    else if constexpr (CB == 8)
                    {
                        const auto v0 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u * 24u), static_cast<int>(ro * 24u), 2));
                        const auto v1 = __builtin_bit_cast(
                            u32x2, __builtin_amdgcn_raw_buffer_load_b64(r_wp, static_cast<int>(col_u * 24u + 16u), static_cast<int>(ro * 24u), 2));
                        r.a = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                        r.b = make_uint4(v1[0], v1[1], 0u, 0u);
                        r.sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 2));
                    }
                    else
                    {
                        const auto v0 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u * 20u), static_cast<int>(ro * 20u), 2));
                        r.a = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                        r.b.x = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_wp, static_cast<int>(col_u * 20u + 16u), static_cast<int>(ro * 20u), 2));
                        const std::uint32_t lin = ro + col_u;
                        r.sw = static_cast<std::uint32_t>(static_cast<std::uint16_t>(
                            __builtin_amdgcn_raw_buffer_load_b16(r_ws, static_cast<int>((lin * 12u) >> 3u), 0, 2)));
                    }
                    return r;
                };
                auto unpackW = [&](int bk, const RawW &rw, std::uint32_t (&w)[8], float &s0, float &s1) __attribute__((always_inline)) {
                    if constexpr (CB == 19)
                    {
                        w[0] = rw.a.x; w[1] = rw.a.y; w[2] = rw.a.z; w[3] = rw.a.w;
                        w[4] = rw.b.x; w[5] = rw.b.y; w[6] = rw.b.z; w[7] = rw.b.w;
                        s0 = __half2float(__ushort_as_half(
                            odd ? static_cast<std::uint16_t>(rw.sw >> 16u) : static_cast<std::uint16_t>(rw.sw & 0xFFFFu)));
                        s1 = 0.0f;
                    }
                    else if constexpr (CB == 8)
                    {
                        const std::uint16_t cw = odd ? static_cast<std::uint16_t>(rw.sw >> 16u) : static_cast<std::uint16_t>(rw.sw & 0xFFFFu);
                        w[0] = (rw.a.x & 0x0F0F0F0Fu) | s_qh_lut[rw.b.x & 0xFFu];
                        w[1] = (rw.a.y & 0x0F0F0F0Fu) | s_qh_lut[(rw.b.x >> 8u) & 0xFFu];
                        w[2] = (rw.a.z & 0x0F0F0F0Fu) | s_qh_lut[(rw.b.x >> 16u) & 0xFFu];
                        w[3] = (rw.a.w & 0x0F0F0F0Fu) | s_qh_lut[(rw.b.x >> 24u) & 0xFFu];
                        w[4] = ((rw.a.x >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[rw.b.y & 0xFFu];
                        w[5] = ((rw.a.y >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(rw.b.y >> 8u) & 0xFFu];
                        w[6] = ((rw.a.z >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(rw.b.y >> 16u) & 0xFFu];
                        w[7] = ((rw.a.w >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(rw.b.y >> 24u) & 0xFFu];
                        const float df = (((static_cast<std::uint32_t>(wb + bk) + up.sb_phase) >> 3u) == sb0) ? df0 : df1;
                        s0 = device_fp32_contract::multiply(df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                        s1 = device_fp32_contract::multiply(df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                    }
                    else
                    {
                        const std::uint32_t qhc = rw.b.x;
                        w[0] = (rw.a.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast(qhc & 0xFu);
                        w[1] = (rw.a.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 4u) & 0xFu);
                        w[2] = (rw.a.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 8u) & 0xFu);
                        w[3] = (rw.a.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 12u) & 0xFu);
                        w[4] = ((rw.a.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 16u) & 0xFu);
                        w[5] = ((rw.a.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 20u) & 0xFu);
                        w[6] = ((rw.a.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 24u) & 0xFu);
                        w[7] = ((rw.a.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 28u) & 0xFu);
                        const std::uint32_t lin = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(wb + bk)) * n_u + col_u;
                        const std::uint32_t code = (rw.sw >> ((lin & 1u) << 2u)) & 0xFFFu;
                        const bool in0 = (((static_cast<std::uint32_t>(wb + bk) + up.sb_phase) >> 3u) == sb0);
                        s0 = __fadd_rn(__half2float(__float2half_rn((in0 ? df0 : df1) * static_cast<float>(code & 63u))), 0.0f);
                        s1 = __fadd_rn(__half2float(__float2half_rn((in0 ? dm0 : dm1) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                    }
                };
                auto accPair = [&](const u32x16 &v, float m0, float m1, float sm0, float sm1,
                                   const std::uint32_t (&wcur)[8], float s0, float s1,
                                   float &r0, float &r1) __attribute__((always_inline)) {
                    int d0a = prefixSignedDot4SV(v[0], wcur[0], 0), d0b = prefixSignedDot4SV(v[4], wcur[4], 0);
                    int d1a = prefixSignedDot4SV(v[8], wcur[0], 0), d1b = prefixSignedDot4SV(v[12], wcur[4], 0);
                    d0a = prefixSignedDot4SV(v[1], wcur[1], d0a); d0b = prefixSignedDot4SV(v[5], wcur[5], d0b);
                    d1a = prefixSignedDot4SV(v[9], wcur[1], d1a); d1b = prefixSignedDot4SV(v[13], wcur[5], d1b);
                    d0a = prefixSignedDot4SV(v[2], wcur[2], d0a); d0b = prefixSignedDot4SV(v[6], wcur[6], d0b);
                    d1a = prefixSignedDot4SV(v[10], wcur[2], d1a); d1b = prefixSignedDot4SV(v[14], wcur[6], d1b);
                    d0a = prefixSignedDot4SV(v[3], wcur[3], d0a); d0b = prefixSignedDot4SV(v[7], wcur[7], d0b);
                    d1a = prefixSignedDot4SV(v[11], wcur[3], d1a); d1b = prefixSignedDot4SV(v[15], wcur[7], d1b);
                    if constexpr (CB == 19)
                    {
                        r0 = device_fp32_contract::add(r0, device_native_quantised_contract::singleScaleBlock(d0a + d0b, s0, m0));
                        r1 = device_fp32_contract::add(r1, device_native_quantised_contract::singleScaleBlock(d1a + d1b, s0, m1));
                    }
                    else if constexpr (CB == 8)
                    {
                        r0 = device_fp32_contract::add(r0, device_native_quantised_contract::dualScaleBlock(d0a, d0b, s0, s1, m0));
                        r1 = device_fp32_contract::add(r1, device_native_quantised_contract::dualScaleBlock(d1a, d1b, s0, s1, m1));
                    }
                    else
                    {
                        const float c0 = device_native_quantised_contract::singleScaleBlock(d0a + d0b, s0, m0);
                        const float cr0 = device_fp32_contract::multiply(device_fp32_contract::multiply(m0, s1), sm0);
                        r0 = device_fp32_contract::add(r0, device_native_quantised_contract::accumulate(c0, cr0));
                        const float c1 = device_native_quantised_contract::singleScaleBlock(d1a + d1b, s0, m1);
                        const float cr1 = device_fp32_contract::multiply(device_fp32_contract::multiply(m1, s1), sm1);
                        r1 = device_fp32_contract::add(r1, device_native_quantised_contract::accumulate(c1, cr1));
                    }
                };
                // Zero-stall gfx906 SMEM helper: consumes v[0]/v[4] FIRST (locking in s_waitcnt lgkmcnt(0)
                // on the ALREADY-inflight current step), THEN issues the next-step s_load_dwordx16 prefetch
                // into the dead buffer while 14 v_dot4 + FP32 scale-adds completely hide SMEM latency!
                auto accPairFixSM = [&](const u32x16 &v, float m0, float m1, float sm0, float sm1,
                                        const std::uint32_t (&wcur)[8], float s0, float s1,
                                        float &r0, float &r1, auto &&prefetch_fn) __attribute__((always_inline)) {
                    int d0a = prefixSignedDot4SV(v[0], wcur[0], 0);
                    int d0b = prefixSignedDot4SV(v[4], wcur[4], 0);
                    __builtin_amdgcn_sched_barrier(0);
                    prefetch_fn();
                    __builtin_amdgcn_sched_barrier(0);
                    int d1a = prefixSignedDot4SV(v[8], wcur[0], 0), d1b = prefixSignedDot4SV(v[12], wcur[4], 0);
                    d0a = prefixSignedDot4SV(v[1], wcur[1], d0a); d0b = prefixSignedDot4SV(v[5], wcur[5], d0b);
                    d1a = prefixSignedDot4SV(v[9], wcur[1], d1a); d1b = prefixSignedDot4SV(v[13], wcur[5], d1b);
                    d0a = prefixSignedDot4SV(v[2], wcur[2], d0a); d0b = prefixSignedDot4SV(v[6], wcur[6], d0b);
                    d1a = prefixSignedDot4SV(v[10], wcur[2], d1a); d1b = prefixSignedDot4SV(v[14], wcur[6], d1b);
                    d0a = prefixSignedDot4SV(v[3], wcur[3], d0a); d0b = prefixSignedDot4SV(v[7], wcur[7], d0b);
                    d1a = prefixSignedDot4SV(v[11], wcur[3], d1a); d1b = prefixSignedDot4SV(v[15], wcur[7], d1b);
                    if constexpr (CB == 19)
                    {
                        r0 = device_fp32_contract::add(r0, device_native_quantised_contract::singleScaleBlock(d0a + d0b, s0, m0));
                        r1 = device_fp32_contract::add(r1, device_native_quantised_contract::singleScaleBlock(d1a + d1b, s0, m1));
                    }
                    else if constexpr (CB == 8)
                    {
                        r0 = device_fp32_contract::add(r0, device_native_quantised_contract::dualScaleBlock(d0a, d0b, s0, s1, m0));
                        r1 = device_fp32_contract::add(r1, device_native_quantised_contract::dualScaleBlock(d1a, d1b, s0, s1, m1));
                    }
                    else
                    {
                        const float c0 = device_native_quantised_contract::singleScaleBlock(d0a + d0b, s0, m0);
                        const float cr0 = device_fp32_contract::multiply(device_fp32_contract::multiply(m0, s1), sm0);
                        r0 = device_fp32_contract::add(r0, device_native_quantised_contract::accumulate(c0, cr0));
                        const float c1 = device_native_quantised_contract::singleScaleBlock(d1a + d1b, s0, m1);
                        const float cr1 = device_fp32_contract::multiply(device_fp32_contract::multiply(m1, s1), sm1);
                        r1 = device_fp32_contract::add(r1, device_native_quantised_contract::accumulate(c1, cr1));
                    }
                };

                // Compact-SGPR cross-block pipelined loop:
                //   - kM == 16: zero-stall FixSM + block-hoisted f32x8 MS[2] (Q8_0/Q6_K) or single f32x4 MS/SM (Q5_K).
                //   - kM ==  8: proven S0 cross-block pipeline (optimal on M=8).
                auto runPipeFull = [&]() __attribute__((always_inline)) {
                    constexpr int NP = kM / 2;
                    constexpr int S = kBlocksPerWave * NP;
                    constexpr int GPB = kM / 4;
                    constexpr int G = kBlocksPerWave * GPB;

                    if constexpr (kM == 16 && CB != 7)
                    {
                        RawW W[2];
                        W[0] = ldW(0);
                        u32x16 P[2];
                        P[0] = q8_w[0];
                        f32x8 MS[2];
                        MS[0] = sc_w8[0];
                        std::uint32_t wcur[8] = {};
                        float s0 = 0.0f, s1 = 0.0f;
                        constexpr int G8 = kBlocksPerWave * (kM / 8);
                        scalarKUnroll<S>([&](auto SI) __attribute__((always_inline)) {
                            constexpr int st = SI.value;
                            constexpr int b = st / NP;
                            constexpr int j = st % NP;
                            constexpr int g8 = st >> 2;
                            constexpr int r0 = j * 2;
                            if constexpr (j == 0)
                            {
                                if constexpr (b + 1 < kBlocksPerWave)
                                    W[(b + 1) & 1] = ldW(b + 1);
                                unpackW(b, W[b & 1], wcur, s0, s1);
                            }
                            const float m0 = MS[g8 & 1][(st & 3) * 2 + 0];
                            const float m1 = MS[g8 & 1][(st & 3) * 2 + 1];
                            accPairFixSM(P[st & 1], m0, m1, 0.0f, 0.0f, wcur, s0, s1, acc[r0], acc[r0 + 1], [&]() __attribute__((always_inline)) {
                                if constexpr (st + 1 < S)
                                    P[(st + 1) & 1] = q8_w[st + 1];
                                if constexpr ((st & 3) == 1 && g8 + 1 < G8)
                                    MS[(g8 + 1) & 1] = sc_w8[g8 + 1];
                            });
                        });
                    }
                    else if constexpr (kM == 16 && CB == 7)
                    {
                        RawW W[2];
                        W[0] = ldW(0);
                        u32x16 P[2];
                        P[0] = q8_w[0];
                        f32x4 MS = sc_w[0];
                        f32x4 SM = sm_w[0];
                        float m2_sav = 0.0f, m3_sav = 0.0f, sm2_sav = 0.0f, sm3_sav = 0.0f;
                        std::uint32_t wcur[8] = {};
                        float s0 = 0.0f, s1 = 0.0f;
                        scalarKUnroll<S>([&](auto SI) __attribute__((always_inline)) {
                            constexpr int st = SI.value;
                            constexpr int b = st / NP;
                            constexpr int j = st % NP;
                            constexpr int g = st >> 1;
                            constexpr int r0 = j * 2;
                            if constexpr (j == 0)
                            {
                                if constexpr (b + 1 < kBlocksPerWave)
                                    W[(b + 1) & 1] = ldW(b + 1);
                                unpackW(b, W[b & 1], wcur, s0, s1);
                            }
                            float m0, m1, sm0, sm1;
                            if constexpr ((st & 1) == 0)
                            {
                                m0 = MS[0]; m1 = MS[1]; m2_sav = MS[2]; m3_sav = MS[3];
                                sm0 = SM[0]; sm1 = SM[1]; sm2_sav = SM[2]; sm3_sav = SM[3];
                            }
                            else
                            {
                                m0 = m2_sav; m1 = m3_sav; sm0 = sm2_sav; sm1 = sm3_sav;
                            }
                            accPairFixSM(P[st & 1], m0, m1, sm0, sm1, wcur, s0, s1, acc[r0], acc[r0 + 1], [&]() __attribute__((always_inline)) {
                                if constexpr (st + 1 < S)
                                    P[(st + 1) & 1] = q8_w[st + 1];
                                if constexpr ((st & 1) == 0 && g + 1 < G)
                                {
                                    MS = sc_w[g + 1];
                                    SM = sm_w[g + 1];
                                }
                            });
                        });
                    }
                    else
                    {
                        RawW W[2];
                        W[0] = ldW(0);
                        u32x16 P[2];
                        P[0] = q8_w[0];
                        if constexpr (S > 1) P[1] = q8_w[1];
                        f32x4 MS[kSingleMS ? 1 : 2];
                        f32x4 SM[kSingleMS ? 1 : 2];
                        MS[0] = sc_w[0];
                        if constexpr (CB == 7) SM[0] = sm_w[0];
                        float m2_sav = 0.0f, m3_sav = 0.0f, sm2_sav = 0.0f, sm3_sav = 0.0f;
                        std::uint32_t wcur[8] = {};
                        float s0 = 0.0f, s1 = 0.0f;

                        scalarKUnroll<S>([&](auto SI) __attribute__((always_inline)) {
                            constexpr int st = SI.value;
                            constexpr int b = st / NP;
                            constexpr int j = st % NP;
                            constexpr int g = st >> 1;
                            constexpr int r0 = j * 2;
                            if constexpr (j == 0)
                            {
                                if constexpr (b + 1 < kBlocksPerWave)
                                    W[(b + 1) & 1] = ldW(b + 1);
                                unpackW(b, W[b & 1], wcur, s0, s1);
                            }
                            float m0, m1, sm0 = 0.0f, sm1 = 0.0f;
                            if constexpr (kSingleMS)
                            {
                                if constexpr ((st & 1) == 0)
                                {
                                    m0 = MS[0][0]; m1 = MS[0][1];
                                    m2_sav = MS[0][2]; m3_sav = MS[0][3];
                                    if constexpr (CB == 7) { sm0 = SM[0][0]; sm1 = SM[0][1]; sm2_sav = SM[0][2]; sm3_sav = SM[0][3]; }
                                    if constexpr (g + 1 < G)
                                    {
                                        MS[0] = sc_w[g + 1];
                                        if constexpr (CB == 7) SM[0] = sm_w[g + 1];
                                    }
                                }
                                else
                                {
                                    m0 = m2_sav; m1 = m3_sav;
                                    if constexpr (CB == 7) { sm0 = sm2_sav; sm1 = sm3_sav; }
                                }
                            }
                            else
                            {
                                if constexpr ((st & 1) == 0 && g + 1 < G)
                                {
                                    MS[(g + 1) & 1] = sc_w[g + 1];
                                    if constexpr (CB == 7) SM[(g + 1) & 1] = sm_w[g + 1];
                                }
                                m0 = MS[g & 1][(st & 1) * 2 + 0]; m1 = MS[g & 1][(st & 1) * 2 + 1];
                                if constexpr (CB == 7) { sm0 = SM[g & 1][(st & 1) * 2 + 0]; sm1 = SM[g & 1][(st & 1) * 2 + 1]; }
                            }
                            accPair(P[st & 1], m0, m1, sm0, sm1, wcur, s0, s1, acc[r0], acc[r0 + 1]);
                            if constexpr (st + 2 < S)
                                P[st & 1] = q8_w[st + 2];
                            __builtin_amdgcn_sched_barrier(0);
                        });
                    }
                };

                if constexpr (kM == 16)
                {
                    if (__builtin_expect(has_hi, 1))
                    {
                        runPipeFull();
                    }
                    else
                    {
                        // Compact rolled 8-row path for kM=16 when dyn live<=8 (saves ~15 KB L1I .text!).
#pragma unroll 1
                        for (int b = 0; b < kBlocksPerWave; ++b)
                        {
                            const RawW rw = ldW(b);
                            std::uint32_t wcur[8];
                            float s0 = 0.0f, s1 = 0.0f;
                            unpackW(b, rw, wcur, s0, s1);
                            const ConstU32x16 *qp = q8_w + b * 8;
                            const ConstF32x4 *sp = sc_w + b * 4;
                            const ConstF32x4 *mp = (CB == 7) ? (sm_w + b * 4) : nullptr;
                            const f32x4 ms0 = sp[0], ms1 = sp[1];
                            const f32x4 sm0v = (CB == 7) ? mp[0] : f32x4{0.0f, 0.0f, 0.0f, 0.0f};
                            const f32x4 sm1v = (CB == 7) ? mp[1] : f32x4{0.0f, 0.0f, 0.0f, 0.0f};
                            u32x16 p0 = qp[0], p1 = qp[1];
                            accPair(p0, ms0[0], ms0[1], sm0v[0], sm0v[1], wcur, s0, s1, acc[0], acc[1]); p0 = qp[2];
                            accPair(p1, ms0[2], ms0[3], sm0v[2], sm0v[3], wcur, s0, s1, acc[2], acc[3]); p1 = qp[3];
                            accPair(p0, ms1[0], ms1[1], sm1v[0], sm1v[1], wcur, s0, s1, acc[4], acc[5]);
                            accPair(p1, ms1[2], ms1[3], sm1v[2], sm1v[3], wcur, s0, s1, acc[6], acc[7]);
                        }
                    }
                }
                else
                {
                    runPipeFull();
                }
            }
            else if constexpr (CB == 8 || CB == 7)
            {
                // General non-SuperblockCoded / nonzero-code_shift fallback (0-ULP parity across all layouts).
                const ConstF32x4 *sc_s4 = reinterpret_cast<const ConstF32x4 *>(toPrefixSmemPtr(sc_T));
                const ConstF32x4 *sm_s4 = (CB == 7) ? reinterpret_cast<const ConstF32x4 *>(toPrefixSmemPtr(sm_T)) : nullptr;
                const NativeEmbeddingIQTables empty_iq{};
                rocm_q8_residual::NativeDecoder dec(empty_iq);
                const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                for (int bk = wb; bk < wb + kBlocksPerWave; ++bk)
                {
                    const auto raw = fast_cb::prefetchFastBlock<CB, true, 0>(up, static_cast<std::uint32_t>(bk), col_u);
                    std::int32_t w[8];
                    float s0 = 0.0f, s1 = 0.0f;
                    fast_cb::decodeFastBlock<CB, 0>(
                        raw, up, static_cast<std::uint32_t>(bk) * n_u + col_u, dec, nullptr, nullptr,
                        w, s0, s1, static_cast<std::uint32_t>(bk), dummy);
                    const ConstU32x16 *qp = q8_s16 + bk * (kM / 2);
                    const ConstF32x4 *sp = sc_s4 + bk * (kM / 4);
                    const ConstF32x4 *mp = (CB == 7) ? (sm_s4 + bk * (kM / 4)) : nullptr;
                    const int npairs = (kM == 16 && has_hi) ? 8 : 4;
#pragma unroll 1
                    for (int pr = 0; pr < npairs; ++pr)
                    {
                        const u32x16 v = qp[pr];
                        const f32x4 ms = sp[pr >> 1];
                        const float m0 = (pr & 1) ? ms[2] : ms[0];
                        const float m1 = (pr & 1) ? ms[3] : ms[1];
                        int d0a = prefixSignedDot4SV(v[0], static_cast<std::uint32_t>(w[0]), 0);
                        int d0b = prefixSignedDot4SV(v[4], static_cast<std::uint32_t>(w[4]), 0);
                        int d1a = prefixSignedDot4SV(v[8], static_cast<std::uint32_t>(w[0]), 0);
                        int d1b = prefixSignedDot4SV(v[12], static_cast<std::uint32_t>(w[4]), 0);
                        d0a = prefixSignedDot4SV(v[1], static_cast<std::uint32_t>(w[1]), d0a);
                        d0b = prefixSignedDot4SV(v[5], static_cast<std::uint32_t>(w[5]), d0b);
                        d1a = prefixSignedDot4SV(v[9], static_cast<std::uint32_t>(w[1]), d1a);
                        d1b = prefixSignedDot4SV(v[13], static_cast<std::uint32_t>(w[5]), d1b);
                        d0a = prefixSignedDot4SV(v[2], static_cast<std::uint32_t>(w[2]), d0a);
                        d0b = prefixSignedDot4SV(v[6], static_cast<std::uint32_t>(w[6]), d0b);
                        d1a = prefixSignedDot4SV(v[10], static_cast<std::uint32_t>(w[2]), d1a);
                        d1b = prefixSignedDot4SV(v[14], static_cast<std::uint32_t>(w[6]), d1b);
                        d0a = prefixSignedDot4SV(v[3], static_cast<std::uint32_t>(w[3]), d0a);
                        d0b = prefixSignedDot4SV(v[7], static_cast<std::uint32_t>(w[7]), d0b);
                        d1a = prefixSignedDot4SV(v[11], static_cast<std::uint32_t>(w[3]), d1a);
                        d1b = prefixSignedDot4SV(v[15], static_cast<std::uint32_t>(w[7]), d1b);
                        const int r0 = pr * 2;
                        if constexpr (CB == 8)
                        {
                            acc[r0] = device_fp32_contract::add(acc[r0], device_native_quantised_contract::dualScaleBlock(d0a, d0b, s0, s1, m0));
                            acc[r0 + 1] = device_fp32_contract::add(acc[r0 + 1], device_native_quantised_contract::dualScaleBlock(d1a, d1b, s0, s1, m1));
                        }
                        else
                        {
                            const f32x4 sm = mp[pr >> 1];
                            const float sm0 = (pr & 1) ? sm[2] : sm[0];
                            const float sm1 = (pr & 1) ? sm[3] : sm[1];
                            const float c0 = device_native_quantised_contract::singleScaleBlock(d0a + d0b, s0, m0);
                            const float cr0 = device_fp32_contract::multiply(device_fp32_contract::multiply(m0, s1), sm0);
                            acc[r0] = device_fp32_contract::add(acc[r0], device_native_quantised_contract::accumulate(c0, cr0));
                            const float c1 = device_native_quantised_contract::singleScaleBlock(d1a + d1b, s0, m1);
                            const float cr1 = device_fp32_contract::multiply(device_fp32_contract::multiply(m1, s1), sm1);
                            acc[r0 + 1] = device_fp32_contract::add(acc[r0 + 1], device_native_quantised_contract::accumulate(c1, cr1));
                        }
                    }
                }
            }
        }

        // Exact ascending 16-partition fold:
        //   - kM == 16: single-barrier 15-slot self-owned Fold16 (saves 1 CTA barrier + 2x LDS pass!
        //               61,440 B for kBPW==5 [kStride=64], 42,240 B for kBPW==3 [kStride=44]).
        //   - kM ==  8: single-barrier 8-row fold (32,768 B).
        if constexpr (kM == 16)
        {
            constexpr int kStride = (kBlocksPerWave == 3) ? 44 : 64;
            float self_acc = 0.0f;
            if (lane < col_cnt)
            {
#pragma unroll
                for (int r = 0; r < 16; ++r)
                {
                    if (r == wave)
                        self_acc = acc[r];
                    else
                        s_fold[(r * 15 + ((wave < r) ? wave : (wave - 1))) * kStride + lane] = acc[r];
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (wave < live && lane < col_cnt)
            {
                const float *fp = s_fold + wave * (15 * kStride) + lane;
                float sum = 0.0f;
#pragma unroll
                for (int pi = 0; pi < 16; pi += 4)
                {
                    const int s0 = (pi + 0 < wave) ? (pi + 0) : ((pi + 0 > wave) ? (pi - 1) : 0);
                    const int s1 = (pi + 1 < wave) ? (pi + 1) : ((pi + 1 > wave) ? (pi + 0) : 0);
                    const int s2 = (pi + 2 < wave) ? (pi + 2) : ((pi + 2 > wave) ? (pi + 1) : 0);
                    const int s3 = (pi + 3 < wave) ? (pi + 3) : ((pi + 3 > wave) ? (pi + 2) : 0);
                    float fv0 = fp[s0 * kStride], fv1 = fp[s1 * kStride];
                    float fv2 = fp[s2 * kStride], fv3 = fp[s3 * kStride];
                    asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                    if (pi + 0 == wave) fv0 = self_acc;
                    if (pi + 1 == wave) fv1 = self_acc;
                    if (pi + 2 == wave) fv2 = self_acc;
                    if (pi + 3 == wave) fv3 = self_acc;
                    sum = device_fp32_contract::add(sum, fv0);
                    sum = device_fp32_contract::add(sum, fv1);
                    sum = device_fp32_contract::add(sum, fv2);
                    sum = device_fp32_contract::add(sum, fv3);
                }
                store_fn(wave, col_base + lane, sum);
            }
        }
        else
        {
            if (lane < col_cnt)
            {
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    s_fold[(r * 16 + wave) * 64 + lane] = acc[r];
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (wave < 8 && wave < live && lane < col_cnt)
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
                store_fn(wave, col_base + lane, sum);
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

        // For Q8_0 (CB == 19), issue cold HBM2 weight loads (j=0, 1) with SLC (aux=2) BEFORE the 46 KB
        // per-wave LDS activation copy so HBM latency hides behind LDS staging (-1.75 us/L M16, -0.39 us/L M8)!
        auto ldQ8 = [&](int j, uint4 &w0, uint4 &w1, std::uint32_t &sw) __attribute__((always_inline)) {
            const std::uint32_t ro =
                static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(b0 + j)) * static_cast<std::uint32_t>(kN);
            const auto a = __builtin_bit_cast(
                u32x4, __builtin_amdgcn_raw_buffer_load_b128(rwp, static_cast<int>(col_u << 5u), static_cast<int>(ro << 5u), 2));
            const auto b = __builtin_bit_cast(
                u32x4, __builtin_amdgcn_raw_buffer_load_b128(rwp, static_cast<int>((col_u << 5u) | 16u), static_cast<int>(ro << 5u), 2));
            w0 = make_uint4(a[0], a[1], a[2], a[3]);
            w1 = make_uint4(b[0], b[1], b[2], b[3]);
            sw = static_cast<std::uint32_t>(
                __builtin_amdgcn_raw_buffer_load_b32(rws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 2));
        };
        uint4 wA0{}, wA1{}, wB0{}, wB1{};
        std::uint32_t sA = 0u, sB = 0u;
        if constexpr (CB == 19)
        {
            if (r_lo < live)
            {
                ldQ8(0, wA0, wA1, sA);
                ldQ8(1, wB0, wB1, sB);
            }
        }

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

        float acc_lo = 0.0f, acc_hi = 0.0f;

        if (r_lo < live)
        {
            if constexpr (CB == 19)
            {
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
                cs(0, wA0, wA1, sA); ldQ8(2, wA0, wA1, sA);
                cs(1, wB0, wB1, sB); ldQ8(3, wB0, wB1, sB);
                cs(2, wA0, wA1, sA); ldQ8(4, wA0, wA1, sA);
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

    // =========================================================================
    // M = 1 (off-mode) Persistent 60x1024 Cooperative Primitives (0-ULP, SS = 0)
    // =========================================================================

    /**
     * @brief Exact 0-ULP 3-barrier M=1 HC Prefix (P1 4-CTA BranchRMSNorm -> Bar 1 ->
     *        P2 15-wave 5x3 Split-P Pipe=3 HC_Down -> Bar 2 -> Zero-Bar-3a in-CTA 20 KB fold +
     *        /4-SiLU + TwoTermQ8 -> 4-wave Pipe=3 HC_Up + ResidualRead -> mixed_out -> Bar 3).
     *
     * Requires `row_capacity == 1`, `live == 1`, `H == 2560`, `R == 320`, `kGrid == 60`,
     * `hc_down.cb == 19 (kp=16)`, `hc_up.cb == 19 (kp=1)`. Leaves `mixed_out[0..2559]` (10 KB)
     * L2-hot for zero-`s_dcache_inv` in-CTA LDS quantization.
     */
    __device__ __forceinline__ void executeM1HCPrefix1024(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &hc_sc,
        float *lds_prefix,
        unsigned &bp) noexcept
    {
        constexpr int H = 2560;
        constexpr int kGrid = 60;
        using i32x4 = int __attribute__((ext_vector_type(4)));

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        auto ldL1D4 = [](__amdgpu_buffer_rsrc_t r, std::uint32_t voff, std::uint32_t soff = 0u) __attribute__((always_inline)) -> uint4 {
            const i32x4 v = __builtin_amdgcn_raw_buffer_load_b128(r, static_cast<int>(voff), static_cast<int>(soff), 0);
            return make_uint4(
                static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]),
                static_cast<std::uint32_t>(v[2]), static_cast<std::uint32_t>(v[3]));
        };
        auto ldL1D32 = [](__amdgpu_buffer_rsrc_t r, std::uint32_t voff, std::uint32_t soff = 0u) __attribute__((always_inline)) -> std::uint32_t {
            return static_cast<std::uint32_t>(
                __builtin_amdgcn_raw_buffer_load_b32(r, static_cast<int>(voff), static_cast<int>(soff), 0));
        };

        // Phase 1: 4-CTA Immediate-Flush BranchRMSNorm
        const bool do_norm = (bid < 4);
        if (do_norm)
        {
            const std::size_t norm_base = static_cast<std::size_t>(bid) * 2560u;
            const float *bg = fast_cb::uniformPtr(hc.norm_gain + norm_base);
            float *lds_vals = lds_prefix + 256;
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
            float4 my_g4{};
            float4 p4{};
            if (tid < 640)
            {
                const uint4 gu = fast_cb::loadG4<false>(bg + (tid << 2));
                my_g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                    __uint_as_float(gu.z), __uint_as_float(gu.w));
                if (hc.has_previous_write)
                {
                    const float *rb = fast_cb::uniformPtr(hc.prev_write_residual + norm_base);
                    const float *bb = fast_cb::uniformPtr(hc.prev_write_block);
                    const uint4 rvu = fast_cb::loadG4<false>(rb + (tid << 2));
                    const uint4 bvu = fast_cb::loadG4<false>(bb + (tid << 2));
                    const float gate = qwen4exp::branch_norm_native::residualGate(
                        __uint_as_float(__builtin_amdgcn_readfirstlane(
                            fast_cb::loadG32<false>(hc.prev_write_gates + bid))));
                    p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                    p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                    p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                    p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                    reinterpret_cast<float4 *>(hc.trunk_out + norm_base)[tid] = p4;
                }
                else
                {
                    const uint4 svu = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.trunk_out + norm_base) + (tid << 2));
                    p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                     __uint_as_float(svu.z), __uint_as_float(svu.w));
                }
                lds_vals4[tid] = p4;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            float partial = 0.0f;
            if (tid < 256)
            {
                float v0 = lds_vals[tid + 0 * 256], v1 = lds_vals[tid + 1 * 256];
                float v2 = lds_vals[tid + 2 * 256], v3 = lds_vals[tid + 3 * 256];
                float v4 = lds_vals[tid + 4 * 256], v5 = lds_vals[tid + 5 * 256];
                float v6 = lds_vals[tid + 6 * 256], v7 = lds_vals[tid + 7 * 256];
                float v8 = lds_vals[tid + 8 * 256], v9 = lds_vals[tid + 9 * 256];
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4),
                                  "+v"(v5), "+v"(v6), "+v"(v7), "+v"(v8), "+v"(v9));
                partial = fmaf(v0, v0, partial); partial = fmaf(v1, v1, partial);
                partial = fmaf(v2, v2, partial); partial = fmaf(v3, v3, partial);
                partial = fmaf(v4, v4, partial); partial = fmaf(v5, v5, partial);
                partial = fmaf(v6, v6, partial); partial = fmaf(v7, v7, partial);
                partial = fmaf(v8, v8, partial); partial = fmaf(v9, v9, partial);
            }
            (void)qwen4exp::branch_norm_native::squareSum<
                qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                partial, lds_prefix, static_cast<unsigned>(tid), tid < 256);
            if (tid < 640)
            {
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(
                    lds_prefix[0], 2560, hc.hc_eps);
                float4 n4{};
                n4.x = qwen4exp::branch_norm_native::normalizedElement(p4.x, inv_rms, my_g4.x);
                n4.y = qwen4exp::branch_norm_native::normalizedElement(p4.y, inv_rms, my_g4.y);
                n4.z = qwen4exp::branch_norm_native::normalizedElement(p4.z, inv_rms, my_g4.z);
                n4.w = qwen4exp::branch_norm_native::normalizedElement(p4.w, inv_rms, my_g4.w);
                reinterpret_cast<float4 *>(hc.normalized_out + norm_base)[tid] = n4;
                quantizeQuad8LaneExact(
                    n4, hc_sc.normQ8() + norm_base + static_cast<std::size_t>(tid << 2),
                    hc_sc.normMeta(), (norm_base >> 5) + static_cast<std::size_t>(tid >> 3), tid & 7);
            }
        }
        gridBarrier1024<false>(hc_sc.bar, kGrid, bp, do_norm);

        // Phase 2: 15-wave 5x3 Split-P Pipe=3 HC_Down
        {
            constexpr int kDownStride = 87;
            const int pc0 = __builtin_amdgcn_readfirstlane((bid * 5120) / kGrid);
            const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 5120) / kGrid);
            const int pc_cnt = pc1 - pc0;
            const int p_min = __builtin_amdgcn_readfirstlane(pc0 / 320);
            const int p_max = __builtin_amdgcn_readfirstlane((pc1 - 1) / 320);
            const int blk_base = p_min * 20;
            const int blk_cnt = (p_max - p_min + 1) * 20;
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_prefix);
            auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_raw);
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            float *lds_sc = reinterpret_cast<float *>(lds_raw + 2048u);
            float *lds_terms = reinterpret_cast<float *>(lds_raw + 2560u);
            if (tid < (blk_cnt << 1))
            {
                lds_q8_u4[tid] = fast_cb::loadG4<false>(
                    reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(hc_sc.normQ8())) + (blk_base << 1) + tid);
            }
            if (tid < blk_cnt)
            {
                lds_sc[tid] = __uint_as_float(
                    fast_cb::loadG32<false>(&fast_cb::uniformPtr(hc_sc.normMeta())[blk_base + tid].x));
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int lc = lane >> 1;
            const int hp = lane & 1;
            const int wg = __builtin_amdgcn_readfirstlane(wave / 3);
            const int wc = __builtin_amdgcn_readfirstlane(wave % 3);
            const int pc_loc = (wc << 5) + lc;
            if (wave < 15 && pc_loc < pc_cnt)
            {
                const int pc = pc0 + pc_loc;
                const int part = pc / 320;
                const int col = pc - part * 320;
                const int b_off = (part - p_min) * 20 + (wg << 2);
                const int g_blk0 = part * 20 + (wg << 2);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                auto ld = [&](int j, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(g_blk0 + j) * 320u + static_cast<std::uint32_t>(col);
                    wv = ldL1D4(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u));
                    const std::uint32_t s32 = ldL1D32(r_ws, (lin & ~1u) << 1u);
                    sv = (lin & 1u) ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                };
                float acc = 0.0f;
                auto cs = [&](int j, const uint4 &wv, std::uint16_t sv) __attribute__((always_inline)) {
                    const int4 a0 = lds_q8_i4[((b_off + j) << 1) + hp];
                    int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(wv.x), 0);
                    d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(wv.y), d);
                    d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(wv.z), d);
                    d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(wv.w), d);
                    const int dm = pairSumXor1Prefix(d);
                    if (hp == 0)
                    {
                        const float term = device_native_quantised_contract::singleScaleBlock(
                            dm, __half2float(__ushort_as_half(sv)), lds_sc[b_off + j]);
                        if (wg == 0)
                            acc = device_fp32_contract::add(acc, term);
                        else
                            lds_terms[((wg << 2) + j - 3) * kDownStride + pc_loc] = term;
                    }
                };
                uint4 w0{}, w1{}, w2{};
                std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                ld(0, w0, s0); ld(1, w1, s1); ld(2, w2, s2);
                cs(0, w0, s0); ld(3, w0, s0);
                cs(1, w1, s1); cs(2, w2, s2); cs(3, w0, s0);
                if (wg == 0 && hp == 0)
                    lds_terms[pc_loc] = acc;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < pc_cnt)
            {
                const float *fp = lds_terms + tid;
                float s = fp[0];
#pragma unroll 1
                for (int k = 1; k < 17; k += 4)
                {
                    float v0 = fp[(k + 0) * kDownStride], v1 = fp[(k + 1) * kDownStride];
                    float v2 = fp[(k + 2) * kDownStride], v3 = fp[(k + 3) * kDownStride];
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                    s = device_fp32_contract::add(s, v0); s = device_fp32_contract::add(s, v1);
                    s = device_fp32_contract::add(s, v2); s = device_fp32_contract::add(s, v3);
                }
                hc_sc.hcDownPartials()[pc0 + tid] = s;
            }
        }
        gridBarrier1024<false>(hc_sc.bar, kGrid, bp, true);

        // Phase 3 (ZERO Bar 3a!): In-CTA L2-hot 20 KB fold + /4-SiLU + TwoTermQ8 ->
        //                         balanced 42..43 ch/CTA 4-wave Pipe=3 HC_Up + ResidualRead -> mixed_out!
        {
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_prefix);
            auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);
            auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 320u);
            const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 320u);
            float *lds_ps = reinterpret_cast<float *>(lds_raw + 640u);
            float *lds_rs = reinterpret_cast<float *>(lds_raw + 704u);
            float *lds_logits = reinterpret_cast<float *>(lds_raw + 768u);

            const int sg0 = tid >> 5;
            const int wl0 = tid & 31;
            if (sg0 < 10)
            {
                const int col = (sg0 << 5) | wl0;
                const float *dp = fast_cb::uniformPtr(hc_sc.hcDownPartials()) + col;
                float raw = 0.0f;
#pragma unroll 1
                for (int pi = 0; pi < 16; pi += 4)
                {
                    float v0 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 0) * 320));
                    float v1 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 1) * 320));
                    float v2 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 2) * 320));
                    float v3 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 3) * 320));
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                    raw = device_fp32_contract::add(raw, v0); raw = device_fp32_contract::add(raw, v1);
                    raw = device_fp32_contract::add(raw, v2); raw = device_fp32_contract::add(raw, v3);
                }
                if (bid == 0 && hc.raw_down_out != nullptr)
                    hc.raw_down_out[col] = raw;
                const float scaled = raw * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (__builtin_expect(!isfinite(val), 0))
                    __builtin_trap();
                if (bid == 0 && hc.activated_down_out != nullptr)
                    hc.activated_down_out[col] = val;
                quantizeTwoTermBlock32ToLds(val, lds_p, lds_ps, lds_r, lds_rs, sg0, wl0);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int ch0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int ch1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            const int n_ch = ch1 - ch0;
            if (wave < 4 && lane < n_ch)
            {
                const int br = wave;
                const int col = br * H + ch0 + lane;
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_up.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_up.quantised.scales));
                const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                const std::uint32_t pv0 = col_u << 5u;
                const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                const bool odd = (col_u & 1u) != 0u;
                auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                    w0 = ldL1D4(r_wp, pv0, bku * (10240u << 5u));
                    w1 = ldL1D4(r_wp, pv0 | 16u, bku * (10240u << 5u));
                    const std::uint32_t s32 = ldL1D32(r_ws, sv0, bku * (10240u << 1u));
                    sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                };
                float sp = 0.0f, sr = 0.0f;
                auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                    const float wsf = __half2float(__ushort_as_half(sv));
                    const int4 pa0 = lds_p_i4[bk << 1], pa1 = lds_p_i4[(bk << 1) | 1];
                    int dp = rocm_integer_contract::signedDot4(pa0.x, static_cast<int>(w0.x), 0);
                    dp = rocm_integer_contract::signedDot4(pa0.y, static_cast<int>(w0.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa0.z, static_cast<int>(w0.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa0.w, static_cast<int>(w0.w), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.x, static_cast<int>(w1.x), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.y, static_cast<int>(w1.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.z, static_cast<int>(w1.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.w, static_cast<int>(w1.w), dp);
                    sp = device_fp32_contract::add(sp, device_native_quantised_contract::singleScaleBlock(dp, wsf, lds_ps[bk]));
                    const int4 ra0 = lds_r_i4[bk << 1], ra1 = lds_r_i4[(bk << 1) | 1];
                    int dq = rocm_integer_contract::signedDot4(ra0.x, static_cast<int>(w0.x), 0);
                    dq = rocm_integer_contract::signedDot4(ra0.y, static_cast<int>(w0.y), dq);
                    dq = rocm_integer_contract::signedDot4(ra0.z, static_cast<int>(w0.z), dq);
                    dq = rocm_integer_contract::signedDot4(ra0.w, static_cast<int>(w0.w), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.x, static_cast<int>(w1.x), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.y, static_cast<int>(w1.y), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.z, static_cast<int>(w1.z), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.w, static_cast<int>(w1.w), dq);
                    sr = device_fp32_contract::add(sr, device_native_quantised_contract::singleScaleBlock(dq, wsf, lds_rs[bk]));
                };
                uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, w0A, w1A, sA); ld(1, w0B, w1B, sB); ld(2, w0C, w1C, sC);
                cs(0, w0A, w1A, sA); ld(3, w0A, w1A, sA);
                cs(1, w0B, w1B, sB); ld(4, w0B, w1B, sB);
                cs(2, w0C, w1C, sC); ld(5, w0C, w1C, sC);
                cs(3, w0A, w1A, sA); ld(6, w0A, w1A, sA);
                cs(4, w0B, w1B, sB); ld(7, w0B, w1B, sB);
                cs(5, w0C, w1C, sC); ld(8, w0C, w1C, sC);
                cs(6, w0A, w1A, sA); ld(9, w0A, w1A, sA);
                cs(7, w0B, w1B, sB); cs(8, w0C, w1C, sC); cs(9, w0A, w1A, sA);
                const float lg_v = device_fp32_contract::add(sp, sr);
                lds_logits[br * 44 + lane] = lg_v;
                if (hc.read_logits_out != nullptr)
                    hc.read_logits_out[col] = lg_v;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < n_ch)
            {
                const int ch = ch0 + tid;
                const float *nr = hc.normalized_out + ch;
                float n0 = __uint_as_float(fast_cb::loadG32<false>(nr));
                float n1 = __uint_as_float(fast_cb::loadG32<false>(nr + 2560));
                float n2 = __uint_as_float(fast_cb::loadG32<false>(nr + 5120));
                float n3 = __uint_as_float(fast_cb::loadG32<false>(nr + 7680));
                asm volatile("" : "+v"(n0), "+v"(n1), "+v"(n2), "+v"(n3));
                float m = 0.0f;
                m = appendReadBranch0ULP(m, lds_logits[0 * 44 + tid], n0);
                m = appendReadBranch0ULP(m, lds_logits[1 * 44 + tid], n1);
                m = appendReadBranch0ULP(m, lds_logits[2 * 44 + tid], n2);
                m = appendReadBranch0ULP(m, lds_logits[3 * 44 + tid], n3);
                hc.mixed_out[ch] = m * 0.25f;
            }
            gridBarrier1024<false>(hc_sc.bar, kGrid, bp, true);
        }
    }

    /**
     * @brief Exact 0-ULP in-CTA M=1 MixedQ8 quantizer (`0.3 us` from L2-hot 10 KB `mixed_out`,
     *        ZERO global Q8 traffic, ZERO `s_dcache_inv`!).
     *
     * LDS layout at `lds_raw`:
     *   - `[   0 .. 2559]`: `lds_q8[80][32B]` (`2,560 B`)
     *   - `[2560 .. 2879]`: `lds_sc[80]` (`320 B`)
     *   - `[2880 .. 3199]`: `lds_sm[80]` (`320 B`, populated when `WriteBlockSum == true`)
     */
    template <bool WriteBlockSum>
    __device__ __forceinline__ void stageMixedQ8M1ToLds(
        const float *mixed_out,
        std::uint8_t *lds_raw,
        int tid) noexcept
    {
        if (tid < 640)
        {
            const uint4 u = fast_cb::loadG4<false>(
                reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(mixed_out)) + tid);
            const float4 v = make_float4(
                __uint_as_float(u.x), __uint_as_float(u.y),
                __uint_as_float(u.z), __uint_as_float(u.w));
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
            reinterpret_cast<unsigned *>(lds_raw)[tid] = packed;
            const int bk = tid >> 3;
            const int q = tid & 7;
            auto *lds_sc = reinterpret_cast<float *>(lds_raw + 2560u);
            if constexpr (WriteBlockSum)
            {
                int sum = (q0 + q1) + (q2 + q3);
                sum += swizzleXorInt1024<4>(sum);
                sum += swizzleXorInt1024<2>(sum);
                sum += swizzleXorInt1024<1>(sum);
                if (q == 0)
                {
                    lds_sc[bk] = scale;
                    reinterpret_cast<float *>(lds_raw + 2880u)[bk] = static_cast<float>(sum);
                }
            }
            else
            {
                if (q == 0)
                    lds_sc[bk] = scale;
            }
        }
    }

    /**
     * @brief Zero-SGPR-spill (`SS = 0`), `0-ULP` 1024-thread M=1 `Pipe=3` LDS-broadcast projection
     *        supporting `Q8_0 (19)`, `Q6_K (8)`, and `Q5_K (7)` for `kBlocksPerWave in {3, 5}`
     *        (full `SuperblockCoded` + `PerBlockPlanes` + `code_shift` parity).
     */
    template <int CB, int kBlocksPerWave, typename StoreFn>
    __device__ __forceinline__ void ldsBroadcastProj64M1Exact(
        const fast_cb::UniformMatrixPlanes &up,
        std::uint32_t n_const_or_zero,
        int col_base,
        int col_cnt,
        const int4 *lds_q8_i4,
        const float *lds_sc,
        const float *lds_sm,
        const std::uint32_t *s_qh_lut,
        float *s_fold, // >= 16 * 64 * 4 = 4,096 B
        StoreFn &&store_fn) noexcept
    {
        static_assert(CB == 19 || CB == 8 || CB == 7);
        static_assert(kBlocksPerWave == 3 || kBlocksPerWave == 5);
        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));

        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        const int wb = __builtin_amdgcn_readfirstlane(wave * kBlocksPerWave);
        const std::uint32_t n_u = (n_const_or_zero != 0u) ? n_const_or_zero : __builtin_amdgcn_readfirstlane(up.n);
        const std::uint32_t col_u = static_cast<std::uint32_t>(col_base + lane);
        const bool odd = (col_u & 1u) != 0u;

        float acc = 0.0f;
        if (lane < col_cnt)
        {
            const bool use_fast = (CB == 19) ||
                (__builtin_amdgcn_readfirstlane((up.is_sb != 0u && up.code_shift == 0u) ? 1 : 0) != 0);
            if (__builtin_expect(use_fast, 1))
            {
                const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                const std::uint32_t sb0 = (CB != 19) ? ((static_cast<std::uint32_t>(wb) + up.sb_phase) >> 3u) : 0u;
                const std::uint32_t sb1 = (CB != 19) ? ((static_cast<std::uint32_t>(wb + kBlocksPerWave - 1) + up.sb_phase) >> 3u) : 0u;
                const bool two_sb = (CB != 19) && (sb1 != sb0);
                float df0 = 0.0f, df1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
                if constexpr (CB == 8)
                {
                    const auto r_wm = fast_cb::makeSlcBufferRsrc(up.mins);
                    const std::uint16_t rdf0 = fast_cb::loadBufL1D16(r_wm, (sb0 * n_u + col_u) << 1u);
                    const std::uint16_t rdf1 = two_sb ? fast_cb::loadBufL1D16(r_wm, (sb1 * n_u + col_u) << 1u) : 0u;
                    df0 = __half2float(__ushort_as_half(rdf0));
                    df1 = two_sb ? __half2float(__ushort_as_half(rdf1)) : df0;
                }
                else if constexpr (CB == 7)
                {
                    const auto r_wm = fast_cb::makeSlcBufferRsrc(up.mins);
                    const std::uint32_t rsb0 = fast_cb::loadBufL1D32(r_wm, (sb0 * n_u + col_u) << 2u);
                    const std::uint32_t rsb1 = two_sb ? fast_cb::loadBufL1D32(r_wm, (sb1 * n_u + col_u) << 2u) : 0u;
                    df0 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb0 & 0xFFFFu)));
                    dm0 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb0 >> 16u)));
                    df1 = two_sb ? __half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb1 & 0xFFFFu))) : df0;
                    dm1 = two_sb ? -__half2float(__ushort_as_half(static_cast<std::uint16_t>(rsb1 >> 16u))) : dm0;
                }

                struct RawW { uint4 a; uint4 b; std::uint32_t sw; };
                auto ldW = [&](int bk) __attribute__((always_inline)) -> RawW {
                    RawW r{};
                    const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(wb + bk)) * n_u;
                    if constexpr (CB == 19)
                    {
                        const auto v0 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u << 5u), static_cast<int>(ro << 5u), 2));
                        const auto v1 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>((col_u << 5u) | 16u), static_cast<int>(ro << 5u), 2));
                        r.a = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                        r.b = make_uint4(v1[0], v1[1], v1[2], v1[3]);
                        r.sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 2));
                    }
                    else if constexpr (CB == 8)
                    {
                        const auto v0 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u * 24u), static_cast<int>(ro * 24u), 2));
                        const auto v1 = __builtin_bit_cast(
                            u32x2, __builtin_amdgcn_raw_buffer_load_b64(r_wp, static_cast<int>(col_u * 24u + 16u), static_cast<int>(ro * 24u), 2));
                        r.a = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                        r.b = make_uint4(v1[0], v1[1], 0u, 0u);
                        r.sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 2));
                    }
                    else
                    {
                        const auto v0 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u * 20u), static_cast<int>(ro * 20u), 2));
                        r.a = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                        r.b.x = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_wp, static_cast<int>(col_u * 20u + 16u), static_cast<int>(ro * 20u), 2));
                        const std::uint32_t lin = ro + col_u;
                        r.sw = static_cast<std::uint32_t>(static_cast<std::uint16_t>(
                            __builtin_amdgcn_raw_buffer_load_b16(r_ws, static_cast<int>((lin * 12u) >> 3u), 0, 2)));
                    }
                    return r;
                };
                auto csW = [&](int bk, const RawW &rw) __attribute__((always_inline)) {
                    const int gbk = wb + bk;
                    const int4 a0 = lds_q8_i4[gbk << 1];
                    const int4 a1 = lds_q8_i4[(gbk << 1) | 1];
                    const float as = lds_sc[gbk];
                    std::uint32_t w[8];
                    float s0 = 0.0f, s1 = 0.0f;
                    if constexpr (CB == 19)
                    {
                        w[0] = rw.a.x; w[1] = rw.a.y; w[2] = rw.a.z; w[3] = rw.a.w;
                        w[4] = rw.b.x; w[5] = rw.b.y; w[6] = rw.b.z; w[7] = rw.b.w;
                        s0 = __half2float(__ushort_as_half(
                            odd ? static_cast<std::uint16_t>(rw.sw >> 16u) : static_cast<std::uint16_t>(rw.sw & 0xFFFFu)));
                    }
                    else if constexpr (CB == 8)
                    {
                        const std::uint16_t cw = odd ? static_cast<std::uint16_t>(rw.sw >> 16u) : static_cast<std::uint16_t>(rw.sw & 0xFFFFu);
                        w[0] = (rw.a.x & 0x0F0F0F0Fu) | s_qh_lut[rw.b.x & 0xFFu];
                        w[1] = (rw.a.y & 0x0F0F0F0Fu) | s_qh_lut[(rw.b.x >> 8u) & 0xFFu];
                        w[2] = (rw.a.z & 0x0F0F0F0Fu) | s_qh_lut[(rw.b.x >> 16u) & 0xFFu];
                        w[3] = (rw.a.w & 0x0F0F0F0Fu) | s_qh_lut[(rw.b.x >> 24u) & 0xFFu];
                        w[4] = ((rw.a.x >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[rw.b.y & 0xFFu];
                        w[5] = ((rw.a.y >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(rw.b.y >> 8u) & 0xFFu];
                        w[6] = ((rw.a.z >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(rw.b.y >> 16u) & 0xFFu];
                        w[7] = ((rw.a.w >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(rw.b.y >> 24u) & 0xFFu];
                        const float df = (((static_cast<std::uint32_t>(gbk) + up.sb_phase) >> 3u) == sb0) ? df0 : df1;
                        s0 = device_fp32_contract::multiply(df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                        s1 = device_fp32_contract::multiply(df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                    }
                    else
                    {
                        const std::uint32_t qhc = rw.b.x;
                        w[0] = (rw.a.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast(qhc & 0xFu);
                        w[1] = (rw.a.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 4u) & 0xFu);
                        w[2] = (rw.a.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 8u) & 0xFu);
                        w[3] = (rw.a.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 12u) & 0xFu);
                        w[4] = ((rw.a.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 16u) & 0xFu);
                        w[5] = ((rw.a.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 20u) & 0xFu);
                        w[6] = ((rw.a.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 24u) & 0xFu);
                        w[7] = ((rw.a.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qhc >> 28u) & 0xFu);
                        const std::uint32_t lin = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(gbk)) * n_u + col_u;
                        const std::uint32_t code = (rw.sw >> ((lin & 1u) << 2u)) & 0xFFFu;
                        const bool in0 = (((static_cast<std::uint32_t>(gbk) + up.sb_phase) >> 3u) == sb0);
                        s0 = __fadd_rn(__half2float(__float2half_rn((in0 ? df0 : df1) * static_cast<float>(code & 63u))), 0.0f);
                        s1 = __fadd_rn(__half2float(__float2half_rn((in0 ? dm0 : dm1) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                    }
                    int d0 = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w[0]), 0);
                    int d1 = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w[4]), 0);
                    d0 = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w[1]), d0);
                    d1 = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w[5]), d1);
                    d0 = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w[2]), d0);
                    d1 = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w[6]), d1);
                    d0 = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w[3]), d0);
                    d1 = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w[7]), d1);
                    if constexpr (CB == 19)
                    {
                        acc = device_fp32_contract::add(acc, device_native_quantised_contract::singleScaleBlock(d0 + d1, s0, as));
                    }
                    else if constexpr (CB == 8)
                    {
                        acc = device_fp32_contract::add(acc, device_native_quantised_contract::dualScaleBlock(d0, d1, s0, s1, as));
                    }
                    else
                    {
                        const float c0 = device_native_quantised_contract::singleScaleBlock(d0 + d1, s0, as);
                        const float cr0 = device_fp32_contract::multiply(device_fp32_contract::multiply(as, s1), lds_sm[gbk]);
                        acc = device_fp32_contract::add(acc, device_native_quantised_contract::accumulate(c0, cr0));
                    }
                };
                RawW wA = ldW(0), wB = ldW(1), wC = ldW(2);
                if constexpr (kBlocksPerWave == 5)
                {
                    csW(0, wA); wA = ldW(3);
                    csW(1, wB); wB = ldW(4);
                    csW(2, wC); csW(3, wA); csW(4, wB);
                }
                else
                {
                    csW(0, wA); csW(1, wB); csW(2, wC);
                }
            }
            else if constexpr (CB == 8 || CB == 7)
            {
                const NativeEmbeddingIQTables empty_iq{};
                rocm_q8_residual::NativeDecoder dec(empty_iq);
                const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                for (int bk = wb; bk < wb + kBlocksPerWave; ++bk)
                {
                    const auto raw = fast_cb::prefetchFastBlock<CB, true, 0>(up, static_cast<std::uint32_t>(bk), col_u);
                    std::int32_t w[8];
                    float s0 = 0.0f, s1 = 0.0f;
                    fast_cb::decodeFastBlock<CB, 0>(
                        raw, up, static_cast<std::uint32_t>(bk) * n_u + col_u, dec, nullptr, nullptr,
                        w, s0, s1, static_cast<std::uint32_t>(bk), dummy);
                    const int4 a0 = lds_q8_i4[bk << 1], a1 = lds_q8_i4[(bk << 1) | 1];
                    const float as = lds_sc[bk];
                    int d0 = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
                    int d1 = rocm_integer_contract::signedDot4(a1.x, w[4], 0);
                    d0 = rocm_integer_contract::signedDot4(a0.y, w[1], d0);
                    d1 = rocm_integer_contract::signedDot4(a1.y, w[5], d1);
                    d0 = rocm_integer_contract::signedDot4(a0.z, w[2], d0);
                    d1 = rocm_integer_contract::signedDot4(a1.z, w[6], d1);
                    d0 = rocm_integer_contract::signedDot4(a0.w, w[3], d0);
                    d1 = rocm_integer_contract::signedDot4(a1.w, w[7], d1);
                    if constexpr (CB == 8)
                    {
                        acc = device_fp32_contract::add(acc, device_native_quantised_contract::dualScaleBlock(d0, d1, s0, s1, as));
                    }
                    else
                    {
                        const float c0 = device_native_quantised_contract::singleScaleBlock(d0 + d1, s0, as);
                        const float cr0 = device_fp32_contract::multiply(device_fp32_contract::multiply(as, s1), lds_sm[bk]);
                        acc = device_fp32_contract::add(acc, device_native_quantised_contract::accumulate(c0, cr0));
                    }
                }
            }
        }
        if (lane < col_cnt)
            s_fold[wave * 64 + lane] = acc;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (wave == 0 && lane < col_cnt)
        {
            const float *fp = s_fold + lane;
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
            store_fn(col_base + lane, sum);
        }
    }

    /**
     * @brief Zero-copy 40-lane 1-shot parallel M=1 32-CTA x 8-col tail projection (`GDN Z2` / `QSA Wv2`).
     *
     * Reads `lds_q8_i4`, `lds_sc`, and `s_qh_lut` ALREADY resident in LDS from Pass 1 (zero global activation
     * traffic!). Inside each wave (`k-partition 0..15`), lanes `0..39` execute all `5 blocks x 8 cols`
     * simultaneously in 1 shot, then lanes `0..7` perform exact ascending intra-partition reduction `j = 0..4`
     * followed by ONE `workgroupJoin` and exact ascending `p = 0..15` fold (strict `0-ULP` bit-identical!).
     */
    template <int CB, int kN>
    __device__ __forceinline__ void tailLDS32ProjM1Exact(
        const DeviceNativeQuantisedMatrixDesc &wdesc,
        int col_offset,
        int bid32,
        const int4 *lds_q8_i4,
        const float *lds_sc,
        const std::uint32_t *s_qh_lut,
        float *s_fold, // >= 3,072 B: [0..639] wave terms (2,560 B) + [640..767] partition fold (512 B)
        float *out) noexcept
    {
        static_assert(CB == 19 || CB == 8);
        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));

        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        const int col_base = col_offset + (bid32 << 3);
        const auto up = fast_cb::hoistUniformPlanes(wdesc, static_cast<std::uint32_t>(kN));
        float *s_wave_terms = s_fold;
        float *s_pfold = s_fold + 640;

        if (lane < 40)
        {
            const int j = lane >> 3;  // 0..4
            const int cl = lane & 7;  // 0..7
            const int bk = wave * 5 + j;
            const std::uint32_t col_u = static_cast<std::uint32_t>(col_base + cl);
            const std::uint32_t lin = static_cast<std::uint32_t>(bk) * static_cast<std::uint32_t>(kN) + col_u;
            const int4 a0 = lds_q8_i4[bk << 1];
            const int4 a1 = lds_q8_i4[(bk << 1) | 1];
            const float as = lds_sc[bk];
            float term = 0.0f;

            if constexpr (CB == 19)
            {
                const auto rwp = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto rws = fast_cb::makeSlcBufferRsrc(up.scales);
                const auto v0 = __builtin_bit_cast(
                    u32x4, __builtin_amdgcn_raw_buffer_load_b128(rwp, static_cast<int>(lin << 5u), 0, 2));
                const auto v1 = __builtin_bit_cast(
                    u32x4, __builtin_amdgcn_raw_buffer_load_b128(rwp, static_cast<int>((lin << 5u) | 16u), 0, 2));
                const std::uint32_t sw = static_cast<std::uint32_t>(
                    __builtin_amdgcn_raw_buffer_load_b32(rws, static_cast<int>((lin & ~1u) << 1u), 0, 2));
                const float wsf = __half2float(__ushort_as_half(
                    (col_u & 1u) ? static_cast<std::uint16_t>(sw >> 16u) : static_cast<std::uint16_t>(sw & 0xFFFFu)));
                int d0 = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(v0[0]), 0);
                int d1 = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(v1[0]), 0);
                d0 = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(v0[1]), d0);
                d1 = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(v1[1]), d1);
                d0 = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(v0[2]), d0);
                d1 = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(v1[2]), d1);
                d0 = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(v0[3]), d0);
                d1 = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(v1[3]), d1);
                term = device_native_quantised_contract::singleScaleBlock(d0 + d1, wsf, as);
            }
            else if (__builtin_expect(up.is_sb != 0u && up.code_shift == 0u, 1))
            {
                const auto rwp = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto rws = fast_cb::makeSlcBufferRsrc(up.scales);
                const auto rwm = fast_cb::makeSlcBufferRsrc(up.mins);
                const auto v0 = __builtin_bit_cast(
                    u32x4, __builtin_amdgcn_raw_buffer_load_b128(rwp, static_cast<int>(lin * 24u), 0, 2));
                const auto v1 = __builtin_bit_cast(
                    u32x2, __builtin_amdgcn_raw_buffer_load_b64(rwp, static_cast<int>(lin * 24u + 16u), 0, 2));
                const std::uint32_t sw = static_cast<std::uint32_t>(
                    __builtin_amdgcn_raw_buffer_load_b32(rws, static_cast<int>((lin & ~1u) << 1u), 0, 2));
                const std::uint32_t sb = (static_cast<std::uint32_t>(bk) + up.sb_phase) >> 3u;
                const float df = __half2float(__ushort_as_half(
                    fast_cb::loadBufL1D16(rwm, (sb * static_cast<std::uint32_t>(kN) + col_u) << 1u)));
                const std::uint16_t cw = (col_u & 1u)
                    ? static_cast<std::uint16_t>(sw >> 16u) : static_cast<std::uint16_t>(sw & 0xFFFFu);
                const float s0 = device_fp32_contract::multiply(df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                const float s1 = device_fp32_contract::multiply(df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                int d0 = rocm_integer_contract::signedDot4(a0.x, static_cast<int>((v0[0] & 0x0F0F0F0Fu) | s_qh_lut[v1[0] & 0xFFu]), 0);
                int d1 = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(((v0[0] >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[v1[1] & 0xFFu]), 0);
                d0 = rocm_integer_contract::signedDot4(a0.y, static_cast<int>((v0[1] & 0x0F0F0F0Fu) | s_qh_lut[(v1[0] >> 8u) & 0xFFu]), d0);
                d1 = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(((v0[1] >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(v1[1] >> 8u) & 0xFFu]), d1);
                d0 = rocm_integer_contract::signedDot4(a0.z, static_cast<int>((v0[2] & 0x0F0F0F0Fu) | s_qh_lut[(v1[0] >> 16u) & 0xFFu]), d0);
                d1 = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(((v0[2] >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(v1[1] >> 16u) & 0xFFu]), d1);
                d0 = rocm_integer_contract::signedDot4(a0.w, static_cast<int>((v0[3] & 0x0F0F0F0Fu) | s_qh_lut[(v1[0] >> 24u) & 0xFFu]), d0);
                d1 = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(((v0[3] >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(v1[1] >> 24u) & 0xFFu]), d1);
                term = device_native_quantised_contract::dualScaleBlock(d0, d1, s0, s1, as);
            }
            else
            {
                const NativeEmbeddingIQTables empty_iq{};
                rocm_q8_residual::NativeDecoder dec(empty_iq);
                const fast_cb::HoistedSuperblock dummy{};
                const auto raw = fast_cb::prefetchFastBlock<8, true, 0>(up, static_cast<std::uint32_t>(bk), col_u);
                std::int32_t w[8];
                float s0 = 0.0f, s1 = 0.0f;
                fast_cb::decodeFastBlock<8, 0>(raw, up, lin, dec, nullptr, nullptr, w, s0, s1, static_cast<std::uint32_t>(bk), dummy);
                int d0 = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
                int d1 = rocm_integer_contract::signedDot4(a1.x, w[4], 0);
                d0 = rocm_integer_contract::signedDot4(a0.y, w[1], d0);
                d1 = rocm_integer_contract::signedDot4(a1.y, w[5], d1);
                d0 = rocm_integer_contract::signedDot4(a0.z, w[2], d0);
                d1 = rocm_integer_contract::signedDot4(a1.z, w[6], d1);
                d0 = rocm_integer_contract::signedDot4(a0.w, w[3], d0);
                d1 = rocm_integer_contract::signedDot4(a1.w, w[7], d1);
                term = device_native_quantised_contract::dualScaleBlock(d0, d1, s0, s1, as);
            }
            s_wave_terms[wave * 40 + lane] = term;
        }
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        if (lane < 8)
        {
            const float *wt = s_wave_terms + wave * 40 + lane;
            float ps = 0.0f;
            ps = device_fp32_contract::add(ps, wt[0 * 8]);
            ps = device_fp32_contract::add(ps, wt[1 * 8]);
            ps = device_fp32_contract::add(ps, wt[2 * 8]);
            ps = device_fp32_contract::add(ps, wt[3 * 8]);
            ps = device_fp32_contract::add(ps, wt[4 * 8]);
            s_pfold[wave * 8 + lane] = ps;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (wave == 0 && lane < 8)
        {
            const float *fp = s_pfold + lane;
            float sum = 0.0f;
#pragma unroll
            for (int pi = 0; pi < 16; pi += 4)
            {
                float v0 = fp[(pi + 0) * 8], v1 = fp[(pi + 1) * 8];
                float v2 = fp[(pi + 2) * 8], v3 = fp[(pi + 3) * 8];
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                sum = device_fp32_contract::add(sum, v0);
                sum = device_fp32_contract::add(sum, v1);
                sum = device_fp32_contract::add(sum, v2);
                sum = device_fp32_contract::add(sum, v3);
            }
            reinterpret_cast<float __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(out))[col_base + lane] = sum;
        }
    }

    /**
     * @brief Exact 0-ULP 4-wave FP32 HC injection on one CTA (`row = 0`, `col = c_inj in 0..3`).
     *
     * CTA-uniform caller (`bid == 56 + c_inj`), uses `1,024 B` at `lds_inj` (zero atomic needed).
     */
    __device__ __forceinline__ void runDeferredFP32InjectionM1Cta(
        const VerifierHCPrefixArgs &hc,
        int c_inj,
        float *lds_inj) noexcept
    {
        if (hc.injection_out == nullptr || hc.injection.encoding != WeightEncoding::FP32)
            return;
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        if (wave < 4)
        {
            const int t256 = (wave << 6) | lane;
            const float *x_g = fast_cb::uniformPtr(hc.normalized_out);
            const float *w_g = fast_cb::uniformPtr(
                static_cast<const float *>(hc.injection.floating_weights) + static_cast<std::size_t>(c_inj) * 10240u);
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
            lds_inj[t256] = partial;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (wave == 0)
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
                reinterpret_cast<float __attribute__((address_space(1))) *>(
                    reinterpret_cast<std::uintptr_t>(hc.injection_out))[c_inj] = v;
        }
    }

    /**
     * @brief Exact 0-ULP M=1 BF16 `[N, 2560]` projection for `num_cols <= 9` cols/CTA (`qsa_key` / `qsa_query`).
     *
     * Four 256-thread teams (`g = tid >> 8`, `t256 = tid & 255`) process `col_base + c` (`c = g, g+4, ...`)
     * with exact 256-lane half-tree reduction in ONE `workgroupJoin` (`num_cols * 1 KB <= 9 KB` at `lds_red`).
     */
    __device__ __forceinline__ void floatingProjColsM1BF16(
        const void *weights,
        int col_base,
        int num_cols,
        const float *mixed_out,
        float *output,
        float *lds_red,
        float *retain_output = nullptr) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int g = tid >> 8;     // 0..3
        const int t256 = tid & 255; // 0..255
        const float *x_g = fast_cb::uniformPtr(mixed_out);
        const auto *w_all = static_cast<const std::uint16_t *>(weights);

        // Preload this thread's 10 L2-hot mixed_out floats once across all cols handled by team `g`!
        float xv[10];
#pragma unroll
        for (int k = 0; k < 10; ++k)
            xv[k] = __uint_as_float(fast_cb::loadG32<false>(x_g + k * 256 + t256));

#pragma unroll 1
        for (int c = g; c < num_cols; c += 4)
        {
            const auto *w_c = fast_cb::uniformPtr(w_all + static_cast<std::size_t>(col_base + c) * 2560u);
            float p = 0.0f;
            std::uint16_t wA = fast_cb::loadG16<false>(w_c + t256);
            std::uint16_t wB = fast_cb::loadG16<false>(w_c + 256 + t256);
#pragma unroll
            for (int k = 0; k < 8; k += 2)
            {
                p = fmaf(xv[k], __uint_as_float(static_cast<std::uint32_t>(wA) << 16u), p);
                wA = fast_cb::loadG16<false>(w_c + (k + 2) * 256 + t256);
                p = fmaf(xv[k + 1], __uint_as_float(static_cast<std::uint32_t>(wB) << 16u), p);
                wB = fast_cb::loadG16<false>(w_c + (k + 3) * 256 + t256);
            }
            p = fmaf(xv[8], __uint_as_float(static_cast<std::uint32_t>(wA) << 16u), p);
            p = fmaf(xv[9], __uint_as_float(static_cast<std::uint32_t>(wB) << 16u), p);
            lds_red[c * 256 + t256] = p;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        const int slot = tid >> 4;
        const int lane = tid & 15;
        if (slot < num_cols)
        {
            const int b0 = slot * 256 + lane;
            const float a0 = ((lds_red[b0 + 0] + lds_red[b0 + 128]) + (lds_red[b0 + 64] + lds_red[b0 + 192])) +
                             ((lds_red[b0 + 32] + lds_red[b0 + 160]) + (lds_red[b0 + 96] + lds_red[b0 + 224]));
            const int b1 = b0 + 16;
            const float a1 = ((lds_red[b1 + 0] + lds_red[b1 + 128]) + (lds_red[b1 + 64] + lds_red[b1 + 192])) +
                             ((lds_red[b1 + 32] + lds_red[b1 + 160]) + (lds_red[b1 + 96] + lds_red[b1 + 224]));
            float v = a0 + a1;
#pragma unroll
            for (int stride = 8; stride > 0; stride >>= 1)
                v += __shfl_down(v, stride, 16);
            if (lane == 0)
            {
                const int col = col_base + slot;
                output[col] = v;
                if (retain_output)
                    retain_output[col] = v;
            }
        }
    }

#endif // defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
#endif // defined(__HIPCC__)
} // namespace llaminar2::rocm::grouped_verifier
