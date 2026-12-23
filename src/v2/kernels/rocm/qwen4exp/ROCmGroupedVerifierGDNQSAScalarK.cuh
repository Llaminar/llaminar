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
    template <int kM, bool WriteMixedSum, int kBlocksPerRow = 80>
    __device__ __forceinline__ void emitMixedQ8TransposedExact(
        const float *mixed_out,
        const VerifierHCScratch &sc,
        int live,
        unsigned &barrier_phase) noexcept
    {
        static_assert(kM == 8 || kM == 16);
        static_assert(kBlocksPerRow == 80 || kBlocksPerRow == 64);
        constexpr int kGrid = 56;
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int tb = live * kBlocksPerRow;
        const int b0 = __builtin_amdgcn_readfirstlane((bid * tb) / kGrid);
        const int b1 = __builtin_amdgcn_readfirstlane(((bid + 1) * tb) / kGrid);
        const int b = b0 + (tid >> 3);
        const int q = tid & 7;
        auto *sc_T = reinterpret_cast<float *>(sc.mixed_meta);
        auto *sm_T = sc_T + static_cast<std::size_t>(kBlocksPerRow * kM);
        if (b < b1)
        {
            const int row = (kBlocksPerRow == 64) ? (b >> 6) : (b / kBlocksPerRow);
            const int bk = (kBlocksPerRow == 64) ? (b & 63) : (b - row * kBlocksPerRow);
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
    template <int CB, int kM, int kBlocksPerWave, int kWeightAux = -1, typename StoreFn>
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
        static_assert(kBlocksPerWave == 2 || kBlocksPerWave == 3 || kBlocksPerWave == 4 ||
                      kBlocksPerWave == 5 || kBlocksPerWave == 8,
                      "scalarKProj64Exact supports 2, 3, 4, 5, or 8 blocks/wave");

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
                constexpr int kEffAux = (kWeightAux >= 0) ? kWeightAux : 2;
                auto ldW = [&](int bk) __attribute__((always_inline)) -> RawW {
                    RawW r{};
                    const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(wb + bk)) * n_u;
                    if constexpr (CB == 19)
                    {
                        const auto v0 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u << 5u), static_cast<int>(ro << 5u), kEffAux));
                        const auto v1 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>((col_u << 5u) | 16u), static_cast<int>(ro << 5u), kEffAux));
                        r.a = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                        r.b = make_uint4(v1[0], v1[1], v1[2], v1[3]);
                        r.sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), kEffAux));
                    }
                    else if constexpr (CB == 8)
                    {
                        const auto v0 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u * 24u), static_cast<int>(ro * 24u), kEffAux));
                        const auto v1 = __builtin_bit_cast(
                            u32x2, __builtin_amdgcn_raw_buffer_load_b64(r_wp, static_cast<int>(col_u * 24u + 16u), static_cast<int>(ro * 24u), kEffAux));
                        r.a = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                        r.b = make_uint4(v1[0], v1[1], 0u, 0u);
                        r.sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), kEffAux));
                    }
                    else
                    {
                        const auto v0 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u * 20u), static_cast<int>(ro * 20u), kEffAux));
                        r.a = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                        r.b.x = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_wp, static_cast<int>(col_u * 20u + 16u), static_cast<int>(ro * 20u), kEffAux));
                        const std::uint32_t lin = ro + col_u;
                        r.sw = static_cast<std::uint32_t>(static_cast<std::uint16_t>(
                            __builtin_amdgcn_raw_buffer_load_b16(r_ws, static_cast<int>((lin * 12u) >> 3u), 0, kEffAux)));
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
                        RawW W0 = ldW(0), W1{};
                        u32x16 P[2];
                        P[0] = q8_w[0];
                        f32x8 MS[2];
                        MS[0] = sc_w8[0];
                        std::uint32_t wcur[8] = {};
                        float s0 = 0.0f, s1 = 0.0f;
                        auto runBlk = [&](int b, bool is_last) __attribute__((always_inline)) {
                            unpackW(b, W0, wcur, s0, s1);
                            const int st_base = b * NP;
                            const int g8_base = b * 2;
                            scalarKUnroll<NP>([&](auto JI) __attribute__((always_inline)) {
                                constexpr int j = JI.value;
                                constexpr int r0 = j * 2;
                                constexpr int g_loc = j >> 2;
                                const float m0 = MS[g_loc][(j & 3) * 2 + 0];
                                const float m1 = MS[g_loc][(j & 3) * 2 + 1];
                                accPairFixSM(P[j & 1], m0, m1, 0.0f, 0.0f, wcur, s0, s1, acc[r0], acc[r0 + 1], [&]() __attribute__((always_inline)) {
                                    if (!is_last || (j + 1 < NP))
                                        P[(j + 1) & 1] = q8_w[st_base + j + 1];
                                    if constexpr ((j & 3) == 1)
                                    {
                                        if (!is_last || (g_loc == 0))
                                            MS[(g_loc + 1) & 1] = sc_w8[g8_base + g_loc + 1];
                                    }
                                });
                            });
                        };
#pragma unroll 1
                        for (int b = 0; b < kBlocksPerWave - 1; ++b)
                        {
                            W1 = ldW(b + 1);
                            runBlk(b, false);
                            W0 = W1;
                        }
                        runBlk(kBlocksPerWave - 1, true);
                    }
                    else if constexpr (kM == 16 && CB == 7)
                    {
                        RawW W0 = ldW(0), W1{};
                        u32x16 P[2];
                        P[0] = q8_w[0];
                        f32x4 MS = sc_w[0];
                        f32x4 SM = sm_w[0];
                        float m2_sav = 0.0f, m3_sav = 0.0f, sm2_sav = 0.0f, sm3_sav = 0.0f;
                        std::uint32_t wcur[8] = {};
                        float s0 = 0.0f, s1 = 0.0f;
                        auto runBlk5 = [&](int b, bool is_last) __attribute__((always_inline)) {
                            unpackW(b, W0, wcur, s0, s1);
                            const int st_base = b * NP;
                            const int g_base = b * GPB;
                            scalarKUnroll<NP>([&](auto JI) __attribute__((always_inline)) {
                                constexpr int j = JI.value;
                                constexpr int r0 = j * 2;
                                constexpr int g_loc = j >> 1;
                                float m0, m1, sm0, sm1;
                                if constexpr ((j & 1) == 0)
                                {
                                    m0 = MS[0]; m1 = MS[1]; m2_sav = MS[2]; m3_sav = MS[3];
                                    sm0 = SM[0]; sm1 = SM[1]; sm2_sav = SM[2]; sm3_sav = SM[3];
                                }
                                else
                                {
                                    m0 = m2_sav; m1 = m3_sav; sm0 = sm2_sav; sm1 = sm3_sav;
                                }
                                accPairFixSM(P[j & 1], m0, m1, sm0, sm1, wcur, s0, s1, acc[r0], acc[r0 + 1], [&]() __attribute__((always_inline)) {
                                    if (!is_last || (j + 1 < NP))
                                        P[(j + 1) & 1] = q8_w[st_base + j + 1];
                                    if constexpr ((j & 1) == 0)
                                    {
                                        if (!is_last || (g_loc + 1 < GPB))
                                        {
                                            MS = sc_w[g_base + g_loc + 1];
                                            SM = sm_w[g_base + g_loc + 1];
                                        }
                                    }
                                });
                            });
                        };
#pragma unroll 1
                        for (int b = 0; b < kBlocksPerWave - 1; ++b)
                        {
                            W1 = ldW(b + 1);
                            runBlk5(b, false);
                            W0 = W1;
                        }
                        runBlk5(kBlocksPerWave - 1, true);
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
                else if constexpr (kBlocksPerWave == 8)
                {
                    // Compact rolled Scalar-K$ loop for K=4096 (8 blocks/wave): scalar RawW (no dynamic array -> 0B priv, 0B spills!).
#pragma unroll 1
                    for (int b = 0; b < 8; ++b)
                    {
                        const RawW rw = ldW(b);
                        std::uint32_t wcur[8];
                        float s0 = 0.0f, s1 = 0.0f;
                        unpackW(b, rw, wcur, s0, s1);
                        const ConstU32x16 *qp = q8_w + b * 4;
                        const ConstF32x4 *sp = sc_w + b * 2;
                        const ConstF32x4 *mp = (CB == 7) ? (sm_w + b * 2) : nullptr;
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
            constexpr int kStride = (kBlocksPerWave == 3) ? 48 : 64;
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
        auto ldQ6 = [&](int j, uint4 &p0v, uint2 &p1v, std::uint32_t &sw) __attribute__((always_inline)) {
            const std::uint32_t ro =
                static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(b0 + j)) * static_cast<std::uint32_t>(kN);
            const auto a = __builtin_bit_cast(
                u32x4, __builtin_amdgcn_raw_buffer_load_b128(rwp, static_cast<int>(col_u * 24u), static_cast<int>(ro * 24u), 2));
            const auto b = __builtin_bit_cast(
                u32x2, __builtin_amdgcn_raw_buffer_load_b64(rwp, static_cast<int>(col_u * 24u + 16u), static_cast<int>(ro * 24u), 2));
            p0v = make_uint4(a[0], a[1], a[2], a[3]);
            p1v = make_uint2(b[0], b[1]);
            sw = static_cast<std::uint32_t>(
                __builtin_amdgcn_raw_buffer_load_b32(rws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 2));
        };
        uint4 wA0{}, wA1{}, wB0{}, wB1{};
        uint2 p1A_pre{}, p1B_pre{};
        std::uint32_t sA = 0u, sB = 0u;
        std::uint16_t rdf0_pre = 0u, rdf1_pre = 0u;
        const bool q6_fast_pre = (CB == 8) && (up.is_sb != 0u && up.code_shift == 0u);
        const std::uint32_t sb0_pre = (CB == 8) ? ((static_cast<std::uint32_t>(b0) + up.sb_phase) >> 3u) : 0u;
        const std::uint32_t sb1_pre = (CB == 8) ? ((static_cast<std::uint32_t>(b0 + 4) + up.sb_phase) >> 3u) : 0u;
        if constexpr (CB == 19)
        {
            if (r_lo < live)
            {
                ldQ8(0, wA0, wA1, sA);
                ldQ8(1, wB0, wB1, sB);
            }
        }
        else if constexpr (CB == 8)
        {
            if (r_lo < live && __builtin_expect(q6_fast_pre, 1))
            {
                const auto rwm = fast_cb::makeSlcBufferRsrc(up.mins);
                rdf0_pre = fast_cb::loadBufL1D16(rwm, (sb0_pre * static_cast<std::uint32_t>(kN) + col_u) << 1u);
                if (sb1_pre != sb0_pre)
                    rdf1_pre = fast_cb::loadBufL1D16(rwm, (sb1_pre * static_cast<std::uint32_t>(kN) + col_u) << 1u);
                ldQ6(0, wA0, p1A_pre, sA);
                ldQ6(1, wB0, p1B_pre, sB);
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
            else if (__builtin_expect(q6_fast_pre, 1))
            {
                const float df0 = __half2float(__ushort_as_half(rdf0_pre));
                const float df1 = (sb1_pre != sb0_pre) ? __half2float(__ushort_as_half(rdf1_pre)) : df0;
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
                    const float df = (((static_cast<std::uint32_t>(b0 + j) + up.sb_phase) >> 3u) == sb0_pre) ? df0 : df1;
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
                cs(0, wA0, p1A_pre, sA); ldQ6(2, wA0, p1A_pre, sA);
                cs(1, wB0, p1B_pre, sB); ldQ6(3, wB0, p1B_pre, sB);
                cs(2, wA0, p1A_pre, sA); ldQ6(4, wA0, p1A_pre, sA);
                cs(3, wB0, p1B_pre, sB);
                cs(4, wA0, p1A_pre, sA);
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
    template <int H = 2560>
    __device__ __forceinline__ void bf16QueryOnePassM8Exact(
        const void *floating_weights,
        int col_base,
        int live_rows,
        const float *input,
        float *output,
        float *lds_64k,
        int num_cols) noexcept
    {
        static_assert(H == 2560 || H == 2048, "bf16QueryOnePassM8Exact supports H=2560 or H=2048");
        constexpr int kPairs = H / 512;
        constexpr std::uint32_t kRowBytes = static_cast<std::uint32_t>(H) * 4u;
        constexpr std::uint32_t kColBytes = static_cast<std::uint32_t>(H) * 2u;
        const int tid = static_cast<int>(threadIdx.x);
        const int team4 = __builtin_amdgcn_readfirstlane(tid >> 8);
        const int t256 = tid & 255;
        const bool has9 = (__builtin_amdgcn_readfirstlane((num_cols >= 9) ? 1 : 0) != 0);
        const bool has10 = (__builtin_amdgcn_readfirstlane((num_cols >= 10) ? 1 : 0) != 0);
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
            static_cast<std::uint32_t>(x_row) * kRowBytes +
            static_cast<std::uint32_t>(ks_sub) * 1024u +
            static_cast<std::uint32_t>(x_k4 << 4u);
        const std::uint32_t c0_b = (static_cast<std::uint32_t>(col_base + team4 * 2) * static_cast<std::uint32_t>(H) + static_cast<std::uint32_t>(t256)) * 2u;
        const std::uint32_t ce_b = (static_cast<std::uint32_t>(col_base + 8) * static_cast<std::uint32_t>(H) + static_cast<std::uint32_t>(t256)) * 2u;
        const int er0 = team4 * 2, er1 = er0 + 1;

        float a0[8] = {}, a1[8] = {};
        float ae0 = 0.0f, ae1 = 0.0f;
        float af0 = 0.0f, af1 = 0.0f;

        auto ldX4 = [&](int pair) __attribute__((always_inline)) -> uint4 {
            return x_load_active
                ? fast_cb::loadBufL1D4(x_rsrc, x_row_b + static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(pair)) * 2048u)
                : make_uint4(0u, 0u, 0u, 0u);
        };
        auto ldW2 = [&](int pair,
                        std::uint32_t &u01a, std::uint32_t &uefa,
                        std::uint32_t &u01b, std::uint32_t &uefb) __attribute__((always_inline)) {
            const std::uint32_t kb = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(pair)) * 1024u;
            const std::uint32_t w0a = fast_cb::loadBufSlc16(w_rsrc, c0_b + kb);
            const std::uint32_t w1a = fast_cb::loadBufSlc16(w_rsrc, c0_b + kColBytes + kb);
            const std::uint32_t wea = has9 ? static_cast<std::uint32_t>(fast_cb::loadBufL1D16(w_rsrc, ce_b + kb)) : 0u;
            const std::uint32_t wfa = has10 ? static_cast<std::uint32_t>(fast_cb::loadBufL1D16(w_rsrc, ce_b + kColBytes + kb)) : 0u;
            const std::uint32_t w0b = fast_cb::loadBufSlc16(w_rsrc, c0_b + kb + 512u);
            const std::uint32_t w1b = fast_cb::loadBufSlc16(w_rsrc, c0_b + kColBytes + kb + 512u);
            const std::uint32_t web = has9 ? static_cast<std::uint32_t>(fast_cb::loadBufL1D16(w_rsrc, ce_b + kb + 512u)) : 0u;
            const std::uint32_t wfb = has10 ? static_cast<std::uint32_t>(fast_cb::loadBufL1D16(w_rsrc, ce_b + kColBytes + kb + 512u)) : 0u;
            u01a = w0a | (w1a << 16u);
            uefa = wea | (wfa << 16u);
            u01b = w0b | (w1b << 16u);
            uefb = web | (wfb << 16u);
        };

        std::uint32_t u01a = 0u, uefa = 0u, u01b = 0u, uefb = 0u;
        {
            const uint4 xv0 = ldX4(0);
            ldW2(0, u01a, uefa, u01b, uefb);
            if (x_load_active)
                reinterpret_cast<uint4 *>(s_x0)[tid] = xv0;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

#pragma unroll 1
        for (int pair = 0; pair < kPairs; ++pair)
        {
            float *sx_r = (pair & 1) ? s_x1 : s_x0;
            float *sx_w = (pair & 1) ? s_x0 : s_x1;
            uint4 xv_n{};
            std::uint32_t n01a = 0u, nefa = 0u, n01b = 0u, nefb = 0u;
            if (pair + 1 < kPairs)
            {
                xv_n = ldX4(pair + 1);
                ldW2(pair + 1, n01a, nefa, n01b, nefb);
            }
            auto step = [&](float *sxp, std::uint32_t k01, std::uint32_t kef) __attribute__((always_inline)) {
                const float w0 = __uint_as_float(k01 << 16u);
                const float w1 = __uint_as_float(k01 & 0xFFFF0000u);
                const float we = __uint_as_float(kef << 16u);
                const float wf = __uint_as_float(kef & 0xFFFF0000u);
#pragma unroll
                for (int r = 0; r < 8; ++r)
                {
                    const float x = sxp[r * 256 + t256];
                    a0[r] += x * w0;
                    a1[r] += x * w1;
                }
                if (has9)
                {
                    const float xe0 = sxp[er0 * 256 + t256];
                    const float xe1 = sxp[er1 * 256 + t256];
                    ae0 += xe0 * we;
                    ae1 += xe1 * we;
                    if (has10)
                    {
                        af0 += xe0 * wf;
                        af1 += xe1 * wf;
                    }
                }
            };
            step(sx_r, u01a, uefa);
            step(sx_r + 8 * 256, u01b, uefb);
            if (pair + 1 < kPairs)
            {
                if (x_load_active)
                    reinterpret_cast<uint4 *>(sx_w)[tid] = xv_n;
                u01a = n01a; uefa = nefa; u01b = n01b; uefb = nefb;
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
            if (has10)
            {
                lds_64k[(8 + er0) * 256 + t256] = af0;
                lds_64k[(8 + er1) * 256 + t256] = af1;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (slot < live_rows)
                red(slot, 8, slot);
            else if (has10 && slot >= 8 && (slot - 8) < live_rows)
                red(slot, 9, slot - 8);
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
    template <int H = 2560, int R = 320>
    __device__ __forceinline__ void executeM1HCPrefix1024(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &hc_sc,
        float *lds_prefix,
        unsigned &bp) noexcept
    {
        static_assert((H == 2560 && R == 320) || (H == 2048 && R == 256),
                      "executeM1HCPrefix1024 supports (2560,320) and (2048,256)");
        constexpr int kHQuads = H >> 2;
        constexpr int kH4 = H << 2;
        constexpr int kBppDown = H >> 7;
        constexpr int kTotalPc = R << 4;
        constexpr int kRBlks = R >> 5;
        constexpr int kDownWG = kBppDown >> 2;
        constexpr int kGrid = 56;
        using i32x4 = int __attribute__((ext_vector_type(4)));

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        if constexpr (H == 2048 && R == 256)
        {
            // H=2048, R=256 Roofline Path: ZERO Bar 0 (in-CTA BranchRMSNorm) +
            // vmcnt-FIFO-safe HBM2-overlapped 16-wave L2-bypassed HC_Down + HC_Up (2 grid barriers, 0-ULP exact!).
            const int norm_br = __builtin_amdgcn_readfirstlane(bid / 14);
            const int br_loc = __builtin_amdgcn_readfirstlane(bid - norm_br * 14);
            const bool is_br_owner = (br_loc == 0);
            const std::size_t norm_base = static_cast<std::size_t>(norm_br) * 2048u;
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_prefix);
            float4 def_p4{};
            {
                // Non-aliasing LDS: lds_q8 [0..2048), lds_sc [2048..2304), lds_red [2304..3328), lds_vals [4096..12288)
                auto *lds_q8_u32 = reinterpret_cast<unsigned *>(lds_raw);
                const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
                float *lds_sc = reinterpret_cast<float *>(lds_raw + 2048u);
                float *lds_red = reinterpret_cast<float *>(lds_raw + 2304u);
                float *lds_vals = reinterpret_cast<float *>(lds_raw + 4096u);
                auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
                float4 my_g4{};
                if (tid < 512)
                {
                    const uint4 gu = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.norm_gain + norm_base) + (tid << 2));
                    my_g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                        __uint_as_float(gu.z), __uint_as_float(gu.w));
                    if (hc.has_previous_write)
                    {
                        const uint4 rvu = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.prev_write_residual + norm_base) + (tid << 2));
                        const uint4 bvu = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.prev_write_block) + (tid << 2));
                        const float gate = qwen4exp::branch_norm_native::residualGate(
                            __uint_as_float(__builtin_amdgcn_readfirstlane(
                                fast_cb::loadG32<false>(hc.prev_write_gates + norm_br))));
                        def_p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                        def_p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                        def_p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                        def_p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                    }
                    else
                    {
                        const uint4 svu = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.trunk_out + norm_base) + (tid << 2));
                        def_p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                             __uint_as_float(svu.z), __uint_as_float(svu.w));
                    }
                    lds_vals4[tid] = def_p4;
                }
                // Phase 1 VMEM loads are now consumed (vmcnt==0); issue cold HBM2 HC_Down loads BEFORE
                // squareSum + inv_rms + Q8 quantize (which have ZERO VMEM loads!) so they overlap 100%!
                constexpr int kDownStride = 76;
                const int pc0 = __builtin_amdgcn_readfirstlane((norm_br << 10) + (((br_loc * 512) / 14) << 1));
                const int pc1 = __builtin_amdgcn_readfirstlane((norm_br << 10) + ((((br_loc + 1) * 512) / 14) << 1));
                const int pc_cnt = pc1 - pc0;
                const int wg = __builtin_amdgcn_readfirstlane(wave >> 1); // 0..7 (2 blks/wave)
                const int wc = __builtin_amdgcn_readfirstlane(wave & 1);  // 0..1
                const int half_pc = __builtin_amdgcn_readfirstlane((pc_cnt + 1) >> 1);
                const int pc_loc = wc * half_pc + lane;
                const bool dn_active = (lane < half_pc && pc_loc < pc_cnt);
                int dn_b_off = 0;
                bool dn_odd = false;
                uint4 dn_w0a{}, dn_w1a{}, dn_w0b{}, dn_w1b{};
                std::uint32_t dn_s32a = 0u, dn_s32b = 0u;
                if (dn_active)
                {
                    const int pc = pc0 + pc_loc;
                    const int part = pc >> 8;
                    const int col = pc & 255;
                    dn_b_off = ((part & 3) << 4) + (wg << 1);
                    const int g_blk0 = (part << 4) + (wg << 1);
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.payload));
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                    dn_odd = (col & 1) != 0;
                    const std::uint32_t lin0 = static_cast<std::uint32_t>(g_blk0) * 256u + static_cast<std::uint32_t>(col);
                    const std::uint32_t lin1 = lin0 + 256u;
                    dn_w0a = fast_cb::loadBufSlc4(r_wp, lin0 << 5u);
                    dn_w1a = fast_cb::loadBufSlc4(r_wp, (lin0 << 5u) | 16u);
                    dn_s32a = fast_cb::loadBufL1D32(r_ws, (lin0 & ~1u) << 1u);
                    dn_w0b = fast_cb::loadBufSlc4(r_wp, lin1 << 5u);
                    dn_w1b = fast_cb::loadBufSlc4(r_wp, (lin1 << 5u) | 16u);
                    dn_s32b = fast_cb::loadBufL1D32(r_ws, (lin1 & ~1u) << 1u);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                float partial = 0.0f;
                if (tid < 256)
                {
                    float v0 = lds_vals[tid + 0 * 256], v1 = lds_vals[tid + 1 * 256];
                    float v2 = lds_vals[tid + 2 * 256], v3 = lds_vals[tid + 3 * 256];
                    float v4 = lds_vals[tid + 4 * 256], v5 = lds_vals[tid + 5 * 256];
                    float v6 = lds_vals[tid + 6 * 256], v7 = lds_vals[tid + 7 * 256];
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3),
                                      "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                    partial = fmaf(v0, v0, partial); partial = fmaf(v1, v1, partial);
                    partial = fmaf(v2, v2, partial); partial = fmaf(v3, v3, partial);
                    partial = fmaf(v4, v4, partial); partial = fmaf(v5, v5, partial);
                    partial = fmaf(v6, v6, partial); partial = fmaf(v7, v7, partial);
                }
                (void)qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, lds_red, static_cast<unsigned>(tid), tid < 256);
                if (tid < 512)
                {
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_red[0], 2048, hc.hc_eps);
                    float4 n4{
                        qwen4exp::branch_norm_native::normalizedElement(def_p4.x, inv_rms, my_g4.x),
                        qwen4exp::branch_norm_native::normalizedElement(def_p4.y, inv_rms, my_g4.y),
                        qwen4exp::branch_norm_native::normalizedElement(def_p4.z, inv_rms, my_g4.z),
                        qwen4exp::branch_norm_native::normalizedElement(def_p4.w, inv_rms, my_g4.w)};
                    if (is_br_owner)
                        reinterpret_cast<float4 *>(hc.normalized_out + norm_base)[tid] = n4;
                    float m = fmaxf(fmaxf(fabsf(n4.x), fabsf(n4.z)), fmaxf(fabsf(n4.y), fabsf(n4.w)));
#if defined(__gfx906__)
                    float r;
                    __asm__ volatile(
                        "s_nop 1\n\t"
                        "v_max_f32_dpp %0, %1, %1 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
                        "v_max_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xa\n\t"
                        "s_nop 1\n\t"
                        "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
                        "s_nop 1\n\t"
                        "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
                        : "=&v"(r) : "v"(m));
                    m = r;
#else
                    m = fmaxf(m, __shfl_xor(m, 4, 8));
                    m = fmaxf(m, __shfl_xor(m, 2, 8));
                    m = fmaxf(m, __shfl_xor(m, 1, 8));
#endif
                    const float scale = fastCanonicalQ8Scale(m);
                    const float inv_s = 1.0f / scale;
                    const int q0 = rocm::decode_equivalent::quantizeQ8(n4.x, inv_s);
                    const int q1 = rocm::decode_equivalent::quantizeQ8(n4.y, inv_s);
                    const int q2 = rocm::decode_equivalent::quantizeQ8(n4.z, inv_s);
                    const int q3 = rocm::decode_equivalent::quantizeQ8(n4.w, inv_s);
                    const unsigned packed =
                        (static_cast<unsigned>(q0) & 0xFFu) | ((static_cast<unsigned>(q1) & 0xFFu) << 8u) |
                        ((static_cast<unsigned>(q2) & 0xFFu) << 16u) | ((static_cast<unsigned>(q3) & 0xFFu) << 24u);
                    lds_q8_u32[tid] = packed;
                    if ((tid & 7) == 0)
                        lds_sc[tid >> 3] = scale;
                    if (is_br_owner)
                    {
                        *reinterpret_cast<unsigned *>(hc_sc.normQ8() + norm_base + static_cast<std::size_t>(tid << 2)) = packed;
                        int sum = (q0 + q1) + (q2 + q3);
                        sum += __shfl_xor(sum, 4, 8);
                        sum += __shfl_xor(sum, 2, 8);
                        sum += __shfl_xor(sum, 1, 8);
                        if ((tid & 7) == 0)
                            hc_sc.normMeta()[(norm_base >> 5) + static_cast<std::size_t>(tid >> 3)] =
                                make_float2(scale, static_cast<float>(sum));
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                float *lds_terms = reinterpret_cast<float *>(lds_raw + 2304u); // 15 * 76 * 4 = 4,560 B
                if (dn_active)
                {
                    auto evalTerm = [&](int b_idx, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) -> float {
                        const int4 a0 = lds_q8_i4[b_idx << 1];
                        const int4 a1 = lds_q8_i4[(b_idx << 1) | 1];
                        int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                        d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                        d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                        d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                        d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                        d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                        d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                        d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                        const std::uint16_t sv = dn_odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        return device_native_quantised_contract::singleScaleBlock(
                            d, __half2float(__ushort_as_half(sv)), lds_sc[b_idx]);
                    };
                    const float t0 = evalTerm(dn_b_off, dn_w0a, dn_w1a, dn_s32a);
                    const float t1 = evalTerm(dn_b_off + 1, dn_w0b, dn_w1b, dn_s32b);
                    if (wg == 0)
                    {
                        lds_terms[pc_loc] = device_fp32_contract::add(t0, t1);
                    }
                    else
                    {
                        lds_terms[(wg * 2 - 1) * kDownStride + pc_loc] = t0;
                        lds_terms[(wg * 2) * kDownStride + pc_loc] = t1;
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < pc_cnt)
                {
                    const float *fp = lds_terms + tid;
                    float s = fp[0];
#pragma unroll
                    for (int k = 1; k < 15; ++k)
                        s = device_fp32_contract::add(s, fp[k * kDownStride]);
                    hc_sc.hcDownPartials()[pc0 + tid] = s;
                }
            }
            gridBarrier1024<false>(hc_sc.bar, kGrid, bp, true);
            if (is_br_owner && hc.has_previous_write && tid < 512)
                reinterpret_cast<float4 *>(hc.trunk_out + norm_base)[tid] = def_p4;

            // Phase 3: vmcnt-FIFO-safe HBM2-overlapped 16-wave L2-bypassed TwoTermQ8 HC_Up + Read!
            // Waves 4..15 have zero dp loads -> issue HC_Up loads immediately;
            // Waves 0..3 fold dp FIRST (vmcnt drains only L2-hot dp), then issue HC_Up loads BEFORE expf + TwoTermQ8!
            {
                auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);           // [0..256)
                auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 256u);   // [256..512)
                const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
                const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 256u);
                float *lds_ps = reinterpret_cast<float *>(lds_raw + 512u);       // [512..544)
                float *lds_rs = reinterpret_cast<float *>(lds_raw + 544u);       // [544..576)
                constexpr int kUpColStride = 40;
                float *lds_tp = reinterpret_cast<float *>(lds_raw + 640u);
                float *lds_tr = lds_tp + 4 * 7 * kUpColStride;

                const int ch0 = __builtin_amdgcn_readfirstlane((bid * 2048) / kGrid);
                const int ch1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 2048) / kGrid);
                const int n_ch = ch1 - ch0;
                const int up_br = __builtin_amdgcn_readfirstlane(wave >> 2); // 0..3
                const int up_ks = __builtin_amdgcn_readfirstlane(wave & 3);  // 0..3
                const int up_bk0 = up_ks << 1;
                const bool up_active = (lane < n_ch);
                bool up_odd = false;
                uint4 up_w0a{}, up_w1a{}, up_w0b{}, up_w1b{};
                std::uint32_t up_s32a = 0u, up_s32b = 0u;
                auto issueUpLoads = [&]() __attribute__((always_inline)) {
                    if (up_active)
                    {
                        const std::uint32_t col_u = static_cast<std::uint32_t>(up_br * 2048 + ch0 + lane);
                        const std::uint32_t pv0 = col_u << 5u;
                        const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                        up_odd = (col_u & 1u) != 0u;
                        const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_up.quantised.payload));
                        const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_up.quantised.scales));
                        const std::uint32_t po0 = static_cast<std::uint32_t>(up_bk0) * (8192u << 5u);
                        const std::uint32_t po1 = static_cast<std::uint32_t>(up_bk0 + 1) * (8192u << 5u);
                        up_w0a = fast_cb::loadBufSlc4(r_wp, pv0, po0);
                        up_w1a = fast_cb::loadBufSlc4(r_wp, pv0 | 16u, po0);
                        up_s32a = fast_cb::loadBufL1D32(r_ws, sv0 + static_cast<std::uint32_t>(up_bk0) * (8192u << 1u));
                        up_w0b = fast_cb::loadBufSlc4(r_wp, pv0, po1);
                        up_w1b = fast_cb::loadBufSlc4(r_wp, pv0 | 16u, po1);
                        up_s32b = fast_cb::loadBufL1D32(r_ws, sv0 + static_cast<std::uint32_t>(up_bk0 + 1) * (8192u << 1u));
                    }
                };

                const int sg0 = tid >> 5;
                const int wl0 = tid & 31;
                if (wave >= 4)
                {
                    issueUpLoads();
                }
                else
                {
                    const int col = (sg0 << 5) | wl0;
                    const float *dp = fast_cb::uniformPtr(hc_sc.hcDownPartials()) + col;
                    float v0 = __uint_as_float(fast_cb::loadG32<false>(dp + 0 * 256));
                    float v1 = __uint_as_float(fast_cb::loadG32<false>(dp + 1 * 256));
                    float v2 = __uint_as_float(fast_cb::loadG32<false>(dp + 2 * 256));
                    float v3 = __uint_as_float(fast_cb::loadG32<false>(dp + 3 * 256));
                    float v4 = __uint_as_float(fast_cb::loadG32<false>(dp + 4 * 256));
                    float v5 = __uint_as_float(fast_cb::loadG32<false>(dp + 5 * 256));
                    float v6 = __uint_as_float(fast_cb::loadG32<false>(dp + 6 * 256));
                    float v7 = __uint_as_float(fast_cb::loadG32<false>(dp + 7 * 256));
                    float raw = 0.0f;
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                    raw = device_fp32_contract::add(raw, v0); raw = device_fp32_contract::add(raw, v1);
                    raw = device_fp32_contract::add(raw, v2); raw = device_fp32_contract::add(raw, v3);
                    raw = device_fp32_contract::add(raw, v4); raw = device_fp32_contract::add(raw, v5);
                    raw = device_fp32_contract::add(raw, v6); raw = device_fp32_contract::add(raw, v7);
                    v0 = __uint_as_float(fast_cb::loadG32<false>(dp + 8 * 256));
                    v1 = __uint_as_float(fast_cb::loadG32<false>(dp + 9 * 256));
                    v2 = __uint_as_float(fast_cb::loadG32<false>(dp + 10 * 256));
                    v3 = __uint_as_float(fast_cb::loadG32<false>(dp + 11 * 256));
                    v4 = __uint_as_float(fast_cb::loadG32<false>(dp + 12 * 256));
                    v5 = __uint_as_float(fast_cb::loadG32<false>(dp + 13 * 256));
                    v6 = __uint_as_float(fast_cb::loadG32<false>(dp + 14 * 256));
                    v7 = __uint_as_float(fast_cb::loadG32<false>(dp + 15 * 256));
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                    raw = device_fp32_contract::add(raw, v0); raw = device_fp32_contract::add(raw, v1);
                    raw = device_fp32_contract::add(raw, v2); raw = device_fp32_contract::add(raw, v3);
                    raw = device_fp32_contract::add(raw, v4); raw = device_fp32_contract::add(raw, v5);
                    raw = device_fp32_contract::add(raw, v6); raw = device_fp32_contract::add(raw, v7);
                    // dp VMEM loads are now 100% consumed; issue HC_Up HBM2 loads BEFORE expf + TwoTermQ8!
                    issueUpLoads();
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

                if (up_active)
                {
                    auto evalTwo = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint32_t s32, float &tp, float &tr) __attribute__((always_inline)) {
                        const int4 pa0 = lds_p_i4[bk << 1], pa1 = lds_p_i4[(bk << 1) | 1];
                        int dp = rocm_integer_contract::signedDot4(pa0.x, static_cast<int>(w0.x), 0);
                        dp = rocm_integer_contract::signedDot4(pa0.y, static_cast<int>(w0.y), dp);
                        dp = rocm_integer_contract::signedDot4(pa0.z, static_cast<int>(w0.z), dp);
                        dp = rocm_integer_contract::signedDot4(pa0.w, static_cast<int>(w0.w), dp);
                        dp = rocm_integer_contract::signedDot4(pa1.x, static_cast<int>(w1.x), dp);
                        dp = rocm_integer_contract::signedDot4(pa1.y, static_cast<int>(w1.y), dp);
                        dp = rocm_integer_contract::signedDot4(pa1.z, static_cast<int>(w1.z), dp);
                        dp = rocm_integer_contract::signedDot4(pa1.w, static_cast<int>(w1.w), dp);
                        const int4 ra0 = lds_r_i4[bk << 1], ra1 = lds_r_i4[(bk << 1) | 1];
                        int dq = rocm_integer_contract::signedDot4(ra0.x, static_cast<int>(w0.x), 0);
                        dq = rocm_integer_contract::signedDot4(ra0.y, static_cast<int>(w0.y), dq);
                        dq = rocm_integer_contract::signedDot4(ra0.z, static_cast<int>(w0.z), dq);
                        dq = rocm_integer_contract::signedDot4(ra0.w, static_cast<int>(w0.w), dq);
                        dq = rocm_integer_contract::signedDot4(ra1.x, static_cast<int>(w1.x), dq);
                        dq = rocm_integer_contract::signedDot4(ra1.y, static_cast<int>(w1.y), dq);
                        dq = rocm_integer_contract::signedDot4(ra1.z, static_cast<int>(w1.z), dq);
                        dq = rocm_integer_contract::signedDot4(ra1.w, static_cast<int>(w1.w), dq);
                        const std::uint16_t sv = up_odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        const float wsf = __half2float(__ushort_as_half(sv));
                        tp = device_native_quantised_contract::singleScaleBlock(dp, wsf, lds_ps[bk]);
                        tr = device_native_quantised_contract::singleScaleBlock(dq, wsf, lds_rs[bk]);
                    };
                    float tp0, tr0, tp1, tr1;
                    evalTwo(up_bk0, up_w0a, up_w1a, up_s32a, tp0, tr0);
                    evalTwo(up_bk0 + 1, up_w0b, up_w1b, up_s32b, tp1, tr1);
                    const int br_base = up_br * 7 * kUpColStride + lane;
                    if (up_ks == 0)
                    {
                        lds_tp[br_base] = device_fp32_contract::add(tp0, tp1);
                        lds_tr[br_base] = device_fp32_contract::add(tr0, tr1);
                    }
                    else
                    {
                        lds_tp[br_base + (up_ks * 2 - 1) * kUpColStride] = tp0;
                        lds_tp[br_base + (up_ks * 2) * kUpColStride] = tp1;
                        lds_tr[br_base + (up_ks * 2 - 1) * kUpColStride] = tr0;
                        lds_tr[br_base + (up_ks * 2) * kUpColStride] = tr1;
                    }
                }
                float ep_n0 = 0.0f, ep_n1 = 0.0f, ep_n2 = 0.0f, ep_n3 = 0.0f;
                if (tid < n_ch)
                {
                    const float *nr = hc.normalized_out + (ch0 + tid);
                    ep_n0 = __uint_as_float(fast_cb::loadG32<false>(nr));
                    ep_n1 = __uint_as_float(fast_cb::loadG32<false>(nr + 2048));
                    ep_n2 = __uint_as_float(fast_cb::loadG32<false>(nr + 4096));
                    ep_n3 = __uint_as_float(fast_cb::loadG32<false>(nr + 6144));
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < n_ch)
                {
                    const int ch = ch0 + tid;
                    float lg[4];
#pragma unroll
                    for (int br = 0; br < 4; ++br)
                    {
                        const int base = br * 7 * kUpColStride + tid;
                        float sp = lds_tp[base];
                        float sr = lds_tr[base];
#pragma unroll
                        for (int s = 1; s < 7; ++s)
                        {
                            sp = device_fp32_contract::add(sp, lds_tp[base + s * kUpColStride]);
                            sr = device_fp32_contract::add(sr, lds_tr[base + s * kUpColStride]);
                        }
                        lg[br] = device_fp32_contract::add(sp, sr);
                        if (hc.read_logits_out != nullptr)
                            hc.read_logits_out[br * 2048 + ch] = lg[br];
                    }
                    asm volatile("" : "+v"(ep_n0), "+v"(ep_n1), "+v"(ep_n2), "+v"(ep_n3));
                    float m = 0.0f;
                    m = appendReadBranch0ULP(m, lg[0], ep_n0);
                    m = appendReadBranch0ULP(m, lg[1], ep_n1);
                    m = appendReadBranch0ULP(m, lg[2], ep_n2);
                    m = appendReadBranch0ULP(m, lg[3], ep_n3);
                    hc.mixed_out[ch] = m * 0.25f;
                }
                gridBarrier1024<false>(hc_sc.bar, kGrid, bp, true);
            }
            return;
        }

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
            const std::size_t norm_base = static_cast<std::size_t>(bid) * static_cast<std::size_t>(H);
            const float *bg = fast_cb::uniformPtr(hc.norm_gain + norm_base);
            float *lds_vals = lds_prefix + 256;
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
            float4 my_g4{};
            float4 p4{};
            if (tid < kHQuads)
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
                if constexpr (H == 2560)
                {
                    float v8 = lds_vals[tid + 8 * 256], v9 = lds_vals[tid + 9 * 256];
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4),
                                      "+v"(v5), "+v"(v6), "+v"(v7), "+v"(v8), "+v"(v9));
                    partial = fmaf(v0, v0, partial); partial = fmaf(v1, v1, partial);
                    partial = fmaf(v2, v2, partial); partial = fmaf(v3, v3, partial);
                    partial = fmaf(v4, v4, partial); partial = fmaf(v5, v5, partial);
                    partial = fmaf(v6, v6, partial); partial = fmaf(v7, v7, partial);
                    partial = fmaf(v8, v8, partial); partial = fmaf(v9, v9, partial);
                }
                else
                {
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3),
                                      "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                    partial = fmaf(v0, v0, partial); partial = fmaf(v1, v1, partial);
                    partial = fmaf(v2, v2, partial); partial = fmaf(v3, v3, partial);
                    partial = fmaf(v4, v4, partial); partial = fmaf(v5, v5, partial);
                    partial = fmaf(v6, v6, partial); partial = fmaf(v7, v7, partial);
                }
            }
            (void)qwen4exp::branch_norm_native::squareSum<
                qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                partial, lds_prefix, static_cast<unsigned>(tid), tid < 256);
            if (tid < kHQuads)
            {
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(
                    lds_prefix[0], H, hc.hc_eps);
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

        // Phase 2: (kDownWG*3)-wave Split-P Pipe=3 HC_Down
        {
            constexpr int kDownStride = 93;
            const int pc0 = __builtin_amdgcn_readfirstlane((bid * kTotalPc) / kGrid);
            const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * kTotalPc) / kGrid);
            const int pc_cnt = pc1 - pc0;
            const int p_min = __builtin_amdgcn_readfirstlane(pc0 / R);
            const int p_max = __builtin_amdgcn_readfirstlane((pc1 - 1) / R);
            const int blk_base = p_min * kBppDown;
            const int blk_cnt = (p_max - p_min + 1) * kBppDown;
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
            if (wave < (kDownWG * 3) && pc_loc < pc_cnt)
            {
                const int pc = pc0 + pc_loc;
                const int part = pc / R;
                const int col = pc - part * R;
                const int b_off = (part - p_min) * kBppDown + (wg << 2);
                const int g_blk0 = part * kBppDown + (wg << 2);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                auto ld = [&](int j, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(g_blk0 + j) * static_cast<std::uint32_t>(R) + static_cast<std::uint32_t>(col);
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
                for (int k = 1; k < (kBppDown - 3); k += 4)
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

        // Phase 3 (ZERO Bar 3a!): In-CTA L2-hot fold + /4-SiLU + TwoTermQ8 ->
        //                         balanced 4-wave Pipe=3 HC_Up + ResidualRead -> mixed_out!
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
            if (sg0 < kRBlks)
            {
                const int col = (sg0 << 5) | wl0;
                const float *dp = fast_cb::uniformPtr(hc_sc.hcDownPartials()) + col;
                float raw = 0.0f;
#pragma unroll 1
                for (int pi = 0; pi < 16; pi += 4)
                {
                    float v0 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 0) * R));
                    float v1 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 1) * R));
                    float v2 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 2) * R));
                    float v3 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 3) * R));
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
                    w0 = ldL1D4(r_wp, pv0, bku * (static_cast<std::uint32_t>(kH4) << 5u));
                    w1 = ldL1D4(r_wp, pv0 | 16u, bku * (static_cast<std::uint32_t>(kH4) << 5u));
                    const std::uint32_t s32 = ldL1D32(r_ws, sv0, bku * (static_cast<std::uint32_t>(kH4) << 1u));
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
                if constexpr (kRBlks == 10)
                {
                    cs(5, w0C, w1C, sC); ld(8, w0C, w1C, sC);
                    cs(6, w0A, w1A, sA); ld(9, w0A, w1A, sA);
                    cs(7, w0B, w1B, sB); cs(8, w0C, w1C, sC); cs(9, w0A, w1A, sA);
                }
                else
                {
                    cs(5, w0C, w1C, sC); cs(6, w0A, w1A, sA); cs(7, w0B, w1B, sB);
                }
                const float lg_v = device_fp32_contract::add(sp, sr);
                lds_logits[br * 48 + lane] = lg_v;
                if (hc.read_logits_out != nullptr)
                    hc.read_logits_out[col] = lg_v;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < n_ch)
            {
                const int ch = ch0 + tid;
                const float *nr = hc.normalized_out + ch;
                float n0 = __uint_as_float(fast_cb::loadG32<false>(nr));
                float n1 = __uint_as_float(fast_cb::loadG32<false>(nr + H));
                float n2 = __uint_as_float(fast_cb::loadG32<false>(nr + 2 * H));
                float n3 = __uint_as_float(fast_cb::loadG32<false>(nr + 3 * H));
                asm volatile("" : "+v"(n0), "+v"(n1), "+v"(n2), "+v"(n3));
                float m = 0.0f;
                m = appendReadBranch0ULP(m, lds_logits[0 * 48 + tid], n0);
                m = appendReadBranch0ULP(m, lds_logits[1 * 48 + tid], n1);
                m = appendReadBranch0ULP(m, lds_logits[2 * 48 + tid], n2);
                m = appendReadBranch0ULP(m, lds_logits[3 * 48 + tid], n3);
                hc.mixed_out[ch] = m * 0.25f;
            }
            gridBarrier1024<false>(hc_sc.bar, kGrid, bp, true);
        }
    }

    /**
     * @brief Exact 0-ULP in-CTA M=1 MixedQ8 quantizer (`0.3 us` from L2-hot `mixed_out`,
     *        ZERO global Q8 traffic, ZERO `s_dcache_inv`!).
     *
     * LDS layout at `lds_raw`:
     *   - `[   0 .. 2559]`: `lds_q8[H/32][32B]` (`<= 2,560 B`)
     *   - `[2560 .. 2879]`: `lds_sc[H/32]` (`<= 320 B`)
     *   - `[2880 .. 3199]`: `lds_sm[H/32]` (`<= 320 B`, populated when `WriteBlockSum == true`)
     */
    template <bool WriteBlockSum, int H = 2560>
    __device__ __forceinline__ void stageMixedQ8M1ToLds(
        const float *mixed_out,
        std::uint8_t *lds_raw,
        float *lds_sc,
        float *lds_sm,
        int tid) noexcept
    {
        if (tid < (H >> 2))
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
            if constexpr (WriteBlockSum)
            {
                int sum = (q0 + q1) + (q2 + q3);
                sum += swizzleXorInt1024<4>(sum);
                sum += swizzleXorInt1024<2>(sum);
                sum += swizzleXorInt1024<1>(sum);
                if (q == 0)
                {
                    lds_sc[bk] = scale;
                    lds_sm[bk] = static_cast<float>(sum);
                }
            }
            else
            {
                (void)lds_sm;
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
    template <int CB, int kBlocksPerWave, int kWeightAux = 0, typename StoreFn>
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
        static_assert(kBlocksPerWave == 2 || kBlocksPerWave == 3 || kBlocksPerWave == 4 || kBlocksPerWave == 5 || kBlocksPerWave == 8);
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
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u << 5u), static_cast<int>(ro << 5u), kWeightAux));
                        const auto v1 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>((col_u << 5u) | 16u), static_cast<int>(ro << 5u), kWeightAux));
                        r.a = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                        r.b = make_uint4(v1[0], v1[1], v1[2], v1[3]);
                        r.sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 0));
                    }
                    else if constexpr (CB == 8)
                    {
                        const auto v0 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u * 24u), static_cast<int>(ro * 24u), kWeightAux));
                        const auto v1 = __builtin_bit_cast(
                            u32x2, __builtin_amdgcn_raw_buffer_load_b64(r_wp, static_cast<int>(col_u * 24u + 16u), static_cast<int>(ro * 24u), kWeightAux));
                        r.a = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                        r.b = make_uint4(v1[0], v1[1], 0u, 0u);
                        r.sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 0));
                    }
                    else
                    {
                        const auto v0 = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u * 20u), static_cast<int>(ro * 20u), kWeightAux));
                        r.a = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                        r.b.x = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_wp, static_cast<int>(col_u * 20u + 16u), static_cast<int>(ro * 20u), kWeightAux));
                        const std::uint32_t lin = ro + col_u;
                        r.sw = static_cast<std::uint32_t>(static_cast<std::uint16_t>(
                            __builtin_amdgcn_raw_buffer_load_b16(r_ws, static_cast<int>((lin * 12u) >> 3u), 0, 0)));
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
                if constexpr (kBlocksPerWave == 8)
                {
                    RawW wA = ldW(0), wB = ldW(1), wC = ldW(2);
                    csW(0, wA); wA = ldW(3);
                    csW(1, wB); wB = ldW(4);
                    csW(2, wC); wC = ldW(5);
                    csW(3, wA); wA = ldW(6);
                    csW(4, wB); wB = ldW(7);
                    csW(5, wC); csW(6, wA); csW(7, wB);
                }
                else if constexpr (kBlocksPerWave == 5)
                {
                    RawW wA = ldW(0), wB = ldW(1), wC = ldW(2);
                    csW(0, wA); wA = ldW(3);
                    csW(1, wB); wB = ldW(4);
                    csW(2, wC); csW(3, wA); csW(4, wB);
                }
                else if constexpr (kBlocksPerWave == 4)
                {
                    RawW wA = ldW(0), wB = ldW(1), wC = ldW(2);
                    csW(0, wA); wA = ldW(3);
                    csW(1, wB); csW(2, wC); csW(3, wA);
                }
                else if constexpr (kBlocksPerWave == 3)
                {
                    RawW wA = ldW(0), wB = ldW(1), wC = ldW(2);
                    csW(0, wA); csW(1, wB); csW(2, wC);
                }
                else
                {
                    RawW wA = ldW(0), wB = ldW(1);
                    csW(0, wA); csW(1, wB);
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
                    u32x4, __builtin_amdgcn_raw_buffer_load_b128(rwp, static_cast<int>(lin << 5u), 0, 0));
                const auto v1 = __builtin_bit_cast(
                    u32x4, __builtin_amdgcn_raw_buffer_load_b128(rwp, static_cast<int>((lin << 5u) | 16u), 0, 0));
                const std::uint32_t sw = static_cast<std::uint32_t>(
                    __builtin_amdgcn_raw_buffer_load_b32(rws, static_cast<int>((lin & ~1u) << 1u), 0, 0));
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
                    u32x4, __builtin_amdgcn_raw_buffer_load_b128(rwp, static_cast<int>(lin * 24u), 0, 0));
                const auto v1 = __builtin_bit_cast(
                    u32x2, __builtin_amdgcn_raw_buffer_load_b64(rwp, static_cast<int>(lin * 24u + 16u), 0, 0));
                const std::uint32_t sw = static_cast<std::uint32_t>(
                    __builtin_amdgcn_raw_buffer_load_b32(rws, static_cast<int>((lin & ~1u) << 1u), 0, 0));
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
    template <int H = 2560>
    __device__ __forceinline__ void runDeferredFP32InjectionM1Cta(
        const VerifierHCPrefixArgs &hc,
        int c_inj,
        float *lds_inj) noexcept
    {
        static_assert(H == 2560 || H == 2048);
        constexpr int kH4 = H << 2;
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
                static_cast<const float *>(hc.injection.floating_weights) +
                static_cast<std::size_t>(c_inj) * static_cast<std::size_t>(kH4));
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
            for (int base = 0; base < (kH4 - 2048); base += 2048)
            {
                ld4(base + 1024, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                partial += xa0 * wa0; partial += xa1 * wa1; partial += xa2 * wa2; partial += xa3 * wa3;
                ld4(base + 2048, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                partial += xb0 * wb0; partial += xb1 * wb1; partial += xb2 * wb2; partial += xb3 * wb3;
            }
            ld4(kH4 - 1024, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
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
     * @brief Exact 0-ULP M=1 BF16 `[N, H]` projection for `num_cols <= 9` cols/CTA (`qsa_key` / `qsa_query`).
     *
     * Four 256-thread teams (`g = tid >> 8`, `t256 = tid & 255`) process `col_base + c` (`c = g, g+4, ...`)
     * with exact 256-lane half-tree reduction in ONE `workgroupJoin` (`num_cols * 1 KB <= 9 KB` at `lds_red`).
     */
    template <int H = 2560>
    __device__ __forceinline__ void floatingProjColsM1BF16(
        const void *weights,
        int col_base,
        int num_cols,
        const float *mixed_out,
        float *output,
        float *lds_red,
        float *retain_output = nullptr) noexcept
    {
        static_assert(H == 2560 || H == 2048);
        constexpr int kSteps = H >> 8;
        const int tid = static_cast<int>(threadIdx.x);
        const int g = tid >> 8;     // 0..3
        const int t256 = tid & 255; // 0..255
        const float *x_g = fast_cb::uniformPtr(mixed_out);
        const auto *w_all = static_cast<const std::uint16_t *>(weights);

        // Preload this thread's L2-hot mixed_out floats once across all cols handled by team `g`!
        float xv[kSteps];
#pragma unroll
        for (int k = 0; k < kSteps; ++k)
            xv[k] = __uint_as_float(fast_cb::loadG32<false>(x_g + k * 256 + t256));

#pragma unroll 1
        for (int c = g; c < num_cols; c += 4)
        {
            const auto *w_c = fast_cb::uniformPtr(w_all + static_cast<std::size_t>(col_base + c) * static_cast<std::size_t>(H));
            float p = 0.0f;
            std::uint16_t wA = fast_cb::loadG16<false>(w_c + t256);
            std::uint16_t wB = fast_cb::loadG16<false>(w_c + 256 + t256);
#pragma unroll
            for (int k = 0; k < (kSteps - 2); k += 2)
            {
                p = fmaf(xv[k], __uint_as_float(static_cast<std::uint32_t>(wA) << 16u), p);
                wA = fast_cb::loadG16<false>(w_c + (k + 2) * 256 + t256);
                p = fmaf(xv[k + 1], __uint_as_float(static_cast<std::uint32_t>(wB) << 16u), p);
                wB = fast_cb::loadG16<false>(w_c + (k + 3) * 256 + t256);
            }
            p = fmaf(xv[kSteps - 2], __uint_as_float(static_cast<std::uint32_t>(wA) << 16u), p);
            p = fmaf(xv[kSteps - 1], __uint_as_float(static_cast<std::uint32_t>(wB) << 16u), p);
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

    /**
     * @brief Silicon-tuned 0-ULP GFX9 MI50 TP=4 HyperConnection Prefix for canonical GDN & QSA
     *        `M <= 8` (`kM == 8, DeferFP32Inj == true`) and `M <= 16` (`kM == 16, DeferFP32Inj == false`)
     *        megakernels (`H = 2560, R = 320, kGrid = 60, hc_down/up Q8_0, hc_down kp = 16, TwoTermQ8`).
     *
     * Builds directly on proven `Prod P2` (`12w 2L/col Pipe=4`) and `Prod P3b` (`12w 2-row do2 Pipe=2`)
     * while upgrading `P1` and `P3a` with silicon-certified wins (`-3.5 us/L` M16, `-0.7 us/L` M8):
     *   - **P1_Fast:** Register-resident `p4_0/gu_0` (and `p4_1/gu_1` on `M=16` dual-branch CTAs),
     *     `SLC` (`aux=2`) `prev_write_residual` load & `trunk_out` store, eliminating `640` LDS reloads
     *     and overlapping cold `branch_gain` loads with `partial10` + `squareSum` (`-1.92 us/L` M16).
     *   - **P3a_Fast:** Packs `2` width-32 blocks per 64-lane wave (`wave == 0` for `kM == 8`,
     *     `wave < 2` for `kM == 16`, 100% lane utilization) while `waves 1..15` / `2..15` preload
     *     `lds_p3sc` in a single unrolled shot (`<= 880 < 896` threads, `-1.60 us/L` M16).
     *   - Drops unused general/fallback/P3c paths on canonical `Compact16` kernels, shrinking `.text`
     *     for better L1I residency while preserving full injection coverage (`FP32`, `Q8_0`, fallback).
     */
    template <int kM, bool DeferFP32Inj = false, int kP3bAux = 0, bool WriteMixedHalf2 = false>
    __device__ __forceinline__ void executeGDNQSAPrefix1024Fast(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        float *lds_buf,
        unsigned &barrier_phase) noexcept
    {
        static_assert(kM == 8 || kM == 16, "executeGDNQSAPrefix1024Fast supports kM in {8, 16}");
        using U2 = std::uint32_t __attribute__((ext_vector_type(2)));
        using U4 = std::uint32_t __attribute__((ext_vector_type(4)));
        using U8 = std::uint32_t __attribute__((ext_vector_type(8)));
        using U16 = std::uint32_t __attribute__((ext_vector_type(16)));
        using SmemU2 = const U2 __attribute__((address_space(4))) *;
        using SmemU8 = const U8 __attribute__((address_space(4))) *;
        using SmemU16 = const U16 __attribute__((address_space(4))) *;

        constexpr int kGrid = 56;
        constexpr std::uint32_t kP2MetaOff = (kM == 8) ? 10240u : 20480u;
        constexpr std::uint32_t kP2ScOff = (kM == 8) ? 12288u : 23040u;
        constexpr std::uint32_t kInjLdsOff = 26880u;
        constexpr std::uint32_t kP3OutOff = (kM == 8) ? 6144u : 12288u;
        constexpr std::uint32_t kP3ScOff = (kM == 8) ? 12288u : 24576u;
        constexpr std::uint32_t kLdsBytes = static_cast<std::uint32_t>(kPrefix1024LdsFloats) * sizeof(float);
        static_assert(kP2ScOff + 20u * 48u * 4u <= kLdsBytes, "lds_p2sc exceeds LDS");
        static_assert(kP3ScOff + 40u * 24u * 4u <= kLdsBytes, "lds_p3sc exceeds LDS");
        static_assert(DeferFP32Inj || (kInjLdsOff + 2u * 260u * sizeof(float) <= kLdsBytes), "lds_inj exceeds LDS");

        live = __builtin_amdgcn_readfirstlane(live);
        const int h_dim = __builtin_amdgcn_readfirstlane(hc.hidden);
        const bool is_2048 = (__builtin_amdgcn_readfirstlane((h_dim == 2048) ? 1 : 0) != 0);
        const int h_quads = h_dim >> 2;
        const int r_dim = h_dim >> 3;
        const int h4_dim = h_dim << 2;
        const int h4_blks = h_dim >> 3;
        const int h4_u4 = h_dim >> 2;
        const int bpp_down = h_dim >> 7;
        const int total_pc = r_dim << 4;
        const int r_blks = is_2048 ? 8 : 10;
        const std::size_t h_u = static_cast<std::size_t>(h_dim);
        const std::size_t h4_u = static_cast<std::size_t>(h4_dim);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
        auto *lds_p2sc = reinterpret_cast<std::uint16_t *>(lds_raw + kP2ScOff);
        auto *lds_p3sc = reinterpret_cast<std::uint16_t *>(lds_raw + kP3ScOff);

        const int pc0 = __builtin_amdgcn_readfirstlane((bid * total_pc) / kGrid);
        const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * total_pc) / kGrid);
        const int pc_cnt = pc1 - pc0;
        const int pc0_ev = pc0 & ~1;
        const int n_pairs = ((pc1 + 1) >> 1) - (pc0_ev >> 1);
        const int tot_p2p = n_pairs * bpp_down;
        const int p2_rec = is_2048 ? 1772 : ((n_pairs == 46) ? 1425 : 1395);
        const int total_branches = live << 2;
        const bool has_two = (kM == 16) &&
            (__builtin_amdgcn_readfirstlane((bid + kGrid < total_branches) ? 1 : 0) != 0);
        const bool do_norm = (__builtin_amdgcn_readfirstlane((bid < total_branches) ? 1 : 0) != 0);

        // =====================================================================
        // Phase 1: Register-Resident SLC P1_Fast || Concurrent HC_Down Scale Preload
        // =====================================================================
        {
            auto loadQuadSlc = [&](int bi, int q, float *lv, float4 &p4_out) __attribute__((always_inline)) {
                const std::size_t base = static_cast<std::size_t>(bi) * h_u;
                float4 p4{};
                if (__builtin_amdgcn_readfirstlane(hc.has_previous_write ? 1 : 0) != 0)
                {
                    const auto r_rv = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.prev_write_residual + base));
                    const uint4 rvu = fast_cb::loadBufSlc4(r_rv, static_cast<std::uint32_t>(q << 4));
                    const uint4 bvu = fast_cb::loadG4<false>(
                        fast_cb::uniformPtr(hc.prev_write_block + static_cast<std::size_t>(bi >> 2) * h_u) + (q << 2));
                    const float gate = qwen4exp::branch_norm_native::residualGate(
                        __uint_as_float(__builtin_amdgcn_readfirstlane(fast_cb::loadG32<false>(hc.prev_write_gates + bi))));
                    p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                    p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                    p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                    p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                    const auto rt = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.trunk_out + base));
                    const U4 pv{__float_as_uint(p4.x), __float_as_uint(p4.y),
                                __float_as_uint(p4.z), __float_as_uint(p4.w)};
                    __builtin_amdgcn_raw_buffer_store_b128(pv, rt, static_cast<std::uint32_t>(q << 4), 0u, 2);
                }
                else
                {
                    const uint4 svu = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.trunk_out + base) + (q << 2));
                    p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                     __uint_as_float(svu.z), __uint_as_float(svu.w));
                }
                reinterpret_cast<float4 *>(lv)[q] = p4;
                p4_out = p4;
            };
            auto partial10 = [&](const float *lv, int t256) __attribute__((always_inline)) {
                float v0 = lv[t256 + 0 * 256], v1 = lv[t256 + 1 * 256];
                float v2 = lv[t256 + 2 * 256], v3 = lv[t256 + 3 * 256];
                float v4 = lv[t256 + 4 * 256], v5 = lv[t256 + 5 * 256];
                float v6 = lv[t256 + 6 * 256], v7 = lv[t256 + 7 * 256];
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3),
                                  "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                float p = 0.0f;
                p = fmaf(v0, v0, p); p = fmaf(v1, v1, p); p = fmaf(v2, v2, p); p = fmaf(v3, v3, p);
                p = fmaf(v4, v4, p); p = fmaf(v5, v5, p); p = fmaf(v6, v6, p); p = fmaf(v7, v7, p);
                if (!is_2048)
                {
                    float v8 = lv[t256 + 8 * 256], v9 = lv[t256 + 9 * 256];
                    p = fmaf(v8, v8, p); p = fmaf(v9, v9, p);
                }
                return p;
            };
            auto storeQuadReg = [&](int bi, int q, const float4 &p4, const uint4 &gu, float inv) __attribute__((always_inline)) {
                const std::size_t base = static_cast<std::size_t>(bi) * h_u;
                const float4 n4{
                    qwen4exp::branch_norm_native::normalizedElement(p4.x, inv, __uint_as_float(gu.x)),
                    qwen4exp::branch_norm_native::normalizedElement(p4.y, inv, __uint_as_float(gu.y)),
                    qwen4exp::branch_norm_native::normalizedElement(p4.z, inv, __uint_as_float(gu.z)),
                    qwen4exp::branch_norm_native::normalizedElement(p4.w, inv, __uint_as_float(gu.w))};
                reinterpret_cast<float4 *>(hc.normalized_out + base)[q] = n4;
                quantizeQuad8LaneNoSumExact(
                    n4, sc.normQ8() + base + static_cast<std::size_t>(q << 2),
                    sc.normMeta(), (base >> 5) + static_cast<std::size_t>(q >> 3), q & 7);
            };

            if (do_norm)
            {
                const int half = has_two ? __builtin_amdgcn_readfirstlane(tid >> 9) : 0;
                const int t_sub = has_two ? (tid & 511) : tid;
                const int bi = bid + half * kGrid;
                float *lv = lds_buf + ((kM == 8) ? 256 : (512 + half * 2560));
                const float *bg = fast_cb::uniformPtr(hc.norm_gain + static_cast<std::size_t>(bi & 3) * h_u);
                float4 p4_0{}, p4_1{};
                uint4 gu_0{}, gu_1{};
                std::uint32_t sc_v[3]{};
                int sc_o[3]{-1, -1, -1};
                if (t_sub < h_quads)
                {
                    loadQuadSlc(bi, t_sub, lv, p4_0);
                    if constexpr (kM == 16)
                    {
                        if (has_two && !is_2048 && t_sub < 128)
                            loadQuadSlc(bi, t_sub + 512, lv, p4_1);
                    }
                    gu_0 = fast_cb::loadG4<false>(bg + (t_sub << 2));
                    if constexpr (kM == 16)
                    {
                        if (has_two && !is_2048 && t_sub < 128)
                            gu_1 = fast_cb::loadG4<false>(bg + ((t_sub + 512) << 2));
                    }
                }
                else if (!has_two)
                {
                    const auto r_dws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                    const int ti = tid - h_quads;
                    const int preload_step = 1024 - h_quads;
#pragma unroll
                    for (int k = 0; k < 3; ++k)
                    {
                        const int idx = ti + k * preload_step;
                        if (idx < tot_p2p)
                        {
                            int jj = (idx * p2_rec) >> 16;
                            int pp = idx - jj * n_pairs;
                            if (pp < 0) { --jj; pp += n_pairs; }
                            const int pc = pc0_ev + (pp << 1);
                            const int part = is_2048 ? (pc >> 8) : (((pc >> 5) * 6554) >> 16);
                            const int col = pc - part * r_dim;
                            sc_v[k] = fast_cb::loadBufSlc32(
                                r_dws, (static_cast<std::uint32_t>(part * bpp_down + jj) * static_cast<std::uint32_t>(r_dim) +
                                        static_cast<std::uint32_t>(col)) << 1u);
                            sc_o[k] = jj * 48 + pp;
                        }
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (!has_two && tid >= h_quads)
                {
                    auto *sc32 = reinterpret_cast<std::uint32_t *>(lds_p2sc);
#pragma unroll
                    for (int k = 0; k < 3; ++k)
                        if (sc_o[k] >= 0) sc32[sc_o[k]] = sc_v[k];
                }
                if (t_sub < 256)
                    lds_buf[half * 256 + t_sub] = partial10(lv, t_sub);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (wave == 0 || (has_two && wave == 8))
                {
                    float *rb = lds_buf + half * 256;
                    float v = __fadd_rn(__fadd_rn(rb[lane], rb[lane + 128]),
                                        __fadd_rn(rb[lane + 64], rb[lane + 192]));
#pragma unroll
                    for (unsigned str = 32u; str > 0u; str >>= 1u)
                    {
                        const float pr = __shfl_down(v, str, 64);
                        if (static_cast<unsigned>(lane) < str)
                            v = __fadd_rn(v, pr);
                    }
                    if (lane == 0)
                        rb[0] = v;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (t_sub < h_quads)
                {
                    const float inv = qwen4exp::branch_norm_native::normalizationInverse(
                        lds_buf[half * 256], h_dim, hc.hc_eps);
                    storeQuadReg(bi, t_sub, p4_0, gu_0, inv);
                    if constexpr (kM == 16)
                    {
                        if (has_two && !is_2048 && t_sub < 128)
                            storeQuadReg(bi, t_sub + 512, p4_1, gu_1, inv);
                    }
                }
            }
            else
            {
                if (tid < tot_p2p)
                {
                    const auto r_dws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                    int jj = (tid * p2_rec) >> 16;
                    int pp = tid - jj * n_pairs;
                    if (pp < 0) { --jj; pp += n_pairs; }
                    const int pc = pc0_ev + (pp << 1);
                    const int part = is_2048 ? (pc >> 8) : (((pc >> 5) * 6554) >> 16);
                    const int col = pc - part * r_dim;
                    reinterpret_cast<std::uint32_t *>(lds_p2sc)[jj * 48 + pp] =
                        fast_cb::loadBufSlc32(
                            r_dws, (static_cast<std::uint32_t>(part * bpp_down + jj) * static_cast<std::uint32_t>(r_dim) +
                                    static_cast<std::uint32_t>(col)) << 1u);
                }
            }
            if constexpr (!DeferFP32Inj)
            {
                if (tid == 0)
                {
                    auto *li0 = reinterpret_cast<std::uint32_t *>(lds_raw + kInjLdsOff);
                    li0[128] = 0u; li0[256] = 0u;
                    li0[260 + 128] = 0u; li0[260 + 256] = 0u;
                }
            }
            const bool drain_p1 = (__builtin_amdgcn_readfirstlane((do_norm && (has_two || (wave < (is_2048 ? 8 : 10)))) ? 1 : 0) != 0);
            gridBarrier1024<false, true>(sc.bar, kGrid, barrier_phase, drain_p1);
        }

        // =====================================================================
        // Phase 2: Pre-Join Weight Prefetch + 12-Wave Lockstep 2L/col Pipe=4 SLC HC_Down
        //          || Concurrent FP32 / Q8_0 Injection when !DeferFP32Inj
        // =====================================================================
        {
            const int p_min = __builtin_amdgcn_readfirstlane(is_2048 ? (pc0 >> 8) : (((pc0 >> 5) * 6554) >> 16));
            const int p_max = __builtin_amdgcn_readfirstlane(is_2048 ? ((pc1 - 1) >> 8) : ((((pc1 - 1) >> 5) * 6554) >> 16));
            const int blk_base = p_min * bpp_down;
            const int blk_cnt = (p_max - p_min + 1) * bpp_down;
            const int blk_u4 = blk_cnt << 1;
            const int total_u4 = live * blk_u4;
            const int total_sc = live * blk_cnt;
            const auto *nq_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.normQ8()));
            const float2 *nm_p = fast_cb::uniformPtr(sc.normMeta());
            auto dU = [&](int i) __attribute__((always_inline)) {
                if (is_2048)
                    return i >> ((blk_cnt == 16) ? 5 : 6);
                const int r = (blk_cnt == 20) ? ((i * 1639) >> 16) : ((i * 820) >> 16);
                return (i - r * blk_u4 < 0) ? (r - 1) : r;
            };
            auto dS = [&](int i) __attribute__((always_inline)) {
                if (is_2048)
                    return i >> ((blk_cnt == 16) ? 4 : 5);
                const int r = (blk_cnt == 20) ? ((i * 3277) >> 16) : ((i * 1639) >> 16);
                return (i - r * blk_cnt < 0) ? (r - 1) : r;
            };
            uint4 sq0{}, sq1{};
            std::uint32_t ssc = 0u, ws_u = 0u;
            int jj = 0, pp = 0;
            if (tid < total_u4)
            {
                const int r = dU(tid);
                sq0 = fast_cb::loadG4<false>(nq_u4 + r * h4_u4 + (blk_base << 1) + (tid - r * blk_u4));
            }
            if constexpr (kM == 16)
            {
                if (tid + 1024 < total_u4)
                {
                    const int i2 = tid + 1024;
                    const int r = dU(i2);
                    sq1 = fast_cb::loadG4<false>(nq_u4 + r * h4_u4 + (blk_base << 1) + (i2 - r * blk_u4));
                }
            }
            if (tid < total_sc)
            {
                const int r = dS(tid);
                ssc = fast_cb::loadG32<false>(&(nm_p[r * h4_blks + blk_base + (tid - r * blk_cnt)].x));
            }
            if constexpr (kM == 16)
            {
                if (has_two && tid < tot_p2p)
                {
                    const auto r_dws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                    jj = (tid * p2_rec) >> 16;
                    pp = tid - jj * n_pairs;
                    if (pp < 0) { --jj; pp += n_pairs; }
                    const int pc = pc0_ev + (pp << 1);
                    const int part = is_2048 ? (pc >> 8) : (((pc >> 5) * 6554) >> 16);
                    const int col = pc - part * r_dim;
                    ws_u = fast_cb::loadBufSlc32(
                        r_dws, (static_cast<std::uint32_t>(part * bpp_down + jj) * static_cast<std::uint32_t>(r_dim) +
                                static_cast<std::uint32_t>(col)) << 1u);
                }
            }

            uint4 w0{}, w1{}, w2{}, w3{};
            const auto r_dwp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.payload));
            const std::uint32_t p2_blk_bytes = static_cast<std::uint32_t>(r_dim) * 32u;
            const int wc = __builtin_amdgcn_readfirstlane(wave >> 2);
            const int wr = __builtin_amdgcn_readfirstlane((live > 2) ? (wave & 3) : ((wave + wc) & 3));
            const int r0 = wr << 1;
            const int lc = lane >> 1;
            const int hp = lane & 1;
            const int pc_loc = (wc << 5) + lc;
            const bool p2_active = (wave < 12) && (r0 < live) && (pc_loc < pc_cnt);
            int pc = 0, b_off = 0;
            std::uint32_t vb = 0u;
            if (p2_active)
            {
                pc = pc0 + pc_loc;
                const int part = is_2048 ? (pc >> 8) : (((pc >> 5) * 6554) >> 16);
                const int col = pc - part * r_dim;
                b_off = (part - p_min) * bpp_down;
                vb = ((static_cast<std::uint32_t>(part * bpp_down) * static_cast<std::uint32_t>(r_dim) +
                       static_cast<std::uint32_t>(col)) << 5u) |
                     (static_cast<std::uint32_t>(hp) << 4u);
                const U4 v0 = __builtin_amdgcn_raw_buffer_load_b128(r_dwp, vb, 0u, 2);
                const U4 v1 = __builtin_amdgcn_raw_buffer_load_b128(r_dwp, vb, p2_blk_bytes, 2);
                w0 = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                w1 = make_uint4(v1[0], v1[1], v1[2], v1[3]);
            }
            if (tid < total_u4) reinterpret_cast<uint4 *>(lds_raw)[tid] = sq0;
            if constexpr (kM == 16)
            {
                if (tid + 1024 < total_u4) reinterpret_cast<uint4 *>(lds_raw)[tid + 1024] = sq1;
            }
            if (tid < total_sc) reinterpret_cast<float *>(lds_raw + kP2MetaOff)[tid] = __uint_as_float(ssc);
            if constexpr (kM == 16)
            {
                if (has_two && tid < tot_p2p) reinterpret_cast<std::uint32_t *>(lds_p2sc)[jj * 48 + pp] = ws_u;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            int inj_kind = 0;
            if constexpr (!DeferFP32Inj)
            {
                if (hc.injection_out != nullptr && hc.injection.n > 0)
                {
                    inj_kind = -1;
                    if (((static_cast<std::uint32_t>(hc.injection.n) ^ 4u) |
                         (static_cast<std::uint32_t>(hc.injection.k) ^ static_cast<std::uint32_t>(h4_dim))) == 0u)
                    {
                        if (hc.injection.encoding == WeightEncoding::FP32)
                            inj_kind = 1;
                        else if constexpr (!WriteMixedHalf2)
                        {
                            if (hc.injection.encoding == WeightEncoding::NativeQuantised &&
                                hc.injection.k_partitions == 16)
                                inj_kind = 2;
                        }
                    }
                }
                inj_kind = __builtin_amdgcn_readfirstlane(inj_kind);
            }

            const auto *lq = reinterpret_cast<const int4 *>(lds_raw);
            const float *ls = reinterpret_cast<const float *>(lds_raw + kP2MetaOff);
            if (wave < 12)
            {
                if (p2_active)
                {
                    const int sc_col = pc_loc + (pc0 & 1);
                    const int r1 = (r0 + 1 < live) ? (r0 + 1) : r0;
                    const int rm_a = hp ? r1 : r0;
                    const int r2 = 8 + r0;
                    const bool has_hi = (kM == 16) && (__builtin_amdgcn_readfirstlane((r2 < live) ? 1 : 0) != 0);
                    const int r3 = (r2 + 1 < live) ? (r2 + 1) : r2;
                    const int rm_b = hp ? r3 : r2;
                    auto ld = [&](int j, uint4 &wv) __attribute__((always_inline)) {
                        const U4 v = __builtin_amdgcn_raw_buffer_load_b128(
                            r_dwp, vb, static_cast<std::uint32_t>(j) * p2_blk_bytes, 2);
                        wv = make_uint4(v[0], v[1], v[2], v[3]);
                    };
                    ld(2, w2); ld(3, w3);
                    float acc_a = 0.0f, acc_b = 0.0f;
                    auto cs = [&](int j, const uint4 &wv) __attribute__((always_inline)) {
                        const float wsf = __half2float(__ushort_as_half(lds_p2sc[j * 96 + sc_col]));
                        const int wx = static_cast<int>(wv.x), wy = static_cast<int>(wv.y);
                        const int wz = static_cast<int>(wv.z), ww = static_cast<int>(wv.w);
                        {
                            const int4 a0 = lq[((r0 * blk_cnt + b_off + j) << 1) + hp];
                            const int4 a1 = lq[((r1 * blk_cnt + b_off + j) << 1) + hp];
                            int d0 = rocm_integer_contract::signedDot4(a0.x, wx, 0);
                            int d1 = rocm_integer_contract::signedDot4(a1.x, wx, 0);
                            d0 = rocm_integer_contract::signedDot4(a0.y, wy, d0);
                            d1 = rocm_integer_contract::signedDot4(a1.y, wy, d1);
                            d0 = rocm_integer_contract::signedDot4(a0.z, wz, d0);
                            d1 = rocm_integer_contract::signedDot4(a1.z, wz, d1);
                            d0 = rocm_integer_contract::signedDot4(a0.w, ww, d0);
                            d1 = rocm_integer_contract::signedDot4(a1.w, ww, d1);
                            const int f0 = pairSumXor1Prefix(d0);
                            const int f1 = pairSumXor1Prefix(d1);
                            acc_a = device_fp32_contract::add(
                                acc_a, device_native_quantised_contract::singleScaleBlock(
                                           hp ? f1 : f0, wsf, ls[rm_a * blk_cnt + b_off + j]));
                        }
                        if constexpr (kM == 16)
                        {
                            if (has_hi)
                            {
                                const int4 a2 = lq[((r2 * blk_cnt + b_off + j) << 1) + hp];
                                const int4 a3 = lq[((r3 * blk_cnt + b_off + j) << 1) + hp];
                                int d2 = rocm_integer_contract::signedDot4(a2.x, wx, 0);
                                int d3 = rocm_integer_contract::signedDot4(a3.x, wx, 0);
                                d2 = rocm_integer_contract::signedDot4(a2.y, wy, d2);
                                d3 = rocm_integer_contract::signedDot4(a3.y, wy, d3);
                                d2 = rocm_integer_contract::signedDot4(a2.z, wz, d2);
                                d3 = rocm_integer_contract::signedDot4(a3.z, wz, d3);
                                d2 = rocm_integer_contract::signedDot4(a2.w, ww, d2);
                                d3 = rocm_integer_contract::signedDot4(a3.w, ww, d3);
                                const int f2 = pairSumXor1Prefix(d2);
                                const int f3 = pairSumXor1Prefix(d3);
                                acc_b = device_fp32_contract::add(
                                    acc_b, device_native_quantised_contract::singleScaleBlock(
                                               hp ? f3 : f2, wsf, ls[rm_b * blk_cnt + b_off + j]));
                            }
                        }
                    };
                    const int j_last = bpp_down - 4;
                    if constexpr (WriteMixedHalf2)
                    {
#pragma unroll 1
                        for (int j = 0; j < bpp_down; j += 4)
                        {
                            cs(j + 0, w0); if (j < j_last) ld(j + 4, w0);
                            cs(j + 1, w1); if (j < j_last) ld(j + 5, w1);
                            cs(j + 2, w2); if (j < j_last) ld(j + 6, w2);
                            cs(j + 3, w3); if (j < j_last) ld(j + 7, w3);
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int j = 0; j < j_last; j += 4)
                        {
                            cs(j + 0, w0); ld(j + 4, w0);
                            cs(j + 1, w1); ld(j + 5, w1);
                            cs(j + 2, w2); ld(j + 6, w2);
                            cs(j + 3, w3); ld(j + 7, w3);
                        }
                        cs(j_last + 0, w0); cs(j_last + 1, w1); cs(j_last + 2, w2); cs(j_last + 3, w3);
                    }
                    const std::size_t total_pc_u = static_cast<std::size_t>(total_pc);
                    if (r0 + hp < live)
                        sc.hcDownPartials()[static_cast<std::size_t>(rm_a) * total_pc_u + static_cast<std::size_t>(pc)] = acc_a;
                    if constexpr (kM == 16)
                    {
                        if (r2 + hp < live)
                            sc.hcDownPartials()[static_cast<std::size_t>(rm_b) * total_pc_u + static_cast<std::size_t>(pc)] = acc_b;
                    }
                }
            }
            else if constexpr (!DeferFP32Inj)
            {
                auto *lds_inj0 = reinterpret_cast<float *>(lds_raw + kInjLdsOff);
                if (inj_kind == 1)
                {
                    const int shifted_bid = (bid >= 8) ? (bid - 8) : (bid + (kGrid - 8));
                    const int w_rel = wave - 12;
                    const int team = (w_rel >= 2) ? 1 : 0;
                    const int ti = team * kGrid + shifted_bid;
                    if (ti < total_branches)
                    {
                        const auto *fw = static_cast<const float *>(hc.injection.floating_weights);
                        fp32Injection2Wave1024(
                            fast_cb::uniformPtr(hc.normalized_out + static_cast<std::size_t>(ti >> 2) * h4_u),
                            fast_cb::uniformPtr(fw + static_cast<std::size_t>(ti & 3) * h4_u),
                            hc.injection_out + ti, w_rel & 1, lane, team ? (lds_inj0 + 260) : lds_inj0, h4_dim);
                    }
                }
                else if constexpr (!WriteMixedHalf2)
                {
                if (wave == 12 && inj_kind == 2)
                {
                    const int row = (bid >= 8) ? (bid - 8) : (bid + (kGrid - 8));
                    if (row < live)
                    {
                        const int p = lane >> 2, col_i = lane & 3;
                        const int b0 = p * bpp_down;
                        const auto r_ip = fast_cb::makeSlcBufferRsrc(
                            fast_cb::uniformPtr(hc.injection.quantised.payload));
                        const auto r_is = fast_cb::makeSlcBufferRsrc(
                            fast_cb::uniformPtr(hc.injection.quantised.scales));
                        const std::int8_t *rq =
                            fast_cb::uniformPtr(sc.normQ8()) + static_cast<std::size_t>(row) * h4_u;
                        const float2 *rm =
                            fast_cb::uniformPtr(sc.normMeta()) + static_cast<std::size_t>(row) * static_cast<std::size_t>(h4_blks);
                        auto loadInj = [&](int b, uint4 &w0i, uint4 &w1i, std::uint16_t &ws_u_i)
                            __attribute__((always_inline)) {
                                const std::uint32_t lin =
                                    static_cast<std::uint32_t>(b) * 4u + static_cast<std::uint32_t>(col_i);
                                w0i = fast_cb::loadBufSlc4(r_ip, lin * 32u);
                                w1i = fast_cb::loadBufSlc4(r_ip, lin * 32u + 16u);
                                ws_u_i = fast_cb::loadBufSlc16(r_is, lin * 2u);
                            };
                        float psum = 0.0f;
                        uint4 w0A{}, w1A{}, w0B{}, w1B{};
                        std::uint16_t sA = 0u, sB = 0u;
                        loadInj(b0, w0A, w1A, sA);
#pragma unroll 1
                        for (int bi = 0; bi < bpp_down; ++bi)
                        {
                            const int b = b0 + bi;
                            if (bi + 1 < bpp_down) loadInj(b + 1, w0B, w1B, sB);
                            const int4 a0 = fast_cb::loadActInt4(rq + static_cast<std::size_t>(b) * 32u);
                            const int4 a1 = fast_cb::loadActInt4(rq + static_cast<std::size_t>(b) * 32u + 16u);
                            const float as = rm[b].x;
                            const float ws = __half2float(__ushort_as_half(sA));
                            int d = 0;
                            d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0A.x), d);
                            d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0A.y), d);
                            d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0A.z), d);
                            d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0A.w), d);
                            d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1A.x), d);
                            d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1A.y), d);
                            d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1A.z), d);
                            d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1A.w), d);
                            psum = device_fp32_contract::add(
                                psum, device_native_quantised_contract::singleScaleBlock(d, ws, as));
                            w0A = w0B; w1A = w1B; sA = sB;
                        }
                        lds_inj0[lane] = psum;
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        __builtin_amdgcn_wave_barrier();
                        if (lane < 4)
                        {
                            float tot = 0.0f;
#pragma unroll 1
                            for (int pi = 0; pi < 16; ++pi)
                                tot = device_fp32_contract::add(tot, lds_inj0[pi * 4 + lane]);
                            hc.injection_out[static_cast<std::size_t>(row) * 4u + static_cast<std::size_t>(lane)] = tot;
                        }
                    }
                }
                }
            }
            if constexpr (!DeferFP32Inj)
            {
                if (__builtin_expect(inj_kind < 0, 0))
                {
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    fallbackInjectionPrefix1024(hc, sc, live, lds_buf, tid);
                }
            }
            gridBarrier1024<false, true>(sc.bar, kGrid, barrier_phase, DeferFP32Inj ? (wave < 12) : true);
        }

        // =====================================================================
        // Phase 3a: 2-Block-Per-Wave64 P3a_Fast (wave==0 for M<=8, wave<2 for M<=16)
        //           || Single-Shot 1.000x SLC Preload of HC_Up FP16 Scales
        // =====================================================================
        const int ch0 = __builtin_amdgcn_readfirstlane((bid * h_dim) / kGrid);
        const int ch1 = __builtin_amdgcn_readfirstlane(((bid + 1) * h_dim) / kGrid);
        const int n_ch = ch1 - ch0;
        const int all_r_blks = live * r_blks;
        const std::uint32_t pr_meta_off = __builtin_amdgcn_readfirstlane(
            static_cast<std::uint32_t>((kM == 8 || live <= 8) ? 8 : 16) * static_cast<std::uint32_t>(r_blks) * 64u);
        {
            constexpr int kP3aWaves = (kM == 8) ? 1 : 2;
            if (wave < kP3aWaves)
            {
                const int half = lane >> 5;
                const int wl = lane & 31;
                const int b_idx = bid + (wave * 2 + half) * kGrid;
                if (b_idx < all_r_blks)
                {
                    int r, rem;
                    if (is_2048)
                    {
                        r = b_idx >> 3;
                        rem = b_idx & 7;
                    }
                    else
                    {
                        r = (b_idx * 6554) >> 16;
                        rem = b_idx - r * 10;
                        if (rem < 0) { --r; rem += 10; }
                    }
                    const int col = rem * 32 + wl;
                    const std::size_t off = static_cast<std::size_t>(b_idx) * 32u + static_cast<std::size_t>(wl);
                    const float *dp = fast_cb::uniformPtr(sc.hcDownPartials()) +
                                      static_cast<std::size_t>(r) * static_cast<std::size_t>(total_pc) + static_cast<std::size_t>(col);
                    float v0 = __uint_as_float(fast_cb::loadG32<false>(dp + 0 * r_dim));
                    float v1 = __uint_as_float(fast_cb::loadG32<false>(dp + 1 * r_dim));
                    float v2 = __uint_as_float(fast_cb::loadG32<false>(dp + 2 * r_dim));
                    float v3 = __uint_as_float(fast_cb::loadG32<false>(dp + 3 * r_dim));
                    float v4 = __uint_as_float(fast_cb::loadG32<false>(dp + 4 * r_dim));
                    float v5 = __uint_as_float(fast_cb::loadG32<false>(dp + 5 * r_dim));
                    float v6 = __uint_as_float(fast_cb::loadG32<false>(dp + 6 * r_dim));
                    float v7 = __uint_as_float(fast_cb::loadG32<false>(dp + 7 * r_dim));
                    float v8 = __uint_as_float(fast_cb::loadG32<false>(dp + 8 * r_dim));
                    float v9 = __uint_as_float(fast_cb::loadG32<false>(dp + 9 * r_dim));
                    float v10 = __uint_as_float(fast_cb::loadG32<false>(dp + 10 * r_dim));
                    float v11 = __uint_as_float(fast_cb::loadG32<false>(dp + 11 * r_dim));
                    float v12 = __uint_as_float(fast_cb::loadG32<false>(dp + 12 * r_dim));
                    float v13 = __uint_as_float(fast_cb::loadG32<false>(dp + 13 * r_dim));
                    float v14 = __uint_as_float(fast_cb::loadG32<false>(dp + 14 * r_dim));
                    float v15 = __uint_as_float(fast_cb::loadG32<false>(dp + 15 * r_dim));
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                    float raw = 0.0f;
                    raw = device_fp32_contract::add(raw, v0); raw = device_fp32_contract::add(raw, v1);
                    raw = device_fp32_contract::add(raw, v2); raw = device_fp32_contract::add(raw, v3);
                    raw = device_fp32_contract::add(raw, v4); raw = device_fp32_contract::add(raw, v5);
                    raw = device_fp32_contract::add(raw, v6); raw = device_fp32_contract::add(raw, v7);
                    asm volatile("" : "+v"(v8), "+v"(v9), "+v"(v10), "+v"(v11), "+v"(v12), "+v"(v13), "+v"(v14), "+v"(v15));
                    raw = device_fp32_contract::add(raw, v8); raw = device_fp32_contract::add(raw, v9);
                    raw = device_fp32_contract::add(raw, v10); raw = device_fp32_contract::add(raw, v11);
                    raw = device_fp32_contract::add(raw, v12); raw = device_fp32_contract::add(raw, v13);
                    raw = device_fp32_contract::add(raw, v14); raw = device_fp32_contract::add(raw, v15);
                    if (hc.raw_down_out) hc.raw_down_out[off] = raw;
                    const float scaled = raw * 0.25f;
                    const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                    if (__builtin_expect(!isfinite(val), 0)) __builtin_trap();
                    if (hc.activated_down_out) hc.activated_down_out[off] = val;
                    std::int8_t *pr_b = sc.normQ8();
                    quantizeTwoTermInterleaved64B(
                        val, pr_b, reinterpret_cast<float2 *>(pr_b + pr_meta_off), b_idx, wl);
                }
            }
            else
            {
                const int ch0_ev = ch0 & ~1;
                const int ch_pairs = ((ch1 + 1) >> 1) - (ch0_ev >> 1);
                const int ch_rec = is_2048
                    ? ((ch_pairs == 18) ? 3641 : 3450)
                    : ((ch_pairs == 23) ? 2850 : 2731);
                const auto r_uws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_up.quantised.scales));
                const int tot_p = (is_2048 ? 32 : 40) * ch_pairs;
                const std::uint32_t h4_u32 = static_cast<std::uint32_t>(h4_dim);
                constexpr int kT0 = kP3aWaves << 6;
                constexpr int kTStride = 1024 - kT0;
                for (int idx = tid - kT0; idx < tot_p; idx += kTStride)
                {
                    int tb = (idx * ch_rec) >> 16;
                    int pp_u = idx - tb * ch_pairs;
                    if (pp_u < 0) { --tb; pp_u += ch_pairs; }
                    reinterpret_cast<std::uint32_t *>(lds_p3sc)[tb * 24 + pp_u] =
                        fast_cb::loadBufSlc32(
                            r_uws, (static_cast<std::uint32_t>(tb >> 2) * h4_u32 +
                                    static_cast<std::uint32_t>((tb & 3) * h_dim + ch0_ev + (pp_u << 1))) << 1u);
                }
            }
            const bool drain_p3a = (wave < kP3aWaves) && (bid + (wave * 2) * kGrid < all_r_blks);
            gridBarrier1024<true, true>(sc.bar, kGrid, barrier_phase, drain_p3a);
        }

        // =====================================================================
        // Phase 3b: Zero-Staging Scalar-K$ 12-Wave Lockstep 2-Row `do2` Pipe=2 SLC HC_Up
        //           || Idle waves 12..15 `normalized_out` LDS Preload -> ResidualRead
        // =====================================================================
        {
            auto *lnorm = reinterpret_cast<float *>(lds_raw);
            auto *lds_logits = reinterpret_cast<float *>(lds_raw + kP3OutOff);
            if (wave < 12)
            {
                const int tot_k = n_ch * 4;
                const int p3_sc_bias = ch0 & 1;
                const auto r_uwp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_up.quantised.payload));
                const int wc = __builtin_amdgcn_readfirstlane(wave >> 2);
                const int wr = __builtin_amdgcn_readfirstlane((live > 2) ? (wave & 3) : ((wave + wc) & 3));
                const int r0 = wr << 1;
                const int k_idx = (wc << 6) + lane;
                if (r0 < live && k_idx < tot_k)
                {
                    const int r1 = (r0 + 1 < live) ? (r0 + 1) : r0;
                    const bool has_r1 = (__builtin_amdgcn_readfirstlane((r0 + 1 < live) ? 1 : 0) != 0);
                    const int r2 = 8 + r0;
                    const bool has_hi = (kM == 16) && (__builtin_amdgcn_readfirstlane((r2 < live) ? 1 : 0) != 0);
                    const int r3 = (r2 + 1 < live) ? (r2 + 1) : r2;
                    const bool has_r3 = (kM == 16) && (__builtin_amdgcn_readfirstlane((r2 + 1 < live) ? 1 : 0) != 0);
                    int br = 0, c = k_idx;
                    if (c >= n_ch) { c -= n_ch; ++br; }
                    if (c >= n_ch) { c -= n_ch; ++br; }
                    if (c >= n_ch) { c -= n_ch; ++br; }
                    const std::uint32_t v0 = static_cast<std::uint32_t>(br * h_dim + ch0 + c) << 5u;
                    const std::uint32_t v1 = v0 | 16u;
                    const std::uint16_t *sc_b = lds_p3sc + br * 48 + c + p3_sc_bias;
                    const auto *s_pr = toPrefixSmemPtr(sc.normQ8());
                    const auto *s_m = s_pr + pr_meta_off;
                    const std::uint32_t row_pr_b = static_cast<std::uint32_t>(r_blks) * 64u;
                    const std::uint32_t row_m_b = static_cast<std::uint32_t>(r_blks) * 8u;
                    const std::uint32_t pb0 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(r0) * row_pr_b);
                    const std::uint32_t mb0 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(r0) * row_m_b);
                    const std::uint32_t pb1 = __builtin_amdgcn_readfirstlane(pb0 + (has_r1 ? row_pr_b : 0u));
                    const std::uint32_t mb1 = __builtin_amdgcn_readfirstlane(mb0 + (has_r1 ? row_m_b : 0u));
                    const std::uint32_t p3_blk_bytes = static_cast<std::uint32_t>(h4_dim) * 32u;
                    auto ld = [&](std::uint32_t bk, uint4 &w0, uint4 &w1) __attribute__((always_inline)) {
                        const std::uint32_t so = __builtin_amdgcn_readfirstlane(bk * p3_blk_bytes);
                        const U4 x0 = __builtin_amdgcn_raw_buffer_load_b128(r_uwp, v0, so, kP3bAux);
                        const U4 x1 = __builtin_amdgcn_raw_buffer_load_b128(r_uwp, v1, so, kP3bAux);
                        w0 = make_uint4(x0[0], x0[1], x0[2], x0[3]);
                        w1 = make_uint4(x1[0], x1[1], x1[2], x1[3]);
                    };
                    float sp0 = 0.0f, sr0 = 0.0f, sp1 = 0.0f, sr1 = 0.0f;
                    float sp2 = 0.0f, sr2 = 0.0f, sp3 = 0.0f, sr3 = 0.0f;
                    auto do2 = [&](std::uint32_t oa, std::uint32_t ob,
                                   std::uint32_t ma, std::uint32_t mb,
                                   float wsf, const uint4 &w0, const uint4 &w1,
                                   float &spa, float &sra, float &spb, float &srb) __attribute__((always_inline)) {
                        const U16 pa = *reinterpret_cast<SmemU16>(s_pr + oa);
                        const U16 pb = *reinterpret_cast<SmemU16>(s_pr + ob);
                        const U2 msa = *reinterpret_cast<SmemU2>(s_m + ma);
                        const U2 msb = *reinterpret_cast<SmemU2>(s_m + mb);
                        int da = prefixSignedDot4SV(pa[0], w0.x, 0), db = prefixSignedDot4SV(pb[0], w0.x, 0);
                        int ea = prefixSignedDot4SV(pa[8], w0.x, 0), eb = prefixSignedDot4SV(pb[8], w0.x, 0);
                        da = prefixSignedDot4SV(pa[1], w0.y, da); db = prefixSignedDot4SV(pb[1], w0.y, db);
                        ea = prefixSignedDot4SV(pa[9], w0.y, ea); eb = prefixSignedDot4SV(pb[9], w0.y, eb);
                        da = prefixSignedDot4SV(pa[2], w0.z, da); db = prefixSignedDot4SV(pb[2], w0.z, db);
                        ea = prefixSignedDot4SV(pa[10], w0.z, ea); eb = prefixSignedDot4SV(pb[10], w0.z, eb);
                        da = prefixSignedDot4SV(pa[3], w0.w, da); db = prefixSignedDot4SV(pb[3], w0.w, db);
                        ea = prefixSignedDot4SV(pa[11], w0.w, ea); eb = prefixSignedDot4SV(pb[11], w0.w, eb);
                        da = prefixSignedDot4SV(pa[4], w1.x, da); db = prefixSignedDot4SV(pb[4], w1.x, db);
                        ea = prefixSignedDot4SV(pa[12], w1.x, ea); eb = prefixSignedDot4SV(pb[12], w1.x, eb);
                        da = prefixSignedDot4SV(pa[5], w1.y, da); db = prefixSignedDot4SV(pb[5], w1.y, db);
                        ea = prefixSignedDot4SV(pa[13], w1.y, ea); eb = prefixSignedDot4SV(pb[13], w1.y, eb);
                        da = prefixSignedDot4SV(pa[6], w1.z, da); db = prefixSignedDot4SV(pb[6], w1.z, db);
                        ea = prefixSignedDot4SV(pa[14], w1.z, ea); eb = prefixSignedDot4SV(pb[14], w1.z, eb);
                        da = prefixSignedDot4SV(pa[7], w1.w, da); db = prefixSignedDot4SV(pb[7], w1.w, db);
                        ea = prefixSignedDot4SV(pa[15], w1.w, ea); eb = prefixSignedDot4SV(pb[15], w1.w, eb);
                        spa = device_fp32_contract::add(
                            spa, device_native_quantised_contract::singleScaleBlock(da, wsf, __uint_as_float(msa[0])));
                        spb = device_fp32_contract::add(
                            spb, device_native_quantised_contract::singleScaleBlock(db, wsf, __uint_as_float(msb[0])));
                        sra = device_fp32_contract::add(
                            sra, device_native_quantised_contract::singleScaleBlock(ea, wsf, __uint_as_float(msa[1])));
                        srb = device_fp32_contract::add(
                            srb, device_native_quantised_contract::singleScaleBlock(eb, wsf, __uint_as_float(msb[1])));
                    };
                    auto cs = [&](std::uint32_t bk, const uint4 &w0, const uint4 &w1) __attribute__((always_inline)) {
                        const float wsf = __half2float(__ushort_as_half(sc_b[bk * 192u]));
                        const std::uint32_t bo = __builtin_amdgcn_readfirstlane(bk << 6u);
                        const std::uint32_t mo = __builtin_amdgcn_readfirstlane(bk << 3u);
                        do2(__builtin_amdgcn_readfirstlane(pb0 + bo),
                            __builtin_amdgcn_readfirstlane(pb1 + bo),
                            __builtin_amdgcn_readfirstlane(mb0 + mo),
                            __builtin_amdgcn_readfirstlane(mb1 + mo),
                            wsf, w0, w1, sp0, sr0, sp1, sr1);
                        if constexpr (kM == 16)
                        {
                            if (has_hi)
                            {
                                const std::uint32_t pa_hi = __builtin_amdgcn_readfirstlane(pb0 + 8u * row_pr_b + bo);
                                const std::uint32_t ma_hi = __builtin_amdgcn_readfirstlane(mb0 + 8u * row_m_b + mo);
                                do2(pa_hi,
                                    __builtin_amdgcn_readfirstlane(pa_hi + (has_r3 ? row_pr_b : 0u)),
                                    ma_hi,
                                    __builtin_amdgcn_readfirstlane(ma_hi + (has_r3 ? row_m_b : 0u)),
                                    wsf, w0, w1, sp2, sr2, sp3, sr3);
                            }
                        }
                    };
                    uint4 wA0{}, wA1{}, wB0{}, wB1{};
                    ld(0u, wA0, wA1);
                    ld(1u, wB0, wB1);
                    const std::uint32_t r_blks_u = static_cast<std::uint32_t>(r_blks);
                    const std::uint32_t b_last = r_blks_u - 2u;
                    if constexpr (WriteMixedHalf2)
                    {
#pragma unroll 1
                        for (std::uint32_t b = 0u; b < r_blks_u; b += 2u)
                        {
                            cs(b, wA0, wA1);
                            if (b < b_last) ld(b + 2u, wA0, wA1);
                            cs(b + 1u, wB0, wB1);
                            if (b < b_last) ld(b + 3u, wB0, wB1);
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (std::uint32_t b = 0u; b < b_last; b += 2u)
                        {
                            cs(b, wA0, wA1); ld(b + 2u, wA0, wA1);
                            cs(b + 1u, wB0, wB1); ld(b + 3u, wB0, wB1);
                        }
                        cs(b_last, wA0, wA1); cs(b_last + 1u, wB0, wB1);
                    }
                    auto storeLogit = [&](int row, float v) __attribute__((always_inline)) {
                        if (__builtin_amdgcn_readfirstlane(hc.read_logits_out != nullptr ? 1 : 0) != 0)
                            hc.read_logits_out[static_cast<std::size_t>(row) * h4_u + static_cast<std::size_t>(br * h_dim + ch0 + c)] = v;
                        lds_logits[(row * 4 + br) * 48 + c] = v;
                    };
                    storeLogit(r0, device_fp32_contract::add(sp0, sr0));
                    if (has_r1) storeLogit(r1, device_fp32_contract::add(sp1, sr1));
                    if constexpr (kM == 16)
                    {
                        if (has_hi)
                        {
                            storeLogit(r2, device_fp32_contract::add(sp2, sr2));
                            if (has_r3) storeLogit(r3, device_fp32_contract::add(sp3, sr3));
                        }
                    }
                }
            }
            else
            {
                const int iw = wave - 12;
                if (lane < n_ch)
                {
                    const float *nb = fast_cb::uniformPtr(hc.normalized_out) + static_cast<std::size_t>(ch0 + lane);
                    constexpr int kNormSteps = (kM == 8) ? 2 : 4;
#pragma unroll 1
                    for (int k = 0; k < kNormSteps; ++k)
                    {
                        const int rr = iw + (k << 2);
                        if (rr < live)
                        {
                            const float *nr = nb + static_cast<std::size_t>(rr) * h4_u;
                            const std::uint32_t x0 = fast_cb::loadG32<false>(nr);
                            const std::uint32_t x1 = fast_cb::loadG32<false>(nr + h_u);
                            const std::uint32_t x2 = fast_cb::loadG32<false>(nr + 2u * h_u);
                            const std::uint32_t x3 = fast_cb::loadG32<false>(nr + 3u * h_u);
                            lnorm[(rr * 4 + 0) * 48 + lane] = __uint_as_float(x0);
                            lnorm[(rr * 4 + 1) * 48 + lane] = __uint_as_float(x1);
                            lnorm[(rr * 4 + 2) * 48 + lane] = __uint_as_float(x2);
                            lnorm[(rr * 4 + 3) * 48 + lane] = __uint_as_float(x3);
                        }
                    }
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (wave < live && lane < n_ch)
            {
                float m = 0.0f;
                m = appendReadBranch0ULP(m, lds_logits[(wave * 4 + 0) * 48 + lane], lnorm[(wave * 4 + 0) * 48 + lane]);
                m = appendReadBranch0ULP(m, lds_logits[(wave * 4 + 1) * 48 + lane], lnorm[(wave * 4 + 1) * 48 + lane]);
                m = appendReadBranch0ULP(m, lds_logits[(wave * 4 + 2) * 48 + lane], lnorm[(wave * 4 + 2) * 48 + lane]);
                m = appendReadBranch0ULP(m, lds_logits[(wave * 4 + 3) * 48 + lane], lnorm[(wave * 4 + 3) * 48 + lane]);
                const float mv = m * 0.25f;
                const std::size_t mix_off = static_cast<std::size_t>(wave) * h_u + static_cast<std::size_t>(ch0 + lane);
                hc.mixed_out[mix_off] = mv;
                if constexpr (WriteMixedHalf2)
                    reinterpret_cast<__half *>(sc.mixedHalf2())[mix_off] = __float2half_rn(mv);
            }
            gridBarrier1024<false, true>(sc.bar, kGrid, barrier_phase, wave < live);
        }
    }

#endif // defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
#endif // defined(__HIPCC__)
} // namespace llaminar2::rocm::grouped_verifier
