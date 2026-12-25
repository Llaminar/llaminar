/**
 * @file ROCmGroupedVerifierHCFFNScalarDown.hip.inc
 * @brief P6 Direct-Down projection helpers (`tryDirectDownScalarK2560`,
 *        `directDownProj256Fast`, `fallbackDownProjRow1024`, `claimNextTile1024`)
 *        factored out of `ROCmGroupedVerifierHCFFN1024Common.hip.inc` for TU hygiene
 *        (`<= 7,000 L` ceiling), including zero-LDS Wave64 Scalar-K$ `r_count == 1`
 *        5-in-flight bursts for `Q5_K`, `Q5_0`, `Q2_0`, and `Q8_0` (`0-ULP`,
 *        `0B` spills on `gfx906`/`gfx1100`).
 */
#pragma once

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    /**
     * @brief Shared GFX9 zero-LDS Scalar-K$ Direct-Down fast path (`N == 2560, bpr == 5`):
     *        - `Q5_1 (7, is_sb == 0)` & `Q5_K SB (7, is_sb != 0)`: unified `Pipe = 3` (`0` LDS, `0` wave_barrier!)
     *        - `Q2_0 (26)` w/ `1 KB` `lds_q2_lut[256]`: unified `Pipe = 3`
     *        - `IQ4_NL (4)`: unified `Pipe = 3` (`v_bfi_b32`/`v_perm_b32` nibble-LUT decode)
     *        - `Q6_K SB (8, is_sb != 0)`: unified `Pipe = 2` (`decodeQ6Word`)
     *        - `Q8_0 (19)`: `c == 1` (`Pipe = 3`) & `c >= 2` (`Pipe = 2`)
     */
    template <int FixedCB, bool NT, int RMax, typename StoreFn>
    __device__ __forceinline__ bool tryDirectDownScalarK2560(
        const fast_cb::UniformMatrixPlanes &up,
        int col,
        int N,
        int bpr,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *x_q8,
        const float2 *x_meta,
        StoreFn &&store_fn,
        const std::uint32_t *lds_q2_lut = nullptr,
        int bpp = 1,
        std::uint8_t *wave_lds = nullptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr bool kSupports2048Down = (FixedCB == 7 || FixedCB == 8 || FixedCB == 19);
        const bool ok_2560 = (bpr == 5 && N == 2560 && bpp == 1);
        const bool ok_2048 = kSupports2048Down && (N == 2048) &&
                             ((bpr == 4 && bpp == 1) ||
                              (bpr == 16 && up.sb_phase == 0u &&
                               (bpp == 1 || (bpp == 2 && (wave_lds != nullptr || (r_count == 1 && FixedCB != 8))))));
        if (col < N && __builtin_expect(ok_2560 || ok_2048, 1))
        {
            const bool is_bpp2 = (__builtin_amdgcn_readfirstlane((bpp == 2) ? 1 : 0) != 0);
            using LdsF32 = float __attribute__((address_space(3))) *;
            const LdsF32 lds_pacc = (LdsF32)wave_lds;
            auto accBpp = [&](int r, int b, float &acc_r, float blk_v) __attribute__((always_inline)) {
                if (__builtin_expect(!is_bpp2, 1))
                {
                    acc_r = device_fp32_contract::add(acc_r, blk_v);
                }
                else
                {
                    const int idx = (r << 6) | (static_cast<int>(threadIdx.x) & 63);
                    if ((b & 1) == 0)
                        lds_pacc[idx] = device_fp32_contract::add(0.0f, blk_v);
                    else
                        acc_r = device_fp32_contract::add(
                            acc_r, device_fp32_contract::add(lds_pacc[idx], blk_v));
                }
            };
            using U8 = std::uint32_t __attribute__((ext_vector_type(8)));
            using U2 = std::uint32_t __attribute__((ext_vector_type(2)));
            using SmemU8 = const U8 __attribute__((address_space(4))) *;
            using SmemU2 = const U2 __attribute__((address_space(4))) *;
            const auto *s_q8_g = toPrefixSmemPtr(x_q8);
            const auto *s_mt_g = toPrefixSmemPtr(x_meta);
            const std::uint32_t cu = static_cast<std::uint32_t>(col);
            const std::uint32_t nu = static_cast<std::uint32_t>(N);
            const std::uint32_t row_q8_u = static_cast<std::uint32_t>(bpr) * 32u;
            const std::uint32_t row_mt_u = static_cast<std::uint32_t>(bpr) * 8u;
            if constexpr (FixedCB == 7)
            {
                const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
                const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
                const std::uint32_t p_base = cu * 20u;
                const std::uint32_t p_step = nu * 20u;
                float acc[RMax]{};
                if (up.is_sb == 0u)
                {
                    if (bpr != 5 || N != 2560)
                        return false;
                    const std::uint32_t sm_base = cu * 2u;
                    auto ld5pb = [&](int b, uint4 &pv, std::uint32_t &qv, std::uint16_t &sv, std::uint16_t &mv) __attribute__((always_inline)) {
                        const std::uint32_t bu = static_cast<std::uint32_t>(b);
                        const std::uint32_t poff = p_base + bu * 51200u;
                        pv = NT ? fast_cb::loadBufSlc4(r_p, poff)
                                : fast_cb::loadBufL1D4(r_p, poff);
                        qv = NT ? fast_cb::loadBufSlc32(r_p, poff + 16u)
                                : fast_cb::loadBufL1D32(r_p, poff + 16u);
                        sv = fast_cb::loadBufL1D16(r_s, sm_base + bu * 5120u);
                        mv = fast_cb::loadBufL1D16(r_m, sm_base + bu * 5120u);
                    };
                    if (__builtin_expect(r_count == 1, 1))
                    {
                        const std::uint32_t sr0 = static_cast<std::uint32_t>(src_rows[0]);
                        const auto *s_q8_0 = s_q8_g + sr0 * 160u;
                        const auto *s_mt_0 = s_mt_g + sr0 * 40u;
                        float a = 0.0f;
                        auto cs5pb1 = [&](int b, const uint4 &pv, std::uint32_t qv, std::uint16_t sv, std::uint16_t mv) __attribute__((always_inline)) {
                            const U8 xq = *reinterpret_cast<SmemU8>(s_q8_0 + static_cast<std::uint32_t>(b) * 32u);
                            const U2 xm = *reinterpret_cast<SmemU2>(s_mt_0 + static_cast<std::uint32_t>(b) * 8u);
                            const float s_lo = __half2float(__ushort_as_half(sv));
                            const float s_mn = __half2float(__ushort_as_half(mv));
                            int dv = prefixSignedDot4SV(xq[0], (pv.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 0) & 0xFu), 0);
                            dv = prefixSignedDot4SV(xq[1], (pv.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 4) & 0xFu), dv);
                            dv = prefixSignedDot4SV(xq[2], (pv.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 8) & 0xFu), dv);
                            dv = prefixSignedDot4SV(xq[3], (pv.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 12) & 0xFu), dv);
                            dv = prefixSignedDot4SV(xq[4], ((pv.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 16) & 0xFu), dv);
                            dv = prefixSignedDot4SV(xq[5], ((pv.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 20) & 0xFu), dv);
                            dv = prefixSignedDot4SV(xq[6], ((pv.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 24) & 0xFu), dv);
                            dv = prefixSignedDot4SV(xq[7], ((pv.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 28) & 0xFu), dv);
                            const float mtx = __uint_as_float(xm[0]);
                            const float mty = __uint_as_float(xm[1]);
                            a = device_fp32_contract::add(
                                a, device_native_quantised_contract::accumulate(
                                       device_native_quantised_contract::singleScaleBlock(dv, s_lo, mtx),
                                       device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mty), s_mn, mtx)));
                        };
                        uint4 p0{}, p1{}, p2{};
                        std::uint32_t q0 = 0u, q1 = 0u, q2 = 0u;
                        std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u, m0 = 0u, m1 = 0u, m2 = 0u;
                        ld5pb(0, p0, q0, s0, m0); ld5pb(1, p1, q1, s1, m1); ld5pb(2, p2, q2, s2, m2);
                        cs5pb1(0, p0, q0, s0, m0); ld5pb(3, p0, q0, s0, m0);
                        cs5pb1(1, p1, q1, s1, m1); ld5pb(4, p1, q1, s1, m1);
                        cs5pb1(2, p2, q2, s2, m2);
                        cs5pb1(3, p0, q0, s0, m0);
                        cs5pb1(4, p1, q1, s1, m1);
                        store_fn(0, col, a);
                        return true;
                    }
                    auto cs5pb = [&](int b, const uint4 &pv, std::uint32_t qv, std::uint16_t sv, std::uint16_t mv) __attribute__((always_inline)) {
                        const float s_lo = __half2float(__ushort_as_half(sv));
                        const float s_mn = __half2float(__ushort_as_half(mv));
                        const std::uint32_t u0 = (pv.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 0) & 0xFu);
                        const std::uint32_t u1 = (pv.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 4) & 0xFu);
                        const std::uint32_t u2 = (pv.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 8) & 0xFu);
                        const std::uint32_t u3 = (pv.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 12) & 0xFu);
                        const std::uint32_t u4 = ((pv.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 16) & 0xFu);
                        const std::uint32_t u5 = ((pv.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 20) & 0xFu);
                        const std::uint32_t u6 = ((pv.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 24) & 0xFu);
                        const std::uint32_t u7 = ((pv.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 28) & 0xFu);
                        const std::uint32_t qbo = static_cast<std::uint32_t>(b) * 32u;
                        const std::uint32_t mbo = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                        for (int r = 0; r < RMax; ++r)
                        {
                            if (r < r_count)
                            {
                                const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                                const U8 xq = *reinterpret_cast<SmemU8>(s_q8_g + sr * 160u + qbo);
                                const U2 xm = *reinterpret_cast<SmemU2>(s_mt_g + sr * 40u + mbo);
                                int dv = prefixSignedDot4SV(xq[0], u0, 0);
                                dv = prefixSignedDot4SV(xq[1], u1, dv);
                                dv = prefixSignedDot4SV(xq[2], u2, dv);
                                dv = prefixSignedDot4SV(xq[3], u3, dv);
                                dv = prefixSignedDot4SV(xq[4], u4, dv);
                                dv = prefixSignedDot4SV(xq[5], u5, dv);
                                dv = prefixSignedDot4SV(xq[6], u6, dv);
                                dv = prefixSignedDot4SV(xq[7], u7, dv);
                                const float mtx = __uint_as_float(xm[0]);
                                const float mty = __uint_as_float(xm[1]);
                                accBpp(r, b, acc[r],
                                       device_native_quantised_contract::accumulate(
                                           device_native_quantised_contract::singleScaleBlock(dv, s_lo, mtx),
                                           device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mty), s_mn, mtx)));
                            }
                        }
                    };
                    uint4 p0{}, p1{};
                    std::uint32_t q0 = 0u, q1 = 0u;
                    std::uint16_t s0 = 0u, s1 = 0u, m0 = 0u, m1 = 0u;
                    ld5pb(0, p0, q0, s0, m0);
                    ld5pb(1, p1, q1, s1, m1); cs5pb(0, p0, q0, s0, m0);
                    ld5pb(2, p0, q0, s0, m0); cs5pb(1, p1, q1, s1, m1);
                    ld5pb(3, p1, q1, s1, m1); cs5pb(2, p0, q0, s0, m0);
                    ld5pb(4, p0, q0, s0, m0); cs5pb(3, p1, q1, s1, m1);
                    cs5pb(4, p0, q0, s0, m0);
                }
                else
                {
                    const std::uint32_t idx0 = up.sb_phase >> 3u;
                    const std::uint32_t idx1 = (static_cast<std::uint32_t>(bpr - 1) + up.sb_phase) >> 3u;
                    const std::uint32_t wm0 = fast_cb::loadBufL1D32(r_m, (idx0 * nu + cu) * 4u);
                    const std::uint32_t wm1 = (idx1 != idx0)
                        ? fast_cb::loadBufL1D32(r_m, (idx1 * nu + cu) * 4u)
                        : wm0;
                    const std::uint32_t sc_sh = (up.code_shift + ((cu & 1u) << 2u)) & 7u;
                    const std::uint32_t sc_step = nu * 12u;
                    const float d0 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wm0 & 0xFFFFu)));
                    const float m0 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(wm0 >> 16u)));
                    const float d1 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wm1 & 0xFFFFu)));
                    const float m1 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(wm1 >> 16u)));
                    auto ld5sb = [&](int b, uint4 &pv, std::uint32_t &qv, std::uint32_t &sv) __attribute__((always_inline)) {
                        const std::uint32_t bu = static_cast<std::uint32_t>(b);
                        const std::uint32_t poff = p_base + bu * p_step;
                        pv = NT ? fast_cb::loadBufSlc4(r_p, poff) : fast_cb::loadBufL1D4(r_p, poff);
                        qv = NT ? fast_cb::loadBufSlc32(r_p, poff + 16u) : fast_cb::loadBufL1D32(r_p, poff + 16u);
                        sv = fast_cb::loadBufL1D32(r_s, (up.code_shift + cu * 12u + bu * sc_step) >> 3u);
                    };
                    if (__builtin_expect(r_count == 1, 1))
                    {
                        const std::uint32_t sr0 = static_cast<std::uint32_t>(src_rows[0]);
                        const auto *s_q8_0 = s_q8_g + sr0 * row_q8_u;
                        const auto *s_mt_0 = s_mt_g + sr0 * row_mt_u;
                        float a = 0.0f, pacc = 0.0f;
                        auto cs5sb1 = [&](int b, const uint4 &pv, std::uint32_t qv, std::uint32_t sv) __attribute__((always_inline)) {
                            const U8 xq = *reinterpret_cast<SmemU8>(s_q8_0 + static_cast<std::uint32_t>(b) * 32u);
                            const U2 xm = *reinterpret_cast<SmemU2>(s_mt_0 + static_cast<std::uint32_t>(b) * 8u);
                            const std::uint32_t code = (sv >> sc_sh) & 0xFFFu;
                            const bool is_sb0 = (((static_cast<std::uint32_t>(b) + up.sb_phase) >> 3u) == idx0);
                            const float s_lo = __fadd_rn(__half2float(__float2half_rn((is_sb0 ? d0 : d1) * static_cast<float>(code & 63u))), 0.0f);
                            const float s_mn = __fadd_rn(__half2float(__float2half_rn((is_sb0 ? m0 : m1) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                            int dv = prefixSignedDot4SV(xq[0], (pv.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 0) & 0xFu), 0);
                            dv = prefixSignedDot4SV(xq[1], (pv.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 4) & 0xFu), dv);
                            dv = prefixSignedDot4SV(xq[2], (pv.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 8) & 0xFu), dv);
                            dv = prefixSignedDot4SV(xq[3], (pv.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 12) & 0xFu), dv);
                            dv = prefixSignedDot4SV(xq[4], ((pv.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 16) & 0xFu), dv);
                            dv = prefixSignedDot4SV(xq[5], ((pv.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 20) & 0xFu), dv);
                            dv = prefixSignedDot4SV(xq[6], ((pv.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 24) & 0xFu), dv);
                            dv = prefixSignedDot4SV(xq[7], ((pv.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 28) & 0xFu), dv);
                            const float mtx = __uint_as_float(xm[0]);
                            const float mty = __uint_as_float(xm[1]);
                            const float blk_v = device_native_quantised_contract::accumulate(
                                device_native_quantised_contract::singleScaleBlock(dv, s_lo, mtx),
                                device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mty), s_mn, mtx));
                            if (!is_bpp2)
                                a = device_fp32_contract::add(a, blk_v);
                            else if ((b & 1) == 0)
                                pacc = device_fp32_contract::add(0.0f, blk_v);
                            else
                            {
                                pacc = device_fp32_contract::add(pacc, blk_v);
                                a = device_fp32_contract::add(a, pacc);
                            }
                        };
                        uint4 p0{}, p1{}, p2{};
                        std::uint32_t q0 = 0u, q1 = 0u, q2 = 0u, s0 = 0u, s1 = 0u, s2 = 0u;
                        ld5sb(0, p0, q0, s0); ld5sb(1, p1, q1, s1); ld5sb(2, p2, q2, s2);
#pragma unroll 1
                        for (int b = 0; b < bpr; ++b)
                        {
                            cs5sb1(b, p0, q0, s0);
                            if (b + 3 < bpr) ld5sb(b + 3, p0, q0, s0);
                            const uint4 tp = p0; const std::uint32_t tq = q0, ts = s0;
                            p0 = p1; q0 = q1; s0 = s1;
                            p1 = p2; q1 = q2; s1 = s2;
                            p2 = tp; q2 = tq; s2 = ts;
                        }
                        store_fn(0, col, a);
                        return true;
                    }
                    auto cs5sb = [&](int b, const uint4 &pv, std::uint32_t qv, std::uint32_t sv) __attribute__((always_inline)) {
                        const std::uint32_t code = (sv >> sc_sh) & 0xFFFu;
                        const bool is_sb0 = (((static_cast<std::uint32_t>(b) + up.sb_phase) >> 3u) == idx0);
                        const float s_lo = __fadd_rn(__half2float(__float2half_rn((is_sb0 ? d0 : d1) * static_cast<float>(code & 63u))), 0.0f);
                        const float s_mn = __fadd_rn(__half2float(__float2half_rn((is_sb0 ? m0 : m1) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                        const std::uint32_t u0 = (pv.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 0) & 0xFu);
                        const std::uint32_t u1 = (pv.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 4) & 0xFu);
                        const std::uint32_t u2 = (pv.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 8) & 0xFu);
                        const std::uint32_t u3 = (pv.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 12) & 0xFu);
                        const std::uint32_t u4 = ((pv.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 16) & 0xFu);
                        const std::uint32_t u5 = ((pv.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 20) & 0xFu);
                        const std::uint32_t u6 = ((pv.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 24) & 0xFu);
                        const std::uint32_t u7 = ((pv.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 28) & 0xFu);
                        const std::uint32_t qbo = static_cast<std::uint32_t>(b) * 32u;
                        const std::uint32_t mbo = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                        for (int r = 0; r < RMax; ++r)
                        {
                            if (r < r_count)
                            {
                                const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                                const U8 xq = *reinterpret_cast<SmemU8>(s_q8_g + sr * row_q8_u + qbo);
                                const U2 xm = *reinterpret_cast<SmemU2>(s_mt_g + sr * row_mt_u + mbo);
                                int dv = prefixSignedDot4SV(xq[0], u0, 0);
                                dv = prefixSignedDot4SV(xq[1], u1, dv);
                                dv = prefixSignedDot4SV(xq[2], u2, dv);
                                dv = prefixSignedDot4SV(xq[3], u3, dv);
                                dv = prefixSignedDot4SV(xq[4], u4, dv);
                                dv = prefixSignedDot4SV(xq[5], u5, dv);
                                dv = prefixSignedDot4SV(xq[6], u6, dv);
                                dv = prefixSignedDot4SV(xq[7], u7, dv);
                                const float mtx = __uint_as_float(xm[0]);
                                const float mty = __uint_as_float(xm[1]);
                                accBpp(r, b, acc[r],
                                       device_native_quantised_contract::accumulate(
                                           device_native_quantised_contract::singleScaleBlock(dv, s_lo, mtx),
                                           device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mty), s_mn, mtx)));
                            }
                        }
                    };
                    uint4 p0{}, p1{}, p2{};
                    std::uint32_t q0 = 0u, q1 = 0u, q2 = 0u;
                    std::uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
                    ld5sb(0, p0, q0, s0);
                    ld5sb(1, p1, q1, s1);
                    ld5sb(2, p2, q2, s2);
#pragma unroll 1
                    for (int b = 0; b < bpr; ++b)
                    {
                        cs5sb(b, p0, q0, s0);
                        if (b + 3 < bpr) ld5sb(b + 3, p0, q0, s0);
                        const uint4 tp = p0; const std::uint32_t tq = q0, ts = s0;
                        p0 = p1; q0 = q1; s0 = s1;
                        p1 = p2; q1 = q2; s1 = s2;
                        p2 = tp; q2 = tq; s2 = ts;
                    }
                }
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) store_fn(r, col, acc[r]);
                return true;
            }
            else if constexpr (FixedCB == 6)
            {
                const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
                const std::uint32_t p_base = cu * 20u;
                const std::uint32_t s_base = cu * 2u;
                auto ld50 = [&](int b, uint4 &pv, std::uint32_t &qv, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t bu = static_cast<std::uint32_t>(b);
                    const std::uint32_t poff = p_base + bu * 51200u;
                    pv = NT ? fast_cb::loadBufSlc4(r_p, poff) : fast_cb::loadBufL1D4(r_p, poff);
                    qv = NT ? fast_cb::loadBufSlc32(r_p, poff + 16u) : fast_cb::loadBufL1D32(r_p, poff + 16u);
                    sv = fast_cb::loadBufL1D16(r_s, s_base + bu * 5120u);
                };
                if (__builtin_expect(r_count == 1, 1))
                {
                    const std::uint32_t sr0 = static_cast<std::uint32_t>(src_rows[0]);
                    const auto *s_q8_0 = s_q8_g + sr0 * 160u;
                    const auto *s_mt_0 = s_mt_g + sr0 * 40u;
                    float a = 0.0f;
                    auto cs50_1 = [&](int b, const uint4 &pv, std::uint32_t qv, std::uint16_t sv) __attribute__((always_inline)) {
                        const U8 xq = *reinterpret_cast<SmemU8>(s_q8_0 + static_cast<std::uint32_t>(b) * 32u);
                        const U2 xm = *reinterpret_cast<SmemU2>(s_mt_0 + static_cast<std::uint32_t>(b) * 8u);
                        const float s_lo = __half2float(__ushort_as_half(sv));
                        int dv = prefixSignedDot4SV(xq[0], (((pv.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 0) & 0xFu)) + 0x70707070u) ^ 0x80808080u, 0);
                        dv = prefixSignedDot4SV(xq[1], (((pv.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 4) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                        dv = prefixSignedDot4SV(xq[2], (((pv.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 8) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                        dv = prefixSignedDot4SV(xq[3], (((pv.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 12) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                        dv = prefixSignedDot4SV(xq[4], ((((pv.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 16) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                        dv = prefixSignedDot4SV(xq[5], ((((pv.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 20) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                        dv = prefixSignedDot4SV(xq[6], ((((pv.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 24) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                        dv = prefixSignedDot4SV(xq[7], ((((pv.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 28) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                        a = device_fp32_contract::add(
                            a, device_native_quantised_contract::singleScaleBlock(dv, s_lo, __uint_as_float(xm[0])));
                    };
                    uint4 p0{}, p1{}, p2{}; std::uint32_t q0 = 0u, q1 = 0u, q2 = 0u; std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                    ld50(0, p0, q0, s0); ld50(1, p1, q1, s1); ld50(2, p2, q2, s2);
                    cs50_1(0, p0, q0, s0); ld50(3, p0, q0, s0);
                    cs50_1(1, p1, q1, s1); ld50(4, p1, q1, s1);
                    cs50_1(2, p2, q2, s2);
                    cs50_1(3, p0, q0, s0);
                    cs50_1(4, p1, q1, s1);
                    store_fn(0, col, a);
                    return true;
                }
                float acc[RMax]{};
                auto cs50 = [&](int b, const uint4 &pv, std::uint32_t qv, std::uint16_t sv) __attribute__((always_inline)) {
                    const float s_lo = __half2float(__ushort_as_half(sv));
                    const std::uint32_t u0 = (((pv.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 0) & 0xFu)) + 0x70707070u) ^ 0x80808080u;
                    const std::uint32_t u1 = (((pv.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 4) & 0xFu)) + 0x70707070u) ^ 0x80808080u;
                    const std::uint32_t u2 = (((pv.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 8) & 0xFu)) + 0x70707070u) ^ 0x80808080u;
                    const std::uint32_t u3 = (((pv.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 12) & 0xFu)) + 0x70707070u) ^ 0x80808080u;
                    const std::uint32_t u4 = ((((pv.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 16) & 0xFu)) + 0x70707070u) ^ 0x80808080u;
                    const std::uint32_t u5 = ((((pv.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 20) & 0xFu)) + 0x70707070u) ^ 0x80808080u;
                    const std::uint32_t u6 = ((((pv.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 24) & 0xFu)) + 0x70707070u) ^ 0x80808080u;
                    const std::uint32_t u7 = ((((pv.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 28) & 0xFu)) + 0x70707070u) ^ 0x80808080u;
                    const std::uint32_t qbo = static_cast<std::uint32_t>(b) * 32u;
                    const std::uint32_t mbo = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                    for (int r = 0; r < RMax; ++r)
                    {
                        if (r < r_count)
                        {
                            const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                            const U8 xq = *reinterpret_cast<SmemU8>(s_q8_g + sr * 160u + qbo);
                            const U2 xm = *reinterpret_cast<SmemU2>(s_mt_g + sr * 40u + mbo);
                            int dv = prefixSignedDot4SV(xq[0], u0, 0);
                            dv = prefixSignedDot4SV(xq[1], u1, dv);
                            dv = prefixSignedDot4SV(xq[2], u2, dv);
                            dv = prefixSignedDot4SV(xq[3], u3, dv);
                            dv = prefixSignedDot4SV(xq[4], u4, dv);
                            dv = prefixSignedDot4SV(xq[5], u5, dv);
                            dv = prefixSignedDot4SV(xq[6], u6, dv);
                            dv = prefixSignedDot4SV(xq[7], u7, dv);
                            acc[r] = device_fp32_contract::add(
                                acc[r], device_native_quantised_contract::singleScaleBlock(dv, s_lo, __uint_as_float(xm[0])));
                        }
                    }
                };
                uint4 p0{}, p1{}, p2{}; std::uint32_t q0 = 0u, q1 = 0u, q2 = 0u; std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                ld50(0, p0, q0, s0); ld50(1, p1, q1, s1); ld50(2, p2, q2, s2);
                cs50(0, p0, q0, s0); ld50(3, p0, q0, s0);
                cs50(1, p1, q1, s1); ld50(4, p1, q1, s1);
                cs50(2, p2, q2, s2);
                cs50(3, p0, q0, s0);
                cs50(4, p1, q1, s1);
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) store_fn(r, col, acc[r]);
                return true;
            }
            else if constexpr (FixedCB == 26)
            {
                if (__builtin_expect(lds_q2_lut != nullptr, 1))
                {
                    const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
                    const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
                    auto ld2 = [&](int b, uint2 &pv, std::uint16_t &sv) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * 2560u + cu;
                        pv = NT ? fast_cb::loadBufSlc2(r_p, lin * 8u)
                                : fast_cb::loadG2<false>(up.payload + static_cast<std::size_t>(lin) * 8u);
                        sv = fast_cb::loadBufL1D16(r_s, lin * 2u);
                    };
                    if (__builtin_expect(r_count == 1, 1))
                    {
                        const std::uint32_t sr0 = static_cast<std::uint32_t>(src_rows[0]);
                        const auto *s_q8_0 = s_q8_g + sr0 * 160u;
                        const auto *s_mt_0 = s_mt_g + sr0 * 40u;
                        float a = 0.0f;
                        auto cs2_1 = [&](int b, const uint2 &pv, std::uint16_t sv) __attribute__((always_inline)) {
                            const U8 xq = *reinterpret_cast<SmemU8>(s_q8_0 + static_cast<std::uint32_t>(b) * 32u);
                            const U2 xm = *reinterpret_cast<SmemU2>(s_mt_0 + static_cast<std::uint32_t>(b) * 8u);
                            const float s_lo = __half2float(__ushort_as_half(sv));
                            int dv = prefixSignedDot4SV(xq[0], lds_q2_lut[pv.x & 0xFFu], 0);
                            dv = prefixSignedDot4SV(xq[1], lds_q2_lut[(pv.x >> 8u) & 0xFFu], dv);
                            dv = prefixSignedDot4SV(xq[2], lds_q2_lut[(pv.x >> 16u) & 0xFFu], dv);
                            dv = prefixSignedDot4SV(xq[3], lds_q2_lut[(pv.x >> 24u) & 0xFFu], dv);
                            dv = prefixSignedDot4SV(xq[4], lds_q2_lut[pv.y & 0xFFu], dv);
                            dv = prefixSignedDot4SV(xq[5], lds_q2_lut[(pv.y >> 8u) & 0xFFu], dv);
                            dv = prefixSignedDot4SV(xq[6], lds_q2_lut[(pv.y >> 16u) & 0xFFu], dv);
                            dv = prefixSignedDot4SV(xq[7], lds_q2_lut[(pv.y >> 24u) & 0xFFu], dv);
                            a = device_fp32_contract::add(
                                a, device_native_quantised_contract::singleScaleBlock(dv, s_lo, __uint_as_float(xm[0])));
                        };
                        uint2 p0{}, p1{}, p2{}; std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                        ld2(0, p0, s0); ld2(1, p1, s1); ld2(2, p2, s2);
                        cs2_1(0, p0, s0); ld2(3, p0, s0);
                        cs2_1(1, p1, s1); ld2(4, p1, s1);
                        cs2_1(2, p2, s2);
                        cs2_1(3, p0, s0);
                        cs2_1(4, p1, s1);
                        store_fn(0, col, a);
                        return true;
                    }
                    float acc[RMax]{};
                    auto cs2 = [&](int b, const uint2 &pv, std::uint16_t sv) __attribute__((always_inline)) {
                        const float s_lo = __half2float(__ushort_as_half(sv));
                        const std::uint32_t u0 = lds_q2_lut[pv.x & 0xFFu];
                        const std::uint32_t u1 = lds_q2_lut[(pv.x >> 8u) & 0xFFu];
                        const std::uint32_t u2 = lds_q2_lut[(pv.x >> 16u) & 0xFFu];
                        const std::uint32_t u3 = lds_q2_lut[(pv.x >> 24u) & 0xFFu];
                        const std::uint32_t u4 = lds_q2_lut[pv.y & 0xFFu];
                        const std::uint32_t u5 = lds_q2_lut[(pv.y >> 8u) & 0xFFu];
                        const std::uint32_t u6 = lds_q2_lut[(pv.y >> 16u) & 0xFFu];
                        const std::uint32_t u7 = lds_q2_lut[(pv.y >> 24u) & 0xFFu];
                        const std::uint32_t qbo = static_cast<std::uint32_t>(b) * 32u;
                        const std::uint32_t mbo = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                        for (int r = 0; r < RMax; ++r)
                        {
                            if (r < r_count)
                            {
                                const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                                const U8 xq = *reinterpret_cast<SmemU8>(s_q8_g + sr * 160u + qbo);
                                const U2 xm = *reinterpret_cast<SmemU2>(s_mt_g + sr * 40u + mbo);
                                int dv = prefixSignedDot4SV(xq[0], u0, 0);
                                dv = prefixSignedDot4SV(xq[1], u1, dv);
                                dv = prefixSignedDot4SV(xq[2], u2, dv);
                                dv = prefixSignedDot4SV(xq[3], u3, dv);
                                dv = prefixSignedDot4SV(xq[4], u4, dv);
                                dv = prefixSignedDot4SV(xq[5], u5, dv);
                                dv = prefixSignedDot4SV(xq[6], u6, dv);
                                dv = prefixSignedDot4SV(xq[7], u7, dv);
                                accBpp(r, b, acc[r],
                                       device_native_quantised_contract::singleScaleBlock(
                                           dv, s_lo, __uint_as_float(xm[0])));
                            }
                        }
                    };
                    uint2 p0{}, p1{}, p2{};
                    std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                    ld2(0, p0, s0);
                    ld2(1, p1, s1);
                    ld2(2, p2, s2);
                    cs2(0, p0, s0); ld2(3, p0, s0);
                    cs2(1, p1, s1); ld2(4, p1, s1);
                    cs2(2, p2, s2);
                    cs2(3, p0, s0);
                    cs2(4, p1, s1);
#pragma unroll
                    for (int r = 0; r < RMax; ++r)
                        if (r < r_count) store_fn(r, col, acc[r]);
                    return true;
                }
            }
            else if constexpr (FixedCB == 4)
            {
                const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
                auto ld4n = [&](int b, uint4 &pv, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * 2560u + cu;
                    pv = NT ? fast_cb::loadBufSlc4(r_p, lin * 16u) : fast_cb::loadBufL1D4(r_p, lin * 16u);
                    sv = fast_cb::loadBufL1D16(r_s, lin * 2u);
                };
                std::uint32_t c03020100 = 0x03020100u;
                asm("" : "+v"(c03020100));
                auto decIQ4 = [&](std::uint32_t w, std::uint32_t &olo, std::uint32_t &ohi) __attribute__((always_inline)) {
                    constexpr std::uint32_t kL0 = 0xbfad9881u, kL1 = 0xf6eaddcfu;
                    constexpr std::uint32_t kL2 = 0x26190d01u, kL3 = 0x71594535u;
                    const std::uint32_t li = w & 0x07070707u;
                    const std::uint32_t lp0 = __builtin_amdgcn_perm(kL1, kL0, li);
                    const std::uint32_t lp1 = __builtin_amdgcn_perm(kL3, kL2, li);
                    std::uint32_t lsel;
                    __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(lsel) : "s"(0x04040404u), "v"(w >> 1u), "v"(c03020100));
                    olo = __builtin_amdgcn_perm(lp1, lp0, lsel);
                    const std::uint32_t hw = w >> 4u;
                    const std::uint32_t hi = hw & 0x07070707u;
                    const std::uint32_t hp0 = __builtin_amdgcn_perm(kL1, kL0, hi);
                    const std::uint32_t hp1 = __builtin_amdgcn_perm(kL3, kL2, hi);
                    std::uint32_t hsel;
                    __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(hsel) : "s"(0x04040404u), "v"(hw >> 1u), "v"(c03020100));
                    ohi = __builtin_amdgcn_perm(hp1, hp0, hsel);
                };
                if (__builtin_expect(r_count == 1, 1))
                {
                    const std::uint32_t sr0 = static_cast<std::uint32_t>(src_rows[0]);
                    const auto *s_q8_0 = s_q8_g + sr0 * 160u;
                    const auto *s_mt_0 = s_mt_g + sr0 * 40u;
                    float a = 0.0f;
                    auto cs4n1 = [&](int b, const uint4 &pv, std::uint16_t sv) __attribute__((always_inline)) {
                        const U8 xq = *reinterpret_cast<SmemU8>(s_q8_0 + static_cast<std::uint32_t>(b) * 32u);
                        const U2 xm = *reinterpret_cast<SmemU2>(s_mt_0 + static_cast<std::uint32_t>(b) * 8u);
                        const float s_lo = __half2float(__ushort_as_half(sv));
                        std::uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u, u4 = 0u, u5 = 0u, u6 = 0u, u7 = 0u;
                        decIQ4(pv.x, u0, u4); decIQ4(pv.y, u1, u5); decIQ4(pv.z, u2, u6); decIQ4(pv.w, u3, u7);
                        int dv = prefixSignedDot4SV(xq[0], u0, 0);
                        dv = prefixSignedDot4SV(xq[1], u1, dv);
                        dv = prefixSignedDot4SV(xq[2], u2, dv);
                        dv = prefixSignedDot4SV(xq[3], u3, dv);
                        dv = prefixSignedDot4SV(xq[4], u4, dv);
                        dv = prefixSignedDot4SV(xq[5], u5, dv);
                        dv = prefixSignedDot4SV(xq[6], u6, dv);
                        dv = prefixSignedDot4SV(xq[7], u7, dv);
                        a = device_fp32_contract::add(
                            a, device_native_quantised_contract::singleScaleBlock(dv, s_lo, __uint_as_float(xm[0])));
                    };
                    uint4 p0{}, p1{}, p2{};
                    std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                    ld4n(0, p0, s0); ld4n(1, p1, s1); ld4n(2, p2, s2);
                    cs4n1(0, p0, s0); ld4n(3, p0, s0);
                    cs4n1(1, p1, s1); ld4n(4, p1, s1);
                    cs4n1(2, p2, s2);
                    cs4n1(3, p0, s0);
                    cs4n1(4, p1, s1);
                    store_fn(0, col, a);
                    return true;
                }
                float acc[RMax]{};
                auto cs4n = [&](int b, const uint4 &pv, std::uint16_t sv) __attribute__((always_inline)) {
                    const float s_lo = __half2float(__ushort_as_half(sv));
                    std::uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u, u4 = 0u, u5 = 0u, u6 = 0u, u7 = 0u;
                    decIQ4(pv.x, u0, u4); decIQ4(pv.y, u1, u5); decIQ4(pv.z, u2, u6); decIQ4(pv.w, u3, u7);
                    const std::uint32_t qbo = static_cast<std::uint32_t>(b) * 32u;
                    const std::uint32_t mbo = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                    for (int r = 0; r < RMax; ++r)
                    {
                        if (r < r_count)
                        {
                            const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                            const U8 xq = *reinterpret_cast<SmemU8>(s_q8_g + sr * 160u + qbo);
                            const U2 xm = *reinterpret_cast<SmemU2>(s_mt_g + sr * 40u + mbo);
                            int dv = prefixSignedDot4SV(xq[0], u0, 0);
                            dv = prefixSignedDot4SV(xq[1], u1, dv);
                            dv = prefixSignedDot4SV(xq[2], u2, dv);
                            dv = prefixSignedDot4SV(xq[3], u3, dv);
                            dv = prefixSignedDot4SV(xq[4], u4, dv);
                            dv = prefixSignedDot4SV(xq[5], u5, dv);
                            dv = prefixSignedDot4SV(xq[6], u6, dv);
                            dv = prefixSignedDot4SV(xq[7], u7, dv);
                            acc[r] = device_fp32_contract::add(
                                acc[r], device_native_quantised_contract::singleScaleBlock(dv, s_lo, __uint_as_float(xm[0])));
                        }
                    }
                };
                uint4 p0{}, p1{}, p2{};
                std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                ld4n(0, p0, s0); ld4n(1, p1, s1); ld4n(2, p2, s2);
#pragma unroll 1
                for (int b = 0; b < 5; ++b)
                {
                    cs4n(b, p0, s0);
                    if (b < 2) ld4n(b + 3, p0, s0);
                    const uint4 tp = p0; const std::uint16_t ts = s0;
                    p0 = p1; s0 = s1; p1 = p2; s1 = s2; p2 = tp; s2 = ts;
                }
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) store_fn(r, col, acc[r]);
                return true;
            }
            else if constexpr (FixedCB == 8)
            {
                if (__builtin_expect(up.is_sb != 0u, 1))
                {
                    const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
                    const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
                    const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
                    const std::uint32_t idx0 = up.sb_phase >> 3u;
                    const std::uint32_t idx1 = (static_cast<std::uint32_t>(bpr - 1) + up.sb_phase) >> 3u;
                    const float d0 = __half2float(__ushort_as_half(fast_cb::loadBufL1D16(r_m, (idx0 * nu + cu) * 2u)));
                    const float d1 = (idx1 != idx0)
                        ? __half2float(__ushort_as_half(fast_cb::loadBufL1D16(r_m, (idx1 * nu + cu) * 2u)))
                        : d0;
                    auto ld6 = [&](int b, uint4 &ql, uint2 &qh, std::uint32_t &sw) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * nu + cu;
                        const std::uint32_t po = lin * 24u;
                        ql = NT ? fast_cb::loadBufSlc4(r_p, po) : fast_cb::loadBufL1D4(r_p, po);
                        qh = NT ? fast_cb::loadBufSlc2(r_p, po + 16u)
                                : fast_cb::loadG2<false>(up.payload + static_cast<std::size_t>(po) + 16u);
                        sw = fast_cb::loadBufL1D32(r_s, (up.code_shift + lin * 16u) >> 3u);
                    };
                    float acc[RMax]{};
                    const std::uint32_t sc_sh = up.code_shift & 7u;
                    auto cs6Body = [&](int b, const uint4 &ql, const uint2 &qh, std::uint32_t sw, auto &&accum_fn) __attribute__((always_inline)) {
                        const float cur_d = (((static_cast<std::uint32_t>(b) + up.sb_phase) >> 3u) == idx0) ? d0 : d1;
                        const std::uint16_t cw = static_cast<std::uint16_t>((sw >> sc_sh) & 0xFFFFu);
                        const float s_lo = device_fp32_contract::multiply(cur_d, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                        const float s_hi = device_fp32_contract::multiply(cur_d, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                        const std::uint32_t w0 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.x, (qh.x >> 0u) & 0xFFu));
                        const std::uint32_t w1 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.y, (qh.x >> 8u) & 0xFFu));
                        const std::uint32_t w2 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.z, (qh.x >> 16u) & 0xFFu));
                        const std::uint32_t w3 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.w, (qh.x >> 24u) & 0xFFu));
                        const std::uint32_t w4 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.x >> 4u, (qh.y >> 0u) & 0xFFu));
                        const std::uint32_t w5 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.y >> 4u, (qh.y >> 8u) & 0xFFu));
                        const std::uint32_t w6 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.z >> 4u, (qh.y >> 16u) & 0xFFu));
                        const std::uint32_t w7 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.w >> 4u, (qh.y >> 24u) & 0xFFu));
                        const std::uint32_t qbo = static_cast<std::uint32_t>(b) * 32u;
                        const std::uint32_t mbo = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                        for (int r = 0; r < RMax; ++r)
                        {
                            if (r < r_count)
                            {
                                const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                                const U8 xq = *reinterpret_cast<SmemU8>(s_q8_g + sr * row_q8_u + qbo);
                                const U2 xm = *reinterpret_cast<SmemU2>(s_mt_g + sr * row_mt_u + mbo);
                                int dlo = prefixSignedDot4SV(xq[0], w0, 0);
                                dlo = prefixSignedDot4SV(xq[1], w1, dlo);
                                dlo = prefixSignedDot4SV(xq[2], w2, dlo);
                                dlo = prefixSignedDot4SV(xq[3], w3, dlo);
                                int dhi = prefixSignedDot4SV(xq[4], w4, 0);
                                dhi = prefixSignedDot4SV(xq[5], w5, dhi);
                                dhi = prefixSignedDot4SV(xq[6], w6, dhi);
                                dhi = prefixSignedDot4SV(xq[7], w7, dhi);
                                accum_fn(r, b, acc[r],
                                         device_native_quantised_contract::dualScaleBlock(
                                             dlo, dhi, s_lo, s_hi, __uint_as_float(xm[0])));
                            }
                        }
                    };
                    if (__builtin_expect(!is_bpp2, 1))
                    {
                        uint4 ql0{}, ql1{};
                        uint2 qh0{}, qh1{};
                        std::uint32_t sw0 = 0u, sw1 = 0u;
                        ld6(0, ql0, qh0, sw0);
#pragma unroll 1
                        for (int b = 0; b < bpr; ++b)
                        {
                            if (b + 1 < bpr) ld6(b + 1, ql1, qh1, sw1);
                            cs6Body(b, ql0, qh0, sw0, [&](int, int, float &ar, float bv) __attribute__((always_inline)) {
                                ar = device_fp32_contract::add(ar, bv);
                            });
                            ql0 = ql1; qh0 = qh1; sw0 = sw1;
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int b = 0; b < bpr; ++b)
                        {
                            uint4 ql0{};
                            uint2 qh0{};
                            std::uint32_t sw0 = 0u;
                            ld6(b, ql0, qh0, sw0);
                            cs6Body(b, ql0, qh0, sw0, [&](int r, int bi, float &ar, float bv) __attribute__((always_inline)) {
                                const int idx = (r << 6) | (static_cast<int>(threadIdx.x) & 63);
                                if ((bi & 1) == 0)
                                    lds_pacc[idx] = device_fp32_contract::add(0.0f, bv);
                                else
                                    ar = device_fp32_contract::add(ar, device_fp32_contract::add(lds_pacc[idx], bv));
                            });
                        }
                    }
#pragma unroll
                    for (int r = 0; r < RMax; ++r)
                        if (r < r_count) store_fn(r, col, acc[r]);
                    return true;
                }
            }
            else if constexpr (FixedCB == 19)
            {
                const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
                const std::uint32_t p_base = cu * 32u;
                const std::uint32_t s_base = cu * 2u;
                const std::uint32_t p_step = nu * 32u;
                const std::uint32_t s_step = nu * 2u;
                auto ldQ8 = [&](int b, uint4 &qa, uint4 &qb, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t bu = static_cast<std::uint32_t>(b);
                    const std::uint32_t po = p_base + bu * p_step;
                    qa = NT ? fast_cb::loadBufSlc4(r_p, po) : fast_cb::loadBufL1D4(r_p, po);
                    qb = NT ? fast_cb::loadBufSlc4(r_p, po + 16u) : fast_cb::loadBufL1D4(r_p, po + 16u);
                    sv = fast_cb::loadBufL1D16(r_s, s_base + bu * s_step);
                };
                if (__builtin_expect(r_count == 1, 1))
                {
                    const int sr0 = src_rows[0];
                    const auto *s_q8 = toPrefixSmemPtr(x_q8 + static_cast<std::size_t>(sr0) * row_q8_u);
                    const auto *s_mt = toPrefixSmemPtr(x_meta + static_cast<std::size_t>(sr0) * static_cast<std::size_t>(bpr));
                    float a = 0.0f, pacc = 0.0f;
                    auto cs1 = [&](int b, const uint4 &qa, const uint4 &qb, std::uint16_t sv) __attribute__((always_inline)) {
                        const U8 xq = *reinterpret_cast<SmemU8>(s_q8 + static_cast<std::uint32_t>(b) * 32u);
                        const U2 xm = *reinterpret_cast<SmemU2>(s_mt + static_cast<std::uint32_t>(b) * 8u);
                        const float s_lo = __half2float(__ushort_as_half(sv));
                        int dv = prefixSignedDot4SV(xq[0], qa.x, 0);
                        dv = prefixSignedDot4SV(xq[1], qa.y, dv);
                        dv = prefixSignedDot4SV(xq[2], qa.z, dv);
                        dv = prefixSignedDot4SV(xq[3], qa.w, dv);
                        dv = prefixSignedDot4SV(xq[4], qb.x, dv);
                        dv = prefixSignedDot4SV(xq[5], qb.y, dv);
                        dv = prefixSignedDot4SV(xq[6], qb.z, dv);
                        dv = prefixSignedDot4SV(xq[7], qb.w, dv);
                        const float blk_v = device_native_quantised_contract::singleScaleBlock(dv, s_lo, __uint_as_float(xm[0]));
                        if (!is_bpp2)
                            a = device_fp32_contract::add(a, blk_v);
                        else if ((b & 1) == 0)
                            pacc = device_fp32_contract::add(0.0f, blk_v);
                        else
                        {
                            pacc = device_fp32_contract::add(pacc, blk_v);
                            a = device_fp32_contract::add(a, pacc);
                        }
                    };
                    uint4 a0{}, b0{}, a1{}, b1{}, a2{}, b2{};
                    std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                    ldQ8(0, a0, b0, s0);
                    ldQ8(1, a1, b1, s1);
                    ldQ8(2, a2, b2, s2);
#pragma unroll 1
                    for (int b = 0; b < bpr; ++b)
                    {
                        cs1(b, a0, b0, s0);
                        if (b + 3 < bpr) ldQ8(b + 3, a0, b0, s0);
                        const uint4 ta = a0, tb = b0; const std::uint16_t ts = s0;
                        a0 = a1; b0 = b1; s0 = s1;
                        a1 = a2; b1 = b2; s1 = s2;
                        a2 = ta; b2 = tb; s2 = ts;
                    }
                    store_fn(0, col, a);
                    return true;
                }
                else
                {
                    float acc[RMax]{};
                    auto csM = [&](int b, const uint4 &qa, const uint4 &qb, std::uint16_t sv) __attribute__((always_inline)) {
                        const float s_lo = __half2float(__ushort_as_half(sv));
                        const std::uint32_t q8_bo = static_cast<std::uint32_t>(b) * 32u;
                        const std::uint32_t mt_bo = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                        for (int r = 0; r < RMax; ++r)
                        {
                            if (r < r_count)
                            {
                                const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                                const U8 xq = *reinterpret_cast<SmemU8>(s_q8_g + sr * row_q8_u + q8_bo);
                                const U2 xm = *reinterpret_cast<SmemU2>(s_mt_g + sr * row_mt_u + mt_bo);
                                int dv = prefixSignedDot4SV(xq[0], qa.x, 0);
                                dv = prefixSignedDot4SV(xq[1], qa.y, dv);
                                dv = prefixSignedDot4SV(xq[2], qa.z, dv);
                                dv = prefixSignedDot4SV(xq[3], qa.w, dv);
                                dv = prefixSignedDot4SV(xq[4], qb.x, dv);
                                dv = prefixSignedDot4SV(xq[5], qb.y, dv);
                                dv = prefixSignedDot4SV(xq[6], qb.z, dv);
                                dv = prefixSignedDot4SV(xq[7], qb.w, dv);
                                accBpp(r, b, acc[r],
                                       device_native_quantised_contract::singleScaleBlock(
                                           dv, s_lo, __uint_as_float(xm[0])));
                            }
                        }
                    };
                    uint4 a0{}, b0{}, a1{}, b1{};
                    std::uint16_t s0 = 0u, s1 = 0u;
                    ldQ8(0, a0, b0, s0);
#pragma unroll 1
                    for (int b = 0; b < bpr; ++b)
                    {
                        if (b + 1 < bpr) ldQ8(b + 1, a1, b1, s1);
                        csM(b, a0, b0, s0);
                        a0 = a1; b0 = b1; s0 = s1;
                    }
#pragma unroll
                    for (int r = 0; r < RMax; ++r)
                        if (r < r_count) store_fn(r, col, acc[r]);
                    return true;
                }
            }
        }
#else
        (void)up; (void)col; (void)N; (void)bpr; (void)bpp; (void)r_count; (void)src_rows; (void)x_q8; (void)x_meta; (void)store_fn; (void)lds_q2_lut; (void)wave_lds;
#endif
        return false;
    }

    /**
     * @brief Fused 2-column (`col0`, `col1 = col0 + 64`) GFX9 zero-LDS Scalar-K$ Direct-Down
     *        fast path for `Q2_0 (26)` (`N == 2560, bpr == 5, r_count == 1`).
     *
     * Loads `routed_q8`/`routed_meta` from scalar K$ once per block for both columns, doubles
     * memory-level parallelism on `8 B/blk` `Q2_0` payloads, and halves P6 tile-claim atomics
     * and expert-descriptor setup overhead while preserving exact 0-ULP arithmetic order.
     */
    template <int FixedCB, bool NT, int RMax, typename StoreFn>
    __device__ __forceinline__ bool tryDirectDownScalarK2560_2Col(
        const fast_cb::UniformMatrixPlanes &up,
        int col0,
        int col1,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *x_q8,
        const float2 *x_meta,
        StoreFn &&store_fn,
        const std::uint32_t *lds_q2_lut = nullptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if constexpr (FixedCB == 26)
        {
            if (__builtin_expect(lds_q2_lut != nullptr && r_count == 1 && col0 < 2560 && col1 < 2560, 1))
            {
                using U8 = std::uint32_t __attribute__((ext_vector_type(8)));
                using U2 = std::uint32_t __attribute__((ext_vector_type(2)));
                using SmemU8 = const U8 __attribute__((address_space(4))) *;
                using SmemU2 = const U2 __attribute__((address_space(4))) *;
                const auto *s_q8_g = toPrefixSmemPtr(x_q8);
                const auto *s_mt_g = toPrefixSmemPtr(x_meta);
                const std::uint32_t c0 = static_cast<std::uint32_t>(col0);
                const std::uint32_t c1 = static_cast<std::uint32_t>(col1);
                const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
                auto ld2p = [&](int b, uint2 &pa, std::uint16_t &sa, uint2 &pb, std::uint16_t &sb) __attribute__((always_inline)) {
                    const std::uint32_t base = static_cast<std::uint32_t>(b) * 2560u;
                    pa = NT ? fast_cb::loadBufSlc2(r_p, (base + c0) * 8u)
                            : fast_cb::loadG2<false>(up.payload + static_cast<std::size_t>(base + c0) * 8u);
                    pb = NT ? fast_cb::loadBufSlc2(r_p, (base + c1) * 8u)
                            : fast_cb::loadG2<false>(up.payload + static_cast<std::size_t>(base + c1) * 8u);
                    sa = fast_cb::loadBufL1D16(r_s, (base + c0) * 2u);
                    sb = fast_cb::loadBufL1D16(r_s, (base + c1) * 2u);
                };
                const std::uint32_t sr0 = static_cast<std::uint32_t>(src_rows[0]);
                const auto *s_q8_0 = s_q8_g + sr0 * 160u;
                const auto *s_mt_0 = s_mt_g + sr0 * 40u;
                float a0 = 0.0f, a1 = 0.0f;
                auto cs2p1 = [&](int b, const uint2 &pa, std::uint16_t sa, const uint2 &pb, std::uint16_t sb) __attribute__((always_inline)) {
                    const U8 xq = *reinterpret_cast<SmemU8>(s_q8_0 + static_cast<std::uint32_t>(b) * 32u);
                    const U2 xm = *reinterpret_cast<SmemU2>(s_mt_0 + static_cast<std::uint32_t>(b) * 8u);
                    const float mtx = __uint_as_float(xm[0]);
                    const float slo0 = __half2float(__ushort_as_half(sa));
                    const float slo1 = __half2float(__ushort_as_half(sb));
                    const std::uint32_t u0 = lds_q2_lut[pa.x & 0xFFu];
                    const std::uint32_t u1 = lds_q2_lut[(pa.x >> 8u) & 0xFFu];
                    const std::uint32_t u2 = lds_q2_lut[(pa.x >> 16u) & 0xFFu];
                    const std::uint32_t u3 = lds_q2_lut[(pa.x >> 24u) & 0xFFu];
                    const std::uint32_t u4 = lds_q2_lut[pa.y & 0xFFu];
                    const std::uint32_t u5 = lds_q2_lut[(pa.y >> 8u) & 0xFFu];
                    const std::uint32_t u6 = lds_q2_lut[(pa.y >> 16u) & 0xFFu];
                    const std::uint32_t u7 = lds_q2_lut[(pa.y >> 24u) & 0xFFu];
                    int d0 = prefixSignedDot4SV(xq[0], u0, 0);
                    d0 = prefixSignedDot4SV(xq[1], u1, d0);
                    d0 = prefixSignedDot4SV(xq[2], u2, d0);
                    d0 = prefixSignedDot4SV(xq[3], u3, d0);
                    d0 = prefixSignedDot4SV(xq[4], u4, d0);
                    d0 = prefixSignedDot4SV(xq[5], u5, d0);
                    d0 = prefixSignedDot4SV(xq[6], u6, d0);
                    d0 = prefixSignedDot4SV(xq[7], u7, d0);
                    const std::uint32_t v0 = lds_q2_lut[pb.x & 0xFFu];
                    const std::uint32_t v1 = lds_q2_lut[(pb.x >> 8u) & 0xFFu];
                    const std::uint32_t v2 = lds_q2_lut[(pb.x >> 16u) & 0xFFu];
                    const std::uint32_t v3 = lds_q2_lut[(pb.x >> 24u) & 0xFFu];
                    const std::uint32_t v4 = lds_q2_lut[pb.y & 0xFFu];
                    const std::uint32_t v5 = lds_q2_lut[(pb.y >> 8u) & 0xFFu];
                    const std::uint32_t v6 = lds_q2_lut[(pb.y >> 16u) & 0xFFu];
                    const std::uint32_t v7 = lds_q2_lut[(pb.y >> 24u) & 0xFFu];
                    int d1 = prefixSignedDot4SV(xq[0], v0, 0);
                    d1 = prefixSignedDot4SV(xq[1], v1, d1);
                    d1 = prefixSignedDot4SV(xq[2], v2, d1);
                    d1 = prefixSignedDot4SV(xq[3], v3, d1);
                    d1 = prefixSignedDot4SV(xq[4], v4, d1);
                    d1 = prefixSignedDot4SV(xq[5], v5, d1);
                    d1 = prefixSignedDot4SV(xq[6], v6, d1);
                    d1 = prefixSignedDot4SV(xq[7], v7, d1);
                    a0 = device_fp32_contract::add(
                        a0, device_native_quantised_contract::singleScaleBlock(d0, slo0, mtx));
                    a1 = device_fp32_contract::add(
                        a1, device_native_quantised_contract::singleScaleBlock(d1, slo1, mtx));
                };
                uint2 p0a{}, p0b{}, p1a{}, p1b{}, p2a{}, p2b{};
                std::uint16_t s0a = 0u, s0b = 0u, s1a = 0u, s1b = 0u, s2a = 0u, s2b = 0u;
                ld2p(0, p0a, s0a, p0b, s0b);
                ld2p(1, p1a, s1a, p1b, s1b);
                ld2p(2, p2a, s2a, p2b, s2b);
                cs2p1(0, p0a, s0a, p0b, s0b); ld2p(3, p0a, s0a, p0b, s0b);
                cs2p1(1, p1a, s1a, p1b, s1b); ld2p(4, p1a, s1a, p1b, s1b);
                cs2p1(2, p2a, s2a, p2b, s2b);
                cs2p1(3, p0a, s0a, p0b, s0b);
                cs2p1(4, p1a, s1a, p1b, s1b);
                store_fn(0, col0, a0);
                store_fn(0, col1, a1);
                return true;
            }
        }
#else
        (void)up; (void)col0; (void)col1; (void)r_count; (void)src_rows;
        (void)x_q8; (void)x_meta; (void)store_fn; (void)lds_q2_lut;
#endif
        return false;
    }

    template <int FixedCB, bool NT, int RMax, typename StoreFn>
    __device__ __forceinline__ void directDownProj256Fast(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int k_partitions,
        int col,
        int N,
        int K,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *x_q8,
        const float2 *x_meta,
        int lane_w,
        int wave_w,
        std::uint8_t *wave_lds, // nullptr or >= RMax * 10 * 40 B wave-private LDS
        rocm_q8_residual::NativeDecoder &decoder,
        StoreFn store_fn,
        const std::uint32_t *lds_q2_lut = nullptr) noexcept
    {
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        if (bpr <= 0)
            return;
        const int kb = __builtin_amdgcn_readfirstlane(
            (k_partitions < 1) ? 1 : ((k_partitions > bpr) ? bpr : k_partitions));
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);

        const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(N));
        if (tryDirectDownScalarK2560<FixedCB, NT, RMax>(up, col, N, bpr, r_count, src_rows, x_q8, x_meta, store_fn, lds_q2_lut, bpp, wave_lds))
            return;

#if defined(__GFX9__)
        if constexpr (FixedCB == 4 || FixedCB == 6 || FixedCB == 7 || FixedCB == 8 || FixedCB == 19 || FixedCB == 26)
        {
            if (col >= N)
                return;
            float acc[RMax]{};
#pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                std::int32_t w[8]; float s_lo = 0.0f, s_hi = 0.0f;
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                auto rdA0 = [&](int r) __attribute__((always_inline)) { return fast_cb::loadActInt4(x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) + static_cast<std::size_t>(b) * 32u); };
                auto rdA1 = [&](int r) __attribute__((always_inline)) { return fast_cb::loadActInt4(x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) + static_cast<std::size_t>(b) * 32u + 16u); };
                auto rdMt = [&](int r) __attribute__((always_inline)) { const uint2 mu = fast_cb::loadG2<false>(x_meta + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(bpr) + static_cast<std::size_t>(b)); return make_float2(__uint_as_float(mu.x), __uint_as_float(mu.y)); };
                fast_cb::accumulateFastBlockRows<FixedCB, RMax>(acc, r_count, w, s_lo, s_hi, rdA0, rdA1, rdMt);
            }
#pragma unroll
            for (int r = 0; r < RMax; ++r)
                if (r < r_count) store_fn(r, col, acc[r]);
            return;
        }
        else
#endif
        {
        // Wave-private LDS activation staging (ZERO s_barrier! Eliminates activation vmcnt pollution!).
        const bool use_lds = (wave_lds != nullptr) && (bpr <= 10) && (r_count <= 8);
        auto *lds_q8_u4 = reinterpret_cast<uint4 *>(wave_lds);
        const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(wave_lds);
        auto *lds_meta_u2 = reinterpret_cast<uint2 *>(wave_lds + static_cast<std::size_t>(r_count * bpr) * 32u);
        const auto *lds_meta_f2 = reinterpret_cast<const float2 *>(lds_meta_u2);
        if (use_lds)
        {
            const int i4_row = bpr << 1;
            if (__builtin_expect(r_count == 1, 1))
            {
                const int sr0 = src_rows[0];
                for (int idx = lane_w; idx < i4_row; idx += wave_w)
                {
                    lds_q8_u4[idx] = fast_cb::loadG4<false>(
                        x_q8 + static_cast<std::size_t>(sr0) * static_cast<std::size_t>(K) +
                        static_cast<std::size_t>(idx) * 16u);
                }
                if (lane_w < bpr)
                {
                    lds_meta_u2[lane_w] = fast_cb::loadG2<false>(
                        x_meta + static_cast<std::size_t>(sr0) * static_cast<std::size_t>(bpr) + lane_w);
                }
            }
            else
            {
                // Stage uniform src_rows in wave-private LDS so dynamic indexing never forces VGPR scratch.
                auto *lds_srows = reinterpret_cast<int *>(
                    wave_lds + static_cast<std::size_t>(r_count * bpr) * 40u);
                prefill_universal::staticFor<RMax>([&](auto R) {
                    constexpr int rr = R.value;
                    if (rr < r_count && lane_w == rr)
                        lds_srows[rr] = src_rows[rr];
                });
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_wave_barrier();
#endif
                const int total_u4 = r_count * i4_row;
                for (int idx = lane_w; idx < total_u4; idx += wave_w)
                {
                    const int rr = (bpr == 5) ? ((idx * 6554) >> 16) : (idx / i4_row);
                    const int j = idx - rr * i4_row;
                    lds_q8_u4[idx] = fast_cb::loadG4<false>(
                        x_q8 + static_cast<std::size_t>(lds_srows[rr]) * static_cast<std::size_t>(K) +
                        static_cast<std::size_t>(j) * 16u);
                }
                const int total_m = r_count * bpr;
                for (int idx = lane_w; idx < total_m; idx += wave_w)
                {
                    const int rr = (bpr == 5) ? ((idx * 13108) >> 16) : (idx / bpr);
                    const int b = idx - rr * bpr;
                    lds_meta_u2[idx] = fast_cb::loadG2<false>(
                        x_meta + static_cast<std::size_t>(lds_srows[rr]) * static_cast<std::size_t>(bpr) + b);
                }
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_wave_barrier();
#endif
        }

        if (col >= N)
            return;

        if (__builtin_expect(r_count == 1, 1))
        {
            const std::int8_t *rx_q8 = fast_cb::uniformPtr(
                x_q8 + static_cast<std::size_t>(src_rows[0]) * static_cast<std::size_t>(K));
            const float2 *rx_meta = fast_cb::uniformPtr(
                x_meta + static_cast<std::size_t>(src_rows[0]) * static_cast<std::size_t>(bpr));
            float acc = 0.0f;
            auto accum1 = [&](int b, std::int32_t (&w)[8], float s_lo, float s_hi) __attribute__((always_inline)) {
                int4 a0, a1;
                float2 mt;
                if (use_lds)
                {
                    a0 = lds_q8_i4[b * 2];
                    a1 = lds_q8_i4[b * 2 + 1];
                    mt = lds_meta_f2[b];
                }
                else
                {
                    a0 = fast_cb::loadActInt4(rx_q8 + static_cast<std::size_t>(b) * 32u);
                    a1 = fast_cb::loadActInt4(rx_q8 + static_cast<std::size_t>(b) * 32u + 16u);
                    const uint2 mu = fast_cb::loadG2<false>(rx_meta + b);
                    mt = make_float2(__uint_as_float(mu.x), __uint_as_float(mu.y));
                }
                acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(acc, w, s_lo, s_hi, a0, a1, mt);
            };
#if defined(__GFX9__)
            if constexpr (fast_cb::kHasSuperblockLayout<FixedCB> && FixedCB != 7 && FixedCB != 8)
            {
                if (__builtin_expect(up.is_sb != 0u && bpr <= 8, 1))
                {
                    if (__builtin_expect(use_lds, 1))
                    {
                        const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                            up, 0u, static_cast<std::uint32_t>(bpr), static_cast<std::uint32_t>(col));
                        auto consumeSbLds = [&](int b, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 2>(
                                acc, raw, up, lin, decoder, nullptr, nullptr,
                                [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2]; },
                                [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2 + 1]; },
                                [&]() __attribute__((always_inline)) { return lds_meta_f2[b]; },
                                static_cast<std::uint32_t>(b), hsb);
                        };
                        if constexpr (FixedCB == 5 || FixedCB == 24 || FixedCB == 12)
                        {
                            if (__builtin_expect(bpr == 5, 1))
                            {
                                auto r0 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 0u, static_cast<std::uint32_t>(col));
                                auto r1 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 1u, static_cast<std::uint32_t>(col));
                                auto r2 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 2u, static_cast<std::uint32_t>(col));
                                consumeSbLds(0, r0); r0 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 3u, static_cast<std::uint32_t>(col));
                                consumeSbLds(1, r1); r1 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 4u, static_cast<std::uint32_t>(col));
                                consumeSbLds(2, r2);
                                consumeSbLds(3, r0);
                                consumeSbLds(4, r1);
                                store_fn(0, col, acc);
                                return;
                            }
                        }
                        auto rA = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 0u, static_cast<std::uint32_t>(col));
                        int b = 0;
#pragma unroll 1
                        for (; b + 1 < bpr; b += 2)
                        {
                            const auto rB = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            consumeSbLds(b, rA);
                            if (b + 2 < bpr)
                                rA = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                            consumeSbLds(b + 1, rB);
                        }
                        if (b < bpr)
                            consumeSbLds(b, rA);
                    }
                    else
                    {
                        const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                            up, 0u, static_cast<std::uint32_t>(bpr), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = 0; b < bpr; ++b)
                        {
                            const auto raw = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 2>(
                                acc, raw, up, lin, decoder, nullptr, nullptr,
                                [&]() __attribute__((always_inline)) { return fast_cb::loadActInt4(rx_q8 + static_cast<std::size_t>(b) * 32u); },
                                [&]() __attribute__((always_inline)) { return fast_cb::loadActInt4(rx_q8 + static_cast<std::size_t>(b) * 32u + 16u); },
                                [&]() __attribute__((always_inline)) {
                                    const uint2 mu = fast_cb::loadG2<false>(rx_meta + b);
                                    return make_float2(__uint_as_float(mu.x), __uint_as_float(mu.y));
                                },
                                static_cast<std::uint32_t>(b), hsb);
                        }
                    }
                    store_fn(0, col, acc);
                    return;
                }
            }
            else if constexpr (FixedCB == 6 || FixedCB == 4 || FixedCB == 26)
            {
                if (__builtin_expect(use_lds && bpr == 5, 1))
                {
                    auto acc1 = [&](std::uint32_t bk, const fast_cb::FastBlockRaw<FixedCB> &rv) __attribute__((always_inline)) {
                        const std::uint32_t lin = bk * up.n + static_cast<std::uint32_t>(col);
                        acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 0>(
                            acc, rv, up, lin, decoder, nullptr, nullptr,
                            [&]() __attribute__((always_inline)) { return lds_q8_i4[bk * 2u]; },
                            [&]() __attribute__((always_inline)) { return lds_q8_i4[bk * 2u + 1u]; },
                            [&]() __attribute__((always_inline)) { return lds_meta_f2[bk]; });
                    };
                    auto r0 = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, 0u, static_cast<std::uint32_t>(col));
                    auto r1 = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, 1u, static_cast<std::uint32_t>(col));
                    auto r2 = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, 2u, static_cast<std::uint32_t>(col));
                    acc1(0u, r0); r0 = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, 3u, static_cast<std::uint32_t>(col));
                    acc1(1u, r1); r1 = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, 4u, static_cast<std::uint32_t>(col));
                    acc1(2u, r2);
                    acc1(3u, r0);
                    acc1(4u, r1);
                    store_fn(0, col, acc);
                    return;
                }
            }
#endif
            if constexpr (FixedCB == 7 || FixedCB == 8)
            {
#pragma unroll 1
                for (int b = 0; b < bpr; ++b)
                {
                    const auto raw = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    if (use_lds)
                    {
                        acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 0>(
                            acc, raw, up, lin, decoder, nullptr, nullptr,
                            [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2]; },
                            [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2 + 1]; },
                            [&]() __attribute__((always_inline)) { return lds_meta_f2[b]; });
                    }
                    else
                    {
                        std::int32_t w[8]; float s_lo = 0.0f, s_hi = 0.0f;
                        fast_cb::decodeFastBlock<FixedCB, 0>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                        accum1(b, w, s_lo, s_hi);
                    }
                }
            }
            else if (__builtin_expect(use_lds, 1))
            {
                auto consumeLds = [&](int b, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 0>(
                        acc, raw, up, lin, decoder, nullptr, nullptr,
                        [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2]; },
                        [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2 + 1]; },
                        [&]() __attribute__((always_inline)) { return lds_meta_f2[b]; });
                };
                auto rA = fast_cb::prefetchFastBlock<FixedCB, NT>(up, 0u, static_cast<std::uint32_t>(col));
#pragma unroll 1
                for (int b = 0; b + 1 < bpr; ++b)
                {
                    const auto rB = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                    consumeLds(b, rA);
                    rA = rB;
                }
                consumeLds(bpr - 1, rA);
            }
            else
            {
#pragma unroll 1
                for (int b = 0; b < bpr; ++b)
                {
                    const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                    std::int32_t w[8];
                    float s_lo = 0.0f, s_hi = 0.0f;
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                    accum1(b, w, s_lo, s_hi);
                }
            }
            store_fn(0, col, acc);
            return;
        }

        float acc[RMax]{};
        const int i4_row = bpr << 1;
        auto accumDownGmem = [&](int b, std::int32_t (&w)[8], float s_lo, float s_hi) __attribute__((always_inline)) {
            auto readA0 = [&](int r) __attribute__((always_inline)) {
                return fast_cb::loadActInt4(
                    x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) + static_cast<std::size_t>(b) * 32u);
            };
            auto readA1 = [&](int r) __attribute__((always_inline)) {
                return fast_cb::loadActInt4(
                    x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) + static_cast<std::size_t>(b) * 32u + 16u);
            };
            auto readMeta = [&](int r) __attribute__((always_inline)) {
                const uint2 mu = fast_cb::loadG2<false>(
                    x_meta + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(bpr) + static_cast<std::size_t>(b));
                return make_float2(__uint_as_float(mu.x), __uint_as_float(mu.y));
            };
            fast_cb::accumulateFastBlockRows<FixedCB, RMax>(acc, r_count, w, s_lo, s_hi, readA0, readA1, readMeta);
        };
        constexpr bool kDownMultiPipe2 =
            (FixedCB != 7 && FixedCB != 8 && FixedCB != 12 && FixedCB != 13 && FixedCB != 14);
#if defined(__GFX9__)
        if constexpr (fast_cb::kHasSuperblockLayout<FixedCB> && FixedCB != 7 && FixedCB != 8)
        {
            if (__builtin_expect(up.is_sb != 0u && bpr <= 8, 1))
            {
                const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                    up, 0u, static_cast<std::uint32_t>(bpr), static_cast<std::uint32_t>(col));
                if (__builtin_expect(use_lds, 1))
                {
                    auto csSbNoD8 = [&](int b, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        auto rdA0 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2]; };
                        auto rdA1 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2 + 1]; };
                        auto rdMt = [&](int r) __attribute__((always_inline)) { return lds_meta_f2[r * bpr + b]; };
                        if constexpr (FixedCB == 8)
                        {
                            std::int32_t w[8]; float s_lo = 0.0f, s_hi = 0.0f;
                            fast_cb::decodeFastBlock<FixedCB, 2>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                            fast_cb::accumulateFastBlockRows<FixedCB, RMax>(acc, r_count, w, s_lo, s_hi, rdA0, rdA1, rdMt);
                        }
                        else
                        {
                            fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, 2, RMax>(
                                acc, r_count, raw, up, lin, decoder, nullptr, nullptr,
                                rdA0, rdA1, rdMt, static_cast<std::uint32_t>(b), hsb);
                        }
                    };
                    if constexpr (kDownMultiPipe2)
                    {
                        auto rA = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 0u, static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = 0; b + 1 < bpr; ++b)
                        {
                            const auto rB = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            csSbNoD8(b, rA);
                            rA = rB;
                        }
                        csSbNoD8(bpr - 1, rA);
                    }
                    else
                    {
#pragma unroll 1
                        for (int b = 0; b < bpr; ++b)
                            csSbNoD8(b, fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
                    }
                }
                else
                {
#pragma unroll 1
                    for (int b = 0; b < bpr; ++b)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        std::int32_t w[8]; float s_lo = 0.0f, s_hi = 0.0f;
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB, 2>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                        accumDownGmem(b, w, s_lo, s_hi);
                    }
                }
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) store_fn(r, col, acc[r]);
                return;
            }
        }
#endif
        if (__builtin_expect(use_lds, 1))
        {
            auto csNoD8 = [&](int b, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                auto rdA0 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2]; };
                auto rdA1 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2 + 1]; };
                auto rdMt = [&](int r) __attribute__((always_inline)) { return lds_meta_f2[r * bpr + b]; };
                if constexpr (FixedCB == 8 || FixedCB == 7)
                {
                    std::int32_t w[8]; float s_lo = 0.0f, s_hi = 0.0f;
                    fast_cb::decodeFastBlock<FixedCB, 0>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                    fast_cb::accumulateFastBlockRows<FixedCB, RMax>(acc, r_count, w, s_lo, s_hi, rdA0, rdA1, rdMt);
                }
                else
                {
                    fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, 0, RMax>(
                        acc, r_count, raw, up, lin, decoder, nullptr, nullptr, rdA0, rdA1, rdMt);
                }
            };
#if defined(__GFX9__)
            if constexpr (kDownMultiPipe2 && !fast_cb::kHasSuperblockLayout<FixedCB> && FixedCB != 19)
#else
            if constexpr (kDownMultiPipe2 && !fast_cb::kHasSuperblockLayout<FixedCB>)
#endif
            {
                auto rA = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, 0u, static_cast<std::uint32_t>(col));
#pragma unroll 1
                for (int b = 0; b + 1 < bpr; ++b)
                {
                    const auto rB = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                    csNoD8(b, rA);
                    rA = rB;
                }
                csNoD8(bpr - 1, rA);
            }
            else
            {
#pragma unroll 1
                for (int b = 0; b < bpr; ++b)
                    csNoD8(b, fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
            }
        }
        else
        {
#pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                std::int32_t w[8];
                float s_lo = 0.0f, s_hi = 0.0f;
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                accumDownGmem(b, w, s_lo, s_hi);
            }
        }
#pragma unroll
        for (int r = 0; r < RMax; ++r)
            if (r < r_count) store_fn(r, col, acc[r]);
        }
    }

    /** @brief Compact 1-row 0-ULP Phase-6 fallback for exotic `!direct_ok` shapes (`kb < bpr` or `bpr > 32`). */
    template <int FixedCB>
    __device__ __forceinline__ float fallbackDownProjRow1024(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int k_partitions,
        int col,
        int N,
        int K,
        int src_row,
        const std::int8_t *x_q8,
        const float2 *x_meta,
        rocm_q8_residual::NativeDecoder &decoder) noexcept
    {
        const int bpr = K >> 5;
        const int kb = (k_partitions < 1) ? 1 : (k_partitions > bpr ? bpr : k_partitions);
        const int bpp = (bpr + kb - 1) / kb;
        const int actual_parts = (bpr + bpp - 1) / bpp;
        const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(N));
        const std::int8_t *rx_q8 = x_q8 + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(K);
        const float2 *rx_meta = x_meta + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(bpr);
        float total = 0.0f;
#pragma unroll 1
        for (int p = 0; p < actual_parts; ++p)
        {
            const int b0 = p * bpp;
            const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
            float part = 0.0f;
#pragma unroll 1
            for (int b = b0; b < b1; ++b)
            {
                const auto cur = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                std::int32_t w[8];
                float s_lo = 0.0f, s_hi = 0.0f;
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                part = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                    part, w, s_lo, s_hi,
                    fast_cb::loadActInt4(rx_q8 + static_cast<std::size_t>(b) * 32u),
                    fast_cb::loadActInt4(rx_q8 + static_cast<std::size_t>(b) * 32u + 16u),
                    rx_meta[b]);
            }
            total = rocm_native_quantised_accumulate_rn(total, part);
        }
        return total;
    }

    /** @brief Dynamic CTA tile claim (batch = 1 for P5, batch = 4 for P6 quadrants). */
    template <unsigned Batch = 1u>
    __device__ __forceinline__ int claimNextTile1024(
        std::uint32_t *counter, int total_tiles, std::uint32_t &lds_slot) noexcept
    {
        if (threadIdx.x == 0u)
            lds_slot = atomicAdd(counter, Batch);
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        const int t = static_cast<int>(__builtin_amdgcn_readfirstlane(lds_slot));
        return (t < total_tiles) ? t : -1;
    }

} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
