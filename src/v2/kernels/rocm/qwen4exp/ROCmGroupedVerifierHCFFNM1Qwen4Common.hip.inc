/**
 * @file ROCmGroupedVerifierHCFFNM1Qwen4Common.hip.inc
 * @brief Shared roofline M=1 persistent cooperative HC+FFN+MoE megakernel template for Qwen4-35B-A3B
 *        (`H=2048, R=256, E=256, topK=8, Fr=Fs in {128 (4xMI50 TP=4), 512 (1xMI50)}`).
 *
 * Key gfx906 (MI50) roofline invariants:
 *   - `.text` kept strictly `< 32 KB` L1I cliff via cold `noinline` fallback for non-superblock `Q4_1`/`Q5_1`
 *     and `NativeQuantised` HC injection, keeping hot `Q4_K/Q5_K/Q6_K/Q8_0` + `FP32` injection compact.
 *   - Full 16-wave `P1P2` (`HC_Down`: 8 K-groups x 2 blks x 2 col-waves) and full 16-wave `P3`
 *     (`HC_Up`: 4 branches x 4 K-splits x 2 blks), 100% 0-ULP bit-identical ascending FP32 reduction order.
 *   - All zero-reuse quantized weights use `slc`-only (`aux=2`: L1D-cached, L2-bypassed) so MI50's 4 MB L2
 *     stays 100% resident for hot activations (`normalized_out`, `hcDownPartials`, `mixed_out`, `rt_q8`, KV).
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN1024Common.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmInlinePeerPushP4Small.cuh"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    __device__ __attribute__((noinline)) float q4m1Dot4BlocksPerBlockCold(
        int cb,
        std::uint32_t N,
        const std::uint8_t *payload,
        const void *scales,
        const void *mins,
        std::uint32_t col_u,
        int b0,
        const int4 *lds_q8_i4,
        const float2 *lds_meta,
        float init_acc,
        int n_blks = 4,
        float *terms_out = nullptr,
        int term_stride = 0) noexcept
    {
        const auto r_p = fast_cb::makeSlcBufferRsrc(payload);
        const auto r_s = fast_cb::makeSlcBufferRsrc(scales);
        const auto r_m = fast_cb::makeSlcBufferRsrc(mins);
        float acc = init_acc;
#pragma unroll 1
        for (int j = 0; j < n_blks; ++j)
        {
            const int bk = b0 + j;
            const std::uint32_t lin = static_cast<std::uint32_t>(bk) * N + col_u;
            const float s_lo = __half2float(__ushort_as_half(fast_cb::loadBufSlc16(r_s, lin * 2u)));
            const float s_mn = __half2float(__ushort_as_half(fast_cb::loadBufSlc16(r_m, lin * 2u)));
            const int4 a0 = lds_q8_i4[bk << 1];
            const int4 a1 = lds_q8_i4[(bk << 1) | 1];
            int dv = 0;
            if (cb == 7)
            {
                const std::uint32_t po = lin * 20u;
                const uint4 pv = fast_cb::loadBufSlc4(r_p, po);
                const std::uint32_t qv = fast_cb::loadBufSlc32(r_p, po + 16u);
                dv = rocm_integer_contract::signedDot4(a0.x, static_cast<int>((pv.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 0) & 0xFu)), 0);
                dv = rocm_integer_contract::signedDot4(a0.y, static_cast<int>((pv.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 4) & 0xFu)), dv);
                dv = rocm_integer_contract::signedDot4(a0.z, static_cast<int>((pv.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 8) & 0xFu)), dv);
                dv = rocm_integer_contract::signedDot4(a0.w, static_cast<int>((pv.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 12) & 0xFu)), dv);
                dv = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(((pv.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 16) & 0xFu)), dv);
                dv = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(((pv.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 20) & 0xFu)), dv);
                dv = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(((pv.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 24) & 0xFu)), dv);
                dv = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(((pv.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 28) & 0xFu)), dv);
            }
            else
            {
                const uint4 pv = fast_cb::loadBufSlc4(r_p, lin * 16u);
                dv = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(pv.x & 0x0F0F0F0Fu), 0);
                dv = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(pv.y & 0x0F0F0F0Fu), dv);
                dv = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(pv.z & 0x0F0F0F0Fu), dv);
                dv = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(pv.w & 0x0F0F0F0Fu), dv);
                dv = rocm_integer_contract::signedDot4(a1.x, static_cast<int>((pv.x >> 4u) & 0x0F0F0F0Fu), dv);
                dv = rocm_integer_contract::signedDot4(a1.y, static_cast<int>((pv.y >> 4u) & 0x0F0F0F0Fu), dv);
                dv = rocm_integer_contract::signedDot4(a1.z, static_cast<int>((pv.z >> 4u) & 0x0F0F0F0Fu), dv);
                dv = rocm_integer_contract::signedDot4(a1.w, static_cast<int>((pv.w >> 4u) & 0x0F0F0F0Fu), dv);
            }
            const float2 mt = lds_meta[bk];
            const float term = device_native_quantised_contract::accumulate(
                device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x),
                device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mt.y), s_mn, mt.x));
            if (terms_out)
                terms_out[j * term_stride] = term;
            else
                acc = device_fp32_contract::add(acc, term);
        }
        return acc;
    }

    __device__ __attribute__((noinline)) void q4m1RunQ8InjectionCold(
        const DeviceNativeQuantisedMatrixDesc &inj_q,
        const std::int8_t *norm_q8,
        const float2 *norm_meta,
        int col,
        int w8,
        int lane,
        float *lds_aux) noexcept
    {
        if (lane < 32)
        {
            const int b = (w8 << 5) | lane;
            const auto up_i = fast_cb::hoistUniformPlanes(inj_q, 4u);
            const std::uint32_t lin = static_cast<std::uint32_t>(b) * 4u + static_cast<std::uint32_t>(col);
            const uint4 w0 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u);
            const uint4 w1 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u + 16u);
            const float ws = __half2float(__ushort_as_half(
                fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up_i.scales) + lin)));
            const int4 a0 = fast_cb::loadActInt4(norm_q8 + static_cast<std::size_t>(b) * 32u);
            const int4 a1 = fast_cb::loadActInt4(norm_q8 + static_cast<std::size_t>(b) * 32u + 16u);
            const float as = fast_cb::uniformPtr(norm_meta)[b].x;
            int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
            d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
            d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
            d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
            d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
            d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
            d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
            d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
            lds_aux[b] = device_native_quantised_contract::singleScaleBlock(d, ws, as);
        }
    }

    /**
     * @brief Exact 4-block (`128`-element) dot-product accumulation for `CB in {5, 7, 8, 19}` from LDS Q8 activations.
     *
     * Uses `slc`-only (`aux=2`, L1D-cached, L2-bypassed) buffer loads so MI50's 4 MB L2 stays hot for activations.
     */
    template <int CB, std::uint32_t N, int NumBlocks = 4, bool StoreTerms = false, typename PlanesT>
    __device__ __forceinline__ float q4m1Dot4BlocksFromLds(
        const PlanesT &up,
        std::uint32_t col_u,
        int b0,
        const int4 *lds_q8_i4,
        const float2 *lds_meta,
        float init_acc = 0.0f,
        float *terms_out = nullptr,
        int term_stride = 0) noexcept
    {
        static_assert(NumBlocks == 2 || NumBlocks == 4, "q4m1Dot4BlocksFromLds supports 2 or 4 blocks");
        const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
        const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
        float acc = init_acc;
        auto emitTerm = [&](int j, float term) __attribute__((always_inline)) {
            if constexpr (StoreTerms)
                terms_out[j * term_stride] = term;
            else
                acc = device_fp32_contract::add(acc, term);
        };

        if constexpr (CB == 19)
        {
            const std::uint32_t pv0 = col_u << 5u;
            const std::uint32_t sv0 = (col_u & ~1u) << 1u;
            const bool odd = (col_u & 1u) != 0u;
            auto ld = [&](int j, uint4 &w0, uint4 &w1, std::uint32_t &s32) __attribute__((always_inline)) {
                const std::uint32_t bku = static_cast<std::uint32_t>(b0 + j);
                const std::uint32_t po = bku * (N << 5u);
                w0 = fast_cb::loadBufSlc4(r_p, pv0, po);
                w1 = fast_cb::loadBufSlc4(r_p, pv0 | 16u, po);
                s32 = fast_cb::loadBufL1D32(r_s, sv0 + bku * (N << 1u));
            };
            auto cs = [&](int j, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) {
                const int bk = b0 + j;
                const int4 a0 = lds_q8_i4[bk << 1];
                const int4 a1 = lds_q8_i4[(bk << 1) | 1];
                int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                const std::uint16_t sv = odd
                    ? static_cast<std::uint16_t>(s32 >> 16u)
                    : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                emitTerm(j, device_native_quantised_contract::singleScaleBlock(
                                d, __half2float(__ushort_as_half(sv)), lds_meta[bk].x));
            };
            if constexpr (NumBlocks == 2)
            {
                uint4 w0A{}, w1A{}, w0B{}, w1B{};
                std::uint32_t sA = 0u, sB = 0u;
                ld(0, w0A, w1A, sA);
                ld(1, w0B, w1B, sB);
                cs(0, w0A, w1A, sA);
                cs(1, w0B, w1B, sB);
            }
            else
            {
                uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, w0A, w1A, sA);
                ld(1, w0B, w1B, sB);
                ld(2, w0C, w1C, sC);
                cs(0, w0A, w1A, sA);
                ld(3, w0A, w1A, sA);
                cs(1, w0B, w1B, sB);
                cs(2, w0C, w1C, sC);
                cs(3, w0A, w1A, sA);
            }
        }
        else if constexpr (CB == 8)
        {
            const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
            const std::uint32_t idx0 = (static_cast<std::uint32_t>(b0) + up.sb_phase) >> 3u;
            const std::uint32_t idx1 = (static_cast<std::uint32_t>(b0 + NumBlocks - 1) + up.sb_phase) >> 3u;
            const float d0 = __half2float(__ushort_as_half(
                fast_cb::loadBufL1D16(r_m, (idx0 * N + col_u) * 2u)));
            const float d1 = (idx1 != idx0)
                ? __half2float(__ushort_as_half(fast_cb::loadBufL1D16(r_m, (idx1 * N + col_u) * 2u)))
                : d0;
            const std::uint32_t sc_sh = up.code_shift & 7u;
            auto ld = [&](int j, uint4 &ql, uint2 &qh, std::uint32_t &sw) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(b0 + j) * N + col_u;
                const std::uint32_t po = lin * 24u;
                ql = fast_cb::loadBufSlc4(r_p, po);
                qh = fast_cb::loadBufSlc2(r_p, po + 16u);
                sw = fast_cb::loadBufL1D32(r_s, (up.code_shift + lin * 16u) >> 3u);
            };
            auto cs = [&](int j, const uint4 &ql, const uint2 &qh, std::uint32_t sw) __attribute__((always_inline)) {
                const int bk = b0 + j;
                const float cur_d = (((static_cast<std::uint32_t>(bk) + up.sb_phase) >> 3u) == idx0) ? d0 : d1;
                const std::uint16_t cw = static_cast<std::uint16_t>((sw >> sc_sh) & 0xFFFFu);
                const float s_lo = device_fp32_contract::multiply(
                    cur_d, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                const float s_hi = device_fp32_contract::multiply(
                    cur_d, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                const int4 a0 = lds_q8_i4[bk << 1];
                const int4 a1 = lds_q8_i4[(bk << 1) | 1];
                int dlo = rocm_integer_contract::signedDot4(a0.x, fast_cb::decodeQ6Word(ql.x, (qh.x >> 0u) & 0xFFu), 0);
                dlo = rocm_integer_contract::signedDot4(a0.y, fast_cb::decodeQ6Word(ql.y, (qh.x >> 8u) & 0xFFu), dlo);
                dlo = rocm_integer_contract::signedDot4(a0.z, fast_cb::decodeQ6Word(ql.z, (qh.x >> 16u) & 0xFFu), dlo);
                dlo = rocm_integer_contract::signedDot4(a0.w, fast_cb::decodeQ6Word(ql.w, (qh.x >> 24u) & 0xFFu), dlo);
                int dhi = rocm_integer_contract::signedDot4(a1.x, fast_cb::decodeQ6Word(ql.x >> 4u, (qh.y >> 0u) & 0xFFu), 0);
                dhi = rocm_integer_contract::signedDot4(a1.y, fast_cb::decodeQ6Word(ql.y >> 4u, (qh.y >> 8u) & 0xFFu), dhi);
                dhi = rocm_integer_contract::signedDot4(a1.z, fast_cb::decodeQ6Word(ql.z >> 4u, (qh.y >> 16u) & 0xFFu), dhi);
                dhi = rocm_integer_contract::signedDot4(a1.w, fast_cb::decodeQ6Word(ql.w >> 4u, (qh.y >> 24u) & 0xFFu), dhi);
                emitTerm(j, device_native_quantised_contract::dualScaleBlock(
                                dlo, dhi, s_lo, s_hi, lds_meta[bk].x));
            };
            uint4 qlA{}, qlB{};
            uint2 qhA{}, qhB{};
            std::uint32_t swA = 0u, swB = 0u;
            ld(0, qlA, qhA, swA);
            ld(1, qlB, qhB, swB); cs(0, qlA, qhA, swA);
            if constexpr (NumBlocks == 4)
            {
                ld(2, qlA, qhA, swA); cs(1, qlB, qhB, swB);
                ld(3, qlB, qhB, swB); cs(2, qlA, qhA, swA);
                cs(3, qlB, qhB, swB);
            }
            else
            {
                cs(1, qlB, qhB, swB);
            }
        }
        else if constexpr (CB == 7)
        {
            if (__builtin_expect(up.is_sb != 0u, 1))
            {
                const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
                const std::uint32_t idx0 = (static_cast<std::uint32_t>(b0) + up.sb_phase) >> 3u;
                const std::uint32_t idx1 = (static_cast<std::uint32_t>(b0 + NumBlocks - 1) + up.sb_phase) >> 3u;
                const std::uint32_t wm0 = fast_cb::loadBufL1D32(r_m, (idx0 * N + col_u) * 4u);
                const std::uint32_t wm1 = (idx1 != idx0)
                    ? fast_cb::loadBufL1D32(r_m, (idx1 * N + col_u) * 4u)
                    : wm0;
                const float d0 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wm0 & 0xFFFFu)));
                const float m0 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(wm0 >> 16u)));
                const float d1 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wm1 & 0xFFFFu)));
                const float m1 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(wm1 >> 16u)));
                const std::uint32_t sc_sh = (up.code_shift + ((col_u & 1u) << 2u)) & 7u;
                auto ld = [&](int j, uint4 &pv, std::uint32_t &qv, std::uint32_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(b0 + j) * N + col_u;
                    const std::uint32_t po = lin * 20u;
                    pv = fast_cb::loadBufSlc4(r_p, po);
                    qv = fast_cb::loadBufSlc32(r_p, po + 16u);
                    sv = fast_cb::loadBufL1D32(r_s, (up.code_shift + lin * 12u) >> 3u);
                };
                auto cs = [&](int j, const uint4 &pv, std::uint32_t qv, std::uint32_t sv) __attribute__((always_inline)) {
                    const int bk = b0 + j;
                    const bool is_sb0 = (((static_cast<std::uint32_t>(bk) + up.sb_phase) >> 3u) == idx0);
                    const std::uint32_t code = (sv >> sc_sh) & 0xFFFu;
                    const float s_lo = __fadd_rn(__half2float(__float2half_rn((is_sb0 ? d0 : d1) * static_cast<float>(code & 63u))), 0.0f);
                    const float s_mn = __fadd_rn(__half2float(__float2half_rn((is_sb0 ? m0 : m1) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                    const int4 a0 = lds_q8_i4[bk << 1];
                    const int4 a1 = lds_q8_i4[(bk << 1) | 1];
                    int dv = rocm_integer_contract::signedDot4(a0.x, static_cast<int>((pv.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 0) & 0xFu)), 0);
                    dv = rocm_integer_contract::signedDot4(a0.y, static_cast<int>((pv.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 4) & 0xFu)), dv);
                    dv = rocm_integer_contract::signedDot4(a0.z, static_cast<int>((pv.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 8) & 0xFu)), dv);
                    dv = rocm_integer_contract::signedDot4(a0.w, static_cast<int>((pv.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 12) & 0xFu)), dv);
                    dv = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(((pv.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 16) & 0xFu)), dv);
                    dv = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(((pv.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 20) & 0xFu)), dv);
                    dv = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(((pv.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 24) & 0xFu)), dv);
                    dv = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(((pv.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 28) & 0xFu)), dv);
                    const float2 mt = lds_meta[bk];
                    emitTerm(j, device_native_quantised_contract::accumulate(
                                    device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x),
                                    device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mt.y), s_mn, mt.x)));
                };
                uint4 pA{}, pB{};
                std::uint32_t qA = 0u, qB = 0u, sA = 0u, sB = 0u;
                ld(0, pA, qA, sA);
                ld(1, pB, qB, sB); cs(0, pA, qA, sA);
                if constexpr (NumBlocks == 4)
                {
                    ld(2, pA, qA, sA); cs(1, pB, qB, sB);
                    ld(3, pB, qB, sB); cs(2, pA, qA, sA);
                    cs(3, pB, qB, sB);
                }
                else
                {
                    cs(1, pB, qB, sB);
                }
            }
            else
            {
                acc = q4m1Dot4BlocksPerBlockCold(
                    7, N, up.payload, up.scales, up.mins, col_u, b0, lds_q8_i4, lds_meta, acc,
                    NumBlocks, StoreTerms ? terms_out : nullptr, term_stride);
            }
        }
        else if constexpr (CB == 5)
        {
            if (__builtin_expect(up.is_sb != 0u, 1))
            {
                const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
                const std::uint32_t idx0 = (static_cast<std::uint32_t>(b0) + up.sb_phase) >> 3u;
                const std::uint32_t idx1 = (static_cast<std::uint32_t>(b0 + NumBlocks - 1) + up.sb_phase) >> 3u;
                const std::uint32_t wm0 = fast_cb::loadBufL1D32(r_m, (idx0 * N + col_u) * 4u);
                const std::uint32_t wm1 = (idx1 != idx0)
                    ? fast_cb::loadBufL1D32(r_m, (idx1 * N + col_u) * 4u)
                    : wm0;
                const float d0 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wm0 & 0xFFFFu)));
                const float m0 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(wm0 >> 16u)));
                const float d1 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wm1 & 0xFFFFu)));
                const float m1 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(wm1 >> 16u)));
                const std::uint32_t sc_sh = (up.code_shift + ((col_u & 1u) << 2u)) & 7u;
                auto ld = [&](int j, uint4 &pv, std::uint32_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(b0 + j) * N + col_u;
                    pv = fast_cb::loadBufSlc4(r_p, lin * 16u);
                    sv = fast_cb::loadBufL1D32(r_s, (up.code_shift + lin * 12u) >> 3u);
                };
                auto cs = [&](int j, const uint4 &pv, std::uint32_t sv) __attribute__((always_inline)) {
                    const int bk = b0 + j;
                    const bool is_sb0 = (((static_cast<std::uint32_t>(bk) + up.sb_phase) >> 3u) == idx0);
                    const std::uint32_t code = (sv >> sc_sh) & 0xFFFu;
                    const float s_lo = __fadd_rn(__half2float(__float2half_rn((is_sb0 ? d0 : d1) * static_cast<float>(code & 63u))), 0.0f);
                    const float s_mn = __fadd_rn(__half2float(__float2half_rn((is_sb0 ? m0 : m1) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                    const int4 a0 = lds_q8_i4[bk << 1];
                    const int4 a1 = lds_q8_i4[(bk << 1) | 1];
                    int dv = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(pv.x & 0x0F0F0F0Fu), 0);
                    dv = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(pv.y & 0x0F0F0F0Fu), dv);
                    dv = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(pv.z & 0x0F0F0F0Fu), dv);
                    dv = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(pv.w & 0x0F0F0F0Fu), dv);
                    dv = rocm_integer_contract::signedDot4(a1.x, static_cast<int>((pv.x >> 4u) & 0x0F0F0F0Fu), dv);
                    dv = rocm_integer_contract::signedDot4(a1.y, static_cast<int>((pv.y >> 4u) & 0x0F0F0F0Fu), dv);
                    dv = rocm_integer_contract::signedDot4(a1.z, static_cast<int>((pv.z >> 4u) & 0x0F0F0F0Fu), dv);
                    dv = rocm_integer_contract::signedDot4(a1.w, static_cast<int>((pv.w >> 4u) & 0x0F0F0F0Fu), dv);
                    const float2 mt = lds_meta[bk];
                    emitTerm(j, device_native_quantised_contract::accumulate(
                                    device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x),
                                    device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mt.y), s_mn, mt.x)));
                };
                if constexpr (NumBlocks == 2)
                {
                    uint4 pA{}, pB{};
                    std::uint32_t sA = 0u, sB = 0u;
                    ld(0, pA, sA);
                    ld(1, pB, sB);
                    cs(0, pA, sA);
                    cs(1, pB, sB);
                }
                else
                {
                    uint4 pA{}, pB{}, pC{};
                    std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                    ld(0, pA, sA);
                    ld(1, pB, sB);
                    ld(2, pC, sC);
                    cs(0, pA, sA);
                    ld(3, pA, sA);
                    cs(1, pB, sB);
                    cs(2, pC, sC);
                    cs(3, pA, sA);
                }
            }
            else
            {
                acc = q4m1Dot4BlocksPerBlockCold(
                    5, N, up.payload, up.scales, up.mins, col_u, b0, lds_q8_i4, lds_meta, acc,
                    NumBlocks, StoreTerms ? terms_out : nullptr, term_stride);
            }
        }
        return acc;
    }
#endif

    template <bool RouterFP16, int RoutedGuCB, int RoutedDnCB, int Fr>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCFFNM1Qwen4Kernel(GroupedVerifierHCFFNInvocation inv)
    {
        static_assert(RoutedGuCB == 5 || RoutedGuCB == 7 || RoutedGuCB == 8 || RoutedGuCB == 19,
                      "Qwen4 M1 HCFFN supports Q4_K/Q5_K/Q6_K/Q8_0 routed gate/up");
        static_assert(RoutedDnCB == 7 || RoutedDnCB == 8 || RoutedDnCB == 19,
                      "Qwen4 M1 HCFFN supports Q5_K/Q6_K/Q8_0 routed down");
        static_assert(Fr == 128 || Fr == 512, "Qwen4 M1 HCFFN supports Fr=Fs=128 (TP=4) and Fr=Fs=512 (1xMI50)");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2048;
        constexpr int R = 256;
        constexpr int E = 256;
        constexpr int kTopK = 8;
        constexpr int kGrid = 56;
        constexpr int Fs = Fr;
        constexpr int kShBlks = Fs >> 5; // 4 for TP=4, 16 for 1xMI50
        // [0..15360):     phase-local workspace
        // [15360..17408): persistent lds_mq8[2048 B]
        // [17408..17920): persistent lds_mmeta[64 x float2 = 512 B]
        // [17920..18048): persistent lds_eid[8], lds_wt[8], lds_loc[8]
        // [18048..18624): persistent lds_sh_q8[Fs B] + lds_sh_sc[kShBlks * 4 B] (<= 576 B)
        __shared__ alignas(64) std::uint8_t lds_raw[19456];

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        if (live == 0)
        {
            const int col = bid * 64 + lane;
            if (wave == 0 && bid < 32)
            {
                if (inv.routed_out) inv.routed_out[col] = 0.0f;
                if (inv.shared_output) inv.shared_output[col] = 0.0f;
                inv.combined_out[col] = 0.0f;
            }
            return;
        }

        std::size_t hc_tail = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, 1, H, R, hc_tail);
        const HCFFN1024ScratchLayout sc{hc_sc, hc_tail, 1, H, E, kTopK, Fr, Fs};
        const auto *rt = fast_cb::uniformPtr(reinterpret_cast<const DeviceMoELayerRuntimeView *>(inv.runtime_layer));
        const std::uint32_t exec_bank_idx = __builtin_amdgcn_readfirstlane(
            router_native::runtime_require_decode_execution_bank(rt));
        const DeviceMoEPlacementBankView *banks = fast_cb::uniformPtr(router_native::runtime_placement_banks(rt));
        if (!banks)
            __builtin_trap();
        const DeviceMoEPlacementBankView &bank = *fast_cb::uniformPtr(&banks[exec_bank_idx]);
        unsigned bp = 0u;

        // =====================================================================
        // Phase 1+2 (ZERO Bar 0): In-CTA BranchRMSNorm (H=2048) -> 16-wave L2-bypassed HC_Down
        // =====================================================================
        const int norm_br = __builtin_amdgcn_readfirstlane(bid / 14);
        const int br_loc = __builtin_amdgcn_readfirstlane(bid - norm_br * 14);
        const bool is_br_owner = (br_loc == 0);
        const std::size_t norm_base = static_cast<std::size_t>(norm_br) * 2048u;
        float4 def_p4{};
        {
            constexpr int kDownStride = 76;
            const int br = norm_br;
            auto *lds_q8_u32 = reinterpret_cast<unsigned *>(lds_raw);
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            float *lds_sc = reinterpret_cast<float *>(lds_raw + 2048u);
            float *lds_red = reinterpret_cast<float *>(lds_raw + 2304u);
            float *lds_vals = reinterpret_cast<float *>(lds_raw + 4096u);
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);

            float4 my_g4{};
            if (tid < 512)
            {
                const uint4 gu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.hc.norm_gain + norm_base) + (tid << 2));
                my_g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                    __uint_as_float(gu.z), __uint_as_float(gu.w));
                if (inv.hc.has_previous_write)
                {
                    const uint4 rvu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.hc.prev_write_residual + norm_base) + (tid << 2));
                    const uint4 bvu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.hc.prev_write_block) + (tid << 2));
                    const float gate = qwen4exp::branch_norm_native::residualGate(
                        __uint_as_float(__builtin_amdgcn_readfirstlane(
                            fast_cb::loadG32<false>(inv.hc.prev_write_gates + br))));
                    def_p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                    def_p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                    def_p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                    def_p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                }
                else
                {
                    const uint4 svu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.hc.trunk_out + norm_base) + (tid << 2));
                    def_p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                         __uint_as_float(svu.z), __uint_as_float(svu.w));
                }
                lds_vals4[tid] = def_p4;
            }
            // Phase 1 VMEM loads are now consumed (vmcnt==0); issue cold HBM2 HC_Down loads BEFORE
            // squareSum + inv_rms + Q8 quantize (which have ZERO VMEM loads!) so they overlap 100%!
            const int pc0 = __builtin_amdgcn_readfirstlane((br << 10) + (((br_loc * 512) / 14) << 1));
            const int pc1 = __builtin_amdgcn_readfirstlane((br << 10) + ((((br_loc + 1) * 512) / 14) << 1));
            const int pc_cnt = pc1 - pc0;
            const int wg = __builtin_amdgcn_readfirstlane(wave >> 1); // 0..7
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
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.scales));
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
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_red[0], 2048, inv.hc.hc_eps);
                float4 n4{
                    qwen4exp::branch_norm_native::normalizedElement(def_p4.x, inv_rms, my_g4.x),
                    qwen4exp::branch_norm_native::normalizedElement(def_p4.y, inv_rms, my_g4.y),
                    qwen4exp::branch_norm_native::normalizedElement(def_p4.z, inv_rms, my_g4.z),
                    qwen4exp::branch_norm_native::normalizedElement(def_p4.w, inv_rms, my_g4.w)};
                if (is_br_owner)
                    reinterpret_cast<float4 *>(inv.hc.normalized_out + norm_base)[tid] = n4;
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
                    *reinterpret_cast<unsigned *>(sc.hc.normQ8() + norm_base + static_cast<std::size_t>(tid << 2)) = packed;
                    int sum = (q0 + q1) + (q2 + q3);
                    sum += __shfl_xor(sum, 4, 8);
                    sum += __shfl_xor(sum, 2, 8);
                    sum += __shfl_xor(sum, 1, 8);
                    if ((tid & 7) == 0)
                        sc.hc.normMeta()[(norm_base >> 5) + static_cast<std::size_t>(tid >> 3)] =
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
                sc.hc.hcDownPartials()[pc0 + tid] = s;
            }
        }
        gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);
        if (is_br_owner && inv.hc.has_previous_write && tid < 512)
            reinterpret_cast<float4 *>(inv.hc.trunk_out + norm_base)[tid] = def_p4;

        // =====================================================================
        // Phase 3: vmcnt-FIFO-safe HBM2-overlapped 16-wave L2-bypassed TwoTermQ8 HC_Up + Read
        // =====================================================================
        {
            auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);
            auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 256u);
            const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 256u);
            float *lds_ps = reinterpret_cast<float *>(lds_raw + 512u);
            float *lds_rs = reinterpret_cast<float *>(lds_raw + 544u);
            constexpr int kUpColStride = 40;
            float *lds_tp = reinterpret_cast<float *>(lds_raw + 640u); // 4 * 7 * 40 * 2 * 4 = 8,960 B
            float *lds_tr = lds_tp + 4 * 7 * kUpColStride;

            const int ch0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / kGrid) << 1);
            const int ch1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / kGrid) << 1);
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
                    const std::uint32_t col_u = static_cast<std::uint32_t>(up_br * H + ch0 + lane);
                    const std::uint32_t pv0 = col_u << 5u;
                    const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                    up_odd = (col_u & 1u) != 0u;
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.payload));
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.scales));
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
                const float *dp = fast_cb::uniformPtr(sc.hc.hcDownPartials()) + col;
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
                issueUpLoads();
                if (bid == 0 && inv.hc.raw_down_out)
                    inv.hc.raw_down_out[col] = raw;
                const float scaled = raw * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (__builtin_expect(!isfinite(val), 0))
                    __builtin_trap();
                if (bid == 0 && inv.hc.activated_down_out)
                    inv.hc.activated_down_out[col] = val;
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
                const float *nr = inv.hc.normalized_out + (ch0 + tid);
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
                    if (inv.hc.read_logits_out != nullptr)
                        inv.hc.read_logits_out[br * 2048 + ch] = lg[br];
                }
                asm volatile("" : "+v"(ep_n0), "+v"(ep_n1), "+v"(ep_n2), "+v"(ep_n3));
                float m = 0.0f;
                m = appendReadBranch0ULP(m, lg[0], ep_n0);
                m = appendReadBranch0ULP(m, lg[1], ep_n1);
                m = appendReadBranch0ULP(m, lg[2], ep_n2);
                m = appendReadBranch0ULP(m, lg[3], ep_n3);
                inv.hc.mixed_out[ch] = m * 0.25f;
            }
            gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);
        }

        // =====================================================================
        // Phase 4a: Balanced 56-CTA Router (E=256) || SharedGU || Injection || SharedGateScalar
        // =====================================================================
        auto *lds_mq8_u32 = reinterpret_cast<unsigned *>(lds_raw + 15360u);
        const auto *lds_mq8_i4 = reinterpret_cast<const int4 *>(lds_raw + 15360u);
        auto *lds_mmeta = reinterpret_cast<float2 *>(lds_raw + 17408u);
        {
            constexpr int kPartStride = 33;
            constexpr int kShGuCtas = (Fr == 128) ? 16 : 32;
            constexpr int kInjStart = kShGuCtas;
            constexpr int kInjEnd = kInjStart + 4;
            constexpr int kShGateBid = kInjEnd; // 20 for TP=4, 36 for 1xMI50
            const float *mixed_base = fast_cb::uniformPtr(inv.hc.mixed_out);
            const auto *x_src4 = reinterpret_cast<const uint4 *>(mixed_base);
            auto *lds_x4 = reinterpret_cast<float4 *>(lds_raw);
            auto *lds_xh2_u2 = reinterpret_cast<uint2 *>(lds_raw);
            const auto *lds_xh2 = reinterpret_cast<const uint4 *>(lds_raw);
            float *lds_aux = reinterpret_cast<float *>(lds_raw + (RouterFP16 ? 10368u : 8192u));

            int e0 = 0, e_cnt = 0;
            if constexpr (Fr == 128)
            {
                // bid 0..20 (21 CTAs): 4 rows = 84; bid 21..52 (32 CTAs): 5 rows = 160; bid 53..55 (3): 4 = 12 -> 256!
                if (bid < 21) { e0 = bid * 4; e_cnt = 4; }
                else if (bid < 53) { e0 = 84 + (bid - 21) * 5; e_cnt = 5; }
                else { e0 = 244 + (bid - 53) * 4; e_cnt = 4; }
            }
            else
            {
                // bid 0..36 (37 CTAs): 4 rows = 148; bid 37..49 (13 CTAs): 6 rows = 78; bid 50..55 (6 CTAs): 5 = 30 -> 256!
                if (bid < 37) { e0 = bid * 4; e_cnt = 4; }
                else if (bid < 50) { e0 = 148 + (bid - 37) * 6; e_cnt = 6; }
                else { e0 = 226 + (bid - 50) * 5; e_cnt = 5; }
            }
            e0 = __builtin_amdgcn_readfirstlane(e0);
            e_cnt = __builtin_amdgcn_readfirstlane(e_cnt);

            uint4 rt_wA{}, rt_wB{}, rt_wC{};
            std::uint32_t rt_wb = 0u;
            unsigned rt_w_swz = 0u;
            if (tid < 512)
            {
                const uint4 xv = fast_cb::loadG4<false>(x_src4 + tid);
                const float4 x4 = make_float4(__uint_as_float(xv.x), __uint_as_float(xv.y),
                                              __uint_as_float(xv.z), __uint_as_float(xv.w));
                if constexpr (RouterFP16)
                {
                    const unsigned rp = static_cast<unsigned>(tid) >> 6u;
                    const unsigned jh2 = static_cast<unsigned>(tid) & 63u;
                    lds_xh2_u2[rp * (kPartStride * 2u) + jh2] = make_uint2(
                        packHalf2BitsExact(x4.x, x4.y),
                        packHalf2BitsExact(x4.z, x4.w));
                    // xv is now consumed (vmcnt==0); hoist cold HBM2 Router loads BEFORE Q8 quantize + workgroupJoin!
                    if (wave < e_cnt)
                    {
                        const int e = e0 + wave;
                        const auto *gate_base = fast_cb::uniformPtr(
                            static_cast<const std::uint32_t *>(inv.router_weights.floating_weights));
                        const auto r_wbuf = fast_cb::makeSlcBufferRsrc(gate_base + static_cast<std::size_t>(e) * 1024u);
                        const unsigned p_loc = static_cast<unsigned>(lane >> 3);
                        const unsigned r_loc = static_cast<unsigned>(lane & 7);
                        rt_w_swz = (p_loc << 3u) | (r_loc ^ p_loc);
                        rt_wb = static_cast<std::uint32_t>(p_loc * 32u + r_loc) * 16u;
                        rt_wA = fast_cb::loadBufSlc4(r_wbuf, rt_wb + 0u);
                        rt_wB = fast_cb::loadBufSlc4(r_wbuf, rt_wb + 128u);
                        rt_wC = fast_cb::loadBufSlc4(r_wbuf, rt_wb + 256u);
                    }
                }
                else
                {
                    lds_x4[tid] = x4;
                }
                float m = fmaxf(fmaxf(fabsf(x4.x), fabsf(x4.z)), fmaxf(fabsf(x4.y), fabsf(x4.w)));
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
                const float inv_s = device_fp32_contract::reciprocalPositive(scale);
                const int q0 = device_q8_activation_contract::quantizePreparedInverse(x4.x, inv_s);
                const int q1 = device_q8_activation_contract::quantizePreparedInverse(x4.y, inv_s);
                const int q2 = device_q8_activation_contract::quantizePreparedInverse(x4.z, inv_s);
                const int q3 = device_q8_activation_contract::quantizePreparedInverse(x4.w, inv_s);
                lds_mq8_u32[tid] = (static_cast<unsigned>(q0) & 0xFFu) | ((static_cast<unsigned>(q1) & 0xFFu) << 8u) |
                                   ((static_cast<unsigned>(q2) & 0xFFu) << 16u) | ((static_cast<unsigned>(q3) & 0xFFu) << 24u);
                int sum = (q0 + q1) + (q2 + q3);
                sum += __shfl_xor(sum, 4, 8);
                sum += __shfl_xor(sum, 2, 8);
                sum += __shfl_xor(sum, 1, 8);
                if ((tid & 7) == 0)
                    lds_mmeta[tid >> 3] = make_float2(scale, static_cast<float>(sum));
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (wave < e_cnt)
            {
                const int e = e0 + wave;
                if constexpr (RouterFP16)
                {
                    const auto *gate_base = fast_cb::uniformPtr(
                        static_cast<const std::uint32_t *>(inv.router_weights.floating_weights));
                    const auto r_wbuf = fast_cb::makeSlcBufferRsrc(gate_base + static_cast<std::size_t>(e) * 1024u);
                    uint4 *my_w = reinterpret_cast<uint4 *>(lds_raw + 4224u) + wave * 64;
                    float acc = 0.0f;
                    const unsigned ul = static_cast<unsigned>(lane);
                    const unsigned hb_i = ul * static_cast<unsigned>(kPartStride);
                    auto run_chunk = [&](unsigned j0, const uint4 &wc) __attribute__((always_inline)) {
                        my_w[rt_w_swz] = wc;
                        __builtin_amdgcn_wave_barrier();
                        if (lane < 8)
                        {
#pragma unroll
                            for (unsigned k = 0u; k < 8u; ++k)
                            {
                                const uint4 ww = my_w[(ul << 3u) | (k ^ ul)];
                                const uint4 xv = lds_xh2[hb_i + j0 + k];
                                acc = router_native::router_fp16_fdot2_pair(xv.x, ww.x, acc);
                                acc = router_native::router_fp16_fdot2_pair(xv.y, ww.y, acc);
                                acc = router_native::router_fp16_fdot2_pair(xv.z, ww.z, acc);
                                acc = router_native::router_fp16_fdot2_pair(xv.w, ww.w, acc);
                            }
                        }
                        __builtin_amdgcn_wave_barrier();
                    };
                    run_chunk(0u, rt_wA);
                    rt_wA = fast_cb::loadBufSlc4(r_wbuf, rt_wb + 384u);
                    run_chunk(8u, rt_wB);
                    run_chunk(16u, rt_wC);
                    run_chunk(24u, rt_wA);
                    const float tot = router_native::router_fp16_reduce_kparts8(acc);
                    if (lane == 0)
                        sc.routerLogits()[e] = tot;
                }
                else
                {
                    const float *w_row = fast_cb::uniformPtr(
                        static_cast<const float *>(inv.router_weights.floating_weights) +
                        static_cast<std::size_t>(e) * 2048u);
                    const auto r_w = fast_cb::makeSlcBufferRsrc(w_row);
                    const std::uint32_t voff = static_cast<std::uint32_t>(lane) << 4u;
                    float sum0 = 0.0f, sum1 = 0.0f;
                    auto accF4 = [&](float &dst, int off, const uint4 &w) __attribute__((always_inline)) {
                        const float4 xv = lds_x4[off];
                        dst += xv.x * __uint_as_float(w.x) + xv.y * __uint_as_float(w.y) +
                               xv.z * __uint_as_float(w.z) + xv.w * __uint_as_float(w.w);
                    };
                    uint4 w0 = fast_cb::loadBufSlc4(r_w, voff, 0u);
                    uint4 w1 = fast_cb::loadBufSlc4(r_w, voff, 1024u);
                    uint4 w2 = fast_cb::loadBufSlc4(r_w, voff, 2048u);
                    uint4 w3 = fast_cb::loadBufSlc4(r_w, voff, 3072u);
                    accF4(sum0, lane, w0);       w0 = fast_cb::loadBufSlc4(r_w, voff, 4096u);
                    accF4(sum1, 64 + lane, w1);  w1 = fast_cb::loadBufSlc4(r_w, voff, 5120u);
                    accF4(sum0, 128 + lane, w2); w2 = fast_cb::loadBufSlc4(r_w, voff, 6144u);
                    accF4(sum1, 192 + lane, w3); w3 = fast_cb::loadBufSlc4(r_w, voff, 7168u);
                    accF4(sum0, 256 + lane, w0);
                    accF4(sum1, 320 + lane, w1);
                    accF4(sum0, 384 + lane, w2);
                    accF4(sum1, 448 + lane, w3);
                    const float sr0 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum0);
                    const float sr1 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum1);
                    if (lane == 0)
                        sc.routerLogits()[e] = sr0 + sr1;
                }
            }
            else if (bid < kShGuCtas && wave >= 8 && ((Fr == 512) || wave < 12))
            {
                const bool is_up = (bid >= (kShGuCtas >> 1));
                const int tile = is_up ? (bid - (kShGuCtas >> 1)) : bid;
                const int part = (Fr == 128)
                    ? (((wave - 8) << 2) | (lane >> 4))
                    : (((wave - 8) << 1) | (lane >> 5));
                const int col_loc = (Fr == 128) ? (lane & 15) : (lane & 31);
                const int col = (Fr == 128) ? ((tile << 4) | col_loc) : ((tile << 5) | col_loc);
                const auto up_s = fast_cb::hoistUniformPlanes(
                    is_up ? inv.shared_up.quantised : inv.shared_gate.quantised, static_cast<std::uint32_t>(Fs));
                const float acc = q4m1Dot4BlocksFromLds<19, static_cast<std::uint32_t>(Fs)>(
                    up_s, static_cast<std::uint32_t>(col), part << 2, lds_mq8_i4, lds_mmeta);
                constexpr int kColTile = (Fr == 128) ? 16 : 32;
                lds_aux[part * kColTile + col_loc] = acc;
            }
            else if (bid >= kInjStart && bid < kInjEnd && wave >= 8 && inv.hc.injection_out != nullptr)
            {
                const int col = bid - kInjStart;
                const int w8 = wave - 8;
                if (__builtin_expect(inv.hc.injection.encoding == WeightEncoding::FP32, 1))
                {
                    if (w8 < 4)
                    {
                        const int t256 = (w8 << 6) | lane;
                        const float *x_g = fast_cb::uniformPtr(inv.hc.normalized_out);
                        const float *w_g = fast_cb::uniformPtr(
                            static_cast<const float *>(inv.hc.injection.floating_weights) +
                            static_cast<std::size_t>(col) * 8192u);
                        float partial = 0.0f;
#pragma unroll 1
                        for (int base = 0; base < 8192; base += 2048)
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
                        lds_aux[t256] = partial;
                    }
                }
                else if (inv.hc.injection.encoding == WeightEncoding::NativeQuantised)
                {
                    q4m1RunQ8InjectionCold(
                        inv.hc.injection.quantised, sc.hc.normQ8(), sc.hc.normMeta(), col, w8, lane, lds_aux);
                }
            }
            else if (bid == kShGateBid && wave >= 8 && wave < 12)
            {
                const int w4 = wave - 8;
                const int t256 = (w4 << 6) | lane;
                const auto *g4 = reinterpret_cast<const float4 *>(fast_cb::uniformPtr(inv.shared_gate_inp));
                float sum = 0.0f;
                for (int i = t256; i < 512; i += 256)
                {
                    float4 xv;
                    if constexpr (RouterFP16)
                    {
                        const uint4 xu = fast_cb::loadG4<false>(x_src4 + i);
                        xv = make_float4(__uint_as_float(xu.x), __uint_as_float(xu.y),
                                         __uint_as_float(xu.z), __uint_as_float(xu.w));
                    }
                    else
                    {
                        xv = lds_x4[i];
                    }
                    const float4 gv = g4[i];
                    sum += xv.x * gv.x + xv.y * gv.y + xv.z * gv.z + xv.w * gv.w;
                }
                sum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum);
                if (lane == 0)
                    lds_aux[w4] = sum;
            }
            if (bid <= kShGateBid)
            {
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                constexpr int kColTile = (Fr == 128) ? 16 : 32;
                if (bid < kShGuCtas && tid < kColTile)
                {
                    const bool is_up = (bid >= (kShGuCtas >> 1));
                    const int tile = is_up ? (bid - (kShGuCtas >> 1)) : bid;
                    float v = 0.0f;
#pragma unroll
                    for (int pi = 0; pi < 16; ++pi)
                        v = device_fp32_contract::add(v, lds_aux[pi * kColTile + tid]);
                    const std::size_t off = static_cast<std::size_t>(tile * kColTile + tid);
                    sc.sharedRaw()[(is_up ? static_cast<std::size_t>(Fs) : 0u) + off] = v;
                    if (!is_up && inv.shared_gate_scratch) inv.shared_gate_scratch[off] = v;
                    if (is_up && inv.shared_up_scratch) inv.shared_up_scratch[off] = v;
                }
                else if (bid >= kInjStart && bid < kInjEnd && wave == 0 && inv.hc.injection_out != nullptr)
                {
                    if (__builtin_expect(inv.hc.injection.encoding == WeightEncoding::FP32, 1))
                    {
                        float v = (lds_aux[lane] + lds_aux[lane + 128]) +
                                  (lds_aux[lane + 64] + lds_aux[lane + 192]);
#pragma unroll
                        for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                        {
                            const float partner = __shfl_down(v, stride, 64);
                            if (static_cast<unsigned>(lane) < stride)
                                v += partner;
                        }
                        if (lane == 0)
                            inv.hc.injection_out[bid - kInjStart] = v;
                    }
                    else if (inv.hc.injection.encoding == WeightEncoding::NativeQuantised)
                    {
                        float psum = 0.0f;
                        if (lane < 16)
                        {
                            const float *bp_p = lds_aux + (lane << 4);
#pragma unroll
                            for (int j = 0; j < 16; ++j)
                                psum = device_fp32_contract::add(psum, bp_p[j]);
                        }
                        float tot = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; ++pi)
                        {
                            const float pv = __shfl(psum, pi);
                            if (lane == 0)
                                tot = device_fp32_contract::add(tot, pv);
                        }
                        if (lane == 0)
                            inv.hc.injection_out[bid - kInjStart] = tot;
                    }
                }
                else if (bid == kShGateBid && wave == 0)
                {
                    float tot = (lane < 4) ? lds_aux[lane] : 0.0f;
                    tot = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(tot);
                    if (lane == 0)
                        sc.sharedGateVals()[0] = 1.0f / (1.0f + expf(-tot));
                }
            }
            gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);
        }

        // =====================================================================
        // Phase 5a: Lean 1-Wave Exact 256-Expert Top-8 || Overlapped SharedGU SwiGLU+Q8
        // =====================================================================
        auto *lds_eid = reinterpret_cast<int *>(lds_raw + 17920u);
        auto *lds_wt = reinterpret_cast<float *>(lds_raw + 17952u);
        auto *lds_loc = reinterpret_cast<std::uint8_t *>(lds_raw + 17984u);
        auto *lds_sh_q8 = reinterpret_cast<std::int8_t *>(lds_raw + 18048u);
        auto *lds_sh_meta = reinterpret_cast<float2 *>(lds_raw + 18048u + static_cast<std::size_t>(Fs));
        {
            if (wave == 0)
            {
                const float *row_logits = sc.routerLogits();
                float v[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    v[i] = __uint_as_float(fast_cb::loadG32<false>(row_logits + i * 64 + lane));
                const float m = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
                const float max_val = waveReduceMaxF32DppFast(m);
                float e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    e[i] = expf(v[i] - max_val);
                float s0 = e[0], s1 = e[1], s2 = e[2], s3 = e[3];
                waveReduceSum4F32DppFast(s0, s1, s2, s3);
                const float sum = __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
                const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

                unsigned k[4];
                bool any_nan = false;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const float pi = e[i] * inv_sum;
                    any_nan = any_nan || (pi != pi);
                    k[i] = router_native::orderedRouteKey32(pi);
                }
                if (__builtin_expect(__ballot(any_nan) != 0ull, 0))
                    __builtin_trap();

                unsigned bk = k[0], bi = 0u;
#pragma unroll
                for (int i = 1; i < 4; ++i)
                    if (k[i] > bk) { bk = k[i]; bi = static_cast<unsigned>(i); }

                int my_eid = 0;
                float my_wt = 0.0f;
                float sel_sum = 0.0f;
#pragma unroll 1
                for (int slot = 0; slot < kTopK; ++slot)
                {
                    const unsigned best_k = waveMaxU32Fast(bk);
                    const unsigned long long hit_mask = __ballot(bk == best_k);
                    int win_eid;
                    if (__builtin_expect((hit_mask & (hit_mask - 1ull)) == 0ull, 1))
                    {
                        const unsigned wl0 = static_cast<unsigned>(__ffsll(static_cast<long long>(hit_mask)) - 1);
                        const unsigned wb0 = static_cast<unsigned>(
                            __builtin_amdgcn_readlane(static_cast<int>(bi), static_cast<int>(wl0)));
                        win_eid = static_cast<int>((wb0 << 6u) | wl0);
                    }
                    else
                    {
                        const unsigned cand_eid = (bk == best_k) ? ((bi << 6u) | static_cast<unsigned>(lane)) : 1024u;
                        win_eid = static_cast<int>(~waveMaxU32Fast(~cand_eid));
                    }
                    const int win_i = win_eid >> 6;
                    const int wl = win_eid & 63;
                    const float win_val = router_native::orderedRouteKey32ToFloat(best_k);
                    if (lane == wl)
                    {
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            if (win_i == i) k[i] = 0u;
                        unsigned nbk = k[0], nbi = 0u;
#pragma unroll
                        for (int i = 1; i < 4; ++i)
                            if (k[i] > nbk) { nbk = k[i]; nbi = static_cast<unsigned>(i); }
                        bk = nbk; bi = nbi;
                    }
                    if (lane == slot)
                    {
                        my_eid = win_eid;
                        my_wt = win_val;
                    }
                    sel_sum += win_val;
                }
                if (lane < kTopK)
                {
                    if (inv.norm_topk_prob && sel_sum > 0.0f)
                        my_wt *= 1.0f / sel_sum;
                    const std::uint8_t is_loc = (fast_cb::uniformPtr(bank.local_compute_mask)[my_eid] != 0u) ? 1u : 0u;
                    lds_eid[lane] = my_eid;
                    lds_wt[lane] = my_wt;
                    lds_loc[lane] = is_loc;
                    if (bid == 0)
                    {
                        inv.routing_indices_out[lane] = static_cast<float>(my_eid);
                        inv.routing_weights_out[lane] = my_wt;
                        sc.slotExpertId()[lane] = my_eid;
                        sc.slotWeight()[lane] = my_wt;
                        sc.slotIsLocal()[lane] = is_loc;
                    }
                }
            }
            else if (((Fr == 128 && bid >= 32 && wave >= 4 && wave < 6) ||
                      (Fr == 512 && wave >= 4 && wave < 12)))
            {
                const int sub = (wave - 4) * 2 + (lane >> 5);
                const int wl = lane & 31;
                const int idx = (sub << 5) | wl;
                const float gv = __uint_as_float(fast_cb::loadG32<false>(sc.sharedRaw() + idx));
                const float uv = __uint_as_float(fast_cb::loadG32<false>(sc.sharedRaw() + Fs + idx));
                const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                float mx = fabsf(sw);
                mx = fmaxf(mx, swizzleXorFloat1024<16>(mx));
                mx = fmaxf(mx, swizzleXorFloat1024<8>(mx));
                mx = fmaxf(mx, swizzleXorFloat1024<4>(mx));
                mx = fmaxf(mx, swizzleXorFloat1024<2>(mx));
                mx = fmaxf(mx, swizzleXorFloat1024<1>(mx));
                const float d = fastCanonicalQ8Scale(mx);
                lds_sh_q8[idx] = static_cast<std::int8_t>(rocm::decode_equivalent::quantizeQ8FromScale(sw, d));
                if (wl == 0)
                    lds_sh_meta[sub] = make_float2(d, 0.0f);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // =====================================================================
        // Phase 5b: Fused RoutedGU (+ Inline Q8) || SharedDown || Shard Validation
        //   - Fr=128 (4xMI50): hcDownPartials() holds [0..1024) rt_q8, [1024..1280) rt_meta, [2048..10240) sh_down.
        //   - Fr=512 (1xMI50): hcDownPartials() (16,384 B) holds [0..3584) rt_q8 (Pass 0+1 blks 0..111),
        //     [4096..4992) rt_meta (blks 0..111), [6144..8192) rt_swiglu_tail (Pass 2 blks 112..127);
        //     dead normQ8() (8,192 B) holds sh_down[2048]! Quantizes 87.5% of blocks ONCE in wave 0!
        // =====================================================================
        constexpr std::size_t kRtQ8Bytes = static_cast<std::size_t>(kTopK) * static_cast<std::size_t>(Fr);
        constexpr std::size_t kRtMetaBytes = static_cast<std::size_t>(kTopK) * static_cast<std::size_t>(Fr >> 5) * sizeof(float2);
        auto *rt_q8_g = reinterpret_cast<std::int8_t *>(sc.hc.hcDownPartials());
        auto *rt_meta_g = (Fr == 128)
            ? reinterpret_cast<float2 *>(reinterpret_cast<std::uint8_t *>(sc.hc.hcDownPartials()) + kRtQ8Bytes)
            : reinterpret_cast<float2 *>(reinterpret_cast<std::uint8_t *>(sc.hc.hcDownPartials()) + 4096u);
        auto *rt_swiglu_tail = reinterpret_cast<float *>(reinterpret_cast<std::uint8_t *>(sc.hc.hcDownPartials()) + 6144u);
        auto *sh_down_g = (Fr == 128)
            ? reinterpret_cast<float *>(reinterpret_cast<std::uint8_t *>(sc.hc.hcDownPartials()) + 2048u)
            : reinterpret_cast<float *>(sc.hc.normQ8());

        if constexpr (Fr == 128)
        {
            if (bid < 32)
            {
                const int tile_idx = bid;
                constexpr int kBlksPerExp = Fr >> 5;
                const int slot = __builtin_amdgcn_readfirstlane(tile_idx / kBlksPerExp);
                const int blk = __builtin_amdgcn_readfirstlane(tile_idx - slot * kBlksPerExp);
                const std::uint8_t is_loc = __builtin_amdgcn_readfirstlane(lds_loc[slot]);
                if (is_loc != 0u)
                {
                    const int is_up = __builtin_amdgcn_readfirstlane(wave >> 3);
                    const int kw = __builtin_amdgcn_readfirstlane(wave & 7);
                    const int k_half = lane >> 5;
                    const int col_loc = lane & 31;
                    const int col = (blk << 5) | col_loc;
                    const int eid = __builtin_amdgcn_readfirstlane(lds_eid[slot]);
                    const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                    const auto up_m = fast_cb::hoistUniformPlanes(is_up ? ed.up : ed.gate, static_cast<std::uint32_t>(Fr));
                    auto *lds_f = reinterpret_cast<float *>(lds_raw); // 2 * 16 * 32 * 4 = 4,096 B
                    const int b0_lane = ((kw << 1) | k_half) << 2;
                    const float acc = q4m1Dot4BlocksFromLds<RoutedGuCB, static_cast<std::uint32_t>(Fr)>(
                        up_m, static_cast<std::uint32_t>(col), b0_lane, lds_mq8_i4, lds_mmeta);
                    lds_f[((is_up << 4) | (kw << 1) | k_half) * 32 + col_loc] = acc;
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (wave == 0)
                    {
                        const float *fp = lds_f + (k_half ? (16 * 32) : 0) + col_loc;
                        float v = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; ++pi)
                            v = device_fp32_contract::add(v, fp[pi * 32]);
                        const float uv = __shfl_xor(v, 32, 64);
                        if (lane < 32)
                        {
                            const float sw = rocm::decode_equivalent::swigluValue(v, uv);
                            float mx = fabsf(sw);
                            mx = fmaxf(mx, swizzleXorFloat1024<16>(mx));
                            mx = fmaxf(mx, swizzleXorFloat1024<8>(mx));
                            mx = fmaxf(mx, swizzleXorFloat1024<4>(mx));
                            mx = fmaxf(mx, swizzleXorFloat1024<2>(mx));
                            mx = fmaxf(mx, swizzleXorFloat1024<1>(mx));
                            const float d = fastCanonicalQ8Scale(mx);
                            const int qv = rocm::decode_equivalent::quantizeQ8FromScale(sw, d);
                            rt_q8_g[(tile_idx << 5) | lane] = static_cast<std::int8_t>(qv);
                            int qsum = qv;
                            qsum += __shfl_xor(qsum, 16, 32);
                            qsum += __shfl_xor(qsum, 8, 32);
                            qsum += __shfl_xor(qsum, 4, 32);
                            qsum += __shfl_xor(qsum, 2, 32);
                            qsum += __shfl_xor(qsum, 1, 32);
                            if (lane == 0)
                                rt_meta_g[tile_idx] = make_float2(d, static_cast<float>(qsum));
                        }
                    }
                }
            }
            else
            {
                const int sh_bid = __builtin_amdgcn_readfirstlane(bid - 32);
                if (wave < 2)
                {
                    const int tile64 = (sh_bid << 1) | wave;
                    if (tile64 < 32)
                    {
                        const int col = (tile64 << 6) | lane;
                        const auto up_d = fast_cb::hoistUniformPlanes(inv.shared_down.quantised, 2048u);
                        sh_down_g[col] = q4m1Dot4BlocksFromLds<19, 2048u>(
                            up_d, static_cast<std::uint32_t>(col), 0,
                            reinterpret_cast<const int4 *>(lds_sh_q8), lds_sh_meta, 0.0f);
                    }
                }
                else if (sh_bid == 0 && wave == 2 && lane < kTopK)
                {
                    const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
                    if (binding.localIntermediateColumns() != 0u)
                    {
                        const int my_eid = lds_eid[lane];
                        const bool is_loc = (lds_loc[lane] != 0u);
                        const int participant_id = __builtin_amdgcn_readfirstlane(
                            static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));
                        MoEIntermediateShardRowSelection sel{};
                        [[clang::always_inline]] sel = selectMoEIntermediateShardRow(binding, bank, my_eid, participant_id);
                        if (sel.disposition == MoEIntermediateShardRowDisposition::Invalid ||
                            (sel.disposition == MoEIntermediateShardRowDisposition::Local) != is_loc)
                            __builtin_trap();
                    }
                }
            }
        }
        else
        {
            // Fr == 512 (1xMI50): Single-call-site #pragma unroll 1 loop over 16-col half-CTA tiles!
            // Pass 0+1: tiles [2*blk, 2*blk+1] (blk = pass*56 + bid in 0..111) -> wave 0 reduces BOTH halves,
            //           merges into 32 lanes via __shfl, and quantizes directly into rt_q8_g/rt_meta_g!
            // Pass 2: bid<32 runs tile [224+bid] on waves 0..7 -> rt_swiglu_tail (2 KB);
            //         bid>=32 runs 24-CTA 16-wave SharedDown (84..86 cols/CTA in 1 pass, 0-ULP exact!).
            auto *lds_f = reinterpret_cast<float *>(lds_raw); // 2 * 2 * 16 * 16 * 4 = 4,096 B
            const int my_passes = (bid < 32) ? 3 : 2;
#pragma unroll 1
            for (int pass = 0; pass < my_passes; ++pass)
            {
                int t_l = static_cast<int>(threadIdx.x);
                asm volatile("" : "+v"(t_l));
                const int w_l = __builtin_amdgcn_readfirstlane(t_l >> 6);
                const int l_l = t_l & 63;
                const int half = __builtin_amdgcn_readfirstlane(w_l >> 3);  // 0 or 1
                const int w_in = __builtin_amdgcn_readfirstlane(w_l & 7);   // 0..7
                const int tile16 = (pass < 2)
                    ? (pass * (kGrid << 1) + (bid << 1) + half)
                    : ((half == 0) ? (224 + bid) : -1);
                if (tile16 >= 0)
                {
                    const int slot = __builtin_amdgcn_readfirstlane(tile16 >> 5);
                    if (__builtin_amdgcn_readfirstlane(lds_loc[slot]) != 0u)
                    {
                        const int is_up = __builtin_amdgcn_readfirstlane(w_in >> 2);
                        const int k_part = ((w_in & 3) << 2) | (l_l >> 4);
                        const int col_loc = l_l & 15;
                        const int col = ((tile16 & 31) << 4) | col_loc;
                        const int eid = __builtin_amdgcn_readfirstlane(lds_eid[slot]);
                        const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                        const auto up_m = fast_cb::hoistUniformPlanes(is_up ? ed.up : ed.gate, static_cast<std::uint32_t>(Fr));
                        const float acc = q4m1Dot4BlocksFromLds<RoutedGuCB, static_cast<std::uint32_t>(Fr)>(
                            up_m, static_cast<std::uint32_t>(col), k_part << 2, lds_mq8_i4, lds_mmeta);
                        lds_f[(((half << 1) | is_up) * 16 + k_part) * 16 + col_loc] = acc;
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (w_l == 0)
                {
                    if (pass < 2)
                    {
                        const int blk = __builtin_amdgcn_readfirstlane(pass * kGrid + bid);
                        const int slot = __builtin_amdgcn_readfirstlane(blk >> 4);
                        if (__builtin_amdgcn_readfirstlane(lds_loc[slot]) != 0u)
                        {
                            const int h_l = l_l >> 5;
                            const int is_u_l = (l_l >> 4) & 1;
                            const int col_loc = l_l & 15;
                            const float *fp = lds_f + (((h_l << 1) | is_u_l) * 256) + col_loc;
                            float v = 0.0f;
#pragma unroll
                            for (int pi = 0; pi < 16; ++pi)
                                v = device_fp32_contract::add(v, fp[pi * 16]);
                            const float uv = __shfl_xor(v, 16, 64);
                            const float sw_raw = rocm::decode_equivalent::swigluValue(v, uv);
                            const float sw = __shfl(sw_raw, (l_l < 16) ? l_l : (l_l + 16), 64);
                            if (l_l < 32)
                            {
                                float mx = fabsf(sw);
                                mx = fmaxf(mx, swizzleXorFloat1024<16>(mx));
                                mx = fmaxf(mx, swizzleXorFloat1024<8>(mx));
                                mx = fmaxf(mx, swizzleXorFloat1024<4>(mx));
                                mx = fmaxf(mx, swizzleXorFloat1024<2>(mx));
                                mx = fmaxf(mx, swizzleXorFloat1024<1>(mx));
                                const float d = fastCanonicalQ8Scale(mx);
                                const int qv = rocm::decode_equivalent::quantizeQ8FromScale(sw, d);
                                rt_q8_g[(blk << 5) | l_l] = static_cast<std::int8_t>(qv);
                                int qsum = qv;
                                qsum += __shfl_xor(qsum, 16, 32);
                                qsum += __shfl_xor(qsum, 8, 32);
                                qsum += __shfl_xor(qsum, 4, 32);
                                qsum += __shfl_xor(qsum, 2, 32);
                                qsum += __shfl_xor(qsum, 1, 32);
                                if (l_l == 0)
                                    rt_meta_g[blk] = make_float2(d, static_cast<float>(qsum));
                            }
                        }
                    }
                    else if (l_l < 32 && __builtin_amdgcn_readfirstlane(lds_loc[7]) != 0u)
                    {
                        const int is_u_lane = l_l >> 4;
                        const int col_loc = l_l & 15;
                        const float *fp = lds_f + (is_u_lane * 256) + col_loc;
                        float v = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; ++pi)
                            v = device_fp32_contract::add(v, fp[pi * 16]);
                        const float uv = __shfl_xor(v, 16, 32);
                        if (l_l < 16)
                            rt_swiglu_tail[(bid << 4) | l_l] = rocm::decode_equivalent::swigluValue(v, uv);
                    }
                }
                if (pass + 1 < my_passes)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            if (bid >= 32)
            {
                // 24-CTA 16-wave SharedDown: 8 K-groups (2 blks/wave) x 2 col-waves (up to 44 cols/wave) -> 1 pass!
                const int sh_bid = __builtin_amdgcn_readfirstlane(bid - 32);
                const int sc0 = __builtin_amdgcn_readfirstlane(((sh_bid * (H >> 1)) / 24) << 1);
                const int sc1 = __builtin_amdgcn_readfirstlane((((sh_bid + 1) * (H >> 1)) / 24) << 1);
                const int snc = sc1 - sc0; // 84 or 86 (<= 88)
                const int wg = __builtin_amdgcn_readfirstlane(wave >> 1); // 0..7
                const int wc = __builtin_amdgcn_readfirstlane(wave & 1);  // 0..1
                const int half_snc = __builtin_amdgcn_readfirstlane((snc + 1) >> 1); // <= 44
                const int c_loc = wc * half_snc + lane;
                constexpr int kShStride = 88;
                float *lds_shf = reinterpret_cast<float *>(lds_raw); // 15 * 88 * 4 = 5,280 B
                if (lane < half_snc && c_loc < snc)
                {
                    const int col = sc0 + c_loc;
                    const auto up_d = fast_cb::hoistUniformPlanes(inv.shared_down.quantised, 2048u);
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up_d.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up_d.scales);
                    const auto *lq_i4 = reinterpret_cast<const int4 *>(lds_sh_q8);
                    const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                    const std::uint32_t pv0 = col_u << 5u;
                    const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                    const bool odd = (col_u & 1u) != 0u;
                    auto evalShBlk = [&](int bk) __attribute__((always_inline)) -> float {
                        const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                        const std::uint32_t po = bku * (2048u << 5u);
                        const uint4 w0 = fast_cb::loadBufSlc4(r_wp, pv0, po);
                        const uint4 w1 = fast_cb::loadBufSlc4(r_wp, pv0 | 16u, po);
                        const std::uint32_t s32 = fast_cb::loadBufL1D32(r_ws, sv0 + bku * (2048u << 1u));
                        const int4 a0 = lq_i4[bk << 1], a1 = lq_i4[(bk << 1) | 1];
                        int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                        d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                        d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                        d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                        d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                        d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                        d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                        d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                        const std::uint16_t sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        return device_native_quantised_contract::singleScaleBlock(
                            d, __half2float(__ushort_as_half(sv)), lds_sh_meta[bk].x);
                    };
                    const float t0 = evalShBlk(wg << 1);
                    const float t1 = evalShBlk((wg << 1) | 1);
                    if (wg == 0)
                    {
                        lds_shf[c_loc] = device_fp32_contract::add(t0, t1);
                    }
                    else
                    {
                        lds_shf[(wg * 2 - 1) * kShStride + c_loc] = t0;
                        lds_shf[(wg * 2) * kShStride + c_loc] = t1;
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < snc)
                {
                    const float *fp = lds_shf + tid;
                    float acc = fp[0];
#pragma unroll
                    for (int k = 1; k < 15; ++k)
                        acc = device_fp32_contract::add(acc, fp[k * kShStride]);
                    sh_down_g[sc0 + tid] = acc;
                }
                if (sh_bid == 0 && wave == 2 && lane < kTopK)
                {
                    const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
                    if (binding.localIntermediateColumns() != 0u)
                    {
                        const int my_eid = lds_eid[lane];
                        const bool is_loc = (lds_loc[lane] != 0u);
                        const int participant_id = __builtin_amdgcn_readfirstlane(
                            static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));
                        MoEIntermediateShardRowSelection sel{};
                        [[clang::always_inline]] sel = selectMoEIntermediateShardRow(binding, bank, my_eid, participant_id);
                        if (sel.disposition == MoEIntermediateShardRowDisposition::Invalid ||
                            (sel.disposition == MoEIntermediateShardRowDisposition::Local) != is_loc)
                            __builtin_trap();
                    }
                }
            }
        }
        gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);

        // =====================================================================
        // Phase 6: Stage rt_q8 + rt_meta into LDS
        //   - Fr=128: L2 load of 1,280 B (rt_q8 + rt_meta)!
        //   - Fr=512: 3.5 KB L2 load (blks 0..111) + 1-pass 512-thread tail Q8 (blks 112..127)!
        // =====================================================================
        auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);
        auto *lds_meta = reinterpret_cast<float2 *>(lds_raw + kRtQ8Bytes);
        {
            if constexpr (Fr == 128)
            {
                constexpr int kQ8Words = static_cast<int>(kRtQ8Bytes >> 2u);    // 256
                constexpr int kMetaCount = static_cast<int>(kTopK * (Fr >> 5)); // 32
                if (tid < kQ8Words)
                    reinterpret_cast<std::uint32_t *>(lds_q8)[tid] =
                        fast_cb::loadG32<false>(reinterpret_cast<const std::uint32_t *>(rt_q8_g) + tid);
                if (tid < kMetaCount)
                {
                    const uint2 mv = fast_cb::loadG2<false>(reinterpret_cast<const uint2 *>(rt_meta_g) + tid);
                    lds_meta[tid] = make_float2(__uint_as_float(mv.x), __uint_as_float(mv.y));
                }
            }
            else
            {
                if (tid < 896)
                    reinterpret_cast<std::uint32_t *>(lds_q8)[tid] =
                        fast_cb::loadG32<false>(reinterpret_cast<const std::uint32_t *>(rt_q8_g) + tid);
                if (tid < 112)
                {
                    const uint2 mv = fast_cb::loadG2<false>(reinterpret_cast<const uint2 *>(rt_meta_g) + tid);
                    lds_meta[tid] = make_float2(__uint_as_float(mv.x), __uint_as_float(mv.y));
                }
                if (tid >= 512 && __builtin_amdgcn_readfirstlane(lds_loc[7]) != 0u)
                {
                    const int t512 = tid - 512;
                    const int sg = t512 >> 5;
                    const int wl = t512 & 31;
                    const int blk = 112 + sg;
                    const float sw = __uint_as_float(fast_cb::loadG32<false>(rt_swiglu_tail + t512));
                    float mx = fabsf(sw);
                    mx = fmaxf(mx, swizzleXorFloat1024<16>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<8>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<4>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<2>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<1>(mx));
                    const float d = fastCanonicalQ8Scale(mx);
                    const int qv = rocm::decode_equivalent::quantizeQ8FromScale(sw, d);
                    lds_q8[(blk << 5) | wl] = static_cast<std::int8_t>(qv);
                    int qsum = qv;
                    qsum += __shfl_xor(qsum, 16, 32);
                    qsum += __shfl_xor(qsum, 8, 32);
                    qsum += __shfl_xor(qsum, 4, 32);
                    qsum += __shfl_xor(qsum, 2, 32);
                    qsum += __shfl_xor(qsum, 1, 32);
                    if (wl == 0)
                        lds_meta[blk] = make_float2(d, static_cast<float>(qsum));
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // =====================================================================
        // Phase 7: Full 16-Wave L2-Bypassed RoutedDown + Exact 0-ULP Ascending Block Merge + Fold
        // =====================================================================
        const int c0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / kGrid) << 1);
        const int c1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / kGrid) << 1);
        const int nc = c1 - c0; // <= 38 <= 40
        constexpr bool kSplit16 = true;
        float *lds_exp = reinterpret_cast<float *>(lds_raw + (kSplit16 ? 0u : (kRtQ8Bytes + kRtMetaBytes)));
        if constexpr (!kSplit16)
        {
            if (wave < kTopK && lane < nc)
            {
                float contrib = 0.0f;
                if (__builtin_amdgcn_readfirstlane(lds_loc[wave]) != 0u)
                {
                    const int eid = __builtin_amdgcn_readfirstlane(lds_eid[wave]);
                    const auto up_d = fast_cb::hoistUniformPlanes(
                        fast_cb::uniformPtr(&bank.experts[eid])->down, 2048u);
                    const auto *exp_q8 = reinterpret_cast<const int4 *>(lds_q8 + wave * Fr);
                    const float2 *exp_meta = lds_meta + wave * (Fr >> 5);
                    const float raw = q4m1Dot4BlocksFromLds<RoutedDnCB, 2048u, 4, false>(
                        up_d, static_cast<std::uint32_t>(c0 + lane), 0, exp_q8, exp_meta, 0.0f);
                    contrib = rocm_native_quantised_weight_route_rn(lds_wt[wave], raw);
                }
                lds_exp[wave * 40 + lane] = contrib;
            }
            else if (wave == kTopK && lane < nc)
            {
                lds_exp[kTopK * 40 + lane] = __uint_as_float(fast_cb::loadG32<false>(sh_down_g + c0 + lane));
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        else
        {
            constexpr int kHiTerms = (Fr == 128) ? 2 : 8;
            constexpr std::size_t kHiOff = (Fr == 128) ? 2048u : (kRtQ8Bytes + kRtMetaBytes); // 2048 or 5120
            float *lds_hi = reinterpret_cast<float *>(lds_raw + kHiOff); // <= 8 * 8 * 40 * 4 = 10,240 B (ends <= 15,360 B)
            const int w_exp = __builtin_amdgcn_readfirstlane(wave & 7);
            const bool w_hi = (__builtin_amdgcn_readfirstlane(wave >> 3) != 0);
            const bool active = (__builtin_amdgcn_readfirstlane(lds_loc[w_exp]) != 0u);
            float raw_lo = 0.0f;
            if (active && lane < nc)
            {
                const int eid = __builtin_amdgcn_readfirstlane(lds_eid[w_exp]);
                const auto up_d = fast_cb::hoistUniformPlanes(
                    fast_cb::uniformPtr(&bank.experts[eid])->down, 2048u);
                const auto *exp_q8 = reinterpret_cast<const int4 *>(lds_q8 + w_exp * Fr);
                const float2 *exp_meta = lds_meta + w_exp * (Fr >> 5);
                const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + lane);
                if constexpr (Fr == 128)
                {
                    if (!w_hi)
                    {
                        raw_lo = q4m1Dot4BlocksFromLds<RoutedDnCB, 2048u, 2, false>(
                            up_d, col_u, 0, exp_q8, exp_meta, 0.0f);
                    }
                    else
                    {
                        (void)q4m1Dot4BlocksFromLds<RoutedDnCB, 2048u, 2, true>(
                            up_d, col_u, 2, exp_q8, exp_meta, 0.0f,
                            lds_hi + (w_exp * 2) * 40 + lane, 40);
                    }
                }
                else
                {
                    if (!w_hi)
                    {
#pragma unroll 1
                        for (int b0 = 0; b0 < 8; b0 += 4)
                        {
                            raw_lo = q4m1Dot4BlocksFromLds<RoutedDnCB, 2048u, 4, false>(
                                up_d, col_u, b0, exp_q8, exp_meta, raw_lo);
                        }
                    }
                    else
                    {
                        float *hi_dst = lds_hi + (w_exp * 8) * 40 + lane;
#pragma unroll 1
                        for (int bi = 0; bi < 8; bi += 4)
                        {
                            (void)q4m1Dot4BlocksFromLds<RoutedDnCB, 2048u, 4, true>(
                                up_d, col_u, 8 + bi, exp_q8, exp_meta, 0.0f,
                                hi_dst + bi * 40, 40);
                        }
                    }
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            // lds_q8/lds_meta at [0..kHiOff) are now dead; lds_exp[9 * 40] = 1,440 B sits at lds_raw + 0!
            if (!w_hi && lane < nc)
            {
                float contrib = 0.0f;
                if (active)
                {
                    const float *hi_src = lds_hi + (w_exp * kHiTerms) * 40 + lane;
#pragma unroll
                    for (int j = 0; j < kHiTerms; ++j)
                        raw_lo = device_fp32_contract::add(raw_lo, hi_src[j * 40]);
                    contrib = rocm_native_quantised_weight_route_rn(lds_wt[w_exp], raw_lo);
                }
                lds_exp[w_exp * 40 + lane] = contrib;
            }
            else if (wave == kTopK && lane < nc)
            {
                lds_exp[kTopK * 40 + lane] = __uint_as_float(fast_cb::loadG32<false>(sh_down_g + c0 + lane));
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        if (tid < nc)
        {
            const int col = c0 + tid;
            const float sh_gate_v = __uint_as_float(__builtin_amdgcn_readfirstlane(
                __float_as_uint(fast_cb::uniformPtr(sc.sharedGateVals())[0])));
            const float sh_raw = lds_exp[kTopK * 40 + tid];
            float routed = 0.0f;
#pragma unroll
            for (int r = 0; r < kTopK; ++r)
                routed = rocm_native_quantised_accumulate_rn(routed, lds_exp[r * 40 + tid]);
            const float sh_acc = rocm_native_quantised_accumulate_rn(
                0.0f, rocm_native_quantised_weight_route_rn(1.0f, sh_raw));
            const float sh_gated = device_fp32_contract::multiply(sh_gate_v, sh_acc);
            if (inv.routed_out) inv.routed_out[col] = routed;
            if (inv.shared_output) inv.shared_output[col] = sh_gated;
            inv.combined_out[col] = device_fp32_contract::add(routed, sh_gated);
        }
        if constexpr (Fr == 128)
        {
            if (inv.inline_out_peer_push_enabled)
            {
                if (inline_pp::rocmRetireLastCTA(
                        sc.hc.bar + inline_pp::kRetireCounterWordOffset,
                        reinterpret_cast<std::uint32_t *>(lds_raw + inline_pp::kRetireLdsFlagByteOffset),
                        static_cast<unsigned>(kGrid), tid))
                {
                    inline_pp::rocmInlinePeerPushP4Small<true, 2048u>(
                        inv.inline_out_peer_push, inv.combined_out, inv.combined_out, lds_raw);
                }
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
