/**
 * @file ROCmRetainedPrefillFastMix.cuh
 * @brief Shared 3-CTA/CU zero-spill mixed `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}`
 *        TwoTermQ8 HC_Up and N=4 HC_Injection primitives for ROCm persistent prefill
 *        megakernels (SP-HC, GDN, QSA, HCFFN).
 *
 * Eliminates `GeneralCompat` dispatches across ALL 21 Qwen4-35B-A3B GGUFs whenever
 * `hc_down`, `hc_up`, or `hc_injection` use non-Q8_0 codebooks (`Q4_K`, `Q5_K`, `Q6_K`)
 * while preserving 0-ULP TwoTermQ8 arithmetic, <= 21,504 B LDS (3 CTAs/CU on MI50),
 * and 0 B register spills on both `gfx906` and `gfx1100`.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastDense.cuh"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastQ6K.cuh"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastFloat.cuh"

namespace llaminar2::rocm::prefill_fast_mix
{
#if defined(__HIPCC__)

    /**
     * @brief Persistent 32x64 256-thread TwoTermQ8 HC_Up GEMM for `CB in {5 (Q4_K), 7 (Q5_K), 8 (Q6_K)}`.
     *
     * Threads `0..127` accumulate the primary (`p`) term (`acc[4][4]`) and threads `128..255`
     * accumulate the residual (`r`) term (`acc[4][4]`) simultaneously over shared LDS weight tiles
     * (`<= 16 KB`, 100% thread utilization, 0-ULP `device_fp32_contract::add(sp, sr)`).
     */
    template <int CB>
    __device__ __forceinline__ void phaseFastQ456HCUp32x64(
        void *__restrict__ raw_smem,
        const std::int8_t *__restrict__ p_q8,
        const float *__restrict__ p_scales,
        const std::int8_t *__restrict__ r_q8,
        const float *__restrict__ r_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_logits,
        int M,
        int N4,
        int bpr) noexcept
    {
        static_assert(CB == 5 || CB == 7 || CB == 8, "phaseFastQ456HCUp32x64 supports Q4_K(5), Q5_K(7), Q6_K(8)");
        using namespace prefill_fast_dense;
        constexpr bool kAsym = (CB == 5 || CB == 7);
        auto &sm = *reinterpret_cast<DenseGemm32x64K2Shared *>(raw_smem);
        constexpr int BM = 32, BN = 64;
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N4));
        const unsigned uBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(bpr));
        const unsigned mTiles = __builtin_amdgcn_readfirstlane((uM + BM - 1u) >> 5);
        const unsigned nTiles = __builtin_amdgcn_readfirstlane((nCols + BN - 1u) >> 6);
        const unsigned totalTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles);

        const auto *pp_s = readfirstlanePtr(p_q8);
        const auto *ps_s = readfirstlanePtr(p_scales);
        const auto *rp_s = readfirstlanePtr(r_q8);
        const auto *rs_s = readfirstlanePtr(r_scales);
        const auto *wp_s = readfirstlanePtr(W.payload);
        const auto *ws_s = readfirstlanePtr(W.scales);
        const auto *wm_s = readfirstlanePtr(W.mins);
        const std::uint8_t layout = loadUniformMetadataLayout(W);
        const bool coded = (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                            ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const std::uint32_t sb_phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);
        const std::uint32_t code_bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);

        #pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < totalTiles; tile += gridDim.x)
        {
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((tile % mTiles) * BM);
            const unsigned colBase = __builtin_amdgcn_readfirstlane((tile / mTiles) * BN);
            const bool mFull = (rowBase + BM <= uM);
            const bool nFull = (colBase + BN <= nCols);
            float acc[4][4]{};

            #pragma unroll 1
            for (unsigned blk = 0u; blk < uBpr; ++blk)
            {
                const int t = freshTid();
                // Threads 0..63 stage p (0..31) and r (32..63) activations (+ exact sum32 for Q4_K/Q5_K).
                if (t < 64)
                {
                    const int term = t >> 5;
                    const int mi = t & 31;
                    const unsigned gm = rowBase + static_cast<unsigned>(mi);
                    auto *sA32 = reinterpret_cast<std::int32_t (*)[36]>(sm.sA[0][term]);
                    if (mFull || gm < uM)
                    {
                        const std::uint32_t lin = gm * uBpr + blk;
                        const uint4 a0 = loadSAddrU4(term ? rp_s : pp_s, lin * 32u);
                        const uint4 a1 = loadSAddrU4(term ? rp_s : pp_s, lin * 32u + 16u);
                        sA32[0][mi] = static_cast<std::int32_t>(a0.x);
                        sA32[1][mi] = static_cast<std::int32_t>(a0.y);
                        sA32[2][mi] = static_cast<std::int32_t>(a0.z);
                        sA32[3][mi] = static_cast<std::int32_t>(a0.w);
                        sA32[4][mi] = static_cast<std::int32_t>(a1.x);
                        sA32[5][mi] = static_cast<std::int32_t>(a1.y);
                        sA32[6][mi] = static_cast<std::int32_t>(a1.z);
                        sA32[7][mi] = static_cast<std::int32_t>(a1.w);
                        sm.sAs[0][term][mi] = __uint_as_float(loadSAddrU32(term ? rs_s : ps_s, lin * 4u));
                        if constexpr (kAsym)
                        {
                            constexpr std::int32_t ones = 0x01010101;
                            std::int32_t asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a0.x), ones, 0);
                            asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a0.y), ones, asum);
                            asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a0.z), ones, asum);
                            asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a0.w), ones, asum);
                            asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a1.x), ones, asum);
                            asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a1.y), ones, asum);
                            asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a1.z), ones, asum);
                            asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a1.w), ones, asum);
                            sm.sAsum[0][term][mi] = static_cast<float>(asum);
                        }
                    }
                    else
                    {
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) sA32[g][mi] = 0;
                        sm.sAs[0][term][mi] = 0.0f;
                        if constexpr (kAsym) sm.sAsum[0][term][mi] = 0.0f;
                    }
                }
                // Threads 64..127 stage 64 weight columns into sB[0][0], sBs[0][0], sBm[0][0].
                else if (t < 128)
                {
                    const int ni = t - 64;
                    const unsigned gn = colBase + static_cast<unsigned>(ni);
                    auto *sB32 = reinterpret_cast<std::int32_t (*)[64]>(sm.sB[0][0]);
                    if (nFull || gn < nCols)
                    {
                        const std::uint32_t wb = blk * nCols + gn;
                        std::int32_t w[8];
                        if constexpr (CB == 8)
                        {
                            const std::uint32_t woff = (wb << 4u) + (wb << 3u);
                            const uint4 ql = loadSAddrU4Align4(wp_s, woff);
                            const uint2 qh = prefill_fast_q6k::loadSAddrU2(wp_s, woff + 16u);
                            w[0] = prefill_fast_q6k::decodeQ6Word(ql.x & 0x0F0F0F0Fu, qh.x & 0xFFu);
                            w[1] = prefill_fast_q6k::decodeQ6Word(ql.y & 0x0F0F0F0Fu, (qh.x >> 8u) & 0xFFu);
                            w[2] = prefill_fast_q6k::decodeQ6Word(ql.z & 0x0F0F0F0Fu, (qh.x >> 16u) & 0xFFu);
                            w[3] = prefill_fast_q6k::decodeQ6Word(ql.w & 0x0F0F0F0Fu, (qh.x >> 24u) & 0xFFu);
                            w[4] = prefill_fast_q6k::decodeQ6Word((ql.x >> 4u) & 0x0F0F0F0Fu, qh.y & 0xFFu);
                            w[5] = prefill_fast_q6k::decodeQ6Word((ql.y >> 4u) & 0x0F0F0F0Fu, (qh.y >> 8u) & 0xFFu);
                            w[6] = prefill_fast_q6k::decodeQ6Word((ql.z >> 4u) & 0x0F0F0F0Fu, (qh.y >> 16u) & 0xFFu);
                            w[7] = prefill_fast_q6k::decodeQ6Word((ql.w >> 4u) & 0x0F0F0F0Fu, (qh.y >> 24u) & 0xFFu);
                            const std::uint16_t ws_val = loadSAddrU16(ws_s, wb * 2u);
                            const std::uint32_t m_idx = coded ? (((blk + sb_phase) >> 3u) * nCols + gn) : wb;
                            const std::uint16_t wm_val = loadSAddrU16(wm_s, m_idx * 2u);
                            const std::uint16_t c16 = coded ? ws_val : wm_val;
                            const std::uint16_t d16 = coded ? wm_val : ws_val;
                            const float base_f = __half2float(__ushort_as_half(d16));
                            sm.sBs[0][0][ni] = device_fp32_contract::multiply(base_f, static_cast<float>(static_cast<std::int8_t>(c16 & 0xFFu)));
                            sm.sBm[0][0][ni] = device_fp32_contract::multiply(base_f, static_cast<float>(static_cast<std::int8_t>(c16 >> 8u)));
                        }
                        else
                        {
                            uint4 v0{};
                            std::uint32_t qh_w = 0u;
                            if constexpr (CB == 7)
                            {
                                const std::uint32_t woff = (wb << 4u) + (wb << 2u);
                                v0 = loadSAddrU4Align4(wp_s, woff);
                                qh_w = loadSAddrU32(wp_s, woff + 16u);
                            }
                            else
                            {
                                v0 = loadSAddrU4(wp_s, wb * 16u);
                            }
                            unpackDenseBlock<CB>(v0, qh_w, w);
                            if (coded)
                            {
                                const std::uint32_t bit_off = code_bshift + wb * 12u;
                                const std::uint32_t code = (loadSAddrU32Unaligned(ws_s, bit_off >> 3u) >> (bit_off & 7u)) & 0xFFFu;
                                const std::uint32_t sb_idx = ((blk + sb_phase) >> 3u) * nCols + gn;
                                const std::uint32_t sb_w = loadSAddrU32(wm_s, sb_idx * 4u);
                                const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_w & 0xFFFFu)));
                                const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_w >> 16u)));
                                sm.sBs[0][0][ni] = __fadd_rn(__half2float(__float2half_rn(d * static_cast<float>(code & 63u))), 0.0f);
                                sm.sBm[0][0][ni] = __fadd_rn(__half2float(__float2half_rn((-dmin) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                            }
                            else
                            {
                                sm.sBs[0][0][ni] = __half2float(__ushort_as_half(loadSAddrU16(ws_s, wb * 2u)));
                                sm.sBm[0][0][ni] = __half2float(__ushort_as_half(loadSAddrU16(wm_s, wb * 2u)));
                            }
                        }
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) sB32[g][ni] = w[g];
                    }
                    else
                    {
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) sB32[g][ni] = 0;
                        sm.sBs[0][0][ni] = 0.0f;
                        sm.sBm[0][0][ni] = 0.0f;
                    }
                }
                __syncthreads();

                // All 256 threads active: 0..127 compute term 0 (p), 128..255 compute term 1 (r)!
                const int tc = freshTid();
                const int term = tc >> 7;
                const int loc = tc & 127;
                const int mr4 = loc & 7;
                const int nc4 = loc >> 3;
                const float4 bs4 = reinterpret_cast<const float4 *>(sm.sBs[0][0])[nc4];
                const float4 bm4 = reinterpret_cast<const float4 *>(sm.sBm[0][0])[nc4];
                const float4 as4 = reinterpret_cast<const float4 *>(sm.sAs[0][term])[mr4];
                const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                const float bm[4] = {bm4.x, bm4.y, bm4.z, bm4.w};
                const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                float am[4]{};
                if constexpr (kAsym)
                {
                    const float4 am4 = reinterpret_cast<const float4 *>(sm.sAsum[0][term])[mr4];
                    am[0] = am4.x; am[1] = am4.y; am[2] = am4.z; am[3] = am4.w;
                }

                #pragma unroll
                for (int rp = 0; rp < 2; ++rp)
                {
                    const int r0 = rp * 2;
                    std::int32_t dlo[2][4]{};
                    std::int32_t dhi[2][4]{};
                    #pragma unroll
                    for (int kg = 0; kg < 4; ++kg)
                    {
                        const int2 av2 = reinterpret_cast<const int2 *>(&sm.sA[0][term][kg][mr4])[rp];
                        const int4 bv = sm.sB[0][0][kg][nc4];
                        const std::int32_t ax[2] = {av2.x, av2.y};
                        const std::int32_t bx[4] = {bv.x, bv.y, bv.z, bv.w};
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                dlo[r][c] = rocm_integer_contract::signedDot4(ax[r], bx[c], dlo[r][c]);
                    }
                    #pragma unroll
                    for (int kg = 4; kg < 8; ++kg)
                    {
                        const int2 av2 = reinterpret_cast<const int2 *>(&sm.sA[0][term][kg][mr4])[rp];
                        const int4 bv = sm.sB[0][0][kg][nc4];
                        const std::int32_t ax[2] = {av2.x, av2.y};
                        const std::int32_t bx[4] = {bv.x, bv.y, bv.z, bv.w};
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                dhi[r][c] = rocm_integer_contract::signedDot4(ax[r], bx[c], dhi[r][c]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                        {
                            float contrib;
                            if constexpr (CB == 8)
                            {
                                contrib = device_native_quantised_contract::dualScaleBlock(
                                    dlo[r][c], dhi[r][c], bf[c], bm[c], af[r0 + r]);
                            }
                            else
                            {
                                const float s_c = device_native_quantised_contract::singleScaleBlock(
                                    dlo[r][c] + dhi[r][c], bf[c], af[r0 + r]);
                                const float m_c = device_native_quantised_contract::singleScaleCorrection(
                                    static_cast<std::int32_t>(am[r0 + r]), bm[c], af[r0 + r]);
                                contrib = device_native_quantised_contract::accumulate(s_c, m_c);
                            }
                            acc[r0 + r][c] = device_fp32_contract::add(acc[r0 + r][c], contrib);
                        }
                    }
                }
                __syncthreads();
            }

            // Epilogue: term 1 (r) stages into sRed[32][64] (8 KB <= 15,872 B), term 0 (p) adds exact sp + sr!
            auto *sRed = reinterpret_cast<float (*)[64]>(raw_smem);
            const int te = freshTid();
            const int term = te >> 7;
            const int loc = te & 127;
            const int lr = (loc & 7) * 4;
            const int lc = (loc >> 3) * 4;
            if (term == 1)
            {
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<float4 *>(&sRed[lr + r][lc]) =
                        make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
            }
            __syncthreads();
            if (term == 0)
            {
                const unsigned gc = colBase + static_cast<unsigned>(lc);
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                {
                    const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                    if (mFull || gr < uM)
                    {
                        const float4 r4 = *reinterpret_cast<const float4 *>(&sRed[lr + r][lc]);
                        const float out0 = device_fp32_contract::add(acc[r][0], r4.x);
                        const float out1 = device_fp32_contract::add(acc[r][1], r4.y);
                        const float out2 = device_fp32_contract::add(acc[r][2], r4.z);
                        const float out3 = device_fp32_contract::add(acc[r][3], r4.w);
                        float *row_dst = dst_logits + static_cast<std::size_t>(gr) * nCols;
                        if (nFull || gc + 3u < nCols)
                            *reinterpret_cast<float4 *>(row_dst + gc) = make_float4(out0, out1, out2, out3);
                        else
                        {
                            const float ov[4] = {out0, out1, out2, out3};
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                if (gc + static_cast<unsigned>(c) < nCols) row_dst[gc + c] = ov[c];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    /** @brief Runtime switch TwoTermQ8 HC_Up across `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}`. */
    __device__ __forceinline__ void phaseFastQ4568TwoTermHCUp(
        void *__restrict__ raw_smem,
        const std::int8_t *__restrict__ p_q8,
        const float *__restrict__ p_scales,
        const std::int8_t *__restrict__ r_q8,
        const float *__restrict__ r_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_logits,
        int M,
        int N4,
        int bpr) noexcept
    {
        const int cb = __builtin_amdgcn_readfirstlane(static_cast<int>(W.codebook_id));
        if (cb == 5)
            phaseFastQ456HCUp32x64<5>(raw_smem, p_q8, p_scales, r_q8, r_scales, W, dst_logits, M, N4, bpr);
        else if (cb == 7)
            phaseFastQ456HCUp32x64<7>(raw_smem, p_q8, p_scales, r_q8, r_scales, W, dst_logits, M, N4, bpr);
        else if (cb == 8)
            phaseFastQ456HCUp32x64<8>(raw_smem, p_q8, p_scales, r_q8, r_scales, W, dst_logits, M, N4, bpr);
        else
            prefill_fast_float::phasePrefillQ8TwoTermHCUp(
                p_q8, p_scales, r_q8, r_scales,
                static_cast<const std::uint8_t *>(W.payload), W.scales,
                dst_logits, M, N4, bpr);
    }

    /**
     * @brief Compact zero-LDS N=4 HC Injection projection for `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}`.
     *
     * Eliminates `blk.40` (where `hc_*_down_inject` is quantized to Q4_K/Q5_K/Q6_K) from falling
     * into `GeneralCompat` while keeping register pressure tiny (<= 32 VGPRs, 0B spills).
     */
    __device__ __forceinline__ void phaseFastQ4568SmallN4(
        const std::int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_out,
        int live_rows,
        int K4) noexcept
    {
        using namespace prefill_fast_dense;
        const int cb = __builtin_amdgcn_readfirstlane(static_cast<int>(W.codebook_id));
        const int bpr = __builtin_amdgcn_readfirstlane(K4 >> 5);
        const auto *wp = readfirstlanePtr(W.payload);
        const auto *ws = readfirstlanePtr(W.scales);
        const auto *wm = readfirstlanePtr(W.mins);
        const std::uint8_t layout = loadUniformMetadataLayout(W);
        const bool coded = (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                            ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const std::uint32_t sb_phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);
        const std::uint32_t code_bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
        const int gtid = static_cast<int>(blockIdx.x) * 256 + freshTid();
        const int gstride = static_cast<int>(gridDim.x) * 256;
        const int total = live_rows * 4;
        constexpr std::int32_t ones = 0x01010101;

        #pragma unroll 1
        for (int idx = gtid; idx < total; idx += gstride)
        {
            const int r = idx >> 2;
            const int c = idx & 3;
            float acc = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                const std::uint32_t ab = static_cast<std::uint32_t>(r) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b);
                const std::uint32_t wb = static_cast<std::uint32_t>(b) * 4u + static_cast<std::uint32_t>(c);
                const uint4 a0 = loadSAddrU4(a_q8, ab * 32u);
                const uint4 a1 = loadSAddrU4(a_q8, ab * 32u + 16u);
                const float asc = a_scales[ab];
                if (cb == 19)
                {
                    const uint4 w0 = loadSAddrU4(wp, wb * 32u);
                    const uint4 w1 = loadSAddrU4(wp, wb * 32u + 16u);
                    int d = rocm_integer_contract::signedDot4(static_cast<int>(a0.x), static_cast<int>(w0.x), 0);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a0.y), static_cast<int>(w0.y), d);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a0.z), static_cast<int>(w0.z), d);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a0.w), static_cast<int>(w0.w), d);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a1.x), static_cast<int>(w1.x), d);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a1.y), static_cast<int>(w1.y), d);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a1.z), static_cast<int>(w1.z), d);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a1.w), static_cast<int>(w1.w), d);
                    const float wsc = __half2float(__ushort_as_half(loadSAddrU16(ws, wb * 2u)));
                    acc = device_fp32_contract::add(acc, device_native_quantised_contract::singleScaleBlock(d, wsc, asc));
                }
                else if (cb == 8)
                {
                    const std::uint32_t woff = (wb << 4u) + (wb << 3u);
                    const uint4 ql = loadSAddrU4Align4(wp, woff);
                    const uint2 qh = prefill_fast_q6k::loadSAddrU2(wp, woff + 16u);
                    std::int32_t dlo = rocm_integer_contract::signedDot4(static_cast<int>(a0.x), prefill_fast_q6k::decodeQ6Word(ql.x & 0x0F0F0F0Fu, qh.x & 0xFFu), 0);
                    dlo = rocm_integer_contract::signedDot4(static_cast<int>(a0.y), prefill_fast_q6k::decodeQ6Word(ql.y & 0x0F0F0F0Fu, (qh.x >> 8u) & 0xFFu), dlo);
                    dlo = rocm_integer_contract::signedDot4(static_cast<int>(a0.z), prefill_fast_q6k::decodeQ6Word(ql.z & 0x0F0F0F0Fu, (qh.x >> 16u) & 0xFFu), dlo);
                    dlo = rocm_integer_contract::signedDot4(static_cast<int>(a0.w), prefill_fast_q6k::decodeQ6Word(ql.w & 0x0F0F0F0Fu, (qh.x >> 24u) & 0xFFu), dlo);
                    std::int32_t dhi = rocm_integer_contract::signedDot4(static_cast<int>(a1.x), prefill_fast_q6k::decodeQ6Word((ql.x >> 4u) & 0x0F0F0F0Fu, qh.y & 0xFFu), 0);
                    dhi = rocm_integer_contract::signedDot4(static_cast<int>(a1.y), prefill_fast_q6k::decodeQ6Word((ql.y >> 4u) & 0x0F0F0F0Fu, (qh.y >> 8u) & 0xFFu), dhi);
                    dhi = rocm_integer_contract::signedDot4(static_cast<int>(a1.z), prefill_fast_q6k::decodeQ6Word((ql.z >> 4u) & 0x0F0F0F0Fu, (qh.y >> 16u) & 0xFFu), dhi);
                    dhi = rocm_integer_contract::signedDot4(static_cast<int>(a1.w), prefill_fast_q6k::decodeQ6Word((ql.w >> 4u) & 0x0F0F0F0Fu, (qh.y >> 24u) & 0xFFu), dhi);
                    const std::uint16_t ws_val = loadSAddrU16(ws, wb * 2u);
                    const std::uint32_t m_idx = coded ? (((static_cast<std::uint32_t>(b) + sb_phase) >> 3u) * 4u + static_cast<std::uint32_t>(c)) : wb;
                    const std::uint16_t wm_val = loadSAddrU16(wm, m_idx * 2u);
                    const std::uint16_t c16 = coded ? ws_val : wm_val;
                    const std::uint16_t d16 = coded ? wm_val : ws_val;
                    const float base_f = __half2float(__ushort_as_half(d16));
                    const float slo = device_fp32_contract::multiply(base_f, static_cast<float>(static_cast<std::int8_t>(c16 & 0xFFu)));
                    const float shi = device_fp32_contract::multiply(base_f, static_cast<float>(static_cast<std::int8_t>(c16 >> 8u)));
                    acc = device_fp32_contract::add(acc, device_native_quantised_contract::dualScaleBlock(dlo, dhi, slo, shi, asc));
                }
                else
                {
                    std::int32_t w[8];
                    if (cb == 7)
                    {
                        const std::uint32_t woff = (wb << 4u) + (wb << 2u);
                        unpackDenseBlock<7>(loadSAddrU4Align4(wp, woff), loadSAddrU32(wp, woff + 16u), w);
                    }
                    else
                    {
                        unpackDenseBlock<5>(loadSAddrU4(wp, wb * 16u), 0u, w);
                    }
                    int d = rocm_integer_contract::signedDot4(static_cast<int>(a0.x), w[0], 0);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a0.y), w[1], d);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a0.z), w[2], d);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a0.w), w[3], d);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a1.x), w[4], d);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a1.y), w[5], d);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a1.z), w[6], d);
                    d = rocm_integer_contract::signedDot4(static_cast<int>(a1.w), w[7], d);
                    std::int32_t asum = rocm_integer_contract::signedDot4(static_cast<int>(a0.x), ones, 0);
                    asum = rocm_integer_contract::signedDot4(static_cast<int>(a0.y), ones, asum);
                    asum = rocm_integer_contract::signedDot4(static_cast<int>(a0.z), ones, asum);
                    asum = rocm_integer_contract::signedDot4(static_cast<int>(a0.w), ones, asum);
                    asum = rocm_integer_contract::signedDot4(static_cast<int>(a1.x), ones, asum);
                    asum = rocm_integer_contract::signedDot4(static_cast<int>(a1.y), ones, asum);
                    asum = rocm_integer_contract::signedDot4(static_cast<int>(a1.z), ones, asum);
                    asum = rocm_integer_contract::signedDot4(static_cast<int>(a1.w), ones, asum);
                    float wsc, wmn;
                    if (coded)
                    {
                        const std::uint32_t bit_off = code_bshift + wb * 12u;
                        const std::uint32_t code = (loadSAddrU32Unaligned(ws, bit_off >> 3u) >> (bit_off & 7u)) & 0xFFFu;
                        const std::uint32_t sb_idx = ((static_cast<std::uint32_t>(b) + sb_phase) >> 3u) * 4u + static_cast<std::uint32_t>(c);
                        const std::uint32_t sb_w = loadSAddrU32(wm, sb_idx * 4u);
                        const float df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_w & 0xFFFFu)));
                        const float dmf = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_w >> 16u)));
                        wsc = __fadd_rn(__half2float(__float2half_rn(df * static_cast<float>(code & 63u))), 0.0f);
                        wmn = __fadd_rn(__half2float(__float2half_rn((-dmf) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                    }
                    else
                    {
                        wsc = __half2float(__ushort_as_half(loadSAddrU16(ws, wb * 2u)));
                        wmn = __half2float(__ushort_as_half(loadSAddrU16(wm, wb * 2u)));
                    }
                    const float c_s = device_native_quantised_contract::singleScaleBlock(d, wsc, asc);
                    const float c_m = device_native_quantised_contract::singleScaleCorrection(asum, wmn, asc);
                    acc = device_fp32_contract::add(acc, device_native_quantised_contract::accumulate(c_s, c_m));
                }
            }
            dst_out[idx] = acc;
        }
    }

#endif // defined(__HIPCC__)
} // namespace llaminar2::rocm::prefill_fast_mix
