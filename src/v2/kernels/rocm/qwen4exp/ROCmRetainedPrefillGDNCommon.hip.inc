/**
 * @file ROCmRetainedPrefillGDNCommon.hip.inc
 * @brief Device phase implementations and persistent GDN prefill megakernel template.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNLayout.hip.inc"

namespace llaminar2::rocm::retained_prefill_gdn
{
namespace
{
    /** @brief Prevent cross-phase CSE of cheap threadIdx.x bit-extractions across grid barriers. */
    __device__ __forceinline__ int freshTid()
    {
        int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
        __asm__("" : "+v"(t));
#endif
        return t;
    }

    // =========================================================================
    // Helper: Portable 32-lane max/sum reductions (wave64 on gfx906 & wave32 on gfx1100)
    // =========================================================================
    __device__ __forceinline__ float shflXor32(float v, int delta)
    {
        return __shfl_xor(v, delta, 32);
    }

    __device__ __forceinline__ float reduceSum256(float v, float *sbuf)
    {
        v += shflXor32(v, 16);
        v += shflXor32(v, 8);
        v += shflXor32(v, 4);
        v += shflXor32(v, 2);
        v += shflXor32(v, 1);
        const int sg = static_cast<int>(threadIdx.x) >> 5;
        if ((threadIdx.x & 31u) == 0u) sbuf[sg] = v;
        __syncthreads();
        float total = 0.0f;
        if (threadIdx.x < 8u)
        {
            float x = sbuf[threadIdx.x];
            x += __shfl_xor(x, 4, 8);
            x += __shfl_xor(x, 2, 8);
            x += __shfl_xor(x, 1, 8);
            sbuf[0] = x;
        }
        __syncthreads();
        total = sbuf[0];
        return total;
    }

    template <int XorMask>
    __device__ __forceinline__ float fastXorF32(float v)
    {
#if defined(__GFX9__)
        return __uint_as_float(__hip_ds_swizzle_N<(XorMask << 10) | 0x1F>(__float_as_uint(v)));
#else
        return __shfl_xor(v, XorMask, 32);
#endif
    }

    template <int XorMask>
    __device__ __forceinline__ std::int32_t fastXorI32(std::int32_t v)
    {
#if defined(__GFX9__)
        return static_cast<std::int32_t>(__hip_ds_swizzle_N<(XorMask << 10) | 0x1F>(static_cast<unsigned>(v)));
#else
        return __shfl_xor(v, XorMask, 32);
#endif
    }

    /** @brief Exhaustively 0-ULP (0 / 2^32 diffs) HC read branch update skipping v_div_scale on the hot path. */
    __device__ __forceinline__ float appendReadBranch0ULP(float sum, float logit, float normalized)
    {
        const float d = 1.0f + expf(-logit);
        float gate;
        if (__builtin_expect(d < 4.2535295865117308e37f, 1))
        {
            float r = __builtin_amdgcn_rcpf(d);
            r = fmaf(fmaf(-d, r, 1.0f), r, r);
            gate = fmaf(fmaf(-d, r, 1.0f), r, r);
        }
        else
        {
            gate = 1.0f / d;
        }
        return fmaf(gate, normalized, sum);
    }

    __device__ __forceinline__ float fastCanonicalQ8Scale(float amax)
    {
        return device_q8_activation_contract::publishPositiveFiniteHalfScale(
            device_q8_activation_contract::boundedScale(amax));
    }

    /** @brief 3-insn 0.5-ULP Newton-Raphson reciprocal for positive normal FP16-range scales [6.1e-5, 65504]. */
    __device__ __forceinline__ float exactNormalRcp(float scale)
    {
#if defined(__GFX9__)
        const float r = __builtin_amdgcn_rcpf(scale);
        return fmaf(fmaf(-scale, r, 1.0f), r, r);
#else
        return 1.0f / scale;
#endif
    }

    __device__ __forceinline__ void quantizeFloat4Group8(
        float4 v, std::uint32_t *dst_q8_u32, float *dst_sc, std::size_t vec4_off, std::size_t blk_off)
    {
        float maximum = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        maximum = fmaxf(maximum, fastXorF32<4>(maximum));
        maximum = fmaxf(maximum, fastXorF32<2>(maximum));
        maximum = fmaxf(maximum, fastXorF32<1>(maximum));
        const float scale = fastCanonicalQ8Scale(maximum);
        const float inv_s = exactNormalRcp(scale);
        if ((freshTid() & 7) == 0)
            dst_sc[blk_off] = scale;
        const std::uint32_t q0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.x, inv_s)));
        const std::uint32_t q1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.y, inv_s)));
        const std::uint32_t q2 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.z, inv_s)));
        const std::uint32_t q3 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.w, inv_s)));
        dst_q8_u32[vec4_off] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    /** @brief Bit-exact 16-lane x 2-float Q8_0 quantization (32 floats/block) for ShortChunk 32x32 P3_Up. */
    __device__ __forceinline__ void quantizeFloat2Group16(
        float2 v, std::uint16_t *dst_q8_u16, float *dst_sc, std::size_t vec2_off, std::size_t blk_off)
    {
        float maximum = fmaxf(fabsf(v.x), fabsf(v.y));
        maximum = fmaxf(maximum, fastXorF32<8>(maximum));
        maximum = fmaxf(maximum, fastXorF32<4>(maximum));
        maximum = fmaxf(maximum, fastXorF32<2>(maximum));
        maximum = fmaxf(maximum, fastXorF32<1>(maximum));
        const float scale = fastCanonicalQ8Scale(maximum);
        const float inv_s = exactNormalRcp(scale);
        if ((threadIdx.x & 15u) == 0u)
            dst_sc[blk_off] = scale;
        const std::uint16_t q0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.x, inv_s)));
        const std::uint16_t q1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.y, inv_s)));
        dst_q8_u16[vec2_off] = static_cast<std::uint16_t>(q0 | (q1 << 8));
    }

    __device__ __forceinline__ void quantizeSubgroup32(
        float val, int8_t *dst_q8, float *dst_sc, std::size_t elem_off, std::size_t blk_off)
    {
        float amax = fabsf(val);
        amax = fmaxf(amax, fastXorF32<16>(amax));
        amax = fmaxf(amax, fastXorF32<8>(amax));
        amax = fmaxf(amax, fastXorF32<4>(amax));
        amax = fmaxf(amax, fastXorF32<2>(amax));
        amax = fmaxf(amax, fastXorF32<1>(amax));
        const float sc = fastCanonicalQ8Scale(amax);
        const float inv = exactNormalRcp(sc);
        dst_q8[elem_off] = static_cast<int8_t>(rocm::decode_equivalent::quantizeQ8(val, inv));
        if ((threadIdx.x & 31u) == 0u)
            dst_sc[blk_off] = sc;
    }

    /** @brief Promote a wave-uniform 64-bit device pointer into SGPRs via split 32-bit readfirstlane. */
    template <typename T>
    __device__ __forceinline__ const T *readfirstlanePtr(const T *p) noexcept
    {
        const std::uint64_t raw = reinterpret_cast<std::uintptr_t>(p);
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw)));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw >> 32)));
        return reinterpret_cast<const T *>((static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo));
    }

    /** @brief Explicit addrspace(1) + 32-bit byte-offset loads enabling GFX9/GFX11 saddr addressing. */
    __device__ __forceinline__ uint4 loadSAddrU4(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        const u32x4 v = *reinterpret_cast<const u32x4 __attribute__((address_space(1))) *>(p + off);
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        return *reinterpret_cast<const uint4 *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    __device__ __forceinline__ std::uint32_t loadSAddrU32(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const std::uint32_t __attribute__((address_space(1))) *>(p + off);
#else
        return *reinterpret_cast<const std::uint32_t *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    __device__ __forceinline__ std::uint16_t loadSAddrU16(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(p + off);
#else
        return *reinterpret_cast<const std::uint16_t *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    // =========================================================================
    // Persistent Q8_0 64x64 Ping-Pong GEMM Phase (82 VGPRs, 0B spills, 25+ TOPS)
    // =========================================================================
    template <bool NtOut = false>
    __device__ __forceinline__ void phaseQ8Gemm64x64(
        PrefillGDNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride,
        int a_bpr_stride = 0,
        void *dyn_scr = nullptr,
        unsigned dyn_slot = 0u,
        int *carry_tile = nullptr)
    {
        constexpr int BM = 64, BN = 64, BPT = 2;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 6);
        const int mnTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles);

        #pragma unroll 1
        for (int tile = (dyn_scr && carry_tile) ? *carry_tile : static_cast<int>(blockIdx.x);
             tile < tile_end;
             (([&]() __attribute__((always_inline)) { tile = dyn_scr ? fetchNextDynTile(dyn_scr, dyn_slot, &smem.q8.sA[0].b0[0][0]) : (tile + static_cast<int>(gridDim.x)); if (dyn_scr && carry_tile) *carry_tile = tile; })()))
        {
            if (tile < tile_begin) continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane((SK > 1 && mnTiles > 0) ? (local / mnTiles) : 0);
            const int mn = __builtin_amdgcn_readfirstlane((SK > 1 && mnTiles > 0) ? (local - sk_id * mnTiles) : local);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int b0 = __builtin_amdgcn_readfirstlane((bpr * sk_id) / SK);
            const int b1 = __builtin_amdgcn_readfirstlane((bpr * (sk_id + 1)) / SK);
            if (b0 >= b1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 v0, v1;
            uint32_t sc;
            const auto *ab_s = readfirstlanePtr(A);
            const auto *as_s = readfirstlanePtr(As);
            const auto *wb_s = readfirstlanePtr(W.payload);
            const auto *ws_s = readfirstlanePtr(W.scales);
            const std::uint32_t uBpr_q8 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>((a_bpr_stride > 0) ? a_bpr_stride : bpr));
            const std::uint32_t uN_q8 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));

            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 1 < b1);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    const int gb = blkBase + bp_st;
                    const int gm = m0 + idx64;
                    if (kFull && mFull)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr_q8 + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(ab_s, off);
                        v1 = loadSAddrU4(ab_s, off + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else if (gb < b1 && gm < M)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr_q8 + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(ab_s, off);
                        v1 = loadSAddrU4(ab_s, off + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int gb = blkBase + bp_st;
                    const int gn = n0 + idx64;
                    if (kFull && nFull)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN_q8 + static_cast<std::uint32_t>(gn);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(wb_s, off);
                        v1 = loadSAddrU4(wb_s, off + 16u);
                        sc = loadSAddrU16(ws_s, lin * 2u);
                    }
                    else if (gb < b1 && gn < N)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN_q8 + static_cast<std::uint32_t>(gn);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(wb_s, off);
                        v1 = loadSAddrU4(wb_s, off + 16u);
                        sc = loadSAddrU16(ws_s, lin * 2u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                auto *sB32 = reinterpret_cast<int32_t (*)[16][68]>(smem.q8.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][80]>(smem.q8.sAs);
                auto *sBsF = reinterpret_cast<float (*)[2][64]>(smem.q8.sBs);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[68]>(bp_st ? smem.q8.sA[buf].b1 : smem.q8.sA[buf].b0);
                    sA32[0][idx64] = static_cast<int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<int32_t>(v1.w);
                    sAsF[buf][bp_st][idx64] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg_st = bp_st * 8;
                    sB32[buf][kg_st + 0][idx64] = static_cast<int32_t>(v0.x);
                    sB32[buf][kg_st + 1][idx64] = static_cast<int32_t>(v0.y);
                    sB32[buf][kg_st + 2][idx64] = static_cast<int32_t>(v0.z);
                    sB32[buf][kg_st + 3][idx64] = static_cast<int32_t>(v0.w);
                    sB32[buf][kg_st + 4][idx64] = static_cast<int32_t>(v1.x);
                    sB32[buf][kg_st + 5][idx64] = static_cast<int32_t>(v1.y);
                    sB32[buf][kg_st + 6][idx64] = static_cast<int32_t>(v1.z);
                    sB32[buf][kg_st + 7][idx64] = static_cast<int32_t>(v1.w);
                    sBsF[buf][bp_st][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float acc[4][4]{};
            issue(b0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int blk = b0; blk < b1; blk += BPT)
            {
                const bool hasNext = (blk + BPT < b1);
                if (hasNext) issue(blk + BPT);
                const int tc = freshTid();
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
                auto doSlot = [&](int s) __attribute__((always_inline)) {
                    if (blk + s >= b1) return;
                    int32_t d[4][4];
                    const int4 (*sAsel)[17] = (s == 0) ? smem.q8.sA[cur].b0 : smem.q8.sA[cur].b1;
                    int4 av_cur = sAsel[0][mr4];
                    int4 bv_cur = smem.q8.sB[cur][s * 8 + 0][nc4];
                    float4 as4{}, bs4{};
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                    {
                        int4 av_nxt{}, bv_nxt{};
                        if (g < 7)
                        {
                            av_nxt = sAsel[g + 1][mr4];
                            bv_nxt = smem.q8.sB[cur][s * 8 + g + 1][nc4];
                        }
                        else
                        {
                            // Overlap scale LDS fetch with the final 16 v_dot4 instructions.
                            as4 = smem.q8.sAs[cur][s][mr4];
                            bs4 = smem.q8.sBs[cur][s][nc4];
                        }
                        const int32_t a4[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int32_t b4[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (g == 0)
                                    ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                    : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }
            using f32x4 = float __attribute__((ext_vector_type(4)));
            const int te = freshTid();
            const int mr_out = (te & 15) * 4;
            const int nc_out = (te >> 4) * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int gm = m0 + mr_out + i;
                if (mFull || gm < M)
                {
                    const int gn = n0 + nc_out;
                    float *row_dst = C + (static_cast<std::size_t>(sk_id) * total_m_stride + gm) * N;
                    if (nFull || gn + 3 < N)
                    {
                        if constexpr (NtOut)
                            __builtin_nontemporal_store(f32x4{acc[i][0], acc[i][1], acc[i][2], acc[i][3]},
                                                        reinterpret_cast<f32x4 *>(row_dst + gn));
                        else
                            *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                    }
                    else
                    {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (gn + j < N) row_dst[gn + j] = acc[i][j];
                    }
                }
            }
            if (!dyn_scr) __syncthreads();
        }
    }


    /**
     * @brief Persistent 32x32 K-parallel (BPT=4) Q8_0 GEMM for short chunks (M <= 128).
     *
     * Four quarter-CTAs (64 threads each) accumulate 4 consecutive K-blocks in parallel
     * with full 4x4 outer-product microtiles (16 v_dot4 per ds_read_b128 pair) and 100%
     * 256-thread load utilization (128 A + 128 B). Eliminates wave-tail stalls on short
     * chunks while preserving deterministic fixed reduction order `(acc + r1) + (r2 + r3)`.
     */
    __device__ __forceinline__ void phaseQ8Gemm32x32K4(
        PrefillGDNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride)
    {
        constexpr int BM = 32, BN = 32, BPT = 4;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 5);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < tile_end; tile += static_cast<int>(gridDim.x))
        {
            if (tile < tile_begin) continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane(local % SK);
            const int mn = __builtin_amdgcn_readfirstlane(local / SK);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int b0 = __builtin_amdgcn_readfirstlane((bpr * sk_id) / SK);
            const int b1 = __builtin_amdgcn_readfirstlane((bpr * (sk_id + 1)) / SK);
            if (b0 >= b1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 v0{}, v1{};
            uint32_t sc = 0u;

            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 3 < b1);
                if (t < 128)
                {
                    const int bp = t & 3;
                    const int idx32 = t >> 2;
                    const int gb = blkBase + bp;
                    const int gm = m0 + idx32;
                    if ((kFull || gb < b1) && (mFull || gm < M))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        const auto *ab = readfirstlanePtr(A);
                        v0 = loadSAddrU4(ab, off);
                        v1 = loadSAddrU4(ab, off + 16u);
                        sc = loadSAddrU32(readfirstlanePtr(As), lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 5;
                    const int idx32 = lw & 31;
                    const int gb = blkBase + bp;
                    const int gn = n0 + idx32;
                    if ((kFull || gb < b1) && (nFull || gn < N))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(N) + static_cast<std::uint32_t>(gn);
                        const std::uint32_t off = lin * 32u;
                        const auto *wb = readfirstlanePtr(W.payload);
                        v0 = loadSAddrU4(wb, off);
                        v1 = loadSAddrU4(wb, off + 16u);
                        sc = loadSAddrU16(readfirstlanePtr(W.scales), lin * 2u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                if (t < 128)
                {
                    const int bp = t & 3;
                    const int idx32 = t >> 2;
                    auto *sA32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32.sA[buf][bp]);
                    sA32[0][idx32] = static_cast<int32_t>(v0.x);
                    sA32[1][idx32] = static_cast<int32_t>(v0.y);
                    sA32[2][idx32] = static_cast<int32_t>(v0.z);
                    sA32[3][idx32] = static_cast<int32_t>(v0.w);
                    sA32[4][idx32] = static_cast<int32_t>(v1.x);
                    sA32[5][idx32] = static_cast<int32_t>(v1.y);
                    sA32[6][idx32] = static_cast<int32_t>(v1.z);
                    sA32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32.sAs[buf][bp][idx32] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 5;
                    const int idx32 = lw & 31;
                    auto *sB32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32.sB[buf][bp]);
                    sB32[0][idx32] = static_cast<int32_t>(v0.x);
                    sB32[1][idx32] = static_cast<int32_t>(v0.y);
                    sB32[2][idx32] = static_cast<int32_t>(v0.z);
                    sB32[3][idx32] = static_cast<int32_t>(v0.w);
                    sB32[4][idx32] = static_cast<int32_t>(v1.x);
                    sB32[5][idx32] = static_cast<int32_t>(v1.y);
                    sB32[6][idx32] = static_cast<int32_t>(v1.z);
                    sB32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32.sBs[buf][bp][idx32] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float acc[4][4]{};
            issue(b0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int blk = b0; blk < b1; blk += BPT)
            {
                const bool hasNext = (blk + BPT < b1);
                if (hasNext) issue(blk + BPT);
                const int tc = freshTid();
                const int ks = tc >> 6;
                const int mr4 = tc & 7;
                const int nc4 = (tc >> 3) & 7;
                if (blk + ks < b1)
                {
                    int32_t d[4][4];
                    int4 av_cur = smem.q8_32.sA[cur][ks][0][mr4];
                    int4 bv_cur = smem.q8_32.sB[cur][ks][0][nc4];
                    #pragma unroll
                    for (int kg = 0; kg < 8; ++kg)
                    {
                        int4 av_nxt, bv_nxt;
                        if (kg < 7)
                        {
                            av_nxt = smem.q8_32.sA[cur][ks][kg + 1][mr4];
                            bv_nxt = smem.q8_32.sB[cur][ks][kg + 1][nc4];
                        }
                        else
                        {
                            av_nxt = reinterpret_cast<const int4 *>(smem.q8_32.sAs[cur][ks])[mr4];
                            bv_nxt = reinterpret_cast<const int4 *>(smem.q8_32.sBs[cur][ks])[nc4];
                        }
                        const int32_t ax[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int32_t bx[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (kg == 0)
                                    ? rocm_integer_contract::signedDot4(ax[i], bx[j], 0)
                                    : rocm_integer_contract::signedDot4(ax[i], bx[j], d[i][j]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {__int_as_float(av_cur.x), __int_as_float(av_cur.y), __int_as_float(av_cur.z), __int_as_float(av_cur.w)};
                    const float bf[4] = {__int_as_float(bv_cur.x), __int_as_float(bv_cur.y), __int_as_float(bv_cur.z), __int_as_float(bv_cur.w)};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            // Deterministic 4-way Quarter-CTA reduction via overlay sRed[3][32][32] (12,288 B inside smem.q8_32)
            __syncthreads();
            auto *sRed = reinterpret_cast<float (*)[32][32]>(&smem.q8_32);
            const int te = freshTid();
            const int ks_out = te >> 6;
            const int mr_out = (te & 7) * 4;
            const int nc_out = ((te >> 3) & 7) * 4;
            if (ks_out > 0)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    *reinterpret_cast<float4 *>(&sRed[ks_out - 1][mr_out + i][nc_out]) =
                        make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            }
            __syncthreads();
            if (ks_out == 0)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int gm = m0 + mr_out + i;
                    if (mFull || gm < M)
                    {
                        const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[0][mr_out + i][nc_out]);
                        const float4 r2 = *reinterpret_cast<const float4 *>(&sRed[1][mr_out + i][nc_out]);
                        const float4 r3 = *reinterpret_cast<const float4 *>(&sRed[2][mr_out + i][nc_out]);
                        const float o0 = (acc[i][0] + r1.x) + (r2.x + r3.x);
                        const float o1 = (acc[i][1] + r1.y) + (r2.y + r3.y);
                        const float o2 = (acc[i][2] + r1.z) + (r2.z + r3.z);
                        const float o3 = (acc[i][3] + r1.w) + (r2.w + r3.w);
                        const int gn = n0 + nc_out;
                        float *row_dst = C + (static_cast<std::size_t>(sk_id) * total_m_stride + gm) * N;
                        if (nFull || gn + 3 < N)
                            *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(o0, o1, o2, o3);
                        else
                        {
                            const float ov[4] = {o0, o1, o2, o3};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                if (gn + j < N) row_dst[gn + j] = ov[j];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    template <bool ShortChunk, bool NtOut = false>
    __device__ __forceinline__ void phaseQ8GemmDispatch(
        PrefillGDNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride,
        int a_bpr_stride = 0,
        void *dyn_scr = nullptr,
        unsigned dyn_slot = 0u,
        int *carry_tile = nullptr)
    {
        if constexpr (ShortChunk)
            phaseQ8Gemm32x32K4(smem, A, As, W, C, M, N, K, SK, tile_begin, tile_end, total_m_stride);
        else
            phaseQ8Gemm64x64<NtOut>(smem, A, As, W, C, M, N, K, SK, tile_begin, tile_end, total_m_stride,
                                   a_bpr_stride, dyn_scr, dyn_slot, carry_tile);
    }

#if defined(LLAMINAR_PREFILL_GDN_ENABLE_Q6K) && LLAMINAR_PREFILL_GDN_ENABLE_Q6K
    /** @brief Private 64x64 BPT=2 Q6_K GEMM with padded A row stride, integer dynamic tile queue, and optional NT store. */
    template <bool SplitQGate = false>
    __device__ __forceinline__ void phaseGDNQ6KGemm64x64Dyn(
        void *__restrict__ raw_smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int total_m_stride,
        int custom_bid = -1, int custom_gdim = -1,
        void *dyn_scr = nullptr, unsigned dyn_slot = 0u, int *carry_tile = nullptr,
        int a_bpr_stride = 0, bool nt_out = false)
    {
        using namespace prefill_fast_q6k;
        auto &q6 = *reinterpret_cast<Q6KGemm64x64Shared *>(raw_smem);
        constexpr int BM = 64, BN = 64, BPT = 2;
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N));
        const unsigned kBlocks = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(K >> 5));
        const unsigned aBpr = __builtin_amdgcn_readfirstlane(
            static_cast<unsigned>((a_bpr_stride > 0) ? a_bpr_stride : (K >> 5)));
        const bool use_nt = (__builtin_amdgcn_readfirstlane(nt_out ? 1 : 0) != 0);
        const unsigned mTiles = __builtin_amdgcn_readfirstlane((uM + BM - 1u) >> 6);
        const unsigned nTiles = __builtin_amdgcn_readfirstlane((nCols + BN - 1u) >> 6);
        const unsigned mnTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles);
        const unsigned sk = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(split_k));
        const unsigned qCols = (SplitQGate || dst_gate != nullptr) ? __builtin_amdgcn_readfirstlane(nCols >> 1) : nCols;

        const auto *ap_s = prefill_fast_q6k::readfirstlanePtr(a_q8);
        const auto *as_s = prefill_fast_q6k::readfirstlanePtr(a_scales);
        const auto *wp_s = prefill_fast_q6k::readfirstlanePtr(W.payload);
        const auto *ws_s = prefill_fast_q6k::readfirstlanePtr(W.scales);
        const auto *wm_s = prefill_fast_q6k::readfirstlanePtr(W.mins);
        const std::uint8_t layout = prefill_fast_q6k::loadUniformMetadataLayout(W);
        const bool q6_coded = (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                               ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const std::uint32_t q6_phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);

#if defined(__GFX9__)
        // Populate 256-entry qh_byte -> 4x signed high-nibble {0xE0,0xF0,0x00,0x10} LUT once per phase (0 HBM reads).
        {
            const std::uint32_t lt = static_cast<std::uint32_t>(prefill_fast_q6k::freshTid());
            constexpr std::uint32_t kLut4 = 0x1000F0E0u;
            q6.sQhLut[lt] = ((kLut4 >> ((lt & 3u) * 8u)) & 0xFFu) |
                            (((kLut4 >> (((lt >> 2u) & 3u) * 8u)) & 0xFFu) << 8u) |
                            (((kLut4 >> (((lt >> 4u) & 3u) * 8u)) & 0xFFu) << 16u) |
                            (((kLut4 >> (((lt >> 6u) & 3u) * 8u)) & 0xFFu) << 24u);
            __syncthreads();
        }
#endif

        const int eff_bid = (custom_bid >= 0) ? custom_bid : static_cast<int>(blockIdx.x);
        const int eff_gdim = (custom_gdim > 0) ? custom_gdim : static_cast<int>(gridDim.x);
        #pragma unroll 1
        for (int gtile = (dyn_scr && carry_tile) ? *carry_tile : eff_bid;
             gtile < tile_end;
             (([&]() __attribute__((always_inline)) { gtile = dyn_scr ? fetchNextDynTile(dyn_scr, dyn_slot, &q6.sA[0][0]) : (gtile + eff_gdim); if (dyn_scr && carry_tile) *carry_tile = gtile; })()))
        {
            if (gtile < tile_begin) continue;
            const unsigned tile = static_cast<unsigned>(gtile - tile_begin);
            const unsigned sk_id = __builtin_amdgcn_readfirstlane((sk > 1u && mnTiles > 0u) ? (tile / mnTiles) : 0u);
            const unsigned mn = __builtin_amdgcn_readfirstlane((sk > 1u && mnTiles > 0u) ? (tile - sk_id * mnTiles) : tile);
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((mn % mTiles) * BM);
            const unsigned colBase = __builtin_amdgcn_readfirstlane((mn / mTiles) * BN);
            const unsigned kBegin = __builtin_amdgcn_readfirstlane((kBlocks * sk_id) / sk);
            const unsigned kEnd   = __builtin_amdgcn_readfirstlane((kBlocks * (sk_id + 1u)) / sk);
            if (kBegin >= kEnd) continue;
            const bool mFull = (rowBase + BM <= uM);
            const bool nFull = (colBase + BN <= nCols);

            // In-flight prefetch regs (unconditionally written in both arms -> ZERO loop-carried PHIs, ZERO vmcnt(0) in issue()!):
            //   tf < 128 (A): v0, v1 = 32B Q8, sc_raw = FP32 scale bits.
            //   tf >= 128 (W): v0 = {ql0..3}, v1 = {qh_lo, qh_hi, ws_u16, wm_u16}.
            // XORing threadIdx.x with (blockIdx.x & 1) << 7 balances Q6_K stage(W) 50/50 across SIMDs 0..1 and 2..3!
            const int aw_flip = (__builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x)) & 1) << 7;
            uint4 v0{}, v1{};
            std::uint32_t sc_or_base = 0u; // t < 128: FP32 A scale bits; t >= 128: cached FP32 Q6_K superblock d bits!

            auto issue = [&](unsigned blkBase) __attribute__((always_inline)) {
                const int t = prefill_fast_q6k::freshTid() ^ aw_flip;
                const bool kFull = __builtin_amdgcn_readfirstlane((blkBase + 1u < kEnd) ? 1 : 0) != 0;
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gm = rowBase + static_cast<unsigned>(idx64);
                    // Separate wave-uniform interior arm prevents LLVM from emitting unconditional
                    // v_mov_b32 0 + s_waitcnt vmcnt(0) before prefetch loads on every K-iteration!
                    if (__builtin_expect(kFull && mFull, 1))
                    {
                        const std::uint32_t ab = gm * aBpr + gb;
                        const std::uint32_t aoff = ab * 32u;
                        v0 = prefill_fast_q6k::loadSAddrU4(ap_s, aoff);
                        v1 = prefill_fast_q6k::loadSAddrU4(ap_s, aoff + 16u);
                        sc_or_base = prefill_fast_q6k::loadSAddrU32(as_s, ab * 4u);
                    }
                    else if (gb < kEnd && gm < uM)
                    {
                        const std::uint32_t ab = gm * aBpr + gb;
                        const std::uint32_t aoff = ab * 32u;
                        v0 = prefill_fast_q6k::loadSAddrU4(ap_s, aoff);
                        v1 = prefill_fast_q6k::loadSAddrU4(ap_s, aoff + 16u);
                        sc_or_base = prefill_fast_q6k::loadSAddrU32(as_s, ab * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                        sc_or_base = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gn = colBase + static_cast<unsigned>(idx64);
                    if (__builtin_expect(kFull && nFull, 1))
                    {
                        const std::uint32_t wb = gb * nCols + gn;
                        const std::uint32_t woff = (wb << 4u) + (wb << 3u);
                        const std::uint32_t cur_sb = (gb + q6_phase) >> 3u;
                        const bool load_d = (!q6_coded) || (blkBase == kBegin) || (((gb + q6_phase) & 7u) < 2u);
                        v0 = loadSAddrU4Align4(wp_s, woff);
                        const uint2 qh01 = loadSAddrU2(wp_s, woff + 16u);
                        const std::uint32_t ws_val = prefill_fast_q6k::loadSAddrU16(ws_s, wb * 2u);
                        std::uint32_t wm_val = 0u;
                        if (load_d)
                        {
                            const std::uint32_t m_idx = q6_coded ? (cur_sb * nCols + gn) : wb;
                            wm_val = prefill_fast_q6k::loadSAddrU16(wm_s, m_idx * 2u);
                        }
                        v1 = make_uint4(qh01.x, qh01.y, ws_val, wm_val);
                    }
                    else if (gb < kEnd && gn < nCols)
                    {
                        const std::uint32_t wb = gb * nCols + gn;
                        const std::uint32_t woff = (wb << 4u) + (wb << 3u);
                        const std::uint32_t cur_sb = (gb + q6_phase) >> 3u;
                        const bool load_d = (!q6_coded) || (blkBase == kBegin) || (((gb + q6_phase) & 7u) < 2u);
                        v0 = loadSAddrU4Align4(wp_s, woff);
                        const uint2 qh01 = loadSAddrU2(wp_s, woff + 16u);
                        const std::uint32_t ws_val = prefill_fast_q6k::loadSAddrU16(ws_s, wb * 2u);
                        std::uint32_t wm_val = 0u;
                        if (load_d)
                        {
                            const std::uint32_t m_idx = q6_coded ? (cur_sb * nCols + gn) : wb;
                            wm_val = prefill_fast_q6k::loadSAddrU16(wm_s, m_idx * 2u);
                        }
                        v1 = make_uint4(qh01.x, qh01.y, ws_val, wm_val);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };

            auto stage = [&](int buf, unsigned blkBase) __attribute__((always_inline)) {
                const int t = prefill_fast_q6k::freshTid() ^ aw_flip;
                auto *sB32 = reinterpret_cast<std::int32_t (*)[16][64]>(q6.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][80]>(q6.sAs);
                auto *sBsLoF = reinterpret_cast<float (*)[2][64]>(q6.sBsLo);
                auto *sBsHiF = reinterpret_cast<float (*)[2][64]>(q6.sBsHi);
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<std::int32_t (*)[64]>(q6.sA[buf][bp].rows);
                    sA32[0][idx64] = static_cast<std::int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<std::int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<std::int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<std::int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<std::int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<std::int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<std::int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<std::int32_t>(v1.w);
                    sAsF[buf][bp][idx64] = __uint_as_float(sc_or_base);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg = bp * 8;
                    const std::uint32_t qh_lo = v1.x;
                    const std::uint32_t qh_hi = v1.y;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const bool load_d = (!q6_coded) || (blkBase == kBegin) || (((gb + q6_phase) & 7u) < 2u);
                    const std::uint16_t c16 = static_cast<std::uint16_t>(q6_coded ? v1.z : v1.w);
                    if (load_d)
                    {
                        const std::uint16_t d16 = static_cast<std::uint16_t>(q6_coded ? v1.w : v1.z);
                        sc_or_base = __float_as_uint(__half2float(__ushort_as_half(d16)));
                    }
                    const float base_f = __uint_as_float(sc_or_base);
                    sBsLoF[buf][bp][idx64] = base_f * static_cast<float>(static_cast<std::int8_t>(c16 & 0xFFu));
                    sBsHiF[buf][bp][idx64] = base_f * static_cast<float>(static_cast<std::int8_t>(c16 >> 8u));
#if defined(__GFX9__)
                    // Batch all 8 1-cycle LDS qh LUT gathers up front -> saturates LDS pipes, 0B spills at 72 VGPRs!
                    const std::uint32_t h0 = q6.sQhLut[qh_lo & 0xFFu];
                    const std::uint32_t h1 = q6.sQhLut[(qh_lo >> 8u) & 0xFFu];
                    const std::uint32_t h2 = q6.sQhLut[(qh_lo >> 16u) & 0xFFu];
                    const std::uint32_t h3 = q6.sQhLut[qh_lo >> 24u];
                    const std::uint32_t h4 = q6.sQhLut[qh_hi & 0xFFu];
                    const std::uint32_t h5 = q6.sQhLut[(qh_hi >> 8u) & 0xFFu];
                    const std::uint32_t h6 = q6.sQhLut[(qh_hi >> 16u) & 0xFFu];
                    const std::uint32_t h7 = q6.sQhLut[qh_hi >> 24u];
                    sB32[buf][kg + 0][idx64] = static_cast<std::int32_t>((v0.x & 0x0F0F0F0Fu) | h0);
                    sB32[buf][kg + 1][idx64] = static_cast<std::int32_t>((v0.y & 0x0F0F0F0Fu) | h1);
                    sB32[buf][kg + 2][idx64] = static_cast<std::int32_t>((v0.z & 0x0F0F0F0Fu) | h2);
                    sB32[buf][kg + 3][idx64] = static_cast<std::int32_t>((v0.w & 0x0F0F0F0Fu) | h3);
                    sB32[buf][kg + 4][idx64] = static_cast<std::int32_t>(((v0.x >> 4u) & 0x0F0F0F0Fu) | h4);
                    sB32[buf][kg + 5][idx64] = static_cast<std::int32_t>(((v0.y >> 4u) & 0x0F0F0F0Fu) | h5);
                    sB32[buf][kg + 6][idx64] = static_cast<std::int32_t>(((v0.z >> 4u) & 0x0F0F0F0Fu) | h6);
                    sB32[buf][kg + 7][idx64] = static_cast<std::int32_t>(((v0.w >> 4u) & 0x0F0F0F0Fu) | h7);
#else
                    sB32[buf][kg + 0][idx64] = decodeQ6WordFromQh<0>(v0.x, qh_lo);
                    sB32[buf][kg + 4][idx64] = decodeQ6WordFromQh<0>(v0.x >> 4u, qh_hi);
                    sB32[buf][kg + 1][idx64] = decodeQ6WordFromQh<1>(v0.y, qh_lo);
                    sB32[buf][kg + 5][idx64] = decodeQ6WordFromQh<1>(v0.y >> 4u, qh_hi);
                    sB32[buf][kg + 2][idx64] = decodeQ6WordFromQh<2>(v0.z, qh_lo);
                    sB32[buf][kg + 6][idx64] = decodeQ6WordFromQh<2>(v0.z >> 4u, qh_hi);
                    sB32[buf][kg + 3][idx64] = decodeQ6WordFromQh<3>(v0.w, qh_lo);
                    sB32[buf][kg + 7][idx64] = decodeQ6WordFromQh<3>(v0.w >> 4u, qh_hi);
#endif
                }
            };

            float acc[4][4]{};
            issue(kBegin);
            stage(0, kBegin);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (unsigned gb = kBegin; gb < kEnd; gb += 2u)
            {
                const bool hasNext = (gb + 2u < kEnd);
                if (hasNext) issue(gb + 2u);
                const int tc = prefill_fast_q6k::freshTid();
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
                auto doSlot = [&](int s) __attribute__((always_inline)) {
                    if (gb + static_cast<unsigned>(s) >= kEnd) return;
#if defined(__GFX9__)
                    // Continuous g=0..7 SW-pipelined 4x4 direct epilogue: 72 VGPRs (0B spills!), ~22 TFLOP/s, 0-ULP exact!
                    int4 av = q6.sA[cur][s].rows[0][mr4];
                    int4 bv = q6.sB[cur][s * 8 + 0][nc4];
                    float4 as4{}, bs_lo4{}, bs_hi4{};
                    {
                        std::int32_t d[4][4];
                        #pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            const int4 an = q6.sA[cur][s].rows[g + 1][mr4];
                            const int4 bn = q6.sB[cur][s * 8 + g + 1][nc4];
                            if (g == 3)
                            {
                                bs_lo4 = q6.sBsLo[cur][s][nc4];
                                as4 = q6.sAs[cur][s][mr4];
                            }
                            const std::int32_t a4[4] = {av.x, av.y, av.z, av.w};
                            const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (g == 0)
                                        ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                        : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                            av = an;
                            bv = bn;
                        }
                        const float b_lo[4] = {bs_lo4.x, bs_lo4.y, bs_lo4.z, bs_lo4.w};
                        const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i] * b_lo[j], static_cast<float>(d[i][j]), acc[i][j]);
                    }
                    {
                        std::int32_t d[4][4];
                        #pragma unroll
                        for (int g = 4; g < 8; ++g)
                        {
                            int4 an{}, bn{};
                            if (g < 7)
                            {
                                an = q6.sA[cur][s].rows[g + 1][mr4];
                                bn = q6.sB[cur][s * 8 + g + 1][nc4];
                            }
                            else
                            {
                                bs_hi4 = q6.sBsHi[cur][s][nc4];
                            }
                            const std::int32_t a4[4] = {av.x, av.y, av.z, av.w};
                            const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (g == 4)
                                        ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                        : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                            av = an;
                            bv = bn;
                        }
                        const float b_hi[4] = {bs_hi4.x, bs_hi4.y, bs_hi4.z, bs_hi4.w};
                        const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i] * b_hi[j], static_cast<float>(d[i][j]), acc[i][j]);
                    }
#else
                    const float4 bs_lo4 = q6.sBsLo[cur][s][nc4];
                    const float4 bs_hi4 = q6.sBsHi[cur][s][nc4];
                    const float4 as4 = q6.sAs[cur][s][mr4];
                    const float b_lo[4] = {bs_lo4.x, bs_lo4.y, bs_lo4.z, bs_lo4.w};
                    const float b_hi[4] = {bs_hi4.x, bs_hi4.y, bs_hi4.z, bs_hi4.w};
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    #pragma unroll
                    for (int rp = 0; rp < 2; ++rp)
                    {
                        const int r0 = rp * 2;
                        std::int32_t d[2][4];
                        #pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            const int2 av2 = reinterpret_cast<const int2 *>(&q6.sA[cur][s].rows[g][mr4])[rp];
                            const int4 bv = q6.sB[cur][s * 8 + g][nc4];
                            const std::int32_t a2[2] = {av2.x, av2.y};
                            const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 2; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (g == 0)
                                        ? rocm_integer_contract::signedDot4(a2[i], b4[j], 0)
                                        : rocm_integer_contract::signedDot4(a2[i], b4[j], d[i][j]);
                        }
                        float lo_f[2][4];
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                lo_f[i][j] = device_fp32_contract::multiply(b_lo[j], static_cast<float>(d[i][j]));

                        #pragma unroll
                        for (int g = 4; g < 8; ++g)
                        {
                            const int2 av2 = reinterpret_cast<const int2 *>(&q6.sA[cur][s].rows[g][mr4])[rp];
                            const int4 bv = q6.sB[cur][s * 8 + g][nc4];
                            const std::int32_t a2[2] = {av2.x, av2.y};
                            const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 2; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (g == 4)
                                        ? rocm_integer_contract::signedDot4(a2[i], b4[j], 0)
                                        : rocm_integer_contract::signedDot4(a2[i], b4[j], d[i][j]);
                        }
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                            {
                                const float paired = device_fp32_contract::add(
                                    lo_f[i][j],
                                    device_fp32_contract::multiply(b_hi[j], static_cast<float>(d[i][j])));
                                acc[r0 + i][j] = device_fp32_contract::add(
                                    acc[r0 + i][j], device_fp32_contract::multiply(af[r0 + i], paired));
                            }
                    }
#endif
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur, gb + 2u); __syncthreads(); }
            }

            {
                const int te = prefill_fast_q6k::freshTid();
                const int lr = (te & 15) * 4;
                const int lc = (te >> 4) * 4;
                if (SplitQGate || dst_gate != nullptr)
                {
                    const unsigned head = colBase >> 9;
                    const unsigned within = colBase & 511u;
                    const bool is_gate = (within >= 256u);
                    const unsigned dst_col = head * 256u + (is_gate ? (within - 256u) : within) + static_cast<unsigned>(lc);
                    float *base_dst = is_gate ? dst_gate : dst_primary;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                            {
                                using f32x4 = float __attribute__((ext_vector_type(4)));
                                float *p_out = base_dst + static_cast<std::size_t>(gr) * qCols + dst_col;
                                if (use_nt)
                                    __builtin_nontemporal_store(f32x4{acc[r][0], acc[r][1], acc[r][2], acc[r][3]}, reinterpret_cast<f32x4 *>(p_out));
                                else
                                    *reinterpret_cast<float4 *>(p_out) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                            }
                    }
                }
                else
                {
                    const unsigned gc = colBase + static_cast<unsigned>(lc);
                    float *plane = dst_primary + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(total_m_stride) * nCols;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            float *row_dst = plane + static_cast<std::size_t>(gr) * nCols;
                            if (nFull || gc + 3u < nCols)
                            {
                                using f32x4 = float __attribute__((ext_vector_type(4)));
                                if (use_nt)
                                    __builtin_nontemporal_store(f32x4{acc[r][0], acc[r][1], acc[r][2], acc[r][3]}, reinterpret_cast<f32x4 *>(row_dst + gc));
                                else
                                    *reinterpret_cast<float4 *>(row_dst + gc) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                            }
                            else
                            {
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    if (gc + static_cast<unsigned>(c) < nCols) row_dst[gc + c] = acc[r][c];
                            }
                        }
                    }
                }
            }
            if (!dyn_scr) __syncthreads();
        }
    }
#endif

#if defined(LLAMINAR_PREFILL_GDN_ENABLE_Q45K) && LLAMINAR_PREFILL_GDN_ENABLE_Q45K
    /** @brief Private 64x64 BPT=2 dense GEMM (Q5_K/Q4_K/IQ4_NL) with padded A stride, integer dynamic queue, and optional NT store. */
    template <int CB, bool SplitQGate = false>
    __device__ __forceinline__ void phaseGDNFastDenseGemm64x64Dyn(
        void *__restrict__ raw_smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int total_m_stride,
        void *dyn_scr = nullptr, unsigned dyn_slot = 0u, int *carry_tile = nullptr,
        int a_bpr_stride = 0, bool nt_out = false)
    {
        using namespace prefill_fast_dense;
        static_assert(CB == 4 || CB == 5 || CB == 7);
        constexpr bool kAsym = (CB == 5 || CB == 7);
        auto &sm = *reinterpret_cast<DenseGemm64x64Shared *>(raw_smem);
        constexpr int BM = 64, BN = 64;
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N));
        const unsigned kBlocks = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(K >> 5));
        const unsigned aBpr = __builtin_amdgcn_readfirstlane(
            static_cast<unsigned>((a_bpr_stride > 0) ? a_bpr_stride : (K >> 5)));
        const bool use_nt = (__builtin_amdgcn_readfirstlane(nt_out ? 1 : 0) != 0);
        const unsigned mTiles = __builtin_amdgcn_readfirstlane((uM + BM - 1u) >> 6);
        const unsigned sk = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(split_k));
        const unsigned qCols = (SplitQGate || dst_gate != nullptr) ? __builtin_amdgcn_readfirstlane(nCols >> 1) : nCols;

        const auto *ap_s = prefill_fast_dense::readfirstlanePtr(a_q8);
        const auto *as_s = prefill_fast_dense::readfirstlanePtr(a_scales);
        const auto *wp_s = prefill_fast_dense::readfirstlanePtr(W.payload);
        const auto *ws_s = prefill_fast_dense::readfirstlanePtr(W.scales);
        const auto *wm_s = prefill_fast_dense::readfirstlanePtr(W.mins);
        const std::uint8_t layout = prefill_fast_dense::loadUniformMetadataLayout(W);
        const bool coded = kAsym && (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                                     ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const std::uint32_t sb_phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);
        const std::uint32_t code_bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);

        #pragma unroll 1
        for (int gtile = (dyn_scr && carry_tile) ? *carry_tile : static_cast<int>(blockIdx.x);
             gtile < tile_end;
             (([&]() __attribute__((always_inline)) { gtile = dyn_scr ? fetchNextDynTile(dyn_scr, dyn_slot, &sm.sA[0][0]) : (gtile + static_cast<int>(gridDim.x)); if (dyn_scr && carry_tile) *carry_tile = gtile; })()))
        {
            if (gtile < tile_begin) continue;
            const unsigned tile = static_cast<unsigned>(gtile - tile_begin);
            const unsigned sk_id = __builtin_amdgcn_readfirstlane(sk > 1u ? (tile % sk) : 0u);
            const unsigned mn = __builtin_amdgcn_readfirstlane(sk > 1u ? (tile / sk) : tile);
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((mn % mTiles) * BM);
            const unsigned colBase = __builtin_amdgcn_readfirstlane((mn / mTiles) * BN);
            const unsigned kBegin = __builtin_amdgcn_readfirstlane((kBlocks * sk_id) / sk);
            const unsigned kEnd   = __builtin_amdgcn_readfirstlane((kBlocks * (sk_id + 1u)) / sk);
            if (kBegin >= kEnd) continue;
            const bool mFull = (rowBase + BM <= uM);
            const bool nFull = (colBase + BN <= nCols);

            const int aw_flip = (__builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x)) & 1) << 7;
            uint4 v0{}, v1{};
            std::uint32_t sc_or_sb = 0u; // t < 128: FP32 A scale; t >= 128: cached SB word (d16 | dmin16<<16)

            auto issue = [&](unsigned blkBase) __attribute__((always_inline)) {
                const int t = prefill_fast_dense::freshTid() ^ aw_flip;
                const bool kFull = __builtin_amdgcn_readfirstlane((blkBase + 1u < kEnd) ? 1 : 0) != 0;
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gm = rowBase + static_cast<unsigned>(idx64);
                    if (__builtin_expect(kFull && mFull, 1))
                    {
                        const std::uint32_t ab = gm * aBpr + gb;
                        const std::uint32_t aoff = ab * 32u;
                        v0 = prefill_fast_dense::loadSAddrU4(ap_s, aoff);
                        v1 = prefill_fast_dense::loadSAddrU4(ap_s, aoff + 16u);
                        sc_or_sb = prefill_fast_dense::loadSAddrU32(as_s, ab * 4u);
                    }
                    else if (gb < kEnd && gm < uM)
                    {
                        const std::uint32_t ab = gm * aBpr + gb;
                        const std::uint32_t aoff = ab * 32u;
                        v0 = prefill_fast_dense::loadSAddrU4(ap_s, aoff);
                        v1 = prefill_fast_dense::loadSAddrU4(ap_s, aoff + 16u);
                        sc_or_sb = prefill_fast_dense::loadSAddrU32(as_s, ab * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                        sc_or_sb = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gn = colBase + static_cast<unsigned>(idx64);
                    auto loadW = [&]() __attribute__((always_inline)) {
                        const std::uint32_t wb = gb * nCols + gn;
                        std::uint32_t qh_w = 0u, ws_w = 0u, wm_w = 0u;
                        if constexpr (CB == 7)
                        {
                            const std::uint32_t woff = (wb << 4u) + (wb << 2u);
                            v0 = prefill_fast_dense::loadSAddrU4Align4(wp_s, woff);
                            qh_w = prefill_fast_dense::loadSAddrU32(wp_s, woff + 16u);
                        }
                        else
                        {
                            v0 = prefill_fast_dense::loadSAddrU4(wp_s, wb * 16u);
                        }
                        if constexpr (kAsym)
                        {
                            if (coded)
                            {
                                const std::uint32_t bit_off = code_bshift + wb * 12u;
                                ws_w = prefill_fast_dense::loadSAddrU32Unaligned(ws_s, bit_off >> 3u);
                                const bool load_sb = (blkBase == kBegin) || (((gb + sb_phase) & 7u) < 2u);
                                if (load_sb)
                                {
                                    const std::uint32_t cur_sb = (gb + sb_phase) >> 3u;
                                    wm_w = prefill_fast_dense::loadSAddrU32(wm_s, (cur_sb * nCols + gn) * 4u);
                                }
                            }
                            else
                            {
                                ws_w = prefill_fast_dense::loadSAddrU16(ws_s, wb * 2u);
                                wm_w = prefill_fast_dense::loadSAddrU16(wm_s, wb * 2u);
                            }
                        }
                        else
                        {
                            ws_w = prefill_fast_dense::loadSAddrU16(ws_s, wb * 2u);
                        }
                        v1 = make_uint4(qh_w, ws_w, wm_w, 1u);
                    };
                    if (__builtin_expect(kFull && nFull, 1))
                        loadW();
                    else if (gb < kEnd && gn < nCols)
                        loadW();
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };

            auto stage = [&](int buf, unsigned blkBase) __attribute__((always_inline)) {
                const int t = prefill_fast_dense::freshTid() ^ aw_flip;
                auto *sB32 = reinterpret_cast<std::int32_t (*)[16][64]>(sm.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][80]>(sm.sAs);
                auto *sAsumF = reinterpret_cast<float (*)[2][64]>(sm.sAsum);
                auto *sBsF = reinterpret_cast<float (*)[2][64]>(sm.sBs);
                auto *sBmF = reinterpret_cast<float (*)[2][64]>(sm.sBm);
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<std::int32_t (*)[64]>(sm.sA[buf][bp].rows);
                    sA32[0][idx64] = static_cast<std::int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<std::int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<std::int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<std::int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<std::int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<std::int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<std::int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<std::int32_t>(v1.w);
                    sAsF[buf][bp][idx64] = __uint_as_float(sc_or_sb);
                    if constexpr (kAsym)
                    {
                        constexpr std::int32_t ones = 0x01010101;
                        std::int32_t asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.x), ones, 0);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.y), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.z), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.w), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.x), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.y), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.z), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.w), ones, asum);
                        sAsumF[buf][bp][idx64] = static_cast<float>(asum);
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg = bp * 8;
                    const bool valid_w = (v1.w != 0u);
                    if constexpr (kAsym)
                    {
                        if (valid_w)
                        {
                            if (coded)
                            {
                                const unsigned gb = blkBase + static_cast<unsigned>(bp);
                                const unsigned gn = colBase + static_cast<unsigned>(idx64);
                                const std::uint32_t wb = gb * nCols + gn;
                                const bool load_sb = (blkBase == kBegin) || (((gb + sb_phase) & 7u) < 2u);
                                if (load_sb) sc_or_sb = v1.z;
                                const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sc_or_sb & 0xFFFFu)));
                                const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sc_or_sb >> 16u)));
                                const std::uint32_t shift = (code_bshift + wb * 12u) & 7u;
                                const std::uint32_t code = (v1.y >> shift) & 0xFFFu;
                                sBsF[buf][bp][idx64] = __fadd_rn(__half2float(__float2half_rn(d * static_cast<float>(code & 63u))), 0.0f);
                                sBmF[buf][bp][idx64] = __fadd_rn(__half2float(__float2half_rn((-dmin) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                            }
                            else
                            {
                                sBsF[buf][bp][idx64] = __half2float(__ushort_as_half(static_cast<std::uint16_t>(v1.y & 0xFFFFu)));
                                sBmF[buf][bp][idx64] = __half2float(__ushort_as_half(static_cast<std::uint16_t>(v1.z & 0xFFFFu)));
                            }
                        }
                        else
                        {
                            sBsF[buf][bp][idx64] = 0.0f;
                            sBmF[buf][bp][idx64] = 0.0f;
                        }
                    }
                    else
                    {
                        sBsF[buf][bp][idx64] = valid_w
                            ? __half2float(__ushort_as_half(static_cast<std::uint16_t>(v1.y & 0xFFFFu)))
                            : 0.0f;
                    }
                    std::int32_t w[8];
                    prefill_fast_dense::unpackDenseBlock<CB>(v0, v1.x, w);
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                        sB32[buf][kg + g][idx64] = w[g];
                }
            };

            float acc[4][4]{};
            issue(kBegin);
            stage(0, kBegin);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (unsigned gb = kBegin; gb < kEnd; gb += 2u)
            {
                const bool hasNext = (gb + 2u < kEnd);
                if (hasNext) issue(gb + 2u);
                const int tc = prefill_fast_dense::freshTid();
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
                auto doSlot = [&](int s) __attribute__((always_inline)) {
                    if (gb + static_cast<unsigned>(s) >= kEnd) return;
#if defined(__GFX9__)
                    int4 av = sm.sA[cur][s].rows[0][mr4];
                    int4 bv = sm.sB[cur][s * 8 + 0][nc4];
                    float4 as4{}, bs4{}, bm4{}, asum4{};
                    std::int32_t d[4][4];
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                    {
                        int4 an{}, bn{};
                        if (g < 7)
                        {
                            an = sm.sA[cur][s].rows[g + 1][mr4];
                            bn = sm.sB[cur][s * 8 + g + 1][nc4];
                        }
                        else
                        {
                            bs4 = sm.sBs[cur][s][nc4];
                            as4 = sm.sAs[cur][s][mr4];
                            if constexpr (kAsym)
                            {
                                bm4 = sm.sBm[cur][s][nc4];
                                asum4 = sm.sAsum[cur][s][mr4];
                            }
                        }
                        const std::int32_t a4[4] = {av.x, av.y, av.z, av.w};
                        const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (g == 0)
                                    ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                    : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                        av = an;
                        bv = bn;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    if constexpr (kAsym)
                    {
                        const float mf[4] = {bm4.x, bm4.y, bm4.z, bm4.w};
                        const float sf[4] = {asum4.x, asum4.y, asum4.z, asum4.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i], fmaf(bf[j], static_cast<float>(d[i][j]), mf[j] * sf[i]), acc[i][j]);
                    }
                    else
                    {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                    }
#else
                    const float4 as4 = sm.sAs[cur][s][mr4];
                    const float4 bs4 = sm.sBs[cur][s][nc4];
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    float4 bm4{}, asum4{};
                    if constexpr (kAsym)
                    {
                        bm4 = sm.sBm[cur][s][nc4];
                        asum4 = sm.sAsum[cur][s][mr4];
                    }
                    const float mf[4] = {bm4.x, bm4.y, bm4.z, bm4.w};
                    const float sf[4] = {asum4.x, asum4.y, asum4.z, asum4.w};
                    #pragma unroll
                    for (int rp = 0; rp < 2; ++rp)
                    {
                        const int r0 = rp * 2;
                        std::int32_t d[2][4];
                        #pragma unroll
                        for (int g = 0; g < 8; ++g)
                        {
                            const int2 av2 = reinterpret_cast<const int2 *>(&sm.sA[cur][s].rows[g][mr4])[rp];
                            const int4 bv = sm.sB[cur][s * 8 + g][nc4];
                            const std::int32_t a2[2] = {av2.x, av2.y};
                            const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 2; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (g == 0)
                                        ? rocm_integer_contract::signedDot4(a2[i], b4[j], 0)
                                        : rocm_integer_contract::signedDot4(a2[i], b4[j], d[i][j]);
                        }
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                            {
                                if constexpr (kAsym)
                                    acc[r0 + i][j] = fmaf(af[r0 + i], fmaf(bf[j], static_cast<float>(d[i][j]), mf[j] * sf[r0 + i]), acc[r0 + i][j]);
                                else
                                    acc[r0 + i][j] = fmaf(af[r0 + i] * bf[j], static_cast<float>(d[i][j]), acc[r0 + i][j]);
                            }
                    }
#endif
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur, gb + 2u); __syncthreads(); }
            }

            {
                const int te = prefill_fast_dense::freshTid();
                const int lr = (te & 15) * 4;
                const int lc = (te >> 4) * 4;
                if (SplitQGate || dst_gate != nullptr)
                {
                    const unsigned head = colBase >> 9;
                    const unsigned within = colBase & 511u;
                    const bool is_gate = (within >= 256u);
                    const unsigned dst_col = head * 256u + (is_gate ? (within - 256u) : within) + static_cast<unsigned>(lc);
                    float *base_dst = is_gate ? dst_gate : dst_primary;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                            {
                                using f32x4 = float __attribute__((ext_vector_type(4)));
                                float *p_out = base_dst + static_cast<std::size_t>(gr) * qCols + dst_col;
                                if (use_nt)
                                    __builtin_nontemporal_store(f32x4{acc[r][0], acc[r][1], acc[r][2], acc[r][3]}, reinterpret_cast<f32x4 *>(p_out));
                                else
                                    *reinterpret_cast<float4 *>(p_out) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                            }
                    }
                }
                else
                {
                    const unsigned gc = colBase + static_cast<unsigned>(lc);
                    float *plane = dst_primary + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(total_m_stride) * nCols;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            float *row_dst = plane + static_cast<std::size_t>(gr) * nCols;
                            if (nFull || gc + 3u < nCols)
                            {
                                using f32x4 = float __attribute__((ext_vector_type(4)));
                                if (use_nt)
                                    __builtin_nontemporal_store(f32x4{acc[r][0], acc[r][1], acc[r][2], acc[r][3]}, reinterpret_cast<f32x4 *>(row_dst + gc));
                                else
                                    *reinterpret_cast<float4 *>(row_dst + gc) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                            }
                            else
                            {
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    if (gc + static_cast<unsigned>(c) < nCols) row_dst[gc + c] = acc[r][c];
                            }
                        }
                    }
                }
            }
            if (!dyn_scr) __syncthreads();
        }
    }
#endif

    template <detail::GDNKernelMode Mode, bool ShortChunk>
    __device__ __forceinline__ void phaseFastDenseGemmDispatch(
        PrefillGDNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride,
        int a_bpr_stride = 0)
    {
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_Q6K) && LLAMINAR_PREFILL_GDN_ENABLE_Q6K
        if constexpr (Mode != detail::GDNKernelMode::Q8Only)
        {
            if (__builtin_amdgcn_readfirstlane(static_cast<int>(W.codebook_id)) == 8)
            {
                if constexpr (ShortChunk)
                    prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                        &smem, A, As, W, C, nullptr, M, N, K, SK, tile_begin, tile_end, total_m_stride);
                else
                    prefill_fast_q6k::phaseQ6KGemm64x64<false>(
                        &smem, A, As, W, C, nullptr, M, N, K, SK, tile_begin, tile_end, total_m_stride);
                return;
            }
        }
#endif
        phaseQ8GemmDispatch<ShortChunk>(smem, A, As, W, C, M, N, K, SK, tile_begin, tile_end, total_m_stride, a_bpr_stride);
    }

#if defined(LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL
    // =========================================================================
    // Persistent All-19-Codebook 64x64 LDS-Tiled General GEMM Phase (0B spills)
    // =========================================================================
    __device__ __forceinline__ void phaseGeneralGemm(
        PrefillGDNShared &smem,
        GDNDecoder &decoder,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK, int total_m_stride,
        int tile_begin = 0)
    {
        prefill_universal::phaseUniversalDenseGemm64x64<false>(
            &smem, decoder, A, As, W, C, nullptr, M, N, K, SK, total_m_stride, tile_begin);
    }
#endif

    /**
     * @brief 4-row LDS-tiled fused alpha + beta projection with Wave-3 idle-CTA packing:
     *        reuses each w_a/w_b load across 4 tokens (4x less weight traffic) and packs
     *        entirely inside the idle CTAs of QKV+Z Wave 3 when >= 24 idle CTAs exist!
     */
    template <bool ShortChunk>
    __device__ __forceinline__ void phase4FusedAlphaBetaLDS(
        PrefillGDNShared &smem,
        const PrefillGDNInvocation &inv,
        int live_rows,
        int cta_start_offset,
        bool pack_wave3_idle,
        void *dyn_scr = nullptr,
        unsigned dyn_slot = 0u,
        int tile_begin = 0,
        int *carry_tile = nullptr)
    {
        const int tid = freshTid();
        const int sg = tid >> 5;   // 0..7 (8 output channels in parallel)
        const int lane = tid & 31; // 0..31 (4 floats/lane)
        const int K = inv.hidden;
        const int nv = inv.n_v_heads;
        const int total_out = 2 * nv;
        const int vh = K >> 2;
        const int gdim = static_cast<int>(gridDim.x);
        const int bid = static_cast<int>(blockIdx.x);

        if (total_out <= 24 && (K & 3) == 0)
        {
            (void)pack_wave3_idle;
            // Prioritize the idle Wave-3 CTAs AND their co-resident lighter CUs first so heavy CUs
            // (which ran an extra QKVZ tile) receive fewer alpha/beta groups (zero straggler CUs!).
            int ab_bid = (bid >= cta_start_offset) ? (bid - cta_start_offset) : (bid + gdim - cta_start_offset);
            if constexpr (!ShortChunk)
            {
                if ((gdim % 3) == 0)
                {
                    const int c_cu = gdim / 3;
                    const int heavy_cus = cta_start_offset - 2 * c_cu;
                    if (heavy_cus > 0 && heavy_cus < c_cu)
                    {
                        const int light_cus = c_cu - heavy_cus;
                        const int cu_idx = bid % c_cu;
                        const int slot_idx = bid / c_cu;
                        if (cu_idx >= heavy_cus)
                        {
                            const int li = cu_idx - heavy_cus;
                            ab_bid = (2 - slot_idx) * light_cus + li;
                        }
                        else
                        {
                            ab_bid = 3 * light_cus + slot_idx * heavy_cus + cu_idx;
                        }
                    }
                }
            }
            const int ab_ctas = gdim;

            auto *sX4 = reinterpret_cast<float4 (*)[320]>(&smem); // 4 rows x 320 float4s = 20,480 B <= 21,504 B LDS!
            const int row_groups = (live_rows + 3) >> 2;
            const int ab_end = tile_begin + row_groups;
            const bool use_dyn = (dyn_scr != nullptr && carry_tile != nullptr);
            #pragma unroll 1
            for (int gt = use_dyn ? *carry_tile : (tile_begin + ab_bid);
                 gt < ab_end;
                 (([&]() __attribute__((always_inline)) {
                     gt = use_dyn ? fetchNextDynTile(dyn_scr, dyn_slot, &smem) : (gt + ab_ctas);
                     if (use_dyn) *carry_tile = gt;
                 })()))
            {
                if (gt < tile_begin) continue;
                const int rg = gt - tile_begin;
                const int r0 = rg * 4;
                float acc[3][4]{};
                #pragma unroll 1
                for (int vb = 0; vb < vh; vb += 320)
                {
                    const int vlim = min(320, vh - vb);
                    const int vr = tid >> 6; // 0..3
                    const int vc0 = tid & 63; // 0..63
                    const int gr = r0 + vr;
                    #pragma unroll
                    for (int blk = 0; blk < 5; ++blk)
                    {
                        const int vc = blk * 64 + vc0;
                        sX4[vr][vc] = (gr < live_rows && vb + vc < vh)
                            ? *reinterpret_cast<const float4 *>(inv.mixed_out + static_cast<std::size_t>(gr) * K + (vb + vc) * 4)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    __syncthreads();

                    #pragma unroll
                    for (int ci = 0; ci < 3; ++ci)
                    {
                        const int out_i = ci * 8 + sg;
                        if (out_i >= total_out) continue;
                        const bool is_b = (out_i >= nv);
                        const int col = is_b ? (out_i - nv) : out_i;
                        const auto &op = is_b ? inv.w_b : inv.w_a;
                        if (op.encoding == WeightEncoding::FP16)
                        {
                            const uint16_t *wrow = static_cast<const uint16_t *>(op.floating_weights) +
                                                   static_cast<std::size_t>(col) * K + vb * 4;
                            #pragma unroll 2
                            for (int s = 0; s < 10; ++s)
                            {
                                const int vi = s * 32 + lane;
                                if (vi >= vlim) break;
                                const uint2 w2 = *reinterpret_cast<const uint2 *>(wrow + vi * 4);
                                const float w0 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x & 0xFFFFu)));
                                const float w1 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x >> 16)));
                                const float w2f = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y & 0xFFFFu)));
                                const float w3 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y >> 16)));
                                #pragma unroll
                                for (int dr = 0; dr < 4; ++dr)
                                {
                                    const float4 av = sX4[dr][vi];
                                    acc[ci][dr] = fmaf(av.x, w0, fmaf(av.y, w1, fmaf(av.z, w2f, fmaf(av.w, w3, acc[ci][dr]))));
                                }
                            }
                        }
                        else if (op.encoding == WeightEncoding::FP32)
                        {
                            const auto *wrow4 = reinterpret_cast<const float4 *>(
                                static_cast<const float *>(op.floating_weights) + static_cast<std::size_t>(col) * K + vb * 4);
                            #pragma unroll 2
                            for (int s = 0; s < 10; ++s)
                            {
                                const int vi = s * 32 + lane;
                                if (vi >= vlim) break;
                                const float4 wv = wrow4[vi];
                                #pragma unroll
                                for (int dr = 0; dr < 4; ++dr)
                                {
                                    const float4 av = sX4[dr][vi];
                                    acc[ci][dr] = fmaf(av.x, wv.x, fmaf(av.y, wv.y, fmaf(av.z, wv.z, fmaf(av.w, wv.w, acc[ci][dr]))));
                                }
                            }
                        }
                        else
                        {
                            const __hip_bfloat16 *wrow = static_cast<const __hip_bfloat16 *>(op.floating_weights) +
                                                         static_cast<std::size_t>(col) * K + vb * 4;
                            #pragma unroll 2
                            for (int s = 0; s < 10; ++s)
                            {
                                const int vi = s * 32 + lane;
                                if (vi >= vlim) break;
                                const float w0 = __bfloat162float(wrow[vi * 4 + 0]);
                                const float w1 = __bfloat162float(wrow[vi * 4 + 1]);
                                const float w2f = __bfloat162float(wrow[vi * 4 + 2]);
                                const float w3 = __bfloat162float(wrow[vi * 4 + 3]);
                                #pragma unroll
                                for (int dr = 0; dr < 4; ++dr)
                                {
                                    const float4 av = sX4[dr][vi];
                                    acc[ci][dr] = fmaf(av.x, w0, fmaf(av.y, w1, fmaf(av.z, w2f, fmaf(av.w, w3, acc[ci][dr]))));
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                #pragma unroll
                for (int ci = 0; ci < 3; ++ci)
                {
                    const int out_i = ci * 8 + sg;
                    if (out_i >= total_out) continue;
                    const bool is_b = (out_i >= nv);
                    const int col = is_b ? (out_i - nv) : out_i;
                    float *dst = is_b ? inv.b_out : inv.a_out;
                    #pragma unroll
                    for (int dr = 0; dr < 4; ++dr)
                    {
                        float sum = acc[ci][dr];
                        sum += shflXor32(sum, 16);
                        sum += shflXor32(sum, 8);
                        sum += shflXor32(sum, 4);
                        sum += shflXor32(sum, 2);
                        sum += shflXor32(sum, 1);
                        if (lane == 0 && r0 + dr < live_rows)
                            dst[static_cast<std::size_t>(r0 + dr) * nv + col] = sum;
                    }
                }
            }
            return;
        }

        auto *sX = reinterpret_cast<float4 *>(&smem);
        const int start_row = (bid >= cta_start_offset) ? (bid - cta_start_offset) : (bid + gdim - cta_start_offset);
        const int ab_row_end = tile_begin + live_rows;
        const bool use_dyn_row = (dyn_scr != nullptr && carry_tile != nullptr);

        #pragma unroll 1
        for (int gt = use_dyn_row ? *carry_tile : (tile_begin + start_row);
             gt < ab_row_end;
             (([&]() __attribute__((always_inline)) {
                 gt = use_dyn_row ? fetchNextDynTile(dyn_scr, dyn_slot, &smem) : (gt + gdim);
                 if (use_dyn_row) *carry_tile = gt;
             })()))
        {
            if (gt < tile_begin) continue;
            const int row = gt - tile_begin;
            const auto *src4 = reinterpret_cast<const float4 *>(inv.mixed_out + static_cast<std::size_t>(row) * K);
            for (int i = tid; i < vh; i += kThreads)
                sX[i] = src4[i];
            __syncthreads();

            for (int out_i = sg; out_i < total_out; out_i += 8)
            {
                const bool is_b = (out_i >= nv);
                const int col = is_b ? (out_i - nv) : out_i;
                const auto &op = is_b ? inv.w_b : inv.w_a;
                float *dst = is_b ? inv.b_out : inv.a_out;
                float sum = 0.0f;
                if (op.encoding == WeightEncoding::FP16)
                {
                    const uint16_t *wrow = static_cast<const uint16_t *>(op.floating_weights) + static_cast<std::size_t>(col) * K;
                    for (int vi = lane; vi < vh; vi += 32)
                    {
                        const float4 av = sX[vi];
                        const uint2 w2 = *reinterpret_cast<const uint2 *>(wrow + vi * 4);
                        const float w0 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x & 0xFFFFu)));
                        const float w1 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x >> 16)));
                        const float w2f = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y & 0xFFFFu)));
                        const float w3 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y >> 16)));
                        sum = fmaf(av.x, w0, fmaf(av.y, w1, fmaf(av.z, w2f, fmaf(av.w, w3, sum))));
                    }
                }
                else if (op.encoding == WeightEncoding::FP32)
                {
                    const auto *wrow4 = reinterpret_cast<const float4 *>(
                        static_cast<const float *>(op.floating_weights) + static_cast<std::size_t>(col) * K);
                    for (int vi = lane; vi < vh; vi += 32)
                    {
                        const float4 av = sX[vi];
                        const float4 wv = wrow4[vi];
                        sum = fmaf(av.x, wv.x, fmaf(av.y, wv.y, fmaf(av.z, wv.z, fmaf(av.w, wv.w, sum))));
                    }
                }
                else
                {
                    const __hip_bfloat16 *wrow = static_cast<const __hip_bfloat16 *>(op.floating_weights) + static_cast<std::size_t>(col) * K;
                    const float *sXf = reinterpret_cast<const float *>(sX);
                    for (int k = lane; k < K; k += 32)
                        sum = fmaf(sXf[k], __bfloat162float(wrow[k]), sum);
                }
                sum += shflXor32(sum, 16);
                sum += shflXor32(sum, 8);
                sum += shflXor32(sum, 4);
                sum += shflXor32(sum, 2);
                sum += shflXor32(sum, 1);
                if (lane == 0)
                    dst[static_cast<std::size_t>(row) * nv + col] = sum;
            }
            __syncthreads();
        }
    }

    // =========================================================================
    // Floating (FP16/BF16/FP32) or Quantised Small Projection (alpha / beta)
    // =========================================================================
    template <bool GeneralCodebooks, bool EnableQ8SmallMat = false>
    __device__ __forceinline__ void phaseSmallProjection(
        PrefillGDNShared &smem,
        GDNDecoder &decoder,
        const float *__restrict__ A_fp32,
        const int8_t *__restrict__ A_q8,
        const float *__restrict__ A_sc,
        const PrefillProjectionOperand &op,
        float *__restrict__ out,
        int M, int K,
        int work_idx_offset, int work_total_stride)
    {
        // One CTA per (row, col) would be tiny; pack 8 rows per CTA (256 threads = 8x32 -> 32 threads reduce K!)
        const int tid = static_cast<int>(threadIdx.x);
        const int sg = tid >> 5;   // 0..7 (8 output elements per CTA)
        const int lane = tid & 31; // 0..31 (reduce K across 32 lanes)
        const int total_elems = M * op.n;
        const int total_ctas = (total_elems + 7) / 8;
        const int bpr = K >> 5;
        (void)smem;
        (void)decoder;
        (void)A_q8;
        (void)A_sc;
        (void)bpr;

        for (int c = static_cast<int>(blockIdx.x) - work_idx_offset; c < total_ctas; c += work_total_stride)
        {
            if (c < 0) continue;
            const int elem = c * 8 + sg;
            if (elem >= total_elems) continue;
            const int row = elem / op.n;
            const int col = elem - row * op.n;
            float sum = 0.0f;
            if (op.encoding == WeightEncoding::FP16)
            {
                const uint16_t *wrow = static_cast<const uint16_t *>(op.floating_weights) + static_cast<std::size_t>(col) * K;
                const float *arow = A_fp32 + static_cast<std::size_t>(row) * K;
                for (int k = lane * 4; k < K; k += 128)
                {
                    const float4 av = *reinterpret_cast<const float4 *>(arow + k);
                    const uint2 w2 = *reinterpret_cast<const uint2 *>(wrow + k);
                    const float w0 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x & 0xFFFFu)));
                    const float w1 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x >> 16)));
                    const float w2f = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y & 0xFFFFu)));
                    const float w3 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y >> 16)));
                    sum = fmaf(av.x, w0, sum);
                    sum = fmaf(av.y, w1, sum);
                    sum = fmaf(av.z, w2f, sum);
                    sum = fmaf(av.w, w3, sum);
                }
            }
            else if (op.encoding == WeightEncoding::BF16)
            {
                const __hip_bfloat16 *wrow = static_cast<const __hip_bfloat16 *>(op.floating_weights) + static_cast<std::size_t>(col) * K;
                const float *arow = A_fp32 + static_cast<std::size_t>(row) * K;
                for (int k = lane; k < K; k += 32)
                    sum = fmaf(arow[k], __bfloat162float(wrow[k]), sum);
            }
            else if (op.encoding == WeightEncoding::FP32)
            {
                const float *wrow = static_cast<const float *>(op.floating_weights) + static_cast<std::size_t>(col) * K;
                const float *arow = A_fp32 + static_cast<std::size_t>(row) * K;
                for (int k = lane * 4; k < K; k += 128)
                {
                    const float4 av = *reinterpret_cast<const float4 *>(arow + k);
                    const float4 wv = *reinterpret_cast<const float4 *>(wrow + k);
                    sum = fmaf(av.x, wv.x, sum);
                    sum = fmaf(av.y, wv.y, sum);
                    sum = fmaf(av.z, wv.z, sum);
                    sum = fmaf(av.w, wv.w, sum);
                }
            }
            else if constexpr (EnableQ8SmallMat)
            {
                if (op.encoding == WeightEncoding::NativeQuantised &&
                    op.quantised.codebook_id == 19u)
                {
                    const auto *wp = op.quantised.payload;
                    const auto *ws = static_cast<const std::uint16_t *>(op.quantised.scales);
                    for (int b = lane; b < bpr; b += 32)
                    {
                        const std::size_t alin = static_cast<std::size_t>(row) * bpr + b;
                        const int4 *ap = reinterpret_cast<const int4 *>(A_q8 + alin * 32u);
                        const std::size_t wlin = static_cast<std::size_t>(b) * static_cast<std::size_t>(op.n) + static_cast<std::size_t>(col);
                        const int4 *wptr = reinterpret_cast<const int4 *>(wp + wlin * 32u);
                        const int4 a0 = ap[0], a1 = ap[1];
                        const int4 w0 = wptr[0], w1 = wptr[1];
                        std::int32_t dot_lo = rocm_integer_contract::signedDot4(a0.x, w0.x, 0);
                        dot_lo = rocm_integer_contract::signedDot4(a0.y, w0.y, dot_lo);
                        dot_lo = rocm_integer_contract::signedDot4(a0.z, w0.z, dot_lo);
                        dot_lo = rocm_integer_contract::signedDot4(a0.w, w0.w, dot_lo);
                        std::int32_t dot_hi = rocm_integer_contract::signedDot4(a1.x, w1.x, 0);
                        dot_hi = rocm_integer_contract::signedDot4(a1.y, w1.y, dot_hi);
                        dot_hi = rocm_integer_contract::signedDot4(a1.z, w1.z, dot_hi);
                        dot_hi = rocm_integer_contract::signedDot4(a1.w, w1.w, dot_hi);
                        const float wsc = __half2float(__ushort_as_half(ws[wlin]));
                        sum = device_fp32_contract::add(
                            sum, device_native_quantised_contract::singleScaleBlock(dot_lo + dot_hi, wsc, A_sc[alin]));
                    }
                }
            }
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL
            else if constexpr (GeneralCodebooks)
            {
                if (op.encoding == WeightEncoding::NativeQuantised)
                {
                    for (int b = lane; b < bpr; b += 32)
                    {
                        const std::size_t alin = static_cast<std::size_t>(row) * bpr + b;
                        const int4 *ap = reinterpret_cast<const int4 *>(A_q8 + alin * 32u);
                        const auto blk = prefill_universal::decodeUniversalWeightBlock(
                            decoder, op.quantised, static_cast<std::uint32_t>(b),
                            static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(op.n));
                        sum = device_fp32_contract::add(
                            sum, prefill_universal::universalBlockContributionInlineSums(ap[0], ap[1], A_sc[alin], blk));
                    }
                }
            }
#else
            (void)decoder; (void)A_q8; (void)A_sc; (void)bpr;
#endif
            sum += shflXor32(sum, 16);
            sum += shflXor32(sum, 8);
            sum += shflXor32(sum, 4);
            sum += shflXor32(sum, 2);
            sum += shflXor32(sum, 1);
            if (lane == 0) out[static_cast<std::size_t>(row) * op.n + col] = sum;
        }
    }

    // =========================================================================
    // Phase 1: Fused HC_Write (optional) + BranchRMSNorm + SingleQ8(norm) + Injection
    //   Zero LDS bounce for post/norm; register-cached float4 + float4 w_inj!
    // =========================================================================
    template <bool ShortChunk, bool SkipNormStore>
    __device__ __forceinline__ void phase1HCWriteNormQ8Inj(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        int8_t *__restrict__ norm_q8,
        float *__restrict__ norm_scales,
        float *__restrict__ inj_partials,
        float *__restrict__ inv_rms_out,
        bool skip_norm_fp32_store,
        unsigned norm_pad_bytes = 0u)
    {
        using f32x4 = float __attribute__((ext_vector_type(4)));
        const unsigned lane = static_cast<unsigned>(freshTid());
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const unsigned uH = static_cast<unsigned>(H);
        const unsigned vh = uH >> 2;
        const std::size_t k4 = static_cast<std::size_t>(4u) * uH;
        const std::size_t vh4 = k4 >> 2;
        const std::size_t q8_row_stride = ShortChunk ? k4 : (k4 + static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(norm_pad_bytes))));
        const bool do_inj_fp32 = (inv.injection.encoding == WeightEncoding::FP32 && inv.injection_out != nullptr);
        const float *w_inj = do_inj_fp32 ? static_cast<const float *>(inv.injection.floating_weights) : nullptr;
        const int total_tasks = live_rows * 4;
        const bool fast_2row = (H <= 3072 && (H % 64) == 0 && live_rows >= 2);
        const bool fast_reg = (H <= 3072 && (H % 64) == 0);

#if defined(__GFX9__)
        if constexpr (SkipNormStore)
        {
            if ((H == 2560 || H == 2048) && live_rows >= 2)
            {
                const bool has_k4 = __builtin_amdgcn_readfirstlane(H == 2560 ? 1 : 0) != 0;
                const unsigned half = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(lane >> 7)));
                const unsigned l128 = lane & 127u;
                const int row_pairs = __builtin_amdgcn_readfirstlane((live_rows + 1) >> 1);
                const int pair_tasks = __builtin_amdgcn_readfirstlane(row_pairs * 4);
                const auto *w_inj4 = reinterpret_cast<const float4 *>(w_inj);
                constexpr bool kUseNtRes = !ShortChunk;
                const bool has_prev = __builtin_amdgcn_readfirstlane(inv.has_previous_write ? 1 : 0) != 0;

                int iter = 0;
                #pragma unroll 1
                for (int ptask = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
                     ptask < pair_tasks;
                     ptask += __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x)), ++iter)
                {
                    const int db = iter & 1;
                    const unsigned branch = static_cast<unsigned>(ptask & 3);
                    const int row = (ptask >> 2) * 2 + static_cast<int>(half);
                    const bool valid = (row < live_rows);
                    const int t0 = row * 4 + static_cast<int>(branch);
                    const std::size_t b0 = static_cast<std::size_t>(t0) * uH;

                    float4 c[5];
                    float p_even = 0.0f, p_odd = 0.0f;
                    if (valid)
                    {
                        const auto *res0 = reinterpret_cast<const float4 *>(
                            (has_prev ? inv.prev_write_residual : inv.trunk_out) + b0);
                        if (has_prev)
                        {
                            const float raw_gate = inv.prev_write_gates[t0];
                            const float4 *__restrict__ blk0 = reinterpret_cast<const float4 *>(inv.prev_write_block + static_cast<std::size_t>(row) * uH);
                            f32x4 *__restrict__ out0 = reinterpret_cast<f32x4 *>(inv.trunk_out + b0);
                            #pragma unroll
                            for (unsigned k = 0u; k < 5u; ++k)
                            {
                                if (k == 4u && !has_k4) continue;
                                const unsigned idx = k * 128u + l128;
                                if constexpr (kUseNtRes)
                                {
                                    const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res0 + idx));
                                    c[k] = make_float4(rv[0], rv[1], rv[2], rv[3]);
                                }
                                else
                                {
                                    c[k] = res0[idx];
                                }
                            }
                            float4 bv0 = blk0[l128];
                            float4 bv1 = blk0[128u + l128];
                            const float g0 = qwen4exp::branch_norm_native::residualGate(raw_gate);
                            #pragma unroll
                            for (unsigned k = 0u; k < 5u; ++k)
                            {
                                if (k == 4u && !has_k4) continue;
                                const unsigned idx = k * 128u + l128;
                                float4 bv_new{};
                                if (k + 2u < 4u || (k + 2u == 4u && has_k4)) bv_new = blk0[(k + 2u) * 128u + l128];
                                float4 v0 = c[k];
                                v0 = make_float4(
                                    qwen4exp::branch_norm_native::residualValue(v0.x, g0, bv0.x),
                                    qwen4exp::branch_norm_native::residualValue(v0.y, g0, bv0.y),
                                    qwen4exp::branch_norm_native::residualValue(v0.z, g0, bv0.z),
                                    qwen4exp::branch_norm_native::residualValue(v0.w, g0, bv0.w));
                                __builtin_nontemporal_store(f32x4{v0.x, v0.y, v0.z, v0.w}, out0 + idx);
                                c[k] = v0;
                                if ((k & 1u) == 0u)
                                {
                                    p_even = fmaf(v0.x, v0.x, p_even); p_even = fmaf(v0.y, v0.y, p_even);
                                    p_even = fmaf(v0.z, v0.z, p_even); p_even = fmaf(v0.w, v0.w, p_even);
                                }
                                else
                                {
                                    p_odd = fmaf(v0.x, v0.x, p_odd); p_odd = fmaf(v0.y, v0.y, p_odd);
                                    p_odd = fmaf(v0.z, v0.z, p_odd); p_odd = fmaf(v0.w, v0.w, p_odd);
                                }
                                bv0 = bv1;
                                bv1 = bv_new;
                            }
                        }
                        else
                        {
                            #pragma unroll
                            for (unsigned k = 0u; k < 5u; ++k)
                            {
                                if (k == 4u && !has_k4) continue;
                                const unsigned idx = k * 128u + l128;
                                float4 v0;
                                if constexpr (kUseNtRes)
                                {
                                    const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res0 + idx));
                                    v0 = make_float4(rv[0], rv[1], rv[2], rv[3]);
                                }
                                else
                                {
                                    v0 = res0[idx];
                                }
                                c[k] = v0;
                                if ((k & 1u) == 0u)
                                {
                                    p_even = fmaf(v0.x, v0.x, p_even); p_even = fmaf(v0.y, v0.y, p_even);
                                    p_even = fmaf(v0.z, v0.z, p_even); p_even = fmaf(v0.w, v0.w, p_even);
                                }
                                else
                                {
                                    p_odd = fmaf(v0.x, v0.x, p_odd); p_odd = fmaf(v0.y, v0.y, p_odd);
                                    p_odd = fmaf(v0.z, v0.z, p_odd); p_odd = fmaf(v0.w, v0.w, p_odd);
                                }
                            }
                        }
                    }
                    smem.norm.sums2w[db][half][l128] = __fadd_rn(p_even, p_odd);
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    if (l128 < 64u && valid)
                    {
                        float sum = __fadd_rn(smem.norm.sums2w[db][half][l128], smem.norm.sums2w[db][half][l128 + 64u]);
                        {
                            const float p32 = __shfl_down(sum, 32, 64);
                            if (l128 < 32u) sum = __fadd_rn(sum, p32);
                        }
                        {
                            const float p16 = fastXorF32<16>(sum);
                            if (l128 < 16u) sum = __fadd_rn(sum, p16);
                        }
                        {
                            const float p8 = fastXorF32<8>(sum);
                            if (l128 < 8u) sum = __fadd_rn(sum, p8);
                        }
                        {
                            const float p4 = fastXorF32<4>(sum);
                            if (l128 < 4u) sum = __fadd_rn(sum, p4);
                        }
                        {
                            const float p2 = fastXorF32<2>(sum);
                            if (l128 < 2u) sum = __fadd_rn(sum, p2);
                        }
                        {
                            const float p1 = fastXorF32<1>(sum);
                            if (l128 < 1u) sum = __fadd_rn(sum, p1);
                        }
                        if (l128 == 0u) smem.norm.sums2w[db][half][0] = sum;
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    const unsigned elane = static_cast<unsigned>(freshTid());
                    const unsigned ehalf = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(elane >> 7)));
                    const unsigned el128 = elane & 127u;
                    const float4 *__restrict__ gain4 = reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(branch) * uH);
                    float4 g_cur{};
                    if (valid) g_cur = gain4[el128];
                    const float ir = valid
                        ? qwen4exp::branch_norm_native::normalizationInverse(smem.norm.sums2w[db][ehalf][0], H, inv.hc_eps)
                        : 0.0f;
                    if (valid && el128 == 0u) inv_rms_out[t0] = ir;

                    float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
                    float ao0 = 0.0f, ao1 = 0.0f, ao2 = 0.0f, ao3 = 0.0f;
                    if (valid)
                    {
                        const std::size_t q8_b0 = ShortChunk ? b0 : (static_cast<std::size_t>(row) * q8_row_stride + static_cast<std::size_t>(branch) * uH);
                        std::uint32_t *__restrict__ code0 = reinterpret_cast<std::uint32_t *>(norm_q8 + q8_b0);
                        float *__restrict__ sc0 = norm_scales + (q8_b0 >> 5);
                        const float4 *__restrict__ w_b0 = w_inj4 + static_cast<std::size_t>(branch) * vh;
                        const float4 *__restrict__ w_b1 = w_b0 + vh4;
                        const float4 *__restrict__ w_b2 = w_b1 + vh4;
                        const float4 *__restrict__ w_b3 = w_b2 + vh4;
                        #pragma unroll
                        for (unsigned k = 0u; k < 5u; ++k)
                        {
                            if (k == 4u && !has_k4) continue;
                            const unsigned idx = k * 128u + el128;
                            const float4 q0 = c[k];
                            const float4 n0 = make_float4(
                                qwen4exp::branch_norm_native::normalizedElement(q0.x, ir, g_cur.x),
                                qwen4exp::branch_norm_native::normalizedElement(q0.y, ir, g_cur.y),
                                qwen4exp::branch_norm_native::normalizedElement(q0.z, ir, g_cur.z),
                                qwen4exp::branch_norm_native::normalizedElement(q0.w, ir, g_cur.w));
                            if (k + 1u < 4u || (k + 1u == 4u && has_k4)) g_cur = gain4[(k + 1u) * 128u + el128];
                            float4 w0{}, w1{};
                            if (do_inj_fp32)
                            {
                                w0 = w_b0[idx];
                                w1 = w_b1[idx];
                            }
                            quantizeFloat4Group8(n0, code0 + k * 128u, sc0 + k * 16u, el128, el128 >> 3);
                            if (do_inj_fp32)
                            {
                                const float4 w2 = w_b2[idx];
                                const float4 w3 = w_b3[idx];
                                if ((k & 1u) == 0u)
                                {
                                    ae0 = fmaf(n0.x, w0.x, fmaf(n0.y, w0.y, fmaf(n0.z, w0.z, fmaf(n0.w, w0.w, ae0))));
                                    ae1 = fmaf(n0.x, w1.x, fmaf(n0.y, w1.y, fmaf(n0.z, w1.z, fmaf(n0.w, w1.w, ae1))));
                                    ae2 = fmaf(n0.x, w2.x, fmaf(n0.y, w2.y, fmaf(n0.z, w2.z, fmaf(n0.w, w2.w, ae2))));
                                    ae3 = fmaf(n0.x, w3.x, fmaf(n0.y, w3.y, fmaf(n0.z, w3.z, fmaf(n0.w, w3.w, ae3))));
                                }
                                else
                                {
                                    ao0 = fmaf(n0.x, w0.x, fmaf(n0.y, w0.y, fmaf(n0.z, w0.z, fmaf(n0.w, w0.w, ao0))));
                                    ao1 = fmaf(n0.x, w1.x, fmaf(n0.y, w1.y, fmaf(n0.z, w1.z, fmaf(n0.w, w1.w, ao1))));
                                    ao2 = fmaf(n0.x, w2.x, fmaf(n0.y, w2.y, fmaf(n0.z, w2.z, fmaf(n0.w, w2.w, ao2))));
                                    ao3 = fmaf(n0.x, w3.x, fmaf(n0.y, w3.y, fmaf(n0.z, w3.z, fmaf(n0.w, w3.w, ao3))));
                                }
                            }
                        }
                    }
                    if (do_inj_fp32)
                    {
                        const unsigned sg = l128 >> 5;
                        auto redSg = [&](float v, int j, unsigned sg_off) __attribute__((always_inline)) {
                            v += fastXorF32<16>(v); v += fastXorF32<8>(v);
                            v += fastXorF32<4>(v);  v += fastXorF32<2>(v); v += fastXorF32<1>(v);
                            if ((l128 & 31u) == 0u) smem.norm.inj2w[db][half][j][sg + sg_off] = v;
                        };
                        redSg(ae0, 0, 0u); redSg(ae1, 1, 0u); redSg(ae2, 2, 0u); redSg(ae3, 3, 0u);
                        redSg(ao0, 0, 4u); redSg(ao1, 1, 4u); redSg(ao2, 2, 4u); redSg(ao3, 3, 4u);
                        __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                        if (valid && l128 < 4u)
                        {
                            float t = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < 8; ++s) t += smem.norm.inj2w[db][half][l128][s];
                            inj_partials[static_cast<std::size_t>(t0) * 4u + l128] = t;
                        }
                    }
                }
                return;
            }
        }
#endif

        if (fast_2row)
        {
            const int row_pairs = (live_rows + 1) >> 1;
            const int pair_tasks = row_pairs * 4;
            const auto *w_inj4 = reinterpret_cast<const float4 *>(w_inj);
            constexpr bool kUseNtRes = !ShortChunk;
            #pragma unroll 1
            for (int ptask = static_cast<int>(blockIdx.x); ptask < pair_tasks; ptask += static_cast<int>(gridDim.x))
            {
                const unsigned branch = static_cast<unsigned>(ptask & 3);
                const int r0 = (ptask >> 2) * 2;
                const bool has_r1 = (r0 + 1 < live_rows);
                const int t0 = r0 * 4 + static_cast<int>(branch);
                const std::size_t b0 = static_cast<std::size_t>(t0) * uH;

                float4 c0[3], c1[3];
                float p0 = 0.0f, p1 = 0.0f;
                {
                    const float g0 = inv.has_previous_write
                        ? qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[t0]) : 0.0f;
                    const float g1 = (has_r1 && inv.has_previous_write)
                        ? qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[t0 + 4]) : 0.0f;
                    const auto *res0 = reinterpret_cast<const float4 *>(
                        (inv.has_previous_write ? inv.prev_write_residual : inv.trunk_out) + b0);
                    const auto *res1 = res0 + vh4;
                    const auto *blk0 = inv.has_previous_write
                        ? reinterpret_cast<const float4 *>(inv.prev_write_block + static_cast<std::size_t>(r0) * uH) : nullptr;
                    const auto *blk1 = blk0 ? (blk0 + vh) : nullptr;
                    auto *out0 = reinterpret_cast<f32x4 *>(inv.trunk_out + b0);
                    auto *out1 = out0 + vh4;
                    #pragma unroll
                    for (unsigned k = 0u; k < 3u; ++k)
                    {
                        const unsigned koff = k * kThreads;
                        if (lane + koff < vh)
                        {
                            float4 v0;
                            if constexpr (kUseNtRes)
                            {
                                const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res0 + koff) + lane);
                                v0 = make_float4(rv[0], rv[1], rv[2], rv[3]);
                            }
                            else
                            {
                                v0 = (res0 + koff)[lane];
                            }
                            if (inv.has_previous_write)
                            {
                                const float4 bv = (blk0 + koff)[lane];
                                v0 = make_float4(
                                    qwen4exp::branch_norm_native::residualValue(v0.x, g0, bv.x),
                                    qwen4exp::branch_norm_native::residualValue(v0.y, g0, bv.y),
                                    qwen4exp::branch_norm_native::residualValue(v0.z, g0, bv.z),
                                    qwen4exp::branch_norm_native::residualValue(v0.w, g0, bv.w));
                                __builtin_nontemporal_store(f32x4{v0.x, v0.y, v0.z, v0.w}, (out0 + koff) + lane);
                            }
                            c0[k] = v0;
                            p0 = fmaf(v0.x, v0.x, p0);
                            p0 = fmaf(v0.y, v0.y, p0);
                            p0 = fmaf(v0.z, v0.z, p0);
                            p0 = fmaf(v0.w, v0.w, p0);

                            if (has_r1)
                            {
                                float4 v1;
                                if constexpr (kUseNtRes)
                                {
                                    const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res1 + koff) + lane);
                                    v1 = make_float4(rv[0], rv[1], rv[2], rv[3]);
                                }
                                else
                                {
                                    v1 = (res1 + koff)[lane];
                                }
                                if (inv.has_previous_write)
                                {
                                    const float4 bv = (blk1 + koff)[lane];
                                    v1 = make_float4(
                                        qwen4exp::branch_norm_native::residualValue(v1.x, g1, bv.x),
                                        qwen4exp::branch_norm_native::residualValue(v1.y, g1, bv.y),
                                        qwen4exp::branch_norm_native::residualValue(v1.z, g1, bv.z),
                                        qwen4exp::branch_norm_native::residualValue(v1.w, g1, bv.w));
                                    __builtin_nontemporal_store(f32x4{v1.x, v1.y, v1.z, v1.w}, (out1 + koff) + lane);
                                }
                                c1[k] = v1;
                                p1 = fmaf(v1.x, v1.x, p1);
                                p1 = fmaf(v1.y, v1.y, p1);
                                p1 = fmaf(v1.z, v1.z, p1);
                                p1 = fmaf(v1.w, v1.w, p1);
                            }
                        }
                    }
                }
                // Parallel 0-ULP WaveOwnsBothRoots reduction for BOTH rows in 2 LDS-only barriers (zero vmcnt drain!)
                smem.norm.sums0[lane] = p0;
                smem.norm.sums1[lane] = p1;
#if defined(__GFX9__)
                __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                if (lane < 64u)
                {
                    const float left = __fadd_rn(smem.norm.sums0[lane], smem.norm.sums0[lane + 128u]);
                    const float right = __fadd_rn(smem.norm.sums0[lane + 64u], smem.norm.sums0[lane + 192u]);
                    float sum = __fadd_rn(left, right);
                    #pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                    {
                        const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                        if (lane < stride) sum = __fadd_rn(sum, partner);
                    }
                    if (lane == 0u) smem.norm.sums0[0] = sum;
                }
                else if (lane < 128u && has_r1)
                {
                    const unsigned l = lane - 64u;
                    const float left = __fadd_rn(smem.norm.sums1[l], smem.norm.sums1[l + 128u]);
                    const float right = __fadd_rn(smem.norm.sums1[l + 64u], smem.norm.sums1[l + 192u]);
                    float sum = __fadd_rn(left, right);
                    #pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                    {
                        const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                        if (l < stride) sum = __fadd_rn(sum, partner);
                    }
                    if (l == 0u) smem.norm.sums1[0] = sum;
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                const float ir0 = qwen4exp::branch_norm_native::normalizationInverse(smem.norm.sums0[0], H, inv.hc_eps);
                const float ir1 = has_r1
                    ? qwen4exp::branch_norm_native::normalizationInverse(smem.norm.sums1[0], H, inv.hc_eps)
                    : 0.0f;
#else
                const float sq0 = qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    p0, smem.norm.sums0, lane, true);
                const float ir0 = qwen4exp::branch_norm_native::normalizationInverse(sq0, H, inv.hc_eps);
                float ir1 = 0.0f;
                if (has_r1)
                {
                    const float sq1 = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        p1, smem.norm.sums1, lane, true);
                    ir1 = qwen4exp::branch_norm_native::normalizationInverse(sq1, H, inv.hc_eps);
                }
                __syncthreads();
#endif
                if (lane == 0u)
                {
                    inv_rms_out[t0] = ir0;
                    if (has_r1) inv_rms_out[t0 + 4] = ir1;
                }

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                {
                    const auto *gain4 = reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(branch) * uH);
                    const std::size_t q8_b0 = ShortChunk ? b0 : (static_cast<std::size_t>(r0) * q8_row_stride + static_cast<std::size_t>(branch) * uH);
                    auto *code0 = reinterpret_cast<std::uint32_t *>(norm_q8 + q8_b0);
                    auto *code1 = ShortChunk ? (code0 + vh4) : (code0 + (q8_row_stride >> 2));
                    float *sc0 = norm_scales + (q8_b0 >> 5);
                    float *sc1 = ShortChunk ? (sc0 + (vh4 >> 3)) : (sc0 + (q8_row_stride >> 5));
                    const auto *w_b = w_inj4 + static_cast<std::size_t>(branch) * vh;

                    #pragma unroll
                    for (unsigned k = 0u; k < 3u; ++k)
                    {
                        const unsigned koff = k * kThreads;
                        if (lane + koff < vh)
                        {
                            const float4 g = (gain4 + koff)[lane];
                            const float4 q0 = c0[k];
                            const float4 n0 = make_float4(
                                qwen4exp::branch_norm_native::normalizedElement(q0.x, ir0, g.x),
                                qwen4exp::branch_norm_native::normalizedElement(q0.y, ir0, g.y),
                                qwen4exp::branch_norm_native::normalizedElement(q0.z, ir0, g.z),
                                qwen4exp::branch_norm_native::normalizedElement(q0.w, ir0, g.w));
                            if constexpr (!SkipNormStore)
                            {
                                if (!skip_norm_fp32_store)
                                    __builtin_nontemporal_store(f32x4{n0.x, n0.y, n0.z, n0.w},
                                        (reinterpret_cast<f32x4 *>(inv.normalized_out + b0) + koff) + lane);
                            }
                            quantizeFloat4Group8(n0, code0 + koff, sc0 + (koff >> 3), lane, lane >> 3);

                            float4 n1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (has_r1)
                            {
                                const float4 q1 = c1[k];
                                n1 = make_float4(
                                    qwen4exp::branch_norm_native::normalizedElement(q1.x, ir1, g.x),
                                    qwen4exp::branch_norm_native::normalizedElement(q1.y, ir1, g.y),
                                    qwen4exp::branch_norm_native::normalizedElement(q1.z, ir1, g.z),
                                    qwen4exp::branch_norm_native::normalizedElement(q1.w, ir1, g.w));
                                if constexpr (!SkipNormStore)
                                {
                                    if (!skip_norm_fp32_store)
                                        __builtin_nontemporal_store(f32x4{n1.x, n1.y, n1.z, n1.w},
                                            (reinterpret_cast<f32x4 *>(inv.normalized_out + b0) + vh4 + koff) + lane);
                                }
                                quantizeFloat4Group8(n1, code1 + koff, sc1 + (koff >> 3), lane, lane >> 3);
                            }
                            if (do_inj_fp32)
                            {
                                const auto *wk = w_b + koff;
                                const float4 w0 = (wk + 0u * vh4)[lane];
                                const float4 w1 = (wk + 1u * vh4)[lane];
                                const float4 w2 = (wk + 2u * vh4)[lane];
                                const float4 w3 = (wk + 3u * vh4)[lane];
                                a0 = fmaf(n0.x, w0.x, fmaf(n0.y, w0.y, fmaf(n0.z, w0.z, fmaf(n0.w, w0.w, a0))));
                                a1 = fmaf(n0.x, w1.x, fmaf(n0.y, w1.y, fmaf(n0.z, w1.z, fmaf(n0.w, w1.w, a1))));
                                a2 = fmaf(n0.x, w2.x, fmaf(n0.y, w2.y, fmaf(n0.z, w2.z, fmaf(n0.w, w2.w, a2))));
                                a3 = fmaf(n0.x, w3.x, fmaf(n0.y, w3.y, fmaf(n0.z, w3.z, fmaf(n0.w, w3.w, a3))));
                                if (has_r1)
                                {
                                    d0 = fmaf(n1.x, w0.x, fmaf(n1.y, w0.y, fmaf(n1.z, w0.z, fmaf(n1.w, w0.w, d0))));
                                    d1 = fmaf(n1.x, w1.x, fmaf(n1.y, w1.y, fmaf(n1.z, w1.z, fmaf(n1.w, w1.w, d1))));
                                    d2 = fmaf(n1.x, w2.x, fmaf(n1.y, w2.y, fmaf(n1.z, w2.z, fmaf(n1.w, w2.w, d2))));
                                    d3 = fmaf(n1.x, w3.x, fmaf(n1.y, w3.y, fmaf(n1.z, w3.z, fmaf(n1.w, w3.w, d3))));
                                }
                            }
                        }
                    }
                }
                if (do_inj_fp32)
                {
                    const unsigned elane = static_cast<unsigned>(freshTid());
                    const unsigned sg = elane >> 5;
                    auto redSg = [&](float v, int j) __attribute__((always_inline)) {
                        v += shflXor32(v, 16); v += shflXor32(v, 8);
                        v += shflXor32(v, 4);  v += shflXor32(v, 2); v += shflXor32(v, 1);
                        if ((elane & 31u) == 0u) smem.norm.inj[j][sg] = v;
                    };
                    redSg(a0, 0); redSg(a1, 1); redSg(a2, 2); redSg(a3, 3);
                    if (has_r1) { redSg(d0, 4); redSg(d1, 5); redSg(d2, 6); redSg(d3, 7); }
#if defined(__GFX9__)
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
                    __syncthreads();
#endif
                    if (elane < (has_r1 ? 8u : 4u))
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm.inj[elane][s];
                        const int dst_t = (elane < 4u) ? t0 : (t0 + 4);
                        inj_partials[static_cast<std::size_t>(dst_t) * 4u + (elane & 3u)] = t;
                    }
#if defined(__GFX9__)
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
                    __syncthreads();
#endif
                }
                else
                {
#if defined(__GFX9__)
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
                    __syncthreads();
#endif
                }
            }
            return;
        }

        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int row = task >> 2;
            const unsigned branch = static_cast<unsigned>(task & 3);
            const std::size_t base = static_cast<std::size_t>(task) * uH;
            const float gate = inv.has_previous_write
                ? qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[task])
                : 0.0f;

            if (fast_reg)
            {
                const auto *res4 = reinterpret_cast<const float4 *>(
                    (inv.has_previous_write ? inv.prev_write_residual : inv.trunk_out) + base);
                const auto *blk4 = inv.has_previous_write
                    ? reinterpret_cast<const float4 *>(inv.prev_write_block + static_cast<std::size_t>(row) * uH)
                    : nullptr;
                auto *out4 = reinterpret_cast<float4 *>(inv.trunk_out + base);

                float4 cache[3];
                float partial = 0.0f;
                #pragma unroll
                for (unsigned k = 0u; k < 3u; ++k)
                {
                    const unsigned i = lane + k * kThreads;
                    if (i < vh)
                    {
                        float4 v = res4[i];
                        if (inv.has_previous_write)
                        {
                            const float4 bv = blk4[i];
                            v = make_float4(
                                qwen4exp::branch_norm_native::residualValue(v.x, gate, bv.x),
                                qwen4exp::branch_norm_native::residualValue(v.y, gate, bv.y),
                                qwen4exp::branch_norm_native::residualValue(v.z, gate, bv.z),
                                qwen4exp::branch_norm_native::residualValue(v.w, gate, bv.w));
                            __builtin_nontemporal_store(f32x4{v.x, v.y, v.z, v.w}, reinterpret_cast<f32x4 *>(&out4[i]));
                        }
                        cache[k] = v;
                        partial = fmaf(v.x, v.x, partial);
                        partial = fmaf(v.y, v.y, partial);
                        partial = fmaf(v.z, v.z, partial);
                        partial = fmaf(v.w, v.w, partial);
                    }
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, smem.norm.sums0, lane, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, H, inv.hc_eps);
                if (lane == 0u) inv_rms_out[task] = inv_rms;

                const auto *gain4 = reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(branch) * uH);
                auto *norm4 = reinterpret_cast<float4 *>(inv.normalized_out + base);
                const std::size_t q8_base = ShortChunk ? base : (static_cast<std::size_t>(row) * q8_row_stride + static_cast<std::size_t>(branch) * uH);
                auto *code4 = reinterpret_cast<std::uint32_t *>(norm_q8 + q8_base);
                float *sc_out = norm_scales + (q8_base >> 5);
                const auto *w_inj4 = reinterpret_cast<const float4 *>(w_inj);
                const std::size_t wv_off = static_cast<std::size_t>(branch) * vh;
                float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

                #pragma unroll
                for (unsigned k = 0u; k < 3u; ++k)
                {
                    const unsigned i = lane + k * kThreads;
                    if (i < vh)
                    {
                        const float4 p = cache[k], g = gain4[i];
                        const float4 nv = make_float4(
                            qwen4exp::branch_norm_native::normalizedElement(p.x, inv_rms, g.x),
                            qwen4exp::branch_norm_native::normalizedElement(p.y, inv_rms, g.y),
                            qwen4exp::branch_norm_native::normalizedElement(p.z, inv_rms, g.z),
                            qwen4exp::branch_norm_native::normalizedElement(p.w, inv_rms, g.w));
                        if (!skip_norm_fp32_store)
                            __builtin_nontemporal_store(f32x4{nv.x, nv.y, nv.z, nv.w}, reinterpret_cast<f32x4 *>(&norm4[i]));
                        quantizeFloat4Group8(nv, code4, sc_out, i, i >> 3);
                        if (do_inj_fp32)
                        {
                            const float4 w0 = w_inj4[0u * vh4 + wv_off + i];
                            const float4 w1 = w_inj4[1u * vh4 + wv_off + i];
                            const float4 w2 = w_inj4[2u * vh4 + wv_off + i];
                            const float4 w3 = w_inj4[3u * vh4 + wv_off + i];
                            inj0 = fmaf(nv.x, w0.x, fmaf(nv.y, w0.y, fmaf(nv.z, w0.z, fmaf(nv.w, w0.w, inj0))));
                            inj1 = fmaf(nv.x, w1.x, fmaf(nv.y, w1.y, fmaf(nv.z, w1.z, fmaf(nv.w, w1.w, inj1))));
                            inj2 = fmaf(nv.x, w2.x, fmaf(nv.y, w2.y, fmaf(nv.z, w2.z, fmaf(nv.w, w2.w, inj2))));
                            inj3 = fmaf(nv.x, w3.x, fmaf(nv.y, w3.y, fmaf(nv.z, w3.z, fmaf(nv.w, w3.w, inj3))));
                        }
                    }
                }
                if (do_inj_fp32)
                {
                    const unsigned sg = lane >> 5;
                    auto reduceInj = [&](float v, int j) __attribute__((always_inline)) {
                        v += shflXor32(v, 16); v += shflXor32(v, 8);
                        v += shflXor32(v, 4);  v += shflXor32(v, 2); v += shflXor32(v, 1);
                        if ((lane & 31u) == 0u) smem.norm.inj[j][sg] = v;
                    };
                    reduceInj(inj0, 0); reduceInj(inj1, 1); reduceInj(inj2, 2); reduceInj(inj3, 3);
                    __syncthreads();
                    if (lane < 4u)
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm.inj[lane][s];
                        inj_partials[static_cast<std::size_t>(task) * 4u + lane] = t;
                    }
                    __syncthreads();
                }
            }
            else
            {
                // General fallback for arbitrary H > 3072
                const float *blk_row = inv.has_previous_write
                    ? (inv.prev_write_block + static_cast<std::size_t>(row) * uH) : nullptr;
                float sum_sq = 0.0f;
                for (unsigned c = lane; c < uH; c += kThreads)
                {
                    float v = inv.has_previous_write
                        ? qwen4exp::branch_norm_native::residualValue(inv.prev_write_residual[base + c], gate, blk_row[c])
                        : inv.trunk_out[base + c];
                    if (inv.has_previous_write) inv.trunk_out[base + c] = v;
                    sum_sq = fmaf(v, v, sum_sq);
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sum_sq, smem.norm.sums0, lane, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, H, inv.hc_eps);
                if (lane == 0u) inv_rms_out[task] = inv_rms;
                const float *gain_b = inv.norm_gain + static_cast<std::size_t>(branch) * uH;
                float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
                const std::size_t q8_base = ShortChunk ? base : (static_cast<std::size_t>(row) * q8_row_stride + static_cast<std::size_t>(branch) * uH);
                for (unsigned c = lane; c < uH; c += kThreads)
                {
                    const float nv = qwen4exp::branch_norm_native::normalizedElement(inv.trunk_out[base + c], inv_rms, gain_b[c]);
                    if (!skip_norm_fp32_store) inv.normalized_out[base + c] = nv;
                    quantizeSubgroup32(nv, norm_q8, norm_scales, q8_base + c, (q8_base + c) >> 5);
                    if (do_inj_fp32)
                    {
                        const std::size_t ch4 = static_cast<std::size_t>(branch) * uH + c;
                        inj0 = fmaf(nv, w_inj[0u * k4 + ch4], inj0);
                        inj1 = fmaf(nv, w_inj[1u * k4 + ch4], inj1);
                        inj2 = fmaf(nv, w_inj[2u * k4 + ch4], inj2);
                        inj3 = fmaf(nv, w_inj[3u * k4 + ch4], inj3);
                    }
                }
                if (do_inj_fp32)
                {
                    const unsigned sg = lane >> 5;
                    auto reduceInj = [&](float v, int j) __attribute__((always_inline)) {
                        v += shflXor32(v, 16); v += shflXor32(v, 8);
                        v += shflXor32(v, 4);  v += shflXor32(v, 2); v += shflXor32(v, 1);
                        if ((lane & 31u) == 0u) smem.norm.inj[j][sg] = v;
                    };
                    reduceInj(inj0, 0); reduceInj(inj1, 1); reduceInj(inj2, 2); reduceInj(inj3, 3);
                    __syncthreads();
                    if (lane < 4u)
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm.inj[lane][s];
                        inj_partials[static_cast<std::size_t>(task) * 4u + lane] = t;
                    }
                    __syncthreads();
                }
            }
        }
    }

    /** @brief Reduce 4 branch injection partials -> injection_out (runs after Phase 1 sync, zero extra barrier!). */
    __device__ __forceinline__ void phase1bReduceInject(
        const PrefillGDNInvocation &inv,
        const float *__restrict__ inj_partials,
        int live_rows)
    {
        if (inv.injection.encoding != WeightEncoding::FP32 || !inv.injection_out)
            return;
        const int total_elems = live_rows * 4;
        const int total_ctas = (total_elems + kThreads - 1) / kThreads;
        const int tid = static_cast<int>(threadIdx.x);
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int idx = c * kThreads + tid;
            if (idx >= total_elems) continue;
            const int row = idx >> 2;
            const int j = idx & 3;
            const std::size_t rb = static_cast<std::size_t>(row) * 16u + static_cast<std::size_t>(j);
            inv.injection_out[idx] =
                (inj_partials[rb + 0u] + inj_partials[rb + 4u]) +
                (inj_partials[rb + 8u] + inj_partials[rb + 12u]);
        }
    }

    // =========================================================================
    // Phase 2b: Split-K Reduce + /4-SiLU + Two-Term Q8 Publication (HC Down)
    // =========================================================================
    __device__ __forceinline__ void phase2bDownReducePublish(
        const PrefillGDNInvocation &inv,
        const float *__restrict__ down_partials,
        int live_rows, int sk,
        int8_t *__restrict__ p_out, float *__restrict__ ps_out,
        int8_t *__restrict__ r_out, float *__restrict__ rs_out)
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int R = __builtin_amdgcn_readfirstlane(inv.low_rank);
        const int blocks_per_row = R >> 5; // 10 for R=320
        const int total_blocks = live_rows * blocks_per_row;
        const int sg = tid >> 5;   // 0..7 (8 blocks of 32 per CTA!)
        const int lane = tid & 31; // 0..31
        const int total_ctas = (total_blocks + 7) / 8;
        const std::size_t plane_stride = static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(R);

        #pragma unroll 1
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int blk_idx = c * 8 + sg;
            if (blk_idx >= total_blocks) continue;
            const int row = (__builtin_expect(blocks_per_row == 10, 1))
                ? static_cast<int>(static_cast<std::uint32_t>(blk_idx) / 10u)
                : (blk_idx / blocks_per_row);
            const int b = blk_idx - row * blocks_per_row;
            const int col = b * 32 + lane;
            const std::uint64_t off = static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(R) + static_cast<std::uint64_t>(col);
            float sum = 0.0f;
            if (__builtin_expect(sk == 6, 1))
            {
                const float p0 = down_partials[off + 0u * plane_stride];
                const float p1 = down_partials[off + 1u * plane_stride];
                const float p2 = down_partials[off + 2u * plane_stride];
                const float p3 = down_partials[off + 3u * plane_stride];
                const float p4 = down_partials[off + 4u * plane_stride];
                const float p5 = down_partials[off + 5u * plane_stride];
                sum = ((((p0 + p1) + p2) + p3) + p4) + p5;
            }
            else
            {
                for (int s = 0; s < sk; ++s)
                    sum += down_partials[off + static_cast<std::size_t>(s) * plane_stride];
            }
            if (inv.raw_down_out && inv.raw_down_out != inv.activated_down_out)
                inv.raw_down_out[off] = sum;

            const float scaled = sum * 0.25f;
            const float value = scaled * (1.0f / (1.0f + expf(-scaled)));
            if (inv.activated_down_out)
                inv.activated_down_out[off] = value;
            if (!isfinite(value)) __builtin_trap();

            float maximum = fabsf(value);
            maximum = fmaxf(maximum, fastXorF32<16>(maximum));
            maximum = fmaxf(maximum, fastXorF32<8>(maximum));
            maximum = fmaxf(maximum, fastXorF32<4>(maximum));
            maximum = fmaxf(maximum, fastXorF32<2>(maximum));
            maximum = fmaxf(maximum, fastXorF32<1>(maximum));
            const float stored = hc_down_publication::NativePositiveHalfScalePublication{}(maximum);
            const int primary = hc_down_publication::quantize(value, stored);
            {
                const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(static_cast<signed char>(primary)));
                const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
                const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                const std::uint32_t b2 = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                if ((lane & 3) == 0)
                    *reinterpret_cast<std::uint32_t *>(p_out + off) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            const float residual = device_fp32_contract::add(
                value, -device_fp32_contract::multiply(stored, static_cast<float>(primary)));
            if (!isfinite(residual)) __builtin_trap();
            float residualMaximum = fabsf(residual);
            residualMaximum = fmaxf(residualMaximum, fastXorF32<16>(residualMaximum));
            residualMaximum = fmaxf(residualMaximum, fastXorF32<8>(residualMaximum));
            residualMaximum = fmaxf(residualMaximum, fastXorF32<4>(residualMaximum));
            residualMaximum = fmaxf(residualMaximum, fastXorF32<2>(residualMaximum));
            residualMaximum = fmaxf(residualMaximum, fastXorF32<1>(residualMaximum));
            const float residualScale = hc_down_publication::NativePositiveHalfScalePublication{}(residualMaximum);
            const int res_q = hc_down_publication::quantize(residual, residualScale);
            {
                const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(static_cast<signed char>(res_q)));
                const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
                const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                const std::uint32_t b2 = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                if ((lane & 3) == 0)
                    *reinterpret_cast<std::uint32_t *>(r_out + off) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            if (lane == 0)
            {
                ps_out[off >> 5] = stored;
                rs_out[off >> 5] = residualScale;
            }
        }
    }

    // =========================================================================
    // Phase 3: Fused HC Up (Two-Term Q8) + ResidualRead + SingleQ8(mixed)
    // Eliminates 20.97MB normalized_out write + 41.94MB read_logits_out R+W + P3b barrier!
    // =========================================================================
    template <bool GeneralCodebooks, bool ShortChunk>
    __device__ __forceinline__ bool phase3FusedHCUpReadQ8(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        GDNDecoder &decoder,
        int live_rows,
        const int8_t *__restrict__ pBase, const float *__restrict__ pScBase,
        const int8_t *__restrict__ rBase, const float *__restrict__ rScBase,
        const float *__restrict__ inv_rms_buf,
        int8_t *__restrict__ mixed_q8,
        float *__restrict__ mixed_scales,
        unsigned mixed_pad_bytes = 0u)
    {
        const int H = inv.hidden;
        const std::size_t q8_mixed_stride = ShortChunk
            ? static_cast<std::size_t>(H)
            : (static_cast<std::size_t>(H) + static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(mixed_pad_bytes))));
        const int N4 = H * 4;
        const int bpr = inv.low_rank >> 5;
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL
        if constexpr (GeneralCodebooks)
        {
            if (inv.hc_up.quantised.codebook_id != 19 || (H & 63) != 0)
            {
                prefill_universal::phaseUniversalHCUp32x64(
                    &smem, decoder, pBase, pScBase, rBase, rScBase,
                    inv.hc_up.quantised, inv.read_logits_out, live_rows, N4, bpr);
                return false;
            }
        }
#else
        (void)decoder;
#endif

#if !defined(LLAMINAR_PREFILL_GDN_ENABLE_Q6K) || !LLAMINAR_PREFILL_GDN_ENABLE_Q6K
        // ShortChunk fast path (Q8Only unrolled 4-branch): 240 tiles on M=83, 10 barriers vs 20, zero sMix LDS!
        // Q6Fast / General skip rolled 1-branch hc_up4 and use unified 2-branch 32x64 (faster & smaller codegen).
        if constexpr (ShortChunk)
        {
            constexpr int Rows = 32, Cols = 32, Words = 8;
            const unsigned uH = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(H));
            const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N4));
            const unsigned uBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(bpr));
            const unsigned uLive = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(live_rows));
            const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uLive + Rows - 1u) >> 5);
            const unsigned colTilesH = __builtin_amdgcn_readfirstlane(uH >> 5);
            const unsigned totalTiles = __builtin_amdgcn_readfirstlane(rowTiles * colTilesH);

            #pragma unroll 1
            for (unsigned tile = blockIdx.x; tile < totalTiles; tile += gridDim.x)
            {
                const unsigned rowBase = __builtin_amdgcn_readfirstlane((tile % rowTiles) * Rows);
                const unsigned colBaseH = __builtin_amdgcn_readfirstlane((tile / rowTiles) * Cols);
                const bool mFull = (rowBase + Rows <= uLive);

                uint4 d0{}, d1{};
                unsigned sc_raw = 0u;
                auto issue = [&](unsigned blk) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        const int mi = t & 31;
                        const bool isR = (t >= 32);
                        const unsigned gm = rowBase + static_cast<unsigned>(mi);
                        if (mFull || gm < uLive)
                        {
                            const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                            const std::uint32_t aoff = ab * 32u;
                            const auto *ap = isR ? rBase : pBase;
                            d0 = loadSAddrU4(ap, aoff);
                            d1 = loadSAddrU4(ap, aoff + 16u);
                            sc_raw = loadSAddrU32(isR ? rScBase : pScBase, ab * 4u);
                        }
                        else
                        {
                            d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                        }
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, br = lw >> 5, ni = lw & 31;
                        const std::uint32_t wb = static_cast<std::uint32_t>(blk) * static_cast<std::uint32_t>(nCols) +
                            (static_cast<std::uint32_t>(br) * static_cast<std::uint32_t>(uH) + static_cast<std::uint32_t>(colBaseH) + static_cast<std::uint32_t>(ni));
                        const std::uint32_t woff = wb * 32u;
                        const auto *wp = readfirstlanePtr(inv.hc_up.quantised.payload);
                        d0 = loadSAddrU4(wp, woff);
                        d1 = loadSAddrU4(wp, woff + 16u);
                        sc_raw = loadSAddrU16(readfirstlanePtr(inv.hc_up.quantised.scales), wb * 2u);
                    }
                };
                auto stage = [&](int buf) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        const int mi = t & 31;
                        const int isR = (t >= 32) ? 2 : 0;
                        const int dw_idx = ((mi >> 1) << 2) + isR + (mi & 1);
                        auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up4.sPR[buf]);
                        auto *dstS = reinterpret_cast<float *>(smem.hc_up4.sPRS[buf]);
                        dst[0][dw_idx] = static_cast<int32_t>(d0.x);
                        dst[1][dw_idx] = static_cast<int32_t>(d0.y);
                        dst[2][dw_idx] = static_cast<int32_t>(d0.z);
                        dst[3][dw_idx] = static_cast<int32_t>(d0.w);
                        dst[4][dw_idx] = static_cast<int32_t>(d1.x);
                        dst[5][dw_idx] = static_cast<int32_t>(d1.y);
                        dst[6][dw_idx] = static_cast<int32_t>(d1.z);
                        dst[7][dw_idx] = static_cast<int32_t>(d1.w);
                        dstS[dw_idx] = __uint_as_float(sc_raw);
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, br = lw >> 5, ni = lw & 31;
                        auto *dst = reinterpret_cast<int32_t (*)[32]>(smem.hc_up4.sW[buf][br]);
                        auto *dstS = reinterpret_cast<uint16_t *>(smem.hc_up4.sWS[buf][br]);
                        dst[0][ni] = static_cast<int32_t>(d0.x);
                        dst[1][ni] = static_cast<int32_t>(d0.y);
                        dst[2][ni] = static_cast<int32_t>(d0.z);
                        dst[3][ni] = static_cast<int32_t>(d0.w);
                        dst[4][ni] = static_cast<int32_t>(d1.x);
                        dst[5][ni] = static_cast<int32_t>(d1.y);
                        dst[6][ni] = static_cast<int32_t>(d1.z);
                        dst[7][ni] = static_cast<int32_t>(d1.w);
                        dstS[ni] = static_cast<uint16_t>(sc_raw);
                    }
                };

                float sum[4][2][2]{};
                if (uBpr > 0u)
                {
                    issue(0u);
                    stage(0);
                    __syncthreads();
                }
                int cur = 0;

                #pragma unroll 1
                for (unsigned blk = 0u; blk < uBpr; ++blk)
                {
                    if (blk + 1u < uBpr) issue(blk + 1u);
                    {
                        const int ctid = freshTid();
                        const int localRow2 = ctid >> 4;
                        const int localCol2 = ctid & 15;
                        const float4 prs4 = smem.hc_up4.sPRS[cur][localRow2];
                        const float pf[2] = {prs4.x, prs4.y};
                        const float rf[2] = {prs4.z, prs4.w};
#if (defined(LLAMINAR_PREFILL_GDN_ENABLE_Q6K) && LLAMINAR_PREFILL_GDN_ENABLE_Q6K) || \
    (defined(LLAMINAR_PREFILL_GDN_ENABLE_Q45K) && LLAMINAR_PREFILL_GDN_ENABLE_Q45K)
                        // Process 1 branch at a time (rolled) in Q6K/Q5K/Q4K shards -> 0B spills at 3 CTAs/CU!
                        #pragma unroll 1
                        for (int bp = 0; bp < 4; ++bp)
                        {
                            int dp[2][2]{}, dr[2][2]{};
                            #pragma unroll 4
                            for (int word = 0; word < Words; ++word)
                            {
                                const int4 prv = smem.hc_up4.sPR[cur][word][localRow2];
                                const int2 w0 = smem.hc_up4.sW[cur][bp][word][localCol2];
                                const int pa[2] = {prv.x, prv.y};
                                const int ra[2] = {prv.z, prv.w};
                                const int w0a[2] = {w0.x, w0.y};
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        dp[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], dp[r][c]);
                                        dr[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], dr[r][c]);
                                    }
                            }
                            const float2 wf0 = __half22float2(__builtin_bit_cast(half2, smem.hc_up4.sWS[cur][bp][localCol2]));
                            const float w0f[2] = {wf0.x, wf0.y};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 2; ++c)
                                {
                                    sum[bp][r][c] = fmaf(w0f[c], fmaf(pf[r], static_cast<float>(dp[r][c]), rf[r] * static_cast<float>(dr[r][c])), sum[bp][r][c]);
                                }
                        }
#else
                        // Process 2 branches at a time (2x fewer sPR ds_read_b128 loads in Q8Only shard!)
                        #pragma unroll
                        for (int bp = 0; bp < 4; bp += 2)
                        {
                            int dp0[2][2]{}, dr0[2][2]{}, dp1[2][2]{}, dr1[2][2]{};
                            #pragma unroll 4
                            for (int word = 0; word < Words; ++word)
                            {
                                const int4 prv = smem.hc_up4.sPR[cur][word][localRow2];
                                const int2 w0 = smem.hc_up4.sW[cur][bp][word][localCol2];
                                const int2 w1 = smem.hc_up4.sW[cur][bp + 1][word][localCol2];
                                const int pa[2] = {prv.x, prv.y};
                                const int ra[2] = {prv.z, prv.w};
                                const int w0a[2] = {w0.x, w0.y};
                                const int w1a[2] = {w1.x, w1.y};
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        dp0[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], dp0[r][c]);
                                        dr0[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], dr0[r][c]);
                                        dp1[r][c] = rocm_integer_contract::signedDot4(pa[r], w1a[c], dp1[r][c]);
                                        dr1[r][c] = rocm_integer_contract::signedDot4(ra[r], w1a[c], dr1[r][c]);
                                    }
                            }
                            const float2 wf0 = __half22float2(__builtin_bit_cast(half2, smem.hc_up4.sWS[cur][bp][localCol2]));
                            const float2 wf1 = __half22float2(__builtin_bit_cast(half2, smem.hc_up4.sWS[cur][bp + 1][localCol2]));
                            const float w0f[2] = {wf0.x, wf0.y};
                            const float w1f[2] = {wf1.x, wf1.y};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 2; ++c)
                                {
                                    sum[bp][r][c] = fmaf(w0f[c], fmaf(pf[r], static_cast<float>(dp0[r][c]), rf[r] * static_cast<float>(dr0[r][c])), sum[bp][r][c]);
                                    sum[bp + 1][r][c] = fmaf(w1f[c], fmaf(pf[r], static_cast<float>(dp1[r][c]), rf[r] * static_cast<float>(dr1[r][c])), sum[bp + 1][r][c]);
                                }
                        }
#endif
                    }
                    if (blk + 1u < uBpr) { cur ^= 1; stage(cur); __syncthreads(); }
                }

                // Inline 4-branch ResidualRead + SingleQ8(mixed) in exact 0->1->2->3 order (zero sMix LDS!)
                {
                    const int etid = freshTid();
                    const int localRow = (etid >> 4) * 2;
                    const int localCol = (etid & 15) * 2;
                    const unsigned gc_h = colBaseH + static_cast<unsigned>(localCol);
                    const float2 gv0 = *reinterpret_cast<const float2 *>(inv.norm_gain + static_cast<std::size_t>(0) * uH + gc_h);
                    const float2 gv1 = *reinterpret_cast<const float2 *>(inv.norm_gain + static_cast<std::size_t>(1) * uH + gc_h);
                    const float2 gv2 = *reinterpret_cast<const float2 *>(inv.norm_gain + static_cast<std::size_t>(2) * uH + gc_h);
                    const float2 gv3 = *reinterpret_cast<const float2 *>(inv.norm_gain + static_cast<std::size_t>(3) * uH + gc_h);
                    const std::size_t q_i2 = static_cast<std::size_t>(gc_h >> 1);
                    const std::size_t q_blk = static_cast<std::size_t>(gc_h >> 5);
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                        if (mFull || gr < uLive)
                        {
                            const std::size_t bt0 = static_cast<std::size_t>(gr) * 4u;
                            float2 acc = make_float2(0.0f, 0.0f);
                            auto addBr = [&](unsigned br, const float2 &gv, float s0, float s1) __attribute__((always_inline)) {
                                const float2 tv = *reinterpret_cast<const float2 *>(inv.trunk_out + (bt0 + br) * uH + gc_h);
                                const float ir = inv_rms_buf[bt0 + br];
                                acc.x = appendReadBranch0ULP(acc.x, s0, qwen4exp::branch_norm_native::normalizedElement(tv.x, ir, gv.x));
                                acc.y = appendReadBranch0ULP(acc.y, s1, qwen4exp::branch_norm_native::normalizedElement(tv.y, ir, gv.y));
                            };
                            addBr(0u, gv0, sum[0][r][0], sum[0][r][1]);
                            addBr(1u, gv1, sum[1][r][0], sum[1][r][1]);
                            addBr(2u, gv2, sum[2][r][0], sum[2][r][1]);
                            addBr(3u, gv3, sum[3][r][0], sum[3][r][1]);
                            const float2 mv = make_float2(acc.x * 0.25f, acc.y * 0.25f);
                            const std::size_t out_base = static_cast<std::size_t>(gr) * uH;
                            const std::size_t q8_base = static_cast<std::size_t>(gr) * q8_mixed_stride;
                            *reinterpret_cast<float2 *>(inv.mixed_out + out_base + gc_h) = mv;
                            quantizeFloat2Group16(mv, reinterpret_cast<std::uint16_t *>(mixed_q8 + q8_base),
                                mixed_scales + (q8_base >> 5), q_i2, q_blk);
                        }
                    }
                }
                __syncthreads();
            }
            return true;
        }
#endif

        // Fast Q8_0 32x64 2-branch fused HC_Up + ResidualRead + Q8_0 (0B spills, 0-ULP exact!)
        constexpr int Rows = 32, Cols = 64, Words = 8;
        const unsigned uH = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(H));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N4));
        const unsigned uBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(bpr));
        const unsigned uLive = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(live_rows));
        const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uLive + Rows - 1u) >> 5);
        const unsigned colTilesH = __builtin_amdgcn_readfirstlane(uH >> 6);
        const unsigned totalTiles = __builtin_amdgcn_readfirstlane(rowTiles * colTilesH);

        #pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < totalTiles; tile += gridDim.x)
        {
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((tile % rowTiles) * Rows);
            const unsigned colBaseH = __builtin_amdgcn_readfirstlane((tile / rowTiles) * Cols);
            const bool mFull = (rowBase + Rows <= uLive);

            #pragma unroll 1
            for (unsigned bp_br = 0u; bp_br < 4u; bp_br += 2u)
            {
                const unsigned cb0 = __builtin_amdgcn_readfirstlane(bp_br * uH + colBaseH);
                const unsigned cb1 = __builtin_amdgcn_readfirstlane((bp_br + 1u) * uH + colBaseH);
                uint4 d0{}, d1{};
                unsigned sc_raw = 0u;
                auto issue = [&](unsigned blk) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        const int mi = t & 31;
                        const bool isR = (t >= 32);
                        const unsigned gm = rowBase + static_cast<unsigned>(mi);
                        if (mFull || gm < uLive)
                        {
                            const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                            const std::uint32_t pr_delta = static_cast<std::uint32_t>(
                                __builtin_amdgcn_readfirstlane(static_cast<int>(inv.scratch_off[kOffDownR] - inv.scratch_off[kOffDownP])));
                            const std::uint32_t prs_delta = static_cast<std::uint32_t>(
                                __builtin_amdgcn_readfirstlane(static_cast<int>(inv.scratch_off[kOffDownRs] - inv.scratch_off[kOffDownPs])));
                            const std::uint32_t aoff = ab * 32u + (isR ? pr_delta : 0u);
                            const std::uint32_t soff = ab * 4u + (isR ? prs_delta : 0u);
                            const auto *pb = readfirstlanePtr(pBase);
                            const auto *psb = readfirstlanePtr(pScBase);
                            d0 = loadSAddrU4(pb, aoff);
                            d1 = loadSAddrU4(pb, aoff + 16u);
                            sc_raw = loadSAddrU32(psb, soff);
                        }
                        else
                        {
                            d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                        }
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, bi = lw >> 6, ni = lw & 63;
                        const std::uint32_t w_blk = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(blk)) * static_cast<std::uint32_t>(nCols);
                        const std::uint32_t wb = w_blk + static_cast<std::uint32_t>((bi ? cb1 : cb0) + static_cast<unsigned>(ni));
                        const std::uint32_t woff = wb * 32u;
                        const auto *wp = readfirstlanePtr(inv.hc_up.quantised.payload);
                        d0 = loadSAddrU4(wp, woff);
                        d1 = loadSAddrU4(wp, woff + 16u);
                        sc_raw = loadSAddrU16(readfirstlanePtr(inv.hc_up.quantised.scales), wb * 2u);
                    }
                };
                auto stage = [&](int buf) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        const int mi = t & 31;
                        const int isR = (t >= 32) ? 2 : 0;
                        const int dw_idx = ((mi >> 1) << 2) + isR + (mi & 1);
                        auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up.sPR[buf]);
                        auto *dstS = reinterpret_cast<float *>(smem.hc_up.sPRS[buf]);
                        dst[0][dw_idx] = static_cast<int32_t>(d0.x);
                        dst[1][dw_idx] = static_cast<int32_t>(d0.y);
                        dst[2][dw_idx] = static_cast<int32_t>(d0.z);
                        dst[3][dw_idx] = static_cast<int32_t>(d0.w);
                        dst[4][dw_idx] = static_cast<int32_t>(d1.x);
                        dst[5][dw_idx] = static_cast<int32_t>(d1.y);
                        dst[6][dw_idx] = static_cast<int32_t>(d1.z);
                        dst[7][dw_idx] = static_cast<int32_t>(d1.w);
                        dstS[dw_idx] = __uint_as_float(sc_raw);
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, bi = lw >> 6, ni = lw & 63;
                        auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up.sW[buf][bi]);
                        auto *dstS = reinterpret_cast<uint16_t *>(smem.hc_up.sWS[buf][bi]);
                        dst[0][ni] = static_cast<int32_t>(d0.x);
                        dst[1][ni] = static_cast<int32_t>(d0.y);
                        dst[2][ni] = static_cast<int32_t>(d0.z);
                        dst[3][ni] = static_cast<int32_t>(d0.w);
                        dst[4][ni] = static_cast<int32_t>(d1.x);
                        dst[5][ni] = static_cast<int32_t>(d1.y);
                        dst[6][ni] = static_cast<int32_t>(d1.z);
                        dst[7][ni] = static_cast<int32_t>(d1.w);
                        dstS[ni] = static_cast<uint16_t>(sc_raw);
                    }
                };

                float sum0[2][4]{}, sum1[2][4]{};
                if (uBpr > 0u)
                {
                    issue(0u);
                    stage(0);
                    __syncthreads();
                }
                int cur = 0;

                #pragma unroll 1
                for (unsigned blk = 0u; blk < uBpr; ++blk)
                {
                    if (blk + 1u < uBpr) issue(blk + 1u);
                    {
                        const int ctid = freshTid();
                        const int localRow2 = ctid >> 4;
                        const int localCol4 = ctid & 15;
                        int d0p[2][4], d0r[2][4], d1p[2][4], d1r[2][4];
                        {
                            const int4 prv = smem.hc_up.sPR[cur][0][localRow2];
                            const int4 wv0 = smem.hc_up.sW[cur][0][0][localCol4];
                            const int4 wv1 = smem.hc_up.sW[cur][1][0][localCol4];
                            const int pa[2] = {prv.x, prv.y}, ra[2] = {prv.z, prv.w};
                            const int w0a[4] = {wv0.x, wv0.y, wv0.z, wv0.w}, w1a[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d0p[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], 0);
                                    d0r[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], 0);
                                }
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d1p[r][c] = rocm_integer_contract::signedDot4(pa[r], w1a[c], 0);
                                    d1r[r][c] = rocm_integer_contract::signedDot4(ra[r], w1a[c], 0);
                                }
                        }
                        #pragma unroll 1
                        for (int word = 1; word < Words; ++word)
                        {
                            const int4 prv = smem.hc_up.sPR[cur][word][localRow2];
                            const int4 wv0 = smem.hc_up.sW[cur][0][word][localCol4];
                            const int4 wv1 = smem.hc_up.sW[cur][1][word][localCol4];
                            const int pa[2] = {prv.x, prv.y}, ra[2] = {prv.z, prv.w};
                            const int w0a[4] = {wv0.x, wv0.y, wv0.z, wv0.w}, w1a[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d0p[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], d0p[r][c]);
                                    d0r[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], d0r[r][c]);
                                }
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d1p[r][c] = rocm_integer_contract::signedDot4(pa[r], w1a[c], d1p[r][c]);
                                    d1r[r][c] = rocm_integer_contract::signedDot4(ra[r], w1a[c], d1r[r][c]);
                                }
                        }
                        const float4 prs4 = smem.hc_up.sPRS[cur][localRow2];
                        const uint2 ws0u = smem.hc_up.sWS[cur][0][localCol4];
                        const uint2 ws1u = smem.hc_up.sWS[cur][1][localCol4];
                        const float2 ws0a = __half22float2(__builtin_bit_cast(half2, ws0u.x));
                        const float2 ws0b = __half22float2(__builtin_bit_cast(half2, ws0u.y));
                        const float2 ws1a = __half22float2(__builtin_bit_cast(half2, ws1u.x));
                        const float2 ws1b = __half22float2(__builtin_bit_cast(half2, ws1u.y));
                        const float pf[2] = {prs4.x, prs4.y};
                        const float rf[2] = {prs4.z, prs4.w};
                        const float wf0[4] = {ws0a.x, ws0a.y, ws0b.x, ws0b.y};
                        const float wf1[4] = {ws1a.x, ws1a.y, ws1b.x, ws1b.y};
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                            {
                                sum0[r][c] = fmaf(wf0[c], fmaf(pf[r], static_cast<float>(d0p[r][c]), rf[r] * static_cast<float>(d0r[r][c])), sum0[r][c]);
                                sum1[r][c] = fmaf(wf1[c], fmaf(pf[r], static_cast<float>(d1p[r][c]), rf[r] * static_cast<float>(d1r[r][c])), sum1[r][c]);
                            }
                    }
                    if (blk + 1u < uBpr) { cur ^= 1; stage(cur); __syncthreads(); }
                }

                // Inline ResidualRead accumulation for branches `bp_br` then `bp_br + 1` (0-ULP exact order!)
                {
                    const int etid = freshTid();
                    const int localRow = (etid >> 4) * 2;
                    const int localCol = (etid & 15) * 4;
                    const unsigned gc_h = colBaseH + static_cast<unsigned>(localCol);
                    const float4 gv0 = *reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(bp_br) * uH + gc_h);
                    const float4 gv1 = *reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(bp_br + 1u) * uH + gc_h);
                    const std::size_t q_i = static_cast<std::size_t>(gc_h >> 2);
                    const std::size_t q_blk = static_cast<std::size_t>(gc_h >> 5);
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                        if (mFull || gr < uLive)
                        {
                            using f32x4 = float __attribute__((ext_vector_type(4)));
                            float4 acc = (bp_br == 0u) ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : smem.hc_up.sMix[r][etid];
                            const std::size_t bt0 = static_cast<std::size_t>(gr) * 4u + bp_br;
                            float4 tv0, tv1;
                            if (uLive > 128u)
                            {
                                const f32x4 raw0 = __builtin_nontemporal_load(
                                    reinterpret_cast<const f32x4 *>(inv.trunk_out + bt0 * uH + gc_h));
                                const f32x4 raw1 = __builtin_nontemporal_load(
                                    reinterpret_cast<const f32x4 *>(inv.trunk_out + (bt0 + 1u) * uH + gc_h));
                                tv0 = make_float4(raw0[0], raw0[1], raw0[2], raw0[3]);
                                tv1 = make_float4(raw1[0], raw1[1], raw1[2], raw1[3]);
                            }
                            else
                            {
                                tv0 = *reinterpret_cast<const float4 *>(inv.trunk_out + bt0 * uH + gc_h);
                                tv1 = *reinterpret_cast<const float4 *>(inv.trunk_out + (bt0 + 1u) * uH + gc_h);
                            }
                            const float2 ir01 = *reinterpret_cast<const float2 *>(inv_rms_buf + bt0);
                            acc.x = appendReadBranch0ULP(acc.x, sum0[r][0], qwen4exp::branch_norm_native::normalizedElement(tv0.x, ir01.x, gv0.x));
                            acc.y = appendReadBranch0ULP(acc.y, sum0[r][1], qwen4exp::branch_norm_native::normalizedElement(tv0.y, ir01.x, gv0.y));
                            acc.z = appendReadBranch0ULP(acc.z, sum0[r][2], qwen4exp::branch_norm_native::normalizedElement(tv0.z, ir01.x, gv0.z));
                            acc.w = appendReadBranch0ULP(acc.w, sum0[r][3], qwen4exp::branch_norm_native::normalizedElement(tv0.w, ir01.x, gv0.w));
                            acc.x = appendReadBranch0ULP(acc.x, sum1[r][0], qwen4exp::branch_norm_native::normalizedElement(tv1.x, ir01.y, gv1.x));
                            acc.y = appendReadBranch0ULP(acc.y, sum1[r][1], qwen4exp::branch_norm_native::normalizedElement(tv1.y, ir01.y, gv1.y));
                            acc.z = appendReadBranch0ULP(acc.z, sum1[r][2], qwen4exp::branch_norm_native::normalizedElement(tv1.z, ir01.y, gv1.z));
                            acc.w = appendReadBranch0ULP(acc.w, sum1[r][3], qwen4exp::branch_norm_native::normalizedElement(tv1.w, ir01.y, gv1.w));

                            if (bp_br == 0u)
                            {
                                smem.hc_up.sMix[r][etid] = acc;
                            }
                            else
                            {
                                const float4 mv = make_float4(acc.x * 0.25f, acc.y * 0.25f, acc.z * 0.25f, acc.w * 0.25f);
                                const std::size_t out_base = static_cast<std::size_t>(gr) * uH;
                                if (uLive > 128u)
                                {
                                    __builtin_nontemporal_store(
                                        f32x4{mv.x, mv.y, mv.z, mv.w},
                                        reinterpret_cast<f32x4 *>(inv.mixed_out + out_base + gc_h));
                                }
                                else
                                {
                                    *reinterpret_cast<float4 *>(inv.mixed_out + out_base + gc_h) = mv;
                                }
                                const std::size_t q8_base = static_cast<std::size_t>(gr) * q8_mixed_stride;
                                auto *q8_u32 = reinterpret_cast<std::uint32_t *>(mixed_q8 + q8_base);
                                float *sc_out = mixed_scales + (q8_base >> 5);
                                quantizeFloat4Group8(mv, q8_u32, sc_out, q_i, q_blk);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
        return true;
    }

    // =========================================================================
    // Phase 3b: Fused ResidualRead + SingleQ8(mixed) (1-CTA/row, zero 64-bit div!)
    // =========================================================================
    __device__ __forceinline__ void phase3bResidualReadQ8(
        const PrefillGDNInvocation &inv,
        int live_rows,
        int8_t *__restrict__ mixed_q8,
        float *__restrict__ mixed_scales,
        unsigned mixed_pad_bytes = 0u)
    {
        using f32x4 = float __attribute__((ext_vector_type(4)));
        const int tid = freshTid();
        const int H = inv.hidden;
        const int vh = H >> 2;
        const int n_iters = (vh + kThreads - 1) / kThreads;
        const std::size_t q8_mixed_stride = static_cast<std::size_t>(H) +
            static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(mixed_pad_bytes)));

        #pragma unroll 1
        for (int row = static_cast<int>(blockIdx.x); row < live_rows; row += static_cast<int>(gridDim.x))
        {
            const std::size_t base4 = static_cast<std::size_t>(row) * 4u * static_cast<std::size_t>(H);
            const auto *logits4 = reinterpret_cast<const float4 *>(inv.read_logits_out + base4);
            const auto *norm4 = reinterpret_cast<const float4 *>(inv.normalized_out + base4);
            const std::size_t out_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
            const std::size_t q8_base = static_cast<std::size_t>(row) * q8_mixed_stride;
            auto *out4 = reinterpret_cast<f32x4 *>(inv.mixed_out + out_base);
            auto *q8_u32 = reinterpret_cast<std::uint32_t *>(mixed_q8 + q8_base);
            float *sc_out = mixed_scales + (q8_base >> 5);

            #pragma unroll 1
            for (int it = 0; it < n_iters; ++it)
            {
                const int i = it * kThreads + tid;
                if (i < vh)
                {
                    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b)
                    {
                        const float4 g = logits4[i + b * vh];
                        const float4 n = norm4[i + b * vh];
                        s.x = appendReadBranch0ULP(s.x, g.x, n.x);
                        s.y = appendReadBranch0ULP(s.y, g.y, n.y);
                        s.z = appendReadBranch0ULP(s.z, g.z, n.z);
                        s.w = appendReadBranch0ULP(s.w, g.w, n.w);
                    }
                    const float4 val = make_float4(s.x * 0.25f, s.y * 0.25f, s.z * 0.25f, s.w * 0.25f);
                    __builtin_nontemporal_store(f32x4{val.x, val.y, val.z, val.w}, &out4[i]);
                    quantizeFloat4Group8(val, q8_u32, sc_out, static_cast<std::size_t>(i), static_cast<std::size_t>(i >> 3));
                }
            }
        }
    }

    /** @brief Sequence-parallel HC entry: quantize already-allgathered FP32 `mixed_out` to SingleQ8 (0-ULP). */
    __device__ __forceinline__ void phaseSkipHCPrefixQuantizeMixed(
        const PrefillGDNInvocation &inv,
        int live_rows,
        int8_t *__restrict__ mixed_q8,
        float *__restrict__ mixed_scales,
        unsigned mixed_pad_bytes = 0u)
    {
        const int tid = freshTid();
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int vh = H >> 2;
        const int n_iters = (vh + kThreads - 1) / kThreads;
        const std::size_t q8_mixed_stride = static_cast<std::size_t>(H) +
            static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(mixed_pad_bytes)));

        #pragma unroll 1
        for (int row = static_cast<int>(blockIdx.x); row < live_rows; row += static_cast<int>(gridDim.x))
        {
            const std::size_t out_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
            const std::size_t q8_base = static_cast<std::size_t>(row) * q8_mixed_stride;
            const auto *in4 = reinterpret_cast<const float4 *>(inv.mixed_out + out_base);
            auto *q8_u32 = reinterpret_cast<std::uint32_t *>(mixed_q8 + q8_base);
            float *sc_out = mixed_scales + (q8_base >> 5);

            #pragma unroll 1
            for (int it = 0; it < n_iters; ++it)
            {
                const int i = it * kThreads + tid;
                if (i < vh)
                {
                    const float4 val = in4[i];
                    quantizeFloat4Group8(val, q8_u32, sc_out, static_cast<std::size_t>(i), static_cast<std::size_t>(i >> 3));
                }
            }
        }
    }

    /**
     * @brief Fused vectorized causal ShortConv1d (k=4) + SiLU + in-register Q/K L2-norm compaction.
     *
     * Eliminates `prefillGridSync<7u>` and the 2.1 MiB/layer (`9.1 GiB` at 62K) Q/K HBM reread
     * from `gdn_recurrence_in` by assigning one 32-lane subgroup (`float4`/lane = 128 dims) per
     * `(t_chunk, 128-dim head)`. Q & K emit non-temporal writes to `gdn_recurrence_in` (still exact
     * for diagnostic/replay verification) while normalizing directly in registers into `q_norm` and
     * `k_norm`. `conv_state` is updated race-free in `phase5bUpdateConvState` after `prefillGridSync<8u>`.
     */
    template <bool HoistConvW = true>
    __device__ __forceinline__ void phase5FusedShortConvCompactQK(
        const PrefillGDNInvocation &inv,
        int live_rows,
        float *__restrict__ q_norm,
        float *__restrict__ k_norm)
    {
        const int channels = __builtin_amdgcn_readfirstlane(inv.w_qkv.n);
        const int nk = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int nv = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        const int total_heads = __builtin_amdgcn_readfirstlane(2 * nk + nv);

        using f32x4 = float __attribute__((ext_vector_type(4)));
        const int tid = freshTid();
        const int sg = tid >> 5;   // 0..7 (8 subgroups/CTA)
        const int lane = tid & 31; // 0..31 (4 contiguous channels/lane = 128 dims!)
        const int qk_width = __builtin_amdgcn_readfirstlane(nk * 128);
        const int grid_sg = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x) * 8);
        const int target_chunks = __builtin_amdgcn_readfirstlane(max(1, grid_sg / total_heads));
        const int t_chunk = __builtin_amdgcn_readfirstlane(max(8, (live_rows + target_chunks - 1) / target_chunks));
        const int t_chunks = __builtin_amdgcn_readfirstlane((live_rows + t_chunk - 1) / t_chunk);
        const int total_sg_tasks = __builtin_amdgcn_readfirstlane(t_chunks * total_heads);
        const int total_ctas = __builtin_amdgcn_readfirstlane((total_sg_tasks + 7) >> 3);

        #pragma unroll 1
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int st = c * 8 + sg;
            if (st >= total_sg_tasks) continue;
            // Head-major mapping: adjacent subgroups in the same Wave64/CTA share `hd`,
            // eliminating Wave64 Q/K-vs-V divergence and giving 8x L1 cache sharing on conv_weight!
            const int hd = st / t_chunks;
            const int tc = st - hd * t_chunks;
            const int t0 = tc * t_chunk;
            const int live_end = min(t0 + t_chunk, live_rows);
            if (t0 >= live_end) continue;

            const int ch0 = hd * 128 + lane * 4;
            const float *cw_base = inv.conv_weight + static_cast<std::size_t>(ch0) * 4u;
            const float *cb_base = inv.conv_bias ? (inv.conv_bias + ch0) : nullptr;
            float4 w0{}, w1{}, w2{}, w3{}, b4{};
            if constexpr (HoistConvW)
            {
                w0 = *reinterpret_cast<const float4 *>(cw_base + 0);
                w1 = *reinterpret_cast<const float4 *>(cw_base + 4);
                w2 = *reinterpret_cast<const float4 *>(cw_base + 8);
                w3 = *reinterpret_cast<const float4 *>(cw_base + 12);
                b4 = cb_base ? *reinterpret_cast<const float4 *>(cb_base) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }

            float4 h0, h1, h2;
            if (t0 >= 3)
            {
                h0 = *reinterpret_cast<const float4 *>(inv.qkv_out + static_cast<std::size_t>(t0 - 3) * channels + ch0);
                h1 = *reinterpret_cast<const float4 *>(inv.qkv_out + static_cast<std::size_t>(t0 - 2) * channels + ch0);
                h2 = *reinterpret_cast<const float4 *>(inv.qkv_out + static_cast<std::size_t>(t0 - 1) * channels + ch0);
            }
            else
            {
                auto loadInit = [&](int dc, float &o0, float &o1, float &o2) __attribute__((always_inline)) {
                    const int ch = ch0 + dc;
                    const std::size_t sb = static_cast<std::size_t>(ch) * 3u;
                    o0 = (t0 == 0) ? inv.conv_state[sb + 0u] : ((t0 == 1) ? inv.conv_state[sb + 1u] : inv.conv_state[sb + 2u]);
                    o1 = (t0 == 0) ? inv.conv_state[sb + 1u] : ((t0 == 1) ? inv.conv_state[sb + 2u] : inv.qkv_out[ch]);
                    o2 = (t0 == 0) ? inv.conv_state[sb + 2u] : inv.qkv_out[static_cast<std::size_t>(t0 - 1) * channels + ch];
                };
                loadInit(0, h0.x, h1.x, h2.x);
                loadInit(1, h0.y, h1.y, h2.y);
                loadInit(2, h0.z, h1.z, h2.z);
                loadInit(3, h0.w, h1.w, h2.w);
            }

            const bool is_q = (hd < nk);
            const bool is_k = (!is_q && hd < 2 * nk);
            const int kh = is_k ? (hd - nk) : hd;

            #pragma unroll 1
            for (int t = t0; t < live_end; ++t)
            {
                const float4 x = *reinterpret_cast<const float4 *>(inv.qkv_out + static_cast<std::size_t>(t) * channels + ch0);
                auto conv1 = [&](int dc, const float4 &wh, float bv, float a0, float a1, float a2, float a3) __attribute__((always_inline)) -> float {
                    const float4 w = HoistConvW ? wh : *reinterpret_cast<const float4 *>(cw_base + dc * 4);
                    float sum = 0.0f;
                    sum += a0 * w.x;
                    sum += a1 * w.y;
                    sum += a2 * w.z;
                    sum += a3 * w.w;
                    if (cb_base) sum += HoistConvW ? bv : cb_base[dc];
                    return sum / (1.0f + __expf(-sum));
                };
                const float4 out_v = make_float4(
                    conv1(0, w0, b4.x, h0.x, h1.x, h2.x, x.x),
                    conv1(1, w1, b4.y, h0.y, h1.y, h2.y, x.y),
                    conv1(2, w2, b4.z, h0.z, h1.z, h2.z, x.z),
                    conv1(3, w3, b4.w, h0.w, h1.w, h2.w, x.w));
                h0 = h1; h1 = h2; h2 = x;

                float *rec_dst = inv.gdn_recurrence_in + static_cast<std::size_t>(t) * channels + ch0;
                if (is_q || is_k)
                {
                    // Phase 6 reads Q & K exclusively from compact q_norm/k_norm; skip unread Q/K stores in production!
                    if (!inv.skip_attn_output_store)
                    {
                        __builtin_nontemporal_store(
                            f32x4{out_v.x, out_v.y, out_v.z, out_v.w},
                            reinterpret_cast<f32x4 *>(rec_dst));
                    }
                    float inv_scale = is_q ? rsqrtf(128.0f) : 1.0f;
                    if (inv.use_qk_l2norm)
                    {
                        float sq = out_v.x * out_v.x + out_v.y * out_v.y + out_v.z * out_v.z + out_v.w * out_v.w;
                        sq += shflXor32(sq, 16); sq += shflXor32(sq, 8);
                        sq += shflXor32(sq, 4);  sq += shflXor32(sq, 2); sq += shflXor32(sq, 1);
                        inv_scale = is_q ? (rsqrtf(128.0f) / sqrtf(sq + 1e-6f)) : (1.0f / sqrtf(sq + 1e-6f));
                    }
                    const std::size_t dst_off = static_cast<std::size_t>(t) * qk_width + static_cast<std::size_t>(kh) * 128u + lane * 4;
                    float *qk_dst = is_q ? q_norm : k_norm;
                    *reinterpret_cast<float4 *>(qk_dst + dst_off) = make_float4(
                        out_v.x * inv_scale, out_v.y * inv_scale, out_v.z * inv_scale, out_v.w * inv_scale);
                }
                else
                {
                    *reinterpret_cast<float4 *>(rec_dst) = out_v;
                }
            }
        }
    }

    /** @brief Race-free conv_state tail update (runs after Phase 5 barrier, optionally packed into idle CTAs!). */
    __device__ __forceinline__ void phase5bUpdateConvState(
        const PrefillGDNInvocation &inv,
        int live_rows,
        int cta_offset)
    {
        if (live_rows <= 0) return;
        const int tid = freshTid();
        const int channels = __builtin_amdgcn_readfirstlane(inv.w_qkv.n);
        const int ch_tiles = __builtin_amdgcn_readfirstlane((channels + kThreads - 1) / kThreads);
        const int gdim = static_cast<int>(gridDim.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int start_ct = (bid >= cta_offset) ? (bid - cta_offset) : (bid + gdim - cta_offset);
        for (int ct = start_ct; ct < ch_tiles; ct += gdim)
        {
            const int ch = ct * kThreads + tid;
            if (ch >= channels) continue;
            const std::size_t sb = static_cast<std::size_t>(ch) * 3u;
            float n0, n1, n2;
            if (live_rows >= 3)
            {
                n0 = inv.qkv_out[static_cast<std::size_t>(live_rows - 3) * channels + ch];
                n1 = inv.qkv_out[static_cast<std::size_t>(live_rows - 2) * channels + ch];
                n2 = inv.qkv_out[static_cast<std::size_t>(live_rows - 1) * channels + ch];
            }
            else if (live_rows == 2)
            {
                n0 = inv.conv_state[sb + 2u];
                n1 = inv.qkv_out[ch];
                n2 = inv.qkv_out[static_cast<std::size_t>(channels) + ch];
            }
            else
            {
                n0 = inv.conv_state[sb + 1u];
                n1 = inv.conv_state[sb + 2u];
                n2 = inv.qkv_out[ch];
            }
            inv.conv_state[sb + 0u] = n0;
            inv.conv_state[sb + 1u] = n1;
            inv.conv_state[sb + 2u] = n2;
        }
    }

    // =========================================================================
    // Phase 6a0 (Long, live_rows >= 192): Joint 1-Wave 32x32 Lower-Tri FP32 Gram (KKT + QKT)
    //   Computes BOTH KKT and QKT per 32x32 lower-tri tile (96 <= 180 tiles = 1 wave!),
    //   halving K_compact reads and eliminating the 12-tile Wave-2 straggler (0-ULP exact!).
    // =========================================================================
    __device__ __forceinline__ void phase6a0WYGram(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        const float *__restrict__ Q_compact,
        const float *__restrict__ K_compact,
        float *__restrict__ gram_scratch)
    {
        constexpr int C = kWyChunk, DK = 128, BK = 16;
        const int tid = freshTid();
        const int nc = __builtin_amdgcn_readfirstlane((live_rows + C - 1) / C);
        const int nk = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int qk_stride = __builtin_amdgcn_readfirstlane(nk * DK);
        const int total_pairs = __builtin_amdgcn_readfirstlane(nk * nc);
        const int total_tasks = __builtin_amdgcn_readfirstlane(total_pairs * 3); // 3 32x32 lower-tri tiles -> 96 <= 180 = 1 wave!

        // Wave-compacted strictly-lower (tid 0..119, waves 0-1) + diagonal 2x2 (tid 128..143, wave 2)
        // mapping for diagonal tiles eliminates intra-wave divergence and skips all 96/2,112 dead K*K
        // diagonal/upper dots and 32 dead Q*K upper dots per (chunk, key-head) while wave 3 exits early.
        const int full_li = (tid >> 4) * 2;
        const int full_lj = (tid & 15) * 2;
        int diag_li = 0, diag_lj = 0;
        const bool diag_strict_lane = (tid < 120);
        const bool diag_center_lane = (tid >= 128 && tid < 144);
        if (diag_strict_lane)
        {
            const int r = tid / 15;
            const int c = tid - r * 15;
            const int bi = (c < r) ? r : (15 - r);
            const int bj = (c < r) ? c : (c - r);
            diag_li = bi * 2;
            diag_lj = bj * 2;
        }
        else if (diag_center_lane)
        {
            const int d = tid - 128;
            diag_li = d * 2;
            diag_lj = d * 2;
        }

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int tri = __builtin_amdgcn_readfirstlane(task % 3); // 0=(0,0), 1=(1,0), 2=(1,1)
            const int row_off = (tri == 0) ? 0 : 32;
            const int col_off = (tri == 2) ? 32 : 0;
            const bool is_diag = (tri != 1);
            const int pair = __builtin_amdgcn_readfirstlane(task / 3);
            const int kh = __builtin_amdgcn_readfirstlane(pair % nk);
            const int cid = __builtin_amdgcn_readfirstlane(pair / nk);
            const int t0 = __builtin_amdgcn_readfirstlane(cid * C);
            const int clen = __builtin_amdgcn_readfirstlane(min(C, live_rows - t0));
            if (row_off >= clen) continue;

            const int li = is_diag ? diag_li : full_li;
            const int lj = is_diag ? diag_lj : full_lj;
            const bool active_full = (row_off + li < clen) && (!is_diag || diag_strict_lane);
            const bool active_diag = is_diag && diag_center_lane && (row_off + li < clen);

            auto loadTile = [&](int kb, float2 &vq, float2 &vk, float2 &vb) __attribute__((always_inline)) {
                const int r = tid >> 3, k2 = (tid & 7) * 2;
                const int gra = row_off + r;
                if (gra < clen)
                {
                    const std::size_t off_a = static_cast<std::size_t>(t0 + gra) * qk_stride + static_cast<std::size_t>(kh) * DK + kb + k2;
                    vq = *reinterpret_cast<const float2 *>(Q_compact + off_a);
                    vk = *reinterpret_cast<const float2 *>(K_compact + off_a);
                }
                else
                {
                    vq = make_float2(0.0f, 0.0f);
                    vk = make_float2(0.0f, 0.0f);
                }
                if (!is_diag)
                {
                    const int grb = col_off + r;
                    if (grb < clen)
                    {
                        const std::size_t off_b = static_cast<std::size_t>(t0 + grb) * qk_stride + static_cast<std::size_t>(kh) * DK + kb + k2;
                        vb = *reinterpret_cast<const float2 *>(K_compact + off_b);
                    }
                    else
                    {
                        vb = make_float2(0.0f, 0.0f);
                    }
                }
            };
            auto stageTile = [&](int buf, float2 vq, float2 vk, float2 vb) __attribute__((always_inline)) {
                const int r = tid >> 3, k2 = (tid & 7) * 2;
                smem.wy_gram32.sQ[buf][k2 + 0][r] = vq.x; smem.wy_gram32.sQ[buf][k2 + 1][r] = vq.y;
                smem.wy_gram32.sK[buf][k2 + 0][r] = vk.x; smem.wy_gram32.sK[buf][k2 + 1][r] = vk.y;
                if (!is_diag)
                {
                    smem.wy_gram32.sB[buf][k2 + 0][r] = vb.x; smem.wy_gram32.sB[buf][k2 + 1][r] = vb.y;
                }
            };

            float ak[2][2]{}, aq[2][2]{};
            float2 pq{}, pk{}, pb{};
            loadTile(0, pq, pk, pb);
            stageTile(0, pq, pk, pb);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int kb = 0; kb < DK; kb += BK)
            {
                if (kb + BK < DK) loadTile(kb + BK, pq, pk, pb);
                if (active_full)
                {
                    #pragma unroll 4
                    for (int k = 0; k < BK; ++k)
                    {
                        const float2 b2 = *reinterpret_cast<const float2 *>(
                            is_diag ? &smem.wy_gram32.sK[cur][k][lj] : &smem.wy_gram32.sB[cur][k][lj]);
                        const float2 k2v = *reinterpret_cast<const float2 *>(&smem.wy_gram32.sK[cur][k][li]);
                        const float2 q2v = *reinterpret_cast<const float2 *>(&smem.wy_gram32.sQ[cur][k][li]);
                        ak[0][0] = fmaf(k2v.x, b2.x, ak[0][0]); ak[0][1] = fmaf(k2v.x, b2.y, ak[0][1]);
                        ak[1][0] = fmaf(k2v.y, b2.x, ak[1][0]); ak[1][1] = fmaf(k2v.y, b2.y, ak[1][1]);
                        aq[0][0] = fmaf(q2v.x, b2.x, aq[0][0]); aq[0][1] = fmaf(q2v.x, b2.y, aq[0][1]);
                        aq[1][0] = fmaf(q2v.y, b2.x, aq[1][0]); aq[1][1] = fmaf(q2v.y, b2.y, aq[1][1]);
                    }
                }
                else if (active_diag)
                {
                    // Strict lower-triangle K*K (only (1,0)) + inclusive lower-triangle Q*K ((0,0),(1,0),(1,1)).
                    #pragma unroll 4
                    for (int k = 0; k < BK; ++k)
                    {
                        const float2 k2v = *reinterpret_cast<const float2 *>(&smem.wy_gram32.sK[cur][k][li]);
                        const float2 q2v = *reinterpret_cast<const float2 *>(&smem.wy_gram32.sQ[cur][k][li]);
                        ak[1][0] = fmaf(k2v.y, k2v.x, ak[1][0]);
                        aq[0][0] = fmaf(q2v.x, k2v.x, aq[0][0]);
                        aq[1][0] = fmaf(q2v.y, k2v.x, aq[1][0]);
                        aq[1][1] = fmaf(q2v.y, k2v.y, aq[1][1]);
                    }
                }
                if (kb + BK < DK) { cur ^= 1; stageTile(cur, pq, pk, pb); __syncthreads(); }
            }

            if (active_full || active_diag)
            {
                float *dst_k = gram_scratch + static_cast<std::size_t>(pair) * (C * C);
                float *dst_q = gram_scratch + static_cast<std::size_t>(total_pairs + pair) * (C * C);
                *reinterpret_cast<float2 *>(dst_k + (row_off + li + 0) * C + col_off + lj) = make_float2(ak[0][0], ak[0][1]);
                *reinterpret_cast<float2 *>(dst_k + (row_off + li + 1) * C + col_off + lj) = make_float2(ak[1][0], ak[1][1]);
                *reinterpret_cast<float2 *>(dst_q + (row_off + li + 0) * C + col_off + lj) = make_float2(aq[0][0], aq[0][1]);
                *reinterpret_cast<float2 *>(dst_q + (row_off + li + 1) * C + col_off + lj) = make_float2(aq[1][0], aq[1][1]);
            }
            __syncthreads();
        }
    }

    // =========================================================================
    // Phase 6a1 (Long, live_rows >= 192): Chunkwise WY Inversion + QKT/G_meta
    //   Computes 64x64 triangular inverse L_inv into wy_sh[ch_total*8192..] and
    //   Beta into wy_sh[ch_total*12288..] so Phase 6a2 materializes W & U0 at
    //   full 180-CTA utilization; elides 47% dead upper-triangle L_inv & QKT HBM traffic!
    // =========================================================================
    __device__ __forceinline__ void phase6a1WYInvAndMat(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        const float *__restrict__ K_compact,
        const float *__restrict__ gram_scratch,
        float *__restrict__ QKT_out,
        float *__restrict__ G_meta,
        float *__restrict__ W_out,
        float *__restrict__ U0_out)
    {
        constexpr int C = kWyChunk, DK = 128, DV = 128, BK = 16;
        const int nc = __builtin_amdgcn_readfirstlane((live_rows + C - 1) / C);
        const int nv = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        const int nk = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int total_pairs = __builtin_amdgcn_readfirstlane(nk * nc);
        const int total_tasks = __builtin_amdgcn_readfirstlane(nv * nc);

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int tid = freshTid();
            const int h = __builtin_amdgcn_readfirstlane(task % nv);
            const int cid = __builtin_amdgcn_readfirstlane(task / nv);
            const int kh = __builtin_amdgcn_readfirstlane((h + inv.global_v_offset) % nk);
            const int t0 = __builtin_amdgcn_readfirstlane(cid * C);
            const int clen = __builtin_amdgcn_readfirstlane(min(C, live_rows - t0));
            if (clen <= 0) continue;
            const std::size_t ch_idx = static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(cid * nv + h));
            const std::size_t pair_idx = static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(cid * nk + kh));

            if (tid < C)
            {
                float g_val = 0.0f;
                float beta = 0.0f;
                if (tid < clen)
                {
                    const int row = t0 + tid;
                    const float x = inv.a_out[static_cast<std::size_t>(row) * nv + h] + inv.dt_bias[h];
                    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                    g_val = inv.A_log[h] * sp;
                    beta = 1.0f / (1.0f + expf(-inv.b_out[static_cast<std::size_t>(row) * nv + h]));
                }
                smem.wy_prep.sBeta[tid] = beta;
#if defined(__GFX9__)
                #pragma unroll
                for (int off = 1; off < C; off <<= 1)
                {
                    const float up = __shfl_up(g_val, off, 64);
                    if (tid >= off) g_val += up;
                }
                const float gend = __shfl(g_val, clen - 1, 64);
                if (tid < clen)
                {
                    smem.wy_prep.sG[tid] = g_val;
                    const float eg = expf(g_val);
                    smem.wy_prep.sExpG[tid] = eg;
                    float *gm = G_meta + ch_idx * kWyGMetaStride;
                    gm[tid] = eg;
                    gm[C + tid] = expf(gend - g_val);
                    if (tid == clen - 1) gm[2 * C] = eg;
                }
#else
                smem.wy_prep.sG[tid] = g_val;
#endif
            }
            __syncthreads();
#if !defined(__GFX9__)
            if (tid == 0)
            {
                float acc = 0.0f;
                for (int i = 0; i < clen; ++i)
                {
                    acc += smem.wy_prep.sG[i];
                    smem.wy_prep.sG[i] = acc;
                    smem.wy_prep.sExpG[i] = expf(acc);
                }
            }
            __syncthreads();
            if (tid < clen)
            {
                float *gm = G_meta + ch_idx * kWyGMetaStride;
                const float gend = smem.wy_prep.sG[clen - 1];
                gm[tid] = smem.wy_prep.sExpG[tid];
                gm[C + tid] = expf(gend - smem.wy_prep.sG[tid]);
                if (tid == clen - 1) gm[2 * C] = smem.wy_prep.sExpG[clen - 1];
            }
            __syncthreads();
#endif

            // Load precomputed K@K^T & Q@K^T (float4!), apply exp(g_i - g_j) and beta[i] in 1 pass
            {
                const int gtid = freshTid();
                const int i0 = (gtid >> 4) * 4;
                const int j0 = (gtid & 15) * 4;
                const float *kkt_src = gram_scratch + pair_idx * (C * C);
                const float *qkt_src = gram_scratch + (static_cast<std::size_t>(total_pairs) + pair_idx) * (C * C);
                float *qkt_dst = QKT_out + ch_idx * (C * C);
                const float gj0 = (j0 + 0 < clen) ? smem.wy_prep.sG[j0 + 0] : 0.0f;
                const float gj1 = (j0 + 1 < clen) ? smem.wy_prep.sG[j0 + 1] : 0.0f;
                const float gj2 = (j0 + 2 < clen) ? smem.wy_prep.sG[j0 + 2] : 0.0f;
                const float gj3 = (j0 + 3 < clen) ? smem.wy_prep.sG[j0 + 3] : 0.0f;
                #pragma unroll
                for (int di = 0; di < 4; ++di)
                {
                    const int i = i0 + di;
                    const float gi = (i < clen) ? smem.wy_prep.sG[i] : 0.0f;
                    const float bi = (i < clen) ? smem.wy_prep.sBeta[i] : 0.0f;
                    float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (i < clen && j0 <= i)
                    {
                        kv = *reinterpret_cast<const float4 *>(kkt_src + i * C + j0);
                        qv = *reinterpret_cast<const float4 *>(qkt_src + i * C + j0);
                    }
                    auto scaleElem = [&](int j, float gj_val, float kv_val, float qv_val) __attribute__((always_inline)) -> float {
                        if (i < clen && j < clen)
                        {
                            if (i > j)
                            {
                                const float dec = expf(gi - gj_val);
                                smem.wy_prep.sL[i][j] = bi * dec * kv_val;
                                return dec * qv_val;
                            }
                            if (i == j)
                            {
                                // expf(gi - gi) == expf(0.0f) == 1.0f exactly; skip transcendental!
                                smem.wy_prep.sL[i][j] = 1.0f;
                                return qv_val;
                            }
                        }
                        smem.wy_prep.sL[i][j] = (i == j) ? 1.0f : 0.0f;
                        return 0.0f;
                    };
                    const float qo0 = scaleElem(j0 + 0, gj0, kv.x, qv.x);
                    const float qo1 = scaleElem(j0 + 1, gj1, kv.y, qv.y);
                    const float qo2 = scaleElem(j0 + 2, gj2, kv.z, qv.z);
                    const float qo3 = scaleElem(j0 + 3, gj3, kv.w, qv.w);
                    if (i < clen && j0 <= i)
                        *reinterpret_cast<float4 *>(qkt_dst + i * C + j0) = make_float4(qo0, qo1, qo2, qo3);
                }
            }
            __syncthreads();

            // Level 1: 4x 16x16 triangular inversion
#if defined(__GFX9__)
            if (tid < 64)
            {
                const int blk = tid >> 4, j = tid & 15, b0 = blk * 16;
                #pragma unroll 1
                for (int i = 1; i < 16; ++i)
                {
                    if (j < i)
                    {
                        float sum = -smem.wy_prep.sL[b0 + i][b0 + j];
                        #pragma unroll 1
                        for (int m = j + 1; m < i; ++m)
                            sum = fmaf(-smem.wy_prep.sL[b0 + i][b0 + m], smem.wy_prep.sL[b0 + m][b0 + j], sum);
                        smem.wy_prep.sL[b0 + i][b0 + j] = sum;
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                }
            }
#else
            {
                const int blk = tid >> 4, j = tid & 15, b0 = blk * 16;
                #pragma unroll 1
                for (int i = 1; i < 16; ++i)
                {
                    if (tid < 64 && j < i)
                    {
                        float sum = -smem.wy_prep.sL[b0 + i][b0 + j];
                        #pragma unroll 1
                        for (int m = j + 1; m < i; ++m)
                            sum = fmaf(-smem.wy_prep.sL[b0 + i][b0 + m], smem.wy_prep.sL[b0 + m][b0 + j], sum);
                        smem.wy_prep.sL[b0 + i][b0 + j] = sum;
                    }
                    __syncthreads();
                }
            }
#endif
            __syncthreads();

            // Level 2: 2x 32x32 inversion (intermediate in upper triangle of sL[0..15][32..63])
            {
                const int blk = tid >> 7, loc = tid & 127;
                const int r0 = loc >> 4, c = loc & 15;
                const int rb = blk * 32 + 16, cb = blk * 32;
                float t0_v = 0.0f, t1_v = 0.0f;
                #pragma unroll 1
                for (int k = 0; k <= r0 + 8; ++k)
                {
                    const float a = smem.wy_prep.sL[rb + k][cb + c];
                    if (k <= r0) t0_v = fmaf(smem.wy_prep.sL[rb + r0][rb + k], a, t0_v);
                    t1_v = fmaf(smem.wy_prep.sL[rb + r0 + 8][rb + k], a, t1_v);
                }
                smem.wy_prep.sL[r0][32 + blk * 16 + c] = t0_v;
                smem.wy_prep.sL[r0 + 8][32 + blk * 16 + c] = t1_v;
                __syncthreads();
                float f0 = 0.0f, f1 = 0.0f;
                #pragma unroll 1
                for (int k = c; k < 16; ++k)
                {
                    const float l = smem.wy_prep.sL[cb + k][cb + c];
                    f0 = fmaf(-smem.wy_prep.sL[r0][32 + blk * 16 + k], l, f0);
                    f1 = fmaf(-smem.wy_prep.sL[r0 + 8][32 + blk * 16 + k], l, f1);
                }
                __syncthreads();
                smem.wy_prep.sL[rb + r0][cb + c] = f0;
                smem.wy_prep.sL[rb + r0 + 8][cb + c] = f1;
                smem.wy_prep.sL[r0][32 + blk * 16 + c] = 0.0f;
                smem.wy_prep.sL[r0 + 8][32 + blk * 16 + c] = 0.0f;
            }
            __syncthreads();

            // Level 3: full 64x64 inversion + prepare beta*expG scale vector in dead sG[]
            {
                const int r = (tid >> 4) * 2, c = (tid & 15) * 2;
                float t[2][2]{};
                #pragma unroll 1
                for (int k = 0; k <= r + 1; ++k)
                {
                    const float l0 = (k <= r) ? smem.wy_prep.sL[32 + r][32 + k] : 0.0f;
                    const float l1 = smem.wy_prep.sL[32 + r + 1][32 + k];
                    const float a0 = smem.wy_prep.sL[32 + k][c], a1 = smem.wy_prep.sL[32 + k][c + 1];
                    t[0][0] = fmaf(l0, a0, t[0][0]); t[0][1] = fmaf(l0, a1, t[0][1]);
                    t[1][0] = fmaf(l1, a0, t[1][0]); t[1][1] = fmaf(l1, a1, t[1][1]);
                }
                smem.wy_prep.sL[r][32 + c] = t[0][0];     smem.wy_prep.sL[r][32 + c + 1] = t[0][1];
                smem.wy_prep.sL[r + 1][32 + c] = t[1][0]; smem.wy_prep.sL[r + 1][32 + c + 1] = t[1][1];
                __syncthreads();
                float f[2][2]{};
                #pragma unroll 1
                for (int k = c; k < 32; ++k)
                {
                    const float l0 = smem.wy_prep.sL[k][c];
                    const float l1 = (k >= c + 1) ? smem.wy_prep.sL[k][c + 1] : 0.0f;
                    const float tr0 = smem.wy_prep.sL[r][32 + k], tr1 = smem.wy_prep.sL[r + 1][32 + k];
                    f[0][0] = fmaf(-tr0, l0, f[0][0]); f[0][1] = fmaf(-tr0, l1, f[0][1]);
                    f[1][0] = fmaf(-tr1, l0, f[1][0]); f[1][1] = fmaf(-tr1, l1, f[1][1]);
                }
                __syncthreads();
                smem.wy_prep.sL[32 + r][c] = f[0][0];     smem.wy_prep.sL[32 + r][c + 1] = f[0][1];
                smem.wy_prep.sL[32 + r + 1][c] = f[1][0]; smem.wy_prep.sL[32 + r + 1][c + 1] = f[1][1];
                smem.wy_prep.sL[r][32 + c] = 0.0f;        smem.wy_prep.sL[r][32 + c + 1] = 0.0f;
                smem.wy_prep.sL[r + 1][32 + c] = 0.0f;    smem.wy_prep.sL[r + 1][32 + c + 1] = 0.0f;
                if (tid < C)
                    smem.wy_prep.sG[tid] = (tid < clen) ? (smem.wy_prep.sBeta[tid] * smem.wy_prep.sExpG[tid]) : 0.0f;
            }
            __syncthreads();

            // Fused in-LDS W & U0 materialization: 4 passes ({W, U0} x {col 0..63, col 64..127})
            // reading L_inv directly from smem.wy_prep.sL[64][65] (zero L_inv HBM traffic, 0-ULP exact!)
            {
                const int qk_stride = __builtin_amdgcn_readfirstlane(nk * DK);
                const int v_stride = __builtin_amdgcn_readfirstlane(inv.w_qkv.n);
                const int v_col_off = __builtin_amdgcn_readfirstlane(2 * qk_stride);
                #pragma unroll 1
                for (int sub = 0; sub < 4; ++sub)
                {
                    const int pass = sub >> 1;          // 0 = W, 1 = U0
                    const int col_base = (sub & 1) * 64;
                    const float *src_base = readfirstlanePtr(pass == 0 ? K_compact : inv.gdn_recurrence_in);
                    const std::size_t src_stride = static_cast<std::size_t>(pass == 0 ? qk_stride : v_stride);
                    const std::size_t src_col0 = static_cast<std::size_t>(
                        (pass == 0) ? (kh * DK + col_base) : (v_col_off + h * DV + col_base));
                    auto loadB = [&](int jb, float4 &vb, float &vsc) __attribute__((always_inline)) {
                        const int lt = freshTid();
                        const int ur = lt >> 4;
                        const int uc4 = (lt & 15) * 4;
                        if (jb + ur < clen)
                        {
                            vsc = (pass == 0) ? smem.wy_prep.sG[jb + ur] : smem.wy_prep.sBeta[jb + ur];
                            const std::size_t off = static_cast<std::size_t>(t0 + jb + ur) * src_stride + src_col0 + uc4;
                            vb = *reinterpret_cast<const float4 *>(src_base + off);
                        }
                        else
                        {
                            vsc = 0.0f;
                            vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    };
                    auto stageB = [&](const float4 &vb, float vsc) __attribute__((always_inline)) {
                        const int st = freshTid();
                        smem.wy_prep.sB[st >> 4][st & 15] = make_float4(vb.x * vsc, vb.y * vsc, vb.z * vsc, vb.w * vsc);
                    };

                    float acc[4][4]{};
                    float4 pv{};
                    float psc = 0.0f;
                    loadB(0, pv, psc);
                    stageB(pv, psc);
                    __syncthreads();

                    #pragma unroll 1
                    for (int jb = 0; jb < clen; jb += BK)
                    {
                        if (jb + BK < clen) loadB(jb + BK, pv, psc);
                        const int ct = freshTid();
                        const int r0 = (ct >> 4) * 4;
                        const int c4 = ct & 15;
                        if (r0 + 3 >= jb)
                        {
                            // Exact diagonal-block upper-triangle skip (sL[r][c]==0 for c > r -> 0-ULP bit-exact, 0 extra VGPRs!)
                            const int jlim = min(min(BK, clen - jb), r0 + 4 - jb);
                            #pragma unroll 1
                            for (int j = 0; j < jlim; ++j)
                            {
                                const float a0 = smem.wy_prep.sL[r0 + 0][jb + j];
                                const float a1 = smem.wy_prep.sL[r0 + 1][jb + j];
                                const float a2 = smem.wy_prep.sL[r0 + 2][jb + j];
                                const float a3 = smem.wy_prep.sL[r0 + 3][jb + j];
                                const float4 b4 = smem.wy_prep.sB[j][c4];
                                acc[0][0] = fmaf(a0, b4.x, acc[0][0]); acc[0][1] = fmaf(a0, b4.y, acc[0][1]);
                                acc[0][2] = fmaf(a0, b4.z, acc[0][2]); acc[0][3] = fmaf(a0, b4.w, acc[0][3]);
                                acc[1][0] = fmaf(a1, b4.x, acc[1][0]); acc[1][1] = fmaf(a1, b4.y, acc[1][1]);
                                acc[1][2] = fmaf(a1, b4.z, acc[1][2]); acc[1][3] = fmaf(a1, b4.w, acc[1][3]);
                                acc[2][0] = fmaf(a2, b4.x, acc[2][0]); acc[2][1] = fmaf(a2, b4.y, acc[2][1]);
                                acc[2][2] = fmaf(a2, b4.z, acc[2][2]); acc[2][3] = fmaf(a2, b4.w, acc[2][3]);
                                acc[3][0] = fmaf(a3, b4.x, acc[3][0]); acc[3][1] = fmaf(a3, b4.y, acc[3][1]);
                                acc[3][2] = fmaf(a3, b4.z, acc[3][2]); acc[3][3] = fmaf(a3, b4.w, acc[3][3]);
                            }
                        }
                        if (jb + BK < clen)
                        {
                            __syncthreads();
                            stageB(pv, psc);
                            __syncthreads();
                        }
                    }

                    const int et = freshTid();
                    const int r0 = (et >> 4) * 4;
                    const int c0 = (et & 15) * 4;
                    float *dst = (pass == 0 ? W_out : U0_out) + ch_idx * (C * 128);
                    using f32x4 = float __attribute__((ext_vector_type(4)));
                    #pragma unroll
                    for (int di = 0; di < 4; ++di)
                    {
                        if (r0 + di < clen)
                        {
                            *reinterpret_cast<float4 *>(dst + (r0 + di) * 128 + col_base + c0) =
                                make_float4(acc[di][0], acc[di][1], acc[di][2], acc[di][3]);
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    /**
     * @brief Broadcast a float from lane `Lane` (0..3) across each 4-lane quad.
     *
     * Uses compiler-native `__builtin_amdgcn_mov_dpp` on GFX9 (1 VALU cycle, automatic
     * hazard spacing, zero LDS/barriers) and `__shfl(..., Lane, 4)` on non-GFX9 wave32/wave64.
     */
    template <int Lane>
    __device__ __forceinline__ float wyQuadBcast(float v)
    {
#if defined(__GFX9__)
        constexpr int kPerm = Lane | (Lane << 2) | (Lane << 4) | (Lane << 6);
        return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), kPerm, 0xf, 0xf, true));
#else
        return __shfl(v, Lane, 4);
#endif
    }

    /**
     * @brief Direct GFX9 `v_fmac_f32_dpp` fused quad-broadcast + FMA (0-ULP bit-identical to `fmaf(wyQuadBcast<Lane>(a), b, acc)`).
     * Eliminates all `v_mov_b32_dpp` broadcast instructions in Phase A / O / B of WY state propagation.
     */
    template <int Lane>
    __device__ __forceinline__ void wyFmacQuadBcast(float &acc, float src0_lane, float src1_val) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if constexpr (Lane == 0)
            __asm__("v_fmac_f32_dpp %0, %1, %2 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(src0_lane), "v"(src1_val));
        else if constexpr (Lane == 1)
            __asm__("v_fmac_f32_dpp %0, %1, %2 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(src0_lane), "v"(src1_val));
        else if constexpr (Lane == 2)
            __asm__("v_fmac_f32_dpp %0, %1, %2 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(src0_lane), "v"(src1_val));
        else
            __asm__("v_fmac_f32_dpp %0, %1, %2 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(src0_lane), "v"(src1_val));
#else
        acc = fmaf(wyQuadBcast<Lane>(src0_lane), src1_val, acc);
#endif
    }

    /**
     * @brief Zero-S_hist 0-ULP bit-exact Quad-DPP BV=16 fused chunkwise WY carry-readout.
     *
     * Eliminates all per-chunk `S_hist` global writes/reads (9x state traffic cut;
     * 864 GiB saved across 262K tokens), all `U_corr` global writeback/re-reads, and
     * the separate readout phase + grid barrier, while beating staged `S_hist` WY in
     * wall-clock time via:
     *   - Phase A (`U_corr = U0 - W @ S` & `O_state = expG * (Q @ S)`): zero-LDS, zero-barrier
     *     quad-DPP broadcast of `W` and `Q` (`4` contiguous `float4`s/quad = 64B coalesced
     *     cache line per row), unconditional software-pipelined prefetch (`min(kb+16, DK-16)` ->
     *     true `vmcnt(2)` overlap with 128 FMAs), 4-deep `ds_read_b128(sS)` pipeline, and exact
     *     sequential `k = 0..127` order (0-ULP).
     *   - Phase O (`O_c = O_state + M_c @ U_corr`): zero-LDS, zero-barrier quad-DPP broadcast
     *     of strictly lower-triangular `M_c` with software-pipelined `float4` prefetch, eliding
     *     all 2,016/4,096 dead upper-triangle products (`j > r_row`) while `sK[0]` stays staged.
     *   - Phase B (`S' = exp(g_end) * S + K_dec^T @ U_corr`): `K[0..15]` prefetched before the
     *     `sU` barrier and overlapped across Phase O; multiply by `exp(g_end - g_j)` deferred
     *     into `stageK16` (zero `vmcnt(0)` stall before compute!); 2-deep `sK`/`sU` LDS pipeline
     *     with `2x4` register-resident `S` update, `0B` spills on `gfx906` & `gfx1100`.
     */
    __device__ __forceinline__ void phase6bWYStatePropAndOutput(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        const float *__restrict__ Q_compact,
        const float *__restrict__ K_compact,
        const float *__restrict__ W_in,
        const float *__restrict__ U0_in,
        const float *__restrict__ QKT_in,
        const float *__restrict__ G_meta)
    {
        const int nv = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        constexpr int C = kWyChunk, DK = 128, DV = 128, BV = 16;
        const int nk = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int qk_stride = __builtin_amdgcn_readfirstlane(nk * DK);
        const int v_stride = __builtin_amdgcn_readfirstlane(nv * DV);
        const int nchunks = __builtin_amdgcn_readfirstlane((live_rows + C - 1) / C);
        const int total_tasks = __builtin_amdgcn_readfirstlane(nv * (DV / BV));

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int h = __builtin_amdgcn_readfirstlane(task % nv);
            const int v_blk = __builtin_amdgcn_readfirstlane((task / nv) * BV);
            const int kh = __builtin_amdgcn_readfirstlane((h + inv.global_v_offset) % nk);
            float *S_ptr = inv.recurrence_state + static_cast<std::size_t>(h) * DV * DK;

            {
                const int stid = freshTid();
                auto *sSf = reinterpret_cast<float (*)[16]>(smem.wy_state.sS);
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass)
                {
                    const int idx = stid + pass * kThreads;
                    const int v = idx >> 5;
                    const int k4 = (idx & 31) * 4;
                    const float4 sv = *reinterpret_cast<const float4 *>(
                        S_ptr + static_cast<std::size_t>(v_blk + v) * DK + k4);
                    sSf[k4 + 0][v] = sv.x;
                    sSf[k4 + 1][v] = sv.y;
                    sSf[k4 + 2][v] = sv.z;
                    sSf[k4 + 3][v] = sv.w;
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (int cid = 0; cid < nchunks; ++cid)
            {
                const int t0 = cid * C;
                const int clen = min(C, live_rows - t0);
                const std::size_t ch_idx = static_cast<std::size_t>(cid) * nv + h;
                const float *gm = G_meta + ch_idx * kWyGMetaStride;

                // Phase A: Zero-LDS, zero-barrier, zero-branch Quad-DPP W @ S and Q @ S (exact sequential k=0..127!).
                // Clamping r_safe removes s_cbranch_execz around global_load_dwordx4 so LLVM SIInsertWaitcnts
                // emits true s_waitcnt vmcnt(2) HBM prefetch overlap across all 128 FMAs!
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                {
                    const int atid = freshTid();
                    const int r_row = atid >> 2;
                    const int vc4 = atid & 3;
                    const int r_safe = (r_row < clen) ? r_row : 0;
                    const float *w_row = W_in + ch_idx * (C * DK) + r_safe * DK + vc4 * 4;
                    const float *q_row = Q_compact + static_cast<std::size_t>(t0 + r_safe) * qk_stride +
                                         static_cast<std::size_t>(kh) * DK + vc4 * 4;

                    auto fmacPair = [&](auto lane_tag, float wv, float qv, const float4 &s4) __attribute__((always_inline)) {
                        constexpr int L = decltype(lane_tag)::value;
                        wyFmacQuadBcast<L>(a0, wv, s4.x); wyFmacQuadBcast<L>(a1, wv, s4.y);
                        wyFmacQuadBcast<L>(a2, wv, s4.z); wyFmacQuadBcast<L>(a3, wv, s4.w);
                        wyFmacQuadBcast<L>(o0, qv, s4.x); wyFmacQuadBcast<L>(o1, qv, s4.y);
                        wyFmacQuadBcast<L>(o2, qv, s4.z); wyFmacQuadBcast<L>(o3, qv, s4.w);
                    };

                    auto do16 = [&](int kb, const float4 &cw, const float4 &cq) __attribute__((always_inline)) {
                        float4 s0 = smem.wy_state.sS[kb + 0][vc4];
                        float4 s1 = smem.wy_state.sS[kb + 1][vc4];
                        auto doQuad4 = [&](auto lane_tag, int k0, bool load_next) __attribute__((always_inline)) {
                            const float4 s2 = smem.wy_state.sS[k0 + 2][vc4];
                            fmacPair(lane_tag, cw.x, cq.x, s0);
                            const float4 s3 = smem.wy_state.sS[k0 + 3][vc4];
                            fmacPair(lane_tag, cw.y, cq.y, s1);
                            if (load_next)
                            {
                                s0 = smem.wy_state.sS[k0 + 4][vc4];
                                s1 = smem.wy_state.sS[k0 + 5][vc4];
                            }
                            fmacPair(lane_tag, cw.z, cq.z, s2);
                            fmacPair(lane_tag, cw.w, cq.w, s3);
                        };
                        doQuad4(std::integral_constant<int, 0>{}, kb + 0, true);
                        doQuad4(std::integral_constant<int, 1>{}, kb + 4, true);
                        doQuad4(std::integral_constant<int, 2>{}, kb + 8, true);
                        doQuad4(std::integral_constant<int, 3>{}, kb + 12, false);
                    };

                    // 2-stage ping-pong (kb += 32) + AMDGPU sched_barrier(0): defeats LLVM GVN un-pipelining
                    // and guarantees true s_waitcnt vmcnt(2) HBM prefetch overlap across all 128 FMAs with 0B spills!
                    float4 w0 = *reinterpret_cast<const float4 *>(w_row + 0);
                    float4 q0 = *reinterpret_cast<const float4 *>(q_row + 0);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    #pragma unroll 1
                    for (int kb = 0; kb < DK; kb += 32)
                    {
                        const float4 w1 = *reinterpret_cast<const float4 *>(w_row + kb + 16);
                        const float4 q1 = *reinterpret_cast<const float4 *>(q_row + kb + 16);
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                        do16(kb, w0, q0);
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                        const int nkb = (kb + 32 < DK) ? (kb + 32) : (DK - 16);
                        w0 = *reinterpret_cast<const float4 *>(w_row + nkb);
                        q0 = *reinterpret_cast<const float4 *>(q_row + nkb);
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                        do16(kb + 16, w1, q1);
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                    }
                }

                // Publish U_corr into non-overlaid sU + sDec[64] in ONE single barrier (sS stays intact!)
                {
                    const int utid = freshTid();
                    const int r_row = utid >> 2;
                    const int vc4 = utid & 3;
                    if (utid < C)
                        smem.wy_state.sDec[utid] = (utid < clen) ? gm[C + utid] : 0.0f;
                    float4 u_corr = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (r_row < clen)
                    {
                        const float *u0_src = U0_in + ch_idx * (C * DV);
                        const float4 uv = *reinterpret_cast<const float4 *>(
                            u0_src + r_row * DV + v_blk + vc4 * 4);
                        const float eg = gm[r_row];
                        u_corr = make_float4(uv.x - a0, uv.y - a1, uv.z - a2, uv.w - a3);
                        o0 *= eg; o1 *= eg; o2 *= eg; o3 *= eg;
                    }
                    smem.wy_state.sU[r_row][vc4] = u_corr;
                }
                __syncthreads();

                // Phase O: Zero-LDS, zero-barrier, branchless-pipelined Quad-DPP lower-triangular M_c @ sU!
                {
                    const int otid = freshTid();
                    const int r_row = otid >> 2;
                    const int vc4 = otid & 3;
                    if (r_row < clen)
                    {
                        const float *m_row = QKT_in + ch_idx * (C * C) + r_row * C + vc4 * 4;
                        float4 cm = *reinterpret_cast<const float4 *>(m_row);
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                        #pragma unroll 1
                        for (int jb = 0; jb <= r_row; jb += 16)
                        {
                            const int njb = (jb + 16 <= r_row) ? (jb + 16) : jb;
                            const float4 nm = *reinterpret_cast<const float4 *>(m_row + njb);
#if defined(__HIP_DEVICE_COMPILE__)
                            __builtin_amdgcn_sched_barrier(0);
#endif
                            const int rem = r_row - jb;
                            auto fmacU = [&](auto lane_tag, float mv, const float4 &uv) __attribute__((always_inline)) {
                                constexpr int L = decltype(lane_tag)::value;
                                wyFmacQuadBcast<L>(o0, mv, uv.x); wyFmacQuadBcast<L>(o1, mv, uv.y);
                                wyFmacQuadBcast<L>(o2, mv, uv.z); wyFmacQuadBcast<L>(o3, mv, uv.w);
                            };
                            if (rem >= 15)
                            {
                                float4 u0 = smem.wy_state.sU[jb + 0][vc4];
                                float4 u1 = smem.wy_state.sU[jb + 1][vc4];
                                auto doM4 = [&](auto lane_tag, int j0, bool load_next) __attribute__((always_inline)) {
                                    const float4 u2 = smem.wy_state.sU[j0 + 2][vc4];
                                    fmacU(lane_tag, cm.x, u0);
                                    const float4 u3 = smem.wy_state.sU[j0 + 3][vc4];
                                    fmacU(lane_tag, cm.y, u1);
                                    if (load_next)
                                    {
                                        u0 = smem.wy_state.sU[j0 + 4][vc4];
                                        u1 = smem.wy_state.sU[j0 + 5][vc4];
                                    }
                                    fmacU(lane_tag, cm.z, u2);
                                    fmacU(lane_tag, cm.w, u3);
                                };
                                doM4(std::integral_constant<int, 0>{}, jb + 0, true);
                                doM4(std::integral_constant<int, 1>{}, jb + 4, true);
                                doM4(std::integral_constant<int, 2>{}, jb + 8, true);
                                doM4(std::integral_constant<int, 3>{}, jb + 12, false);
                            }
                            else
                            {
                                // Pipelined 4-deep ds_read_b128 + direct v_fmac_f32_dpp on full sub-quads & bit-exact masked tail.
                                auto doM4Tail = [&](auto lane_tag, int j0) __attribute__((always_inline)) {
                                    constexpr int L = decltype(lane_tag)::value;
                                    if (j0 + 3 <= r_row)
                                    {
                                        const float4 u0 = smem.wy_state.sU[j0 + 0][vc4];
                                        const float4 u1 = smem.wy_state.sU[j0 + 1][vc4];
                                        const float4 u2 = smem.wy_state.sU[j0 + 2][vc4];
                                        const float4 u3 = smem.wy_state.sU[j0 + 3][vc4];
                                        fmacU(lane_tag, cm.x, u0);
                                        fmacU(lane_tag, cm.y, u1);
                                        fmacU(lane_tag, cm.z, u2);
                                        fmacU(lane_tag, cm.w, u3);
                                    }
                                    else
                                    {
                                        const float4 u0 = smem.wy_state.sU[j0 + 0][vc4];
                                        const float4 u1 = smem.wy_state.sU[j0 + 1][vc4];
                                        const float c0 = wyQuadBcast<L>(cm.x), c1 = wyQuadBcast<L>(cm.y);
                                        const float4 u2 = smem.wy_state.sU[j0 + 2][vc4];
                                        const float4 u3 = smem.wy_state.sU[j0 + 3][vc4];
                                        const float c2 = wyQuadBcast<L>(cm.z), c3 = wyQuadBcast<L>(cm.w);
                                        const bool m0 = (j0 + 0 <= r_row), m1 = (j0 + 1 <= r_row);
                                        const bool m2 = (j0 + 2 <= r_row), m3 = (j0 + 3 <= r_row);
                                        o0 = m0 ? fmaf(c0, u0.x, o0) : o0; o1 = m0 ? fmaf(c0, u0.y, o1) : o1;
                                        o2 = m0 ? fmaf(c0, u0.z, o2) : o2; o3 = m0 ? fmaf(c0, u0.w, o3) : o3;
                                        o0 = m1 ? fmaf(c1, u1.x, o0) : o0; o1 = m1 ? fmaf(c1, u1.y, o1) : o1;
                                        o2 = m1 ? fmaf(c1, u1.z, o2) : o2; o3 = m1 ? fmaf(c1, u1.w, o3) : o3;
                                        o0 = m2 ? fmaf(c2, u2.x, o0) : o0; o1 = m2 ? fmaf(c2, u2.y, o1) : o1;
                                        o2 = m2 ? fmaf(c2, u2.z, o2) : o2; o3 = m2 ? fmaf(c2, u2.w, o3) : o3;
                                        o0 = m3 ? fmaf(c3, u3.x, o0) : o0; o1 = m3 ? fmaf(c3, u3.y, o1) : o1;
                                        o2 = m3 ? fmaf(c3, u3.z, o2) : o2; o3 = m3 ? fmaf(c3, u3.w, o3) : o3;
                                    }
                                };
                                doM4Tail(std::integral_constant<int, 0>{}, jb + 0);
                                if (rem >= 4) doM4Tail(std::integral_constant<int, 1>{}, jb + 4);
                                if (rem >= 8) doM4Tail(std::integral_constant<int, 2>{}, jb + 8);
                                if (rem >= 12) doM4Tail(std::integral_constant<int, 3>{}, jb + 12);
                            }
#if defined(__HIP_DEVICE_COMPILE__)
                            __builtin_amdgcn_sched_barrier(0);
#endif
                            cm = nm;
                        }
                        *reinterpret_cast<float4 *>(
                            inv.attn_output + static_cast<std::size_t>(t0 + r_row) * v_stride +
                            static_cast<std::size_t>(h) * DV + v_blk + vc4 * 4) = make_float4(o0, o1, o2, o3);
                    }
                }

                // Phase B: Zero-LDS K Quad-DPP + Zero Loop Barriers + 4-deep sU LDS pipeline (0-ULP sequential j=0..clen-1!).
                // Each 4-lane quad shares kp (2 K-dims); lane bvc loads coalesced float2 K[j+bvc][2*kp..2*kp+1]
                // directly from L2-hot K_compact (128B contiguous per row/wave!), eliminating sK LDS & 32 barriers!
                {
                    const int btid = freshTid();
                    const int kp = btid >> 2;
                    const int bvc = btid & 3;
                    const float cdec = gm[2 * C];
                    const float4 s0 = smem.wy_state.sS[kp * 2 + 0][bvc];
                    const float4 s1 = smem.wy_state.sS[kp * 2 + 1][bvc];
                    float sr00 = s0.x * cdec, sr01 = s0.y * cdec, sr02 = s0.z * cdec, sr03 = s0.w * cdec;
                    float sr10 = s1.x * cdec, sr11 = s1.y * cdec, sr12 = s1.z * cdec, sr13 = s1.w * cdec;

                    const float *k_col = K_compact + static_cast<std::size_t>(t0) * qk_stride +
                                         static_cast<std::size_t>(kh) * DK + kp * 2;
                    auto loadK4 = [&](int j0) __attribute__((always_inline)) -> float2 {
                        return *reinterpret_cast<const float2 *>(
                            k_col + static_cast<std::size_t>(j0 + bvc) * qk_stride);
                    };
                    auto do4 = [&](int j0, float2 kv_raw) __attribute__((always_inline)) {
                        const float d = smem.wy_state.sDec[j0 + bvc];
                        float kx = kv_raw.x * d;
                        float ky = kv_raw.y * d;
                        const float4 u0 = smem.wy_state.sU[j0 + 0][bvc];
                        const float4 u1 = smem.wy_state.sU[j0 + 1][bvc];
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        // Explicit 2-cycle GFX9 VALU->DPP hazard separation after v_mul_f32 writes DPP src0.
                        __asm__ volatile("s_nop 1" : "+v"(kx), "+v"(ky));
#endif
                        auto stepL = [&](auto lane_tag, const float4 &u) __attribute__((always_inline)) {
                            constexpr int L = decltype(lane_tag)::value;
                            wyFmacQuadBcast<L>(sr00, kx, u.x); wyFmacQuadBcast<L>(sr01, kx, u.y);
                            wyFmacQuadBcast<L>(sr02, kx, u.z); wyFmacQuadBcast<L>(sr03, kx, u.w);
                            wyFmacQuadBcast<L>(sr10, ky, u.x); wyFmacQuadBcast<L>(sr11, ky, u.y);
                            wyFmacQuadBcast<L>(sr12, ky, u.z); wyFmacQuadBcast<L>(sr13, ky, u.w);
                        };
                        const float4 u2 = smem.wy_state.sU[j0 + 2][bvc];
                        stepL(std::integral_constant<int, 0>{}, u0);
                        const float4 u3 = smem.wy_state.sU[j0 + 3][bvc];
                        stepL(std::integral_constant<int, 1>{}, u1);
                        stepL(std::integral_constant<int, 2>{}, u2);
                        stepL(std::integral_constant<int, 3>{}, u3);
                    };

                    const int full8 = clen & ~7;
                    if (full8 > 0)
                    {
                        float2 k0 = loadK4(0);
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                        #pragma unroll 1
                        for (int j = 0; j < full8; j += 8)
                        {
                            const float2 k1 = loadK4(j + 4);
#if defined(__HIP_DEVICE_COMPILE__)
                            __builtin_amdgcn_sched_barrier(0);
#endif
                            do4(j + 0, k0);
#if defined(__HIP_DEVICE_COMPILE__)
                            __builtin_amdgcn_sched_barrier(0);
#endif
                            const int nj = (j + 8 < full8) ? (j + 8) : (full8 - 4);
                            k0 = loadK4(nj);
#if defined(__HIP_DEVICE_COMPILE__)
                            __builtin_amdgcn_sched_barrier(0);
#endif
                            do4(j + 4, k1);
#if defined(__HIP_DEVICE_COMPILE__)
                            __builtin_amdgcn_sched_barrier(0);
#endif
                        }
                    }
                    #pragma unroll 1
                    for (int j = full8; j < clen; ++j)
                    {
                        const float d = smem.wy_state.sDec[j];
                        const float2 kv = *reinterpret_cast<const float2 *>(
                            k_col + static_cast<std::size_t>(j) * qk_stride);
                        const float4 u = smem.wy_state.sU[j][bvc];
                        const float kx = kv.x * d;
                        const float ky = kv.y * d;
                        sr00 = fmaf(kx, u.x, sr00); sr01 = fmaf(kx, u.y, sr01);
                        sr02 = fmaf(kx, u.z, sr02); sr03 = fmaf(kx, u.w, sr03);
                        sr10 = fmaf(ky, u.x, sr10); sr11 = fmaf(ky, u.y, sr11);
                        sr12 = fmaf(ky, u.z, sr12); sr13 = fmaf(ky, u.w, sr13);
                    }
                    // Each thread overwrites only its own sS[kp*2 + 0/1][bvc]; 1 barrier publishes sS for next chunk!
                    smem.wy_state.sS[kp * 2 + 0][bvc] = make_float4(sr00, sr01, sr02, sr03);
                    smem.wy_state.sS[kp * 2 + 1][bvc] = make_float4(sr10, sr11, sr12, sr13);
                    __syncthreads();
                }
            }

            {
                const int stid = freshTid();
                auto *sSf = reinterpret_cast<float (*)[16]>(smem.wy_state.sS);
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass)
                {
                    const int idx = stid + pass * kThreads;
                    const int v = idx >> 5;
                    const int k4 = (idx & 31) * 4;
                    *reinterpret_cast<float4 *>(S_ptr + static_cast<std::size_t>(v_blk + v) * DK + k4) =
                        make_float4(sSf[k4 + 0][v], sSf[k4 + 1][v], sSf[k4 + 2][v], sSf[k4 + 3][v]);
                }
            }
            __syncthreads();
        }
    }

    /**
     * @brief Exact deterministic 32-lane butterfly all-reduce of two floats simultaneously.
     *
     * On GFX9, interleaves `a` and `b` through VALU DPP instructions (`quad_perm` for
     * XOR 1 & 2, `row_half_mirror` for XOR 4 on quads, `row_mirror` for XOR 8 on
     * half-rows, with explicit 2-cycle VALU->DPP hazard spacing) followed by one
     * `ds_swizzle` XOR 16. Every lane computes the exact identical butterfly tree sum
     * without LDS latency on the first four stages.
     */
    __device__ __forceinline__ void reduce32DualButterfly(float &a, float &b)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        __asm__ volatile(
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 0\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 0\n\t"
            "v_add_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %1, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 0\n\t"
            "v_add_f32_dpp %0, %0, %0 row_mirror row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %1, %1, %1 row_mirror row_mask:0xf bank_mask:0xf\n\t"
            : "+v"(a), "+v"(b));
        a += __uint_as_float(__hip_ds_swizzle_N<(16 << 10) | 0x1F>(__float_as_uint(a)));
        b += __uint_as_float(__hip_ds_swizzle_N<(16 << 10) | 0x1F>(__float_as_uint(b)));
#else
        a += shflXor32(a, 1);  b += shflXor32(b, 1);
        a += shflXor32(a, 2);  b += shflXor32(b, 2);
        a += shflXor32(a, 4);  b += shflXor32(b, 4);
        a += shflXor32(a, 8);  b += shflXor32(b, 8);
        a += shflXor32(a, 16); b += shflXor32(b, 16);
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /** @brief Exact deterministic 16-lane pure-DPP butterfly all-reduce (zero ds_swizzle!). */
    __device__ __forceinline__ float reduce16Butterfly(float a)
    {
        __asm__ volatile(
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 row_mirror row_mask:0xf bank_mask:0xf\n\t"
            : "+v"(a));
        return a;
    }
#endif

    // =========================================================================
    // Phase 6 (Short, live_rows < 192): Exact Deterministic Serial Per-Head Recurrence
    //   GFX9: 16 lanes/K-row x 1 V-row/thread (2x float4 state) -> 16 V-cols/CTA,
    //         pure 4-stage VALU DPP reduction (zero ds_swizzle!) + double-buffered TILE_T=8!
    //   Other: portable 32 lanes/K-row x 2 V-rows/thread -> 16 V-cols/CTA.
    // =========================================================================
    __device__ __forceinline__ void phase6SerialRecurrence(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        const float *__restrict__ Q_compact,
        const float *__restrict__ K_compact,
        const float *__restrict__ serial_dec_bet)
    {
        constexpr int DK = 128, DV = 128, CPB = 16;
        const int tid = freshTid();
        const int nv = inv.n_v_heads;
        const int nk = inv.n_k_heads;
        const int qk_stride = nk * DK;
        const int v_in_stride = inv.w_qkv.n;
        const int v_in_off = 2 * qk_stride;
        const int v_out_stride = nv * DV;
        const int total_tasks = nv * (DV / CPB);
        const std::size_t bet_base = static_cast<std::size_t>(nv) * static_cast<std::size_t>(live_rows);

#if defined(__GFX9__)
        constexpr int TILE_T = 8;
        const int v_loc = tid >> 4;   // 0..15 (16 V-cols/CTA, 1 V-row/thread!)
        const int kp = tid & 15;      // 0..15 (16 lanes x 2 float4 = 128 K-dims!)

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int h = task % nv;
            const int v_blk = (task / nv) * CPB;
            const int vi = v_blk + v_loc;
            const int kh = (h + inv.global_v_offset) % nk;
            float *S_r = inv.recurrence_state + (static_cast<std::size_t>(h) * DV + vi) * DK + kp * 8;
            float4 s0 = *reinterpret_cast<const float4 *>(S_r);
            float4 s1 = *reinterpret_cast<const float4 *>(S_r + 4);

            if (tid < live_rows)
            {
                const std::size_t h_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(live_rows) + static_cast<std::size_t>(tid);
                smem.serial.g_dec[tid] = serial_dec_bet[h_off];
                smem.serial.g_bet[tid] = serial_dec_bet[bet_base + h_off];
            }
            auto loadT = [&](int t0, int tc, float4 &pq, float4 &pk, float4 &pv4) __attribute__((always_inline)) {
                const int tr = tid >> 5, k4 = tid & 31;
                if (tr < tc)
                {
                    const std::size_t base = static_cast<std::size_t>(t0 + tr) * qk_stride + static_cast<std::size_t>(kh) * DK + k4 * 4;
                    pq = *reinterpret_cast<const float4 *>(Q_compact + base);
                    pk = *reinterpret_cast<const float4 *>(K_compact + base);
                }
                if (tid < tc * 4)
                {
                    const int vr = tid >> 2, vc4 = tid & 3;
                    pv4 = *reinterpret_cast<const float4 *>(
                        inv.gdn_recurrence_in +
                        static_cast<std::size_t>(t0 + vr) * v_in_stride + v_in_off + static_cast<std::size_t>(h) * DV + v_blk + vc4 * 4);
                }
            };
            auto stageT = [&](int buf, int tc, float4 pq, float4 pk, float4 pv4) __attribute__((always_inline)) {
                const int tr = tid >> 5, k4 = tid & 31;
                if (tr < tc)
                {
                    smem.serial.q_tile[buf][tr][k4] = pq;
                    smem.serial.k_tile[buf][tr][k4] = pk;
                }
                if (tid < tc * 4)
                {
                    smem.serial.v_tile4[buf][tid >> 2][tid & 3] = pv4;
                }
            };
            float4 pq{}, pk{}, pv4{};
            const int tc0 = min(TILE_T, live_rows);
            loadT(0, tc0, pq, pk, pv4);
            stageT(0, tc0, pq, pk, pv4);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int t0 = 0; t0 < live_rows; t0 += TILE_T)
            {
                const int t_cnt = min(TILE_T, live_rows - t0);
                const int nxt_cnt = (t0 + TILE_T < live_rows) ? min(TILE_T, live_rows - (t0 + TILE_T)) : 0;
                if (nxt_cnt > 0) loadT(t0 + TILE_T, nxt_cnt, pq, pk, pv4);

                #pragma unroll 1
                for (int tr = 0; tr < t_cnt; ++tr)
                {
                    const float dec = smem.serial.g_dec[t0 + tr];
                    const float bet = smem.serial.g_bet[t0 + tr];
                    const float4 ka0 = smem.serial.k_tile[cur][tr][kp * 2 + 0];
                    const float4 ka1 = smem.serial.k_tile[cur][tr][kp * 2 + 1];
                    const float4 qa0 = smem.serial.q_tile[cur][tr][kp * 2 + 0];
                    const float4 qa1 = smem.serial.q_tile[cur][tr][kp * 2 + 1];

                    s0.x *= dec; s0.y *= dec; s0.z *= dec; s0.w *= dec;
                    s1.x *= dec; s1.y *= dec; s1.z *= dec; s1.w *= dec;

                    float kv = fmaf(s0.x, ka0.x, fmaf(s0.y, ka0.y, fmaf(s0.z, ka0.z, s0.w * ka0.w)))
                             + fmaf(s1.x, ka1.x, fmaf(s1.y, ka1.y, fmaf(s1.z, ka1.z, s1.w * ka1.w)));
                    kv = reduce16Butterfly(kv);

                    const float d = (smem.serial.v_tile[cur][tr][v_loc] - kv) * bet;
                    s0.x = fmaf(ka0.x, d, s0.x); s0.y = fmaf(ka0.y, d, s0.y);
                    s0.z = fmaf(ka0.z, d, s0.z); s0.w = fmaf(ka0.w, d, s0.w);
                    s1.x = fmaf(ka1.x, d, s1.x); s1.y = fmaf(ka1.y, d, s1.y);
                    s1.z = fmaf(ka1.z, d, s1.z); s1.w = fmaf(ka1.w, d, s1.w);

                    float ov = fmaf(s0.x, qa0.x, fmaf(s0.y, qa0.y, fmaf(s0.z, qa0.z, s0.w * qa0.w)))
                             + fmaf(s1.x, qa1.x, fmaf(s1.y, qa1.y, fmaf(s1.z, qa1.z, s1.w * qa1.w)));
                    ov = reduce16Butterfly(ov);

                    if (kp == 0)
                        smem.serial.o_tile[cur][tr][v_loc] = ov;
                }
                const int obuf = cur;
                if (nxt_cnt > 0)
                {
                    cur ^= 1;
                    stageT(cur, nxt_cnt, pq, pk, pv4);
                }
                __syncthreads();
                if (tid < t_cnt * 4)
                {
                    const int orow = tid >> 2, oc4 = tid & 3;
                    *reinterpret_cast<float4 *>(
                        inv.attn_output + static_cast<std::size_t>(t0 + orow) * v_out_stride +
                        static_cast<std::size_t>(h) * DV + v_blk + oc4 * 4) = smem.serial.o_tile4[obuf][orow][oc4];
                }
            }

            *reinterpret_cast<float4 *>(S_r) = s0;
            *reinterpret_cast<float4 *>(S_r + 4) = s1;
            __syncthreads();
        }
#else
        constexpr int TILE_T = 16;
        const int v_loc = tid >> 5;
        const int kp = tid & 31;

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int h = task % nv;
            const int v_blk = (task / nv) * CPB;
            const int vi0 = v_blk + v_loc;
            const int vi1 = vi0 + 8;
            const int kh = (h + inv.global_v_offset) % nk;
            float *S_r0 = inv.recurrence_state + (static_cast<std::size_t>(h) * DV + vi0) * DK + kp * 4;
            float *S_r1 = inv.recurrence_state + (static_cast<std::size_t>(h) * DV + vi1) * DK + kp * 4;
            float4 s0 = *reinterpret_cast<const float4 *>(S_r0);
            float4 s1 = *reinterpret_cast<const float4 *>(S_r1);

            if (tid < live_rows)
            {
                const std::size_t h_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(live_rows) + static_cast<std::size_t>(tid);
                smem.serial.g_dec[tid] = serial_dec_bet[h_off];
                smem.serial.g_bet[tid] = serial_dec_bet[bet_base + h_off];
            }
            __syncthreads();

            #pragma unroll 1
            for (int t0 = 0; t0 < live_rows; t0 += TILE_T)
            {
                const int t_cnt = min(TILE_T, live_rows - t0);
                for (int idx = tid; idx < t_cnt * 32; idx += kThreads)
                {
                    const int tr = idx >> 5, k4 = idx & 31;
                    const std::size_t base = static_cast<std::size_t>(t0 + tr) * qk_stride + static_cast<std::size_t>(kh) * DK + k4 * 4;
                    smem.serial.q_tile[tr][k4] = *reinterpret_cast<const float4 *>(Q_compact + base);
                    smem.serial.k_tile[tr][k4] = *reinterpret_cast<const float4 *>(K_compact + base);
                }
                for (int idx = tid; idx < t_cnt * CPB; idx += kThreads)
                {
                    const int tr = idx >> 4, vc = idx & 15;
                    smem.serial.v_tile[tr][vc] = inv.gdn_recurrence_in[
                        static_cast<std::size_t>(t0 + tr) * v_in_stride + v_in_off + static_cast<std::size_t>(h) * DV + v_blk + vc];
                }
                __syncthreads();

                #pragma unroll 1
                for (int tr = 0; tr < t_cnt; ++tr)
                {
                    const float dec = smem.serial.g_dec[t0 + tr];
                    const float bet = smem.serial.g_bet[t0 + tr];
                    const float4 ka = smem.serial.k_tile[tr][kp];
                    const float4 qa = smem.serial.q_tile[tr][kp];

                    s0.x *= dec; s0.y *= dec; s0.z *= dec; s0.w *= dec;
                    s1.x *= dec; s1.y *= dec; s1.z *= dec; s1.w *= dec;

                    float kv0 = fmaf(s0.x, ka.x, fmaf(s0.y, ka.y, fmaf(s0.z, ka.z, s0.w * ka.w)));
                    float kv1 = fmaf(s1.x, ka.x, fmaf(s1.y, ka.y, fmaf(s1.z, ka.z, s1.w * ka.w)));
                    reduce32DualButterfly(kv0, kv1);

                    const float d0 = (smem.serial.v_tile[tr][v_loc] - kv0) * bet;
                    const float d1 = (smem.serial.v_tile[tr][v_loc + 8] - kv1) * bet;
                    s0.x = fmaf(ka.x, d0, s0.x); s0.y = fmaf(ka.y, d0, s0.y);
                    s0.z = fmaf(ka.z, d0, s0.z); s0.w = fmaf(ka.w, d0, s0.w);
                    s1.x = fmaf(ka.x, d1, s1.x); s1.y = fmaf(ka.y, d1, s1.y);
                    s1.z = fmaf(ka.z, d1, s1.z); s1.w = fmaf(ka.w, d1, s1.w);

                    float ov0 = fmaf(s0.x, qa.x, fmaf(s0.y, qa.y, fmaf(s0.z, qa.z, s0.w * qa.w)));
                    float ov1 = fmaf(s1.x, qa.x, fmaf(s1.y, qa.y, fmaf(s1.z, qa.z, s1.w * qa.w)));
                    reduce32DualButterfly(ov0, ov1);

                    if (kp == 0)
                    {
                        const std::size_t out_base = static_cast<std::size_t>(t0 + tr) * v_out_stride + static_cast<std::size_t>(h) * DV;
                        inv.attn_output[out_base + vi0] = ov0;
                        inv.attn_output[out_base + vi1] = ov1;
                    }
                }
                __syncthreads();
            }

            *reinterpret_cast<float4 *>(S_r0) = s0;
            *reinterpret_cast<float4 *>(S_r1) = s1;
            __syncthreads();
        }
#endif
    }

    // =========================================================================
    // Phase 6d: Fused GatedRMSNorm(attn_output, Z, gamma) + SingleQ8(gdn_out)
    //   8 heads/CTA (32 lanes/head x float4 = 128 dims), ZERO __syncthreads()!
    // =========================================================================
    __device__ __forceinline__ void phase6dGatedNormSingleQ8(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        int8_t *__restrict__ out_q8,
        float *__restrict__ out_scales)
    {
        (void)smem;
        const int tid = freshTid();
        const int sg = tid >> 5;   // 0..7 (8 heads per CTA!)
        const int lane = tid & 31; // 0..31 (4 floats per lane = 128 dims!)
        const int nv = inv.n_v_heads;
        const int total_heads = live_rows * nv;
        const int total_ctas = (total_heads + 7) / 8;
        const float4 gam4 = *reinterpret_cast<const float4 *>(inv.ssm_norm_gamma + lane * 4);
        const float4 g_eff = inv.ssm_norm_subtract_one
            ? make_float4(1.0f + gam4.x, 1.0f + gam4.y, 1.0f + gam4.z, 1.0f + gam4.w)
            : gam4;
        using f32x4 = float __attribute__((ext_vector_type(4)));

        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int hi = c * 8 + sg;
            if (hi >= total_heads) continue;
            const std::size_t v_off = static_cast<std::size_t>(hi) * 32u + static_cast<std::size_t>(lane);
            const float4 v = reinterpret_cast<const float4 *>(inv.attn_output)[v_off];
            const f32x4 zr = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(inv.z_out) + v_off);
            const float4 z = make_float4(zr[0], zr[1], zr[2], zr[3]);
            float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            sq += shflXor32(sq, 16); sq += shflXor32(sq, 8);
            sq += shflXor32(sq, 4);  sq += shflXor32(sq, 2); sq += shflXor32(sq, 1);
            const float inv_rms = rsqrtf(device_fp32_contract::add(sq * (1.0f / 128.0f), inv.ssm_norm_eps));
            auto act = [&](float zv) __attribute__((always_inline)) -> float {
                return (inv.ssm_norm_activation == GatedNormActivation::SiLU)
                    ? (zv / (1.0f + __expf(-zv)))
                    : (1.0f / (1.0f + __expf(-zv)));
            };
            const float4 out_val = make_float4(
                (v.x * inv_rms) * g_eff.x * act(z.x),
                (v.y * inv_rms) * g_eff.y * act(z.y),
                (v.z * inv_rms) * g_eff.z * act(z.z),
                (v.w * inv_rms) * g_eff.w * act(z.w));
            if (!inv.skip_attn_output_store)
                reinterpret_cast<float4 *>(inv.attn_output)[v_off] = out_val;
            const std::size_t blk_off = static_cast<std::size_t>(hi) * 4u + static_cast<std::size_t>(lane >> 3);
            quantizeFloat4Group8(out_val, reinterpret_cast<std::uint32_t *>(out_q8), out_scales, v_off, blk_off);
        }
    }

    // =========================================================================
    // Phase 7b: Optional Split-K Reduce for ssm_out (when SK > 1 on C2)
    // =========================================================================
    __device__ __forceinline__ void phase7bReduceOutProj(
        const PrefillGDNInvocation &inv,
        const float *__restrict__ partials,
        int live_rows, int sk)
    {
        const int H = inv.hidden;
        const int total_vec = live_rows * (H / 4);
        const int tid = freshTid();
        const int total_ctas = (total_vec + kThreads - 1) / kThreads;
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int vi = c * kThreads + tid;
            if (vi >= total_vec) continue;
            const int row = vi / (H / 4);
            const int col4 = (vi - row * (H / 4)) * 4;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const std::size_t out_plane_stride = static_cast<std::size_t>(splitKCompactPlaneStrideRows(live_rows));
            for (int s = 0; s < sk; ++s)
            {
                const float4 p = *reinterpret_cast<const float4 *>(
                    partials + (static_cast<std::size_t>(s) * out_plane_stride + row) * H + col4);
                acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
            }
            *reinterpret_cast<float4 *>(inv.attn_proj_out + static_cast<std::size_t>(row) * H + col4) = acc;
        }
    }

    // =========================================================================

    // =========================================================================
    // Complete Persistent Cooperative Per-Layer Pre-Attention Full GDN Kernel
    // =========================================================================
    template <detail::GDNKernelMode Mode, bool ShortChunk, bool SkipHC = false>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, (Mode == detail::GDNKernelMode::General) ? 2 : 3)
#else
    __global__ __launch_bounds__(kThreads, (Mode == detail::GDNKernelMode::General) ? 1 : 2)
#endif
    void rocmRetainedPrefillGDNKernel(PrefillGDNInvocation inv)
    {
        constexpr bool GeneralCodebooks = (Mode == detail::GDNKernelMode::General);
        __shared__ PrefillGDNShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0) return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };

        if constexpr (SkipHC)
        {
            constexpr bool kPadMixedQ8Skip = (!ShortChunk && Mode != detail::GDNKernelMode::General);
            const unsigned skip_pad_blocks = (kPadMixedQ8Skip && inv.w_a.encoding != WeightEncoding::NativeQuantised &&
                                              inv.w_b.encoding != WeightEncoding::NativeQuantised) ? 2u : 0u;
            auto *skip_scratch = static_cast<std::uint8_t *>(inv.scratch);
            phaseSkipHCPrefixQuantizeMixed(inv, live_rows,
                reinterpret_cast<int8_t *>(skip_scratch + inv.scratch_off[kOffMixedQ8]),
                reinterpret_cast<float *>(skip_scratch + inv.scratch_off[kOffMixedScales]),
                skip_pad_blocks * 32u);
            if constexpr (!ShortChunk && Mode != detail::GDNKernelMode::General)
                resetDynTileCounter<0u>(inv.scratch, gridDim.x);
            prefillGridSync<4u>(inv.scratch);
        }
        else
        {
        // --- Phase 1: Optional previous HC write + BranchRMSNorm + SingleQ8(norm) + FP32 Injection partials ---
        auto *inj_partials = reinterpret_cast<float *>(sp(kOffInjPartials));
        auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.row_capacity) * 16u;
        const bool use_fused_p3 = (!GeneralCodebooks || inv.hc_up.quantised.codebook_id == 19) && ((inv.hidden & 63) == 0);
        const bool need_norm_fp32 = !use_fused_p3 ||
            (GeneralCodebooks && inv.injection.encoding != WeightEncoding::Absent &&
             inv.injection.encoding != WeightEncoding::FP32 && inv.injection_out != nullptr);
        const bool pad_norm_q8 = (!GeneralCodebooks && !ShortChunk &&
            __builtin_amdgcn_readfirstlane(static_cast<int>(inv.hc_down.quantised.codebook_id)) == 19);
        const unsigned norm_pad_blocks = pad_norm_q8 ? 2u : 0u;
        phase1HCWriteNormQ8Inj<ShortChunk, !GeneralCodebooks>(inv, smem, live_rows,
            reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
            reinterpret_cast<float *>(sp(kOffNormScales)),
            inj_partials, inv_rms_buf, !need_norm_fp32, norm_pad_blocks * 32u);
        prefillGridSync<0u>(inv.scratch);
        phase1bReduceInject(inv, inj_partials, live_rows);

#if defined(LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL
        if constexpr (GeneralCodebooks)
        {
            if (inv.injection.encoding != WeightEncoding::Absent &&
                inv.injection.encoding != WeightEncoding::FP32 &&
                inv.injection_out)
            {
                GDNDecoder decoder = makeGDNDecoder(inv.iq_tables);
                phaseSmallProjection<true>(smem, decoder, inv.normalized_out,
                    reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<float *>(sp(kOffNormScales)),
                    inv.injection, inv.injection_out, live_rows, inv.hidden * 4, 0, static_cast<int>(gridDim.x));
                prefillGridSync<1u>(inv.scratch);
            }
        }
#endif

        // --- Phase 2: HC Down ---
        const int sk_down = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
        {
            auto *norm_q8 = reinterpret_cast<int8_t *>(sp(kOffNormQ8));
            auto *norm_scales = reinterpret_cast<float *>(sp(kOffNormScales));
            auto *down_partials = reinterpret_cast<float *>(sp(kOffDownPartials));
            if constexpr (!GeneralCodebooks)
            {
                const int tiles = q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.low_rank) * sk_down;
                const int norm_bpr_stride = ((inv.hidden * 4) >> 5) + static_cast<int>(norm_pad_blocks);
                phaseFastDenseGemmDispatch<Mode, ShortChunk>(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                    down_partials, live_rows, inv.low_rank, inv.hidden * 4, sk_down, 0, tiles, live_rows, norm_bpr_stride);
            }
            else
            {
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL
                const int cb = inv.hc_down.quantised.codebook_id;
                if (cb == 19)
                {
                    const int tiles = q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.low_rank) * sk_down;
                    phaseFastDenseGemmDispatch<Mode, ShortChunk>(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, live_rows, inv.low_rank, inv.hidden * 4, sk_down, 0, tiles, live_rows);
                }
                else
                {
                    GDNDecoder decoder = makeGDNDecoder(inv.iq_tables);
                    phaseGeneralGemm(smem, decoder, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, live_rows, inv.low_rank, inv.hidden * 4, sk_down, live_rows);
                }
#endif
            }
        }
        prefillGridSync<2u>(inv.scratch);

        // --- Phase 2b: HC Down Split-K Reduce + /4-SiLU + Two-Term Q8 Publication ---
        phase2bDownReducePublish(inv,
            reinterpret_cast<const float *>(sp(kOffDownPartials)),
            live_rows, sk_down,
            reinterpret_cast<int8_t *>(sp(kOffDownP)),
            reinterpret_cast<float *>(sp(kOffDownPs)),
            reinterpret_cast<int8_t *>(sp(kOffDownR)),
            reinterpret_cast<float *>(sp(kOffDownRs)));
        prefillGridSync<3u>(inv.scratch);

        // --- Phase 3: Fused HC Up (Two-Term Q8) + ResidualRead + SingleQ8(mixed) ---
        constexpr bool kPadMixedQ8 = (!ShortChunk && Mode != detail::GDNKernelMode::General);
        const unsigned mixed_pad_blocks = (kPadMixedQ8 && inv.w_a.encoding != WeightEncoding::NativeQuantised &&
                                           inv.w_b.encoding != WeightEncoding::NativeQuantised) ? 2u : 0u;
        {
            GDNDecoder decoder = makeGDNDecoder(inv.iq_tables);
            const bool p3_fused = phase3FusedHCUpReadQ8<GeneralCodebooks, ShortChunk>(inv, smem, decoder, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffDownP)),
                reinterpret_cast<float *>(sp(kOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kOffDownR)),
                reinterpret_cast<float *>(sp(kOffDownRs)),
                inv_rms_buf,
                reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                reinterpret_cast<float *>(sp(kOffMixedScales)),
                mixed_pad_blocks * 32u);
            if constexpr (!ShortChunk && Mode != detail::GDNKernelMode::General)
                resetDynTileCounter<0u>(inv.scratch, gridDim.x);
            prefillGridSync<4u>(inv.scratch);
            if (!p3_fused)
            {
                phase3bResidualReadQ8(inv, live_rows,
                    reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                    reinterpret_cast<float *>(sp(kOffMixedScales)),
                    mixed_pad_blocks * 32u);
                prefillGridSync<5u>(inv.scratch);
            }
        }
        }

        // --- Phase 4: Fused GDN_Proj (QKV + Z + LDS-cached alpha/beta) with zero inter-GEMM barrier ---
        {
            constexpr int kQkvCB =
                (Mode == detail::GDNKernelMode::Q8Only || Mode == detail::GDNKernelMode::Q8_Q6 ||
                 Mode == detail::GDNKernelMode::Q8Q6_Q8) ? 19 :
                (Mode == detail::GDNKernelMode::Q6Fast || Mode == detail::GDNKernelMode::Q6_Q6 || Mode == detail::GDNKernelMode::Q6_Q5) ? 8 :
                (Mode == detail::GDNKernelMode::Q5_Q8 || Mode == detail::GDNKernelMode::Q5_Q5 ||
                 Mode == detail::GDNKernelMode::Q5Q6_Q8 || Mode == detail::GDNKernelMode::Q5Q6_Q5) ? 7 :
                (Mode == detail::GDNKernelMode::Q4_Q8 || Mode == detail::GDNKernelMode::Q4_Q4) ? 5 : 0;
            constexpr int kZCB =
                (Mode == detail::GDNKernelMode::Q5Q6_Q8 || Mode == detail::GDNKernelMode::Q5Q6_Q5 ||
                 Mode == detail::GDNKernelMode::Q8Q6_Q8) ? 8 : kQkvCB;
            auto *mixed_q8 = reinterpret_cast<int8_t *>(sp(kOffMixedQ8));
            auto *mixed_scales = reinterpret_cast<float *>(sp(kOffMixedScales));
            const int mTiles = q8MTiles<ShortChunk>(live_rows);
            const bool qkv_bn64_short = (ShortChunk && (kQkvCB == 8 || kQkvCB == 7 || kQkvCB == 5));
            const bool z_bn64_short = (ShortChunk && (kZCB == 8 || kZCB == 7 || kZCB == 5));
            const int qkv_tiles = mTiles * (qkv_bn64_short ? ((inv.w_qkv.n + 63) >> 6) : q8NTiles<ShortChunk>(inv.w_qkv.n));
            const int z_tiles = mTiles * (z_bn64_short ? ((inv.w_z.n + 63) >> 6) : q8NTiles<ShortChunk>(inv.w_z.n));
            GDNDecoder decoder = makeGDNDecoder(inv.iq_tables);
            constexpr bool kPadMixedQ8P4 = (!ShortChunk && Mode != detail::GDNKernelMode::General);
            const unsigned mixed_pad_blocks = (kPadMixedQ8P4 && inv.w_a.encoding != WeightEncoding::NativeQuantised &&
                                               inv.w_b.encoding != WeightEncoding::NativeQuantised) ? 2u : 0u;
            const int mixed_bpr_stride = (inv.hidden >> 5) + static_cast<int>(mixed_pad_blocks);
            int p4_tile = static_cast<int>(blockIdx.x);
            if constexpr (kQkvCB == 19 && kZCB == 19)
            {
                // Keep qkv_out L2-cached (immediately consumed by P5 ShortConv), NT-store z_out (only read in P6d).
                phaseQ8GemmDispatch<ShortChunk, false>(smem, mixed_q8, mixed_scales, inv.w_qkv.quantised,
                    inv.qkv_out, live_rows, inv.w_qkv.n, inv.hidden, 1, 0, qkv_tiles, inv.row_capacity,
                    mixed_bpr_stride, ShortChunk ? nullptr : inv.scratch, 0u, ShortChunk ? nullptr : &p4_tile);
                phaseQ8GemmDispatch<ShortChunk, true>(smem, mixed_q8, mixed_scales, inv.w_z.quantised,
                    inv.z_out, live_rows, inv.w_z.n, inv.hidden, 1, qkv_tiles, qkv_tiles + z_tiles, inv.row_capacity,
                    mixed_bpr_stride, ShortChunk ? nullptr : inv.scratch, 0u, ShortChunk ? nullptr : &p4_tile);
            }
            else if constexpr (kQkvCB == 19 && kZCB == 8)
            {
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_Q6K) && LLAMINAR_PREFILL_GDN_ENABLE_Q6K
                // Mixed Q8_0 w_qkv + Q6_K w_z (UD-IQ2_XS / UD-Q2_K_XL 36L): share dynamic tile queue cleanly.
                phaseQ8GemmDispatch<ShortChunk, false>(smem, mixed_q8, mixed_scales, inv.w_qkv.quantised,
                    inv.qkv_out, live_rows, inv.w_qkv.n, inv.hidden, 1, 0, qkv_tiles, inv.row_capacity,
                    mixed_bpr_stride, ShortChunk ? nullptr : inv.scratch, 0u, ShortChunk ? nullptr : &p4_tile);
                if constexpr (ShortChunk)
                {
                    prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                        &smem, mixed_q8, mixed_scales, inv.w_z.quantised,
                        inv.z_out, nullptr, live_rows, inv.w_z.n, inv.hidden, 1, qkv_tiles, qkv_tiles + z_tiles, inv.row_capacity);
                }
                else
                {
                    phaseGDNQ6KGemm64x64Dyn<false>(
                        &smem, mixed_q8, mixed_scales, inv.w_z.quantised,
                        inv.z_out, nullptr, live_rows, inv.w_z.n, inv.hidden, 1, qkv_tiles, qkv_tiles + z_tiles, inv.row_capacity,
                        -1, -1, inv.scratch, 0u, &p4_tile, mixed_bpr_stride, true);
                }
#endif
            }
            else if constexpr (kQkvCB == 7 && kZCB == 8)
            {
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_Q45K) && LLAMINAR_PREFILL_GDN_ENABLE_Q45K && \
    defined(LLAMINAR_PREFILL_GDN_ENABLE_Q6K) && LLAMINAR_PREFILL_GDN_ENABLE_Q6K
                if constexpr (ShortChunk)
                {
                    prefill_fast_dense::phaseFastDenseGemm32x64K2<7, false>(
                        &smem, mixed_q8, mixed_scales, inv.w_qkv.quantised,
                        inv.qkv_out, nullptr, live_rows, inv.w_qkv.n, inv.hidden, 1, 0, qkv_tiles, inv.row_capacity);
                    prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                        &smem, mixed_q8, mixed_scales, inv.w_z.quantised,
                        inv.z_out, nullptr, live_rows, inv.w_z.n, inv.hidden, 1, qkv_tiles, qkv_tiles + z_tiles, inv.row_capacity);
                }
                else
                {
                    phaseGDNFastDenseGemm64x64Dyn<7, false>(
                        &smem, mixed_q8, mixed_scales, inv.w_qkv.quantised,
                        inv.qkv_out, nullptr, live_rows, inv.w_qkv.n, inv.hidden, 1, 0, qkv_tiles, inv.row_capacity,
                        inv.scratch, 0u, &p4_tile, mixed_bpr_stride, false);
                    phaseGDNQ6KGemm64x64Dyn<false>(
                        &smem, mixed_q8, mixed_scales, inv.w_z.quantised,
                        inv.z_out, nullptr, live_rows, inv.w_z.n, inv.hidden, 1, qkv_tiles, qkv_tiles + z_tiles, inv.row_capacity,
                        -1, -1, inv.scratch, 0u, &p4_tile, mixed_bpr_stride, true);
                }
#endif
            }
            else if constexpr (kQkvCB == 8)
            {
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_Q6K) && LLAMINAR_PREFILL_GDN_ENABLE_Q6K
                // Rolled 2-projection Q6_K loop for w_qkv + w_z (zero Q8 dead code, compact I-cache, 0B spills!).
                #pragma unroll 1
                for (int pi = 0; pi < 2; ++pi)
                {
                    const auto &op = (pi == 0) ? inv.w_qkv : inv.w_z;
                    float *dst = (pi == 0) ? inv.qkv_out : inv.z_out;
                    const int tb = (pi == 0) ? 0 : qkv_tiles;
                    const int te = (pi == 0) ? qkv_tiles : (qkv_tiles + z_tiles);
                    if constexpr (ShortChunk)
                        prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                            &smem, mixed_q8, mixed_scales, op.quantised,
                            dst, nullptr, live_rows, op.n, inv.hidden, 1, tb, te, inv.row_capacity);
                    else
                        phaseGDNQ6KGemm64x64Dyn<false>(
                            &smem, mixed_q8, mixed_scales, op.quantised,
                            dst, nullptr, live_rows, op.n, inv.hidden, 1, tb, te, inv.row_capacity,
                            -1, -1, inv.scratch, 0u, &p4_tile, mixed_bpr_stride, pi == 1);
                }
#endif
            }
            else if constexpr (kQkvCB == 7 || kQkvCB == 5)
            {
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_Q45K) && LLAMINAR_PREFILL_GDN_ENABLE_Q45K
                #pragma unroll 1
                for (int pi = 0; pi < 2; ++pi)
                {
                    const auto &op = (pi == 0) ? inv.w_qkv : inv.w_z;
                    float *dst = (pi == 0) ? inv.qkv_out : inv.z_out;
                    const int tb = (pi == 0) ? 0 : qkv_tiles;
                    const int te = (pi == 0) ? qkv_tiles : (qkv_tiles + z_tiles);
                    if constexpr (ShortChunk)
                        prefill_fast_dense::phaseFastDenseGemm32x64K2<kQkvCB, false>(
                            &smem, mixed_q8, mixed_scales, op.quantised,
                            dst, nullptr, live_rows, op.n, inv.hidden, 1, tb, te, inv.row_capacity);
                    else
                        phaseGDNFastDenseGemm64x64Dyn<kQkvCB, false>(
                            &smem, mixed_q8, mixed_scales, op.quantised,
                            dst, nullptr, live_rows, op.n, inv.hidden, 1, tb, te, inv.row_capacity,
                            inv.scratch, 0u, &p4_tile, mixed_bpr_stride, pi == 1);
                }
#endif
            }
            else
            {
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL
                int gen_tile_cursor = 0;
                const int cb_qkv = inv.w_qkv.quantised.codebook_id;
                if (cb_qkv == 19)
                {
                    phaseFastDenseGemmDispatch<Mode, ShortChunk>(smem, mixed_q8, mixed_scales, inv.w_qkv.quantised,
                        inv.qkv_out, live_rows, inv.w_qkv.n, inv.hidden, 1, 0, qkv_tiles, inv.row_capacity);
                    gen_tile_cursor = qkv_tiles;
                }
                else
                {
                    const int gt_qkv = prefill_universal::universalDenseTileCount(live_rows, inv.w_qkv.n, 1);
                    phaseGeneralGemm(smem, decoder, mixed_q8, mixed_scales, inv.w_qkv.quantised,
                        inv.qkv_out, live_rows, inv.w_qkv.n, inv.hidden, 1, inv.row_capacity, 0);
                    gen_tile_cursor = gt_qkv;
                }
                const int cb_z = inv.w_z.quantised.codebook_id;
                if (cb_z == 19)
                    phaseFastDenseGemmDispatch<Mode, ShortChunk>(smem, mixed_q8, mixed_scales, inv.w_z.quantised,
                        inv.z_out, live_rows, inv.w_z.n, inv.hidden, 1, gen_tile_cursor, gen_tile_cursor + z_tiles, inv.row_capacity);
                else
                    phaseGeneralGemm(smem, decoder, mixed_q8, mixed_scales, inv.w_z.quantised,
                        inv.z_out, live_rows, inv.w_z.n, inv.hidden, 1, inv.row_capacity, gen_tile_cursor);
#endif
            }
            if (inv.hidden <= 4096 &&
                inv.w_a.encoding != WeightEncoding::NativeQuantised &&
                inv.w_b.encoding != WeightEncoding::NativeQuantised)
            {
                const int ab_start = (qkv_tiles + z_tiles) % static_cast<int>(gridDim.x);
                bool pack_idle = true;
                if constexpr (GeneralCodebooks)
                {
                    const int cb_qkv = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.w_qkv.quantised.codebook_id));
                    const int cb_z = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.w_z.quantised.codebook_id));
                    pack_idle = ((cb_qkv == 19) && (cb_z == 19));
                }
                void *ab_dyn = (!ShortChunk && !GeneralCodebooks) ? inv.scratch : nullptr;
                int *ab_carry = (!ShortChunk && !GeneralCodebooks) ? &p4_tile : nullptr;
                phase4FusedAlphaBetaLDS<ShortChunk>(
                    smem, inv, live_rows, ab_start, pack_idle,
                    ab_dyn, 0u, qkv_tiles + z_tiles, ab_carry);
            }
            else
            {
                #pragma unroll 1
                for (int sp_i = 0; sp_i < 2; ++sp_i)
                {
                    const auto &op = (sp_i == 0) ? inv.w_a : inv.w_b;
                    float *dst = (sp_i == 0) ? inv.a_out : inv.b_out;
                    phaseSmallProjection<GeneralCodebooks, (Mode == detail::GDNKernelMode::Q8Only)>(
                        smem, decoder, inv.mixed_out, mixed_q8, mixed_scales,
                        op, dst, live_rows, inv.hidden, 0, static_cast<int>(gridDim.x));
                }
            }
        }
        prefillGridSync<6u>(inv.scratch);

        // --- Phase 5: Fused Vectorized ShortConv1d (k=4) + SiLU + Compact Q_norm/K_norm ---
        phase5FusedShortConvCompactQK<!ShortChunk>(inv, live_rows,
            reinterpret_cast<float *>(sp(kOffQNorm)),
            reinterpret_cast<float *>(sp(kOffKNorm)));
        if (ShortChunk || live_rows < kSerialThreshold)
        {
            // Hoist serial recurrence decay/beta ONCE per (head, row) into unused wy_w
            // before prefillGridSync<8u>, eliminating 7x redundant expf/log1pf across BV=16 tasks.
            auto *serial_dec = reinterpret_cast<float *>(sp(kOffWyW));
            const int nv = inv.n_v_heads;
            const std::size_t bet_base = static_cast<std::size_t>(nv) * static_cast<std::size_t>(live_rows);
            const int total_ht = live_rows * nv;
            const int gtid = static_cast<int>(blockIdx.x) * kThreads + freshTid();
            const int gstride = static_cast<int>(gridDim.x) * kThreads;
            for (int idx = gtid; idx < total_ht; idx += gstride)
            {
                const int t = idx / nv;
                const int h = idx - t * nv;
                const float x = inv.a_out[idx] + inv.dt_bias[h];
                const float sp_val = (x > 20.0f) ? x : log1pf(expf(x));
                const std::size_t dst_idx = static_cast<std::size_t>(h) * static_cast<std::size_t>(live_rows) + static_cast<std::size_t>(t);
                serial_dec[dst_idx] = expf(inv.A_log[h] * sp_val);
                serial_dec[bet_base + dst_idx] = 1.0f / (1.0f + expf(-inv.b_out[idx]));
            }
        }
        prefillGridSync<8u>(inv.scratch);
        {
            // All Phase 5 conv_state reads are globally complete; update conv_state tail race-free,
            // packing into idle CTAs (96..) so it overlaps Phase 6a0/6Serial for 0.0 us wall-clock cost!
            const int conv_cta_off = (static_cast<int>(gridDim.x) > 112) ? 96 : 0;
            phase5bUpdateConvState(inv, live_rows, conv_cta_off);
        }

        // --- Phase 6: GDN Recurrence (Chunkwise WY for >=192, Exact Serial for <192) + GatedRMSNorm + SingleQ8 ---
        if constexpr (ShortChunk)
        {
            phase6SerialRecurrence(inv, smem, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                reinterpret_cast<float *>(sp(kOffKNorm)),
                reinterpret_cast<const float *>(sp(kOffWyW)));
            prefillGridSync<11u>(inv.scratch);
            phase6dGatedNormSingleQ8(inv, smem, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffGdnOutQ8)),
                reinterpret_cast<float *>(sp(kOffGdnOutScales)));
            if constexpr (!ShortChunk && Mode != detail::GDNKernelMode::General)
                resetDynTileCounter<1u>(inv.scratch, gridDim.x);
            prefillGridSync<12u>(inv.scratch);
        }
        else if (live_rows >= kSerialThreshold)
        {
            auto *wy_gram = reinterpret_cast<float *>(sp(kOffWyTmp));
            auto *wy_w = reinterpret_cast<float *>(sp(kOffWyW));
            phase6a0WYGram(inv, smem, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                reinterpret_cast<float *>(sp(kOffKNorm)),
                wy_gram);
            prefillGridSync<14u>(inv.scratch);
            phase6a1WYInvAndMat(inv, smem, live_rows,
                reinterpret_cast<const float *>(sp(kOffKNorm)),
                wy_gram,
                reinterpret_cast<float *>(sp(kOffWyQkt)),
                reinterpret_cast<float *>(sp(kOffWyG)),
                wy_w,
                reinterpret_cast<float *>(sp(kOffWyU)));
            prefillGridSync<9u>(inv.scratch);
            phase6bWYStatePropAndOutput(inv, smem, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                reinterpret_cast<float *>(sp(kOffKNorm)),
                wy_w,
                reinterpret_cast<float *>(sp(kOffWyU)),
                reinterpret_cast<float *>(sp(kOffWyQkt)),
                reinterpret_cast<float *>(sp(kOffWyG)));
            prefillGridSync<11u>(inv.scratch);
            phase6dGatedNormSingleQ8(inv, smem, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffGdnOutQ8)),
                reinterpret_cast<float *>(sp(kOffGdnOutScales)));
            if constexpr (!ShortChunk && Mode != detail::GDNKernelMode::General)
                resetDynTileCounter<1u>(inv.scratch, gridDim.x);
            prefillGridSync<12u>(inv.scratch);
        }
        else
        {
            phase6SerialRecurrence(inv, smem, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                reinterpret_cast<float *>(sp(kOffKNorm)),
                reinterpret_cast<const float *>(sp(kOffWyW)));
            prefillGridSync<11u>(inv.scratch);
            phase6dGatedNormSingleQ8(inv, smem, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffGdnOutQ8)),
                reinterpret_cast<float *>(sp(kOffGdnOutScales)));
            if constexpr (!ShortChunk && Mode != detail::GDNKernelMode::General)
                resetDynTileCounter<1u>(inv.scratch, gridDim.x);
            prefillGridSync<12u>(inv.scratch);
        }

        // --- Phase 7: GDN ssm_out Projection -> attn_proj_out ---
        {
            constexpr int kOutCB =
                (Mode == detail::GDNKernelMode::Q8Only || Mode == detail::GDNKernelMode::Q6Fast ||
                 Mode == detail::GDNKernelMode::Q5_Q8 || Mode == detail::GDNKernelMode::Q4_Q8 ||
                 Mode == detail::GDNKernelMode::Q5Q6_Q8 || Mode == detail::GDNKernelMode::Q8Q6_Q8) ? 19 :
                (Mode == detail::GDNKernelMode::Q6_Q6 || Mode == detail::GDNKernelMode::Q8_Q6) ? 8 :
                (Mode == detail::GDNKernelMode::Q5_Q5 || Mode == detail::GDNKernelMode::Q6_Q5 ||
                 Mode == detail::GDNKernelMode::Q5Q6_Q5) ? 7 :
                (Mode == detail::GDNKernelMode::Q4_Q4) ? 5 : 0;
            const int sk_out = selectOutProjSplitK(live_rows, inv.ssm_out.k >> 5);
            const int out_plane_stride = splitKCompactPlaneStrideRows(live_rows);
            float *out_dst = (sk_out > 1) ? reinterpret_cast<float *>(sp(kOffOutPartials)) : inv.attn_proj_out;
            auto *gdn_out_q8 = reinterpret_cast<int8_t *>(sp(kOffGdnOutQ8));
            auto *gdn_out_scales = reinterpret_cast<float *>(sp(kOffGdnOutScales));
            if constexpr (kOutCB == 19)
            {
                const int tiles = q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.hidden) * sk_out;
                // Non-temporal stores on 5.24 MB attn_proj_out avoid dirty 4 MB L2 writeback stalls before RCCL AllReduce.
                phaseQ8GemmDispatch<ShortChunk, true>(smem, gdn_out_q8, gdn_out_scales, inv.ssm_out.quantised,
                    out_dst, live_rows, inv.hidden, inv.ssm_out.k, sk_out, 0, tiles, out_plane_stride,
                    0, ShortChunk ? nullptr : inv.scratch, 1u, nullptr);
            }
            else if constexpr (kOutCB == 8)
            {
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_Q6K) && LLAMINAR_PREFILL_GDN_ENABLE_Q6K
                const int tiles = q8MTiles<ShortChunk>(live_rows) * ((inv.hidden + 63) >> 6) * sk_out;
                if constexpr (ShortChunk)
                    prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                        &smem, gdn_out_q8, gdn_out_scales, inv.ssm_out.quantised,
                        out_dst, nullptr, live_rows, inv.hidden, inv.ssm_out.k, sk_out, 0, tiles, out_plane_stride);
                else
                    phaseGDNQ6KGemm64x64Dyn<false>(
                        &smem, gdn_out_q8, gdn_out_scales, inv.ssm_out.quantised,
                        out_dst, nullptr, live_rows, inv.hidden, inv.ssm_out.k, sk_out, 0, tiles, out_plane_stride,
                        -1, -1, inv.scratch, 1u, nullptr, 0, true);
#endif
            }
            else if constexpr (kOutCB == 7 || kOutCB == 5)
            {
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_Q45K) && LLAMINAR_PREFILL_GDN_ENABLE_Q45K
                const int tiles = q8MTiles<ShortChunk>(live_rows) * ((inv.hidden + 63) >> 6) * sk_out;
                if constexpr (ShortChunk)
                    prefill_fast_dense::phaseFastDenseGemm32x64K2<kOutCB, false>(
                        &smem, gdn_out_q8, gdn_out_scales, inv.ssm_out.quantised,
                        out_dst, nullptr, live_rows, inv.hidden, inv.ssm_out.k, sk_out, 0, tiles, out_plane_stride);
                else
                    phaseGDNFastDenseGemm64x64Dyn<kOutCB, false>(
                        &smem, gdn_out_q8, gdn_out_scales, inv.ssm_out.quantised,
                        out_dst, nullptr, live_rows, inv.hidden, inv.ssm_out.k, sk_out, 0, tiles, out_plane_stride,
                        inv.scratch, 1u, nullptr, 0, true);
#endif
            }
            else
            {
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL
                const int cb = inv.ssm_out.quantised.codebook_id;
                if (cb == 19)
                {
                    const int tiles = q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.hidden) * sk_out;
                    phaseFastDenseGemmDispatch<Mode, ShortChunk>(smem, gdn_out_q8, gdn_out_scales, inv.ssm_out.quantised,
                        out_dst, live_rows, inv.hidden, inv.ssm_out.k, sk_out, 0, tiles, out_plane_stride);
                }
                else
                {
                    GDNDecoder decoder = makeGDNDecoder(inv.iq_tables);
                    phaseGeneralGemm(smem, decoder, gdn_out_q8, gdn_out_scales, inv.ssm_out.quantised,
                        out_dst, live_rows, inv.hidden, inv.ssm_out.k, sk_out, out_plane_stride);
                }
#endif
            }
            if (sk_out > 1)
            {
                prefillGridSync<13u>(inv.scratch);
                phase7bReduceOutProj(inv, out_dst, live_rows, sk_out);
            }
        }
    }

} // namespace
} // namespace llaminar2::rocm::retained_prefill_gdn
