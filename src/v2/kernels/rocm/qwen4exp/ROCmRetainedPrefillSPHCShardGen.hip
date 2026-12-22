/**
 * @file ROCmRetainedPrefillSPHCShardGen.hip
 * @brief Universal all-19-codebook + fast IQ4_NL shard for the persistent cooperative
 *        ROCm Sequence-Parallel HyperConnections megakernel (0-ULP, 0B spills).
 */
#define LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL 1
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillSPHCCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_sp_hc
{
namespace
{
    /** @brief Exact 32x32 K-parallel (BPT=4, 2-way half-CTA) IQ4_NL HC_Down GEMM matching HCFFN ShortChunk. */
    __device__ __forceinline__ void phaseIQ4NLDown32x32K2(
        PrefillSPHCShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int total_m_stride)
    {
        constexpr int BM = 32, BN = 32, BPT = 4;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 5);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 5);
        const int totalTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles * SK);
        const auto *ab_s = readfirstlanePtr(A);
        const auto *as_s = readfirstlanePtr(As);
        const auto *wb_s = readfirstlanePtr(W.payload);
        const auto *ws_s = readfirstlanePtr(W.scales);
        const std::uint32_t uBpr = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(bpr));
        const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < totalTiles; tile += static_cast<int>(gridDim.x))
        {
            const int sk_id = __builtin_amdgcn_readfirstlane(tile % SK);
            const int mn = __builtin_amdgcn_readfirstlane(tile / SK);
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
            std::uint32_t sc = 0u;
            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 3 < b1);
                if (t < 128)
                {
                    const int bp = t & 3, idx32 = t >> 2;
                    const int gb = blkBase + bp, gm = m0 + idx32;
                    if ((kFull || gb < b1) && (mFull || gm < M))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr + static_cast<std::uint32_t>(gb);
                        v0 = loadSAddrU4(ab_s, lin * 32u);
                        v1 = loadSAddrU4(ab_s, lin * 32u + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128, bp = lw >> 5, idx32 = lw & 31;
                    const int gb = blkBase + bp, gn = n0 + idx32;
                    if ((kFull || gb < b1) && (nFull || gn < N))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN + static_cast<std::uint32_t>(gn);
                        v0 = loadSAddrU4(wb_s, lin * 16u);
                        sc = loadSAddrU16(ws_s, lin * 2u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                if (t < 128)
                {
                    const int bp = t & 3, idx32 = t >> 2;
                    auto *sA32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32k4.sA[buf][bp]);
                    sA32[0][idx32] = static_cast<int32_t>(v0.x); sA32[1][idx32] = static_cast<int32_t>(v0.y);
                    sA32[2][idx32] = static_cast<int32_t>(v0.z); sA32[3][idx32] = static_cast<int32_t>(v0.w);
                    sA32[4][idx32] = static_cast<int32_t>(v1.x); sA32[5][idx32] = static_cast<int32_t>(v1.y);
                    sA32[6][idx32] = static_cast<int32_t>(v1.z); sA32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32k4.sAs[buf][bp][idx32] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128, bp = lw >> 5, idx32 = lw & 31;
                    auto *sB32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32k4.sB[buf][bp]);
                    std::int32_t w[8];
                    prefill_fast_dense::unpackDenseBlock<4>(v0, 0u, w);
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) sB32[g][idx32] = w[g];
                    smem.q8_32k4.sBs[buf][bp][idx32] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float sum[2][4]{};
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
                const int ks = tc >> 7, mr2 = tc & 15, nc4 = (tc >> 4) & 7;
                #pragma unroll
                for (int p = 0; p < 2; ++p)
                {
                    const int bp = ks + p * 2;
                    if (blk + bp < b1)
                    {
                        const auto *sA2 = reinterpret_cast<const int2 (*)[18]>(smem.q8_32k4.sA[cur][bp]);
                        int2 av = sA2[0][mr2];
                        int4 bv = smem.q8_32k4.sB[cur][bp][0][nc4];
                        float2 as2{};
                        float4 bs4{};
                        int32_t dot[2][4];
                        #pragma unroll
                        for (int kg = 0; kg < 8; ++kg)
                        {
                            int2 an{}; int4 bn{};
                            if (kg < 7) { an = sA2[kg + 1][mr2]; bn = smem.q8_32k4.sB[cur][bp][kg + 1][nc4]; }
                            else
                            {
                                as2 = reinterpret_cast<const float2 *>(smem.q8_32k4.sAs[cur][bp])[mr2];
                                bs4 = reinterpret_cast<const float4 *>(smem.q8_32k4.sBs[cur][bp])[nc4];
                            }
                            const int32_t ax[2] = {av.x, av.y};
                            const int32_t bx[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    dot[r][c] = (kg == 0)
                                        ? rocm_integer_contract::signedDot4(ax[r], bx[c], 0)
                                        : rocm_integer_contract::signedDot4(ax[r], bx[c], dot[r][c]);
                            av = an; bv = bn;
                        }
                        const float af[2] = {as2.x, as2.y};
                        const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                sum[r][c] = fmaf(af[r] * bf[c], static_cast<float>(dot[r][c]), sum[r][c]);
                    }
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            __syncthreads();
            auto *sRed = reinterpret_cast<float (*)[32]>(&smem);
            const int etid = freshTid();
            const int ks_out = etid >> 7, lr = (etid & 15) * 2, lc = ((etid >> 4) & 7) * 4;
            if (ks_out == 1)
            {
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                    *reinterpret_cast<float4 *>(&sRed[lr + r][lc]) =
                        make_float4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]);
            }
            __syncthreads();
            if (ks_out == 0)
            {
                const int gn = n0 + lc;
                float *plane = C + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(total_m_stride) * N;
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    const int gm = m0 + lr + r;
                    if (mFull || gm < M)
                    {
                        const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[lr + r][lc]);
                        const float o0 = sum[r][0] + r1.x, o1 = sum[r][1] + r1.y;
                        const float o2 = sum[r][2] + r1.z, o3 = sum[r][3] + r1.w;
                        float *row_dst = plane + static_cast<std::size_t>(gm) * N;
                        if (nFull || gn + 3 < N)
                            *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(o0, o1, o2, o3);
                        else
                        {
                            const float ov[4] = {o0, o1, o2, o3};
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                if (gn + c < N) row_dst[gn + c] = ov[c];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    __device__ __forceinline__ uint32_t packHalf2Gen(float a, float b)
    {
        const __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t *>(&h);
    }

    __device__ __forceinline__ float fdot2PairGen(uint32_t a_h2, uint32_t b_h2, float acc)
    {
#if defined(__GFX9__) || defined(__GFX11__) || defined(__GFX12__)
        using Half2Vec = _Float16 __attribute__((ext_vector_type(2)));
        Half2Vec av, bv;
        *reinterpret_cast<uint32_t *>(&av) = a_h2;
        *reinterpret_cast<uint32_t *>(&bv) = b_h2;
        return __builtin_amdgcn_fdot2(av, bv, acc, false);
#else
        const float2 af = __half22float2(*reinterpret_cast<const __half2 *>(&a_h2));
        const float2 bf = __half22float2(*reinterpret_cast<const __half2 *>(&b_h2));
        return __fadd_rn(acc, __fadd_rn(__fmul_rn(af.x, bf.x), __fmul_rn(af.y, bf.y)));
#endif
    }

    /**
     * @brief General FP16/BF16/NativeQuantised injection export for non-FP32 weights.
     *
     * Matches QSA's phaseFloatingGemm64x64 (sequential fdot2Pair / packHalf2 on FP16/BF16,
     * sequential K-block add on NativeQuantised) when QsaContract == true, and GDN/HCFFN's
     * 32-lane strided reduction when QsaContract == false for strict 0-ULP parity.
     */
    template <bool QsaContract>
    __device__ __forceinline__ void phase1bInjectGeneral(
        const PrefillSPHCInvocation &inv,
        rocm_q8_residual::NativeDecoder &decoder,
        const int8_t *__restrict__ norm_q8,
        const float *__restrict__ norm_scales,
        int local_live)
    {
        if (!inv.hc_injection_out ||
            inv.hc_injection.encoding == WeightEncoding::Absent ||
            inv.hc_injection.encoding == WeightEncoding::FP32)
            return;

        const int tid = freshTid();
        const int K4 = inv.hidden * 4;
        const int bpr = K4 >> 5;
        const int total_elems = local_live * 4;

        if constexpr (QsaContract)
        {
            const int stride = static_cast<int>(gridDim.x) * kThreads;
            for (int elem = static_cast<int>(blockIdx.x) * kThreads + tid; elem < total_elems; elem += stride)
            {
                const int row = elem >> 2;
                const int col = elem & 3;
                float sum = 0.0f;
                if ((inv.hc_injection.encoding == WeightEncoding::FP16 ||
                     inv.hc_injection.encoding == WeightEncoding::BF16) && (K4 & 31) == 0)
                {
                    const uint16_t *wrow = static_cast<const uint16_t *>(inv.hc_injection.floating_weights) +
                        static_cast<std::size_t>(col) * K4;
                    const float *arow = inv.hc_normalized_out + static_cast<std::size_t>(row) * K4;
                    const bool is_fp16 = (inv.hc_injection.encoding == WeightEncoding::FP16);
                    auto bf2ToH2 = [](uint32_t pair) __attribute__((always_inline)) -> uint32_t {
                        const float lo = __uint_as_float((pair & 0xFFFFu) << 16);
                        const float hi = __uint_as_float(pair & 0xFFFF0000u);
                        return packHalf2Gen(lo, hi);
                    };
                    #pragma unroll 1
                    for (int k = 0; k < K4; k += 8)
                    {
                        const float4 a0 = *reinterpret_cast<const float4 *>(arow + k);
                        const float4 a1 = *reinterpret_cast<const float4 *>(arow + k + 4);
                        const uint4 w4 = *reinterpret_cast<const uint4 *>(wrow + k);
                        const uint32_t x0 = packHalf2Gen(a0.x, a0.y);
                        const uint32_t x1 = packHalf2Gen(a0.z, a0.w);
                        const uint32_t x2 = packHalf2Gen(a1.x, a1.y);
                        const uint32_t x3 = packHalf2Gen(a1.z, a1.w);
                        sum = fdot2PairGen(x0, is_fp16 ? w4.x : bf2ToH2(w4.x), sum);
                        sum = fdot2PairGen(x1, is_fp16 ? w4.y : bf2ToH2(w4.y), sum);
                        sum = fdot2PairGen(x2, is_fp16 ? w4.z : bf2ToH2(w4.z), sum);
                        sum = fdot2PairGen(x3, is_fp16 ? w4.w : bf2ToH2(w4.w), sum);
                    }
                }
                else if (inv.hc_injection.encoding == WeightEncoding::FP16)
                {
                    const uint16_t *wrow = static_cast<const uint16_t *>(inv.hc_injection.floating_weights) +
                        static_cast<std::size_t>(col) * K4;
                    const float *arow = inv.hc_normalized_out + static_cast<std::size_t>(row) * K4;
                    for (int k = 0; k < K4; ++k)
                        sum = fmaf(arow[k], __half2float(__ushort_as_half(wrow[k])), sum);
                }
                else if (inv.hc_injection.encoding == WeightEncoding::BF16)
                {
                    const __hip_bfloat16 *wrow = static_cast<const __hip_bfloat16 *>(inv.hc_injection.floating_weights) +
                        static_cast<std::size_t>(col) * K4;
                    const float *arow = inv.hc_normalized_out + static_cast<std::size_t>(row) * K4;
                    for (int k = 0; k < K4; ++k)
                        sum = fmaf(arow[k], __bfloat162float(wrow[k]), sum);
                }
                else if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised)
                {
                    for (int b = 0; b < bpr; ++b)
                    {
                        const std::size_t alin = static_cast<std::size_t>(row) * bpr + b;
                        const int4 *ap = reinterpret_cast<const int4 *>(norm_q8 + alin * 32u);
                        const auto blk = prefill_universal::decodeUniversalWeightBlock(
                            decoder, inv.hc_injection.quantised, static_cast<std::uint32_t>(b),
                            static_cast<std::uint32_t>(col), 4u);
                        sum = device_fp32_contract::add(
                            sum, prefill_universal::universalBlockContributionInlineSums(
                                     ap[0], ap[1], norm_scales[alin], blk));
                    }
                }
                inv.hc_injection_out[elem] = sum;
            }
            return;
        }

        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int total_ctas = (total_elems + 7) / 8;

        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int elem = c * 8 + sg;
            if (elem >= total_elems) continue;
            const int row = elem >> 2;
            const int col = elem & 3;
            float sum = 0.0f;
            if (inv.hc_injection.encoding == WeightEncoding::FP16)
            {
                const uint16_t *wrow = static_cast<const uint16_t *>(inv.hc_injection.floating_weights) + static_cast<std::size_t>(col) * K4;
                const float *arow = inv.hc_normalized_out + static_cast<std::size_t>(row) * K4;
                for (int k = lane * 4; k < K4; k += 128)
                {
                    const float4 av = *reinterpret_cast<const float4 *>(arow + k);
                    const uint2 w2 = *reinterpret_cast<const uint2 *>(wrow + k);
                    sum = fmaf(av.x, __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x & 0xFFFFu))), sum);
                    sum = fmaf(av.y, __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x >> 16))), sum);
                    sum = fmaf(av.z, __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y & 0xFFFFu))), sum);
                    sum = fmaf(av.w, __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y >> 16))), sum);
                }
            }
            else if (inv.hc_injection.encoding == WeightEncoding::BF16)
            {
                const __hip_bfloat16 *wrow = static_cast<const __hip_bfloat16 *>(inv.hc_injection.floating_weights) + static_cast<std::size_t>(col) * K4;
                const float *arow = inv.hc_normalized_out + static_cast<std::size_t>(row) * K4;
                for (int k = lane; k < K4; k += 32)
                    sum = fmaf(arow[k], __bfloat162float(wrow[k]), sum);
            }
            else if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised)
            {
                for (int b = lane; b < bpr; b += 32)
                {
                    const std::size_t alin = static_cast<std::size_t>(row) * bpr + b;
                    const int4 *ap = reinterpret_cast<const int4 *>(norm_q8 + alin * 32u);
                    const auto blk = prefill_universal::decodeUniversalWeightBlock(
                        decoder, inv.hc_injection.quantised, static_cast<std::uint32_t>(b),
                        static_cast<std::uint32_t>(col), 4u);
                    sum = device_fp32_contract::add(
                        sum, prefill_universal::universalBlockContributionInlineSums(
                                 ap[0], ap[1], norm_scales[alin], blk));
                }
            }
            sum += shflXor32(sum, 16); sum += shflXor32(sum, 8);
            sum += shflXor32(sum, 4);  sum += shflXor32(sum, 2); sum += shflXor32(sum, 1);
            if (lane == 0) inv.hc_injection_out[elem] = sum;
        }
    }

    /** @brief ResidualRead from compat hc_normalized_out + hc_read_logits_out -> local_mixed_out. */
    __device__ __forceinline__ void phase3bResidualReadToMixed(
        const PrefillSPHCInvocation &inv,
        int local_live)
    {
        const int tid = freshTid();
        const int H = inv.hidden;
        const int vh = H >> 2;
        for (int row = static_cast<int>(blockIdx.x); row < local_live; row += static_cast<int>(gridDim.x))
        {
            const std::size_t base4 = static_cast<std::size_t>(row) * 4u * H;
            const auto *n_base = reinterpret_cast<const float4 *>(inv.hc_normalized_out + base4);
            const auto *l_base = reinterpret_cast<const float4 *>(inv.hc_read_logits_out + base4);
            auto *out4 = reinterpret_cast<float4 *>(inv.local_mixed_out + static_cast<std::size_t>(row) * H);
            for (int i = tid; i < vh; i += kThreads)
            {
                float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int br = 0; br < 4; ++br)
                {
                    const float4 a = n_base[i + br * vh];
                    const float4 b = l_base[i + br * vh];
                    m.x = appendReadBranch0ULP(m.x, b.x, a.x);
                    m.y = appendReadBranch0ULP(m.y, b.y, a.y);
                    m.z = appendReadBranch0ULP(m.z, b.z, a.z);
                    m.w = appendReadBranch0ULP(m.w, b.w, a.w);
                }
                out4[i] = make_float4(m.x * 0.25f, m.y * 0.25f, m.z * 0.25f, m.w * 0.25f);
            }
        }
    }

    template <bool QsaContract, bool ShortChunk>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 2)
#else
    __global__ __launch_bounds__(kThreads, 1)
#endif
    void rocmRetainedPrefillSPHCGenKernel(PrefillSPHCInvocation inv)
    {
        __shared__ PrefillSPHCShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int global_live = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (global_live <= 0)
            return;

        if (phase0PeerPushReduceScatter(inv, smem.peer, global_live))
            return;

        const auto slice = computeQwen4ExpSPRowSlice(global_live, inv.rank, inv.participants);
        const int local_live = __builtin_amdgcn_readfirstlane(slice.row_count);
        if (local_live > 0)
        {
            auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
                return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
            };

            const int up_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.hc_up.quantised.codebook_id));
            const int dn_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.hc_down.quantised.codebook_id));
            const bool iq4_up_fast = (!QsaContract && inv.iq4nl_hc_fast && up_cb == 4);
            const bool use_fused_p3 = (up_cb == 19 || iq4_up_fast) && ((inv.hidden & 63) == 0);
            const bool need_norm_fp32 = !use_fused_p3 ||
                (inv.hc_injection_out != nullptr &&
                 (inv.hc_injection.encoding == WeightEncoding::FP16 ||
                  inv.hc_injection.encoding == WeightEncoding::BF16));

            // Phase 1
            {
                auto *inj_partials = reinterpret_cast<float *>(sp(kOffInjPartials));
                auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.local_row_capacity) * 16u;
                phase1HCWriteNormQ8Inj<QsaContract, ShortChunk, false>(
                    inv, smem, local_live, global_live, slice.row_start,
                    reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<float *>(sp(kOffNormScales)),
                    inj_partials, inv_rms_buf, !need_norm_fp32, 0u);
            }
            prefillGridSync<0u>(inv.scratch);

            // Phase 1b
            phase1bReduceInjectFP32(inv, reinterpret_cast<const float *>(sp(kOffInjPartials)), local_live);
            if (inv.hc_injection_out &&
                inv.hc_injection.encoding != WeightEncoding::Absent &&
                inv.hc_injection.encoding != WeightEncoding::FP32)
            {
                rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
                phase1bInjectGeneral<QsaContract>(
                    inv, decoder,
                    reinterpret_cast<const int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<const float *>(sp(kOffNormScales)),
                    local_live);
            }

            // Phase 2: HC Down
            const int k_blocks = (inv.hidden * 4) >> 5;
            int down_sk = QsaContract ? ((global_live <= 128) ? 12 : 6) : 6;
            if (down_sk > k_blocks) down_sk = (k_blocks > 0) ? k_blocks : 1;
            {
                auto *norm_q8 = reinterpret_cast<const int8_t *>(sp(kOffNormQ8));
                auto *norm_scales = reinterpret_cast<const float *>(sp(kOffNormScales));
                auto *down_partials = reinterpret_cast<float *>(sp(kOffDownPartials));
                if (dn_cb == 19)
                {
                    if constexpr (ShortChunk)
                    {
                        if constexpr (QsaContract)
                            phaseQ8Down32x64K2(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                                down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live);
                        else
                            phaseQ8Down32x32K4(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                                down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live);
                    }
                    else
                    {
                        phaseQ8Down32x64SeqK<false>(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                            down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live, 0);
                    }
                }
                else if (!QsaContract && inv.iq4nl_hc_fast && dn_cb == 4)
                {
                    if constexpr (ShortChunk)
                        phaseIQ4NLDown32x32K2(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                            down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live);
                    else
                        phaseQ8Down32x64SeqK<true>(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                            down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live, 0);
                }
                else
                {
                    rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
                    prefill_universal::phaseUniversalDenseGemm64x64<false>(
                        &smem, decoder, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, nullptr, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live, 0);
                }
            }
            prefillGridSync<1u>(inv.scratch);

            // Phase 2b
            phase2bDownReducePublish<QsaContract>(
                inv,
                reinterpret_cast<const float *>(sp(kOffDownPartials)),
                local_live, down_sk,
                reinterpret_cast<int8_t *>(sp(kOffDownP)),
                reinterpret_cast<float *>(sp(kOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kOffDownR)),
                reinterpret_cast<float *>(sp(kOffDownRs)));
            prefillGridSync<2u>(inv.scratch);

            // Phase 3
            {
                auto *down_p = reinterpret_cast<const int8_t *>(sp(kOffDownP));
                auto *down_ps = reinterpret_cast<const float *>(sp(kOffDownPs));
                auto *down_r = reinterpret_cast<const int8_t *>(sp(kOffDownR));
                auto *down_rs = reinterpret_cast<const float *>(sp(kOffDownRs));
                const auto *inv_rms_buf = reinterpret_cast<const float *>(sp(kOffInjPartials)) +
                    static_cast<std::size_t>(inv.local_row_capacity) * 16u;
                if (up_cb == 19 && ((inv.hidden & 63) == 0))
                {
                    phase3HCUp4ReadToMixed<false>(inv, smem, local_live, down_p, down_ps, down_r, down_rs, inv_rms_buf);
                }
                else if (iq4_up_fast && ((inv.hidden & 63) == 0))
                {
                    phase3HCUp4ReadToMixed<true>(inv, smem, local_live, down_p, down_ps, down_r, down_rs, inv_rms_buf);
                }
                else
                {
                    rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
                    prefill_universal::phaseUniversalHCUp32x64(
                        &smem, decoder, down_p, down_ps, down_r, down_rs,
                        inv.hc_up.quantised, inv.hc_read_logits_out, local_live, inv.hidden * 4, inv.low_rank >> 5);
                    prefillGridSync<3u>(inv.scratch);
                    phase3bResidualReadToMixed(inv, local_live);
                }
            }
        }

        phase4PeerPushAllGather(inv, smem.peer, inv.local_mixed_out, global_live);
    }
    /** @brief Fast 3-CTA/CU IQ4_NL persistent cooperative SP-HC megakernel (zero universal overhead, 0-ULP, 0B spills). */
    template <bool ShortChunk>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillSPHCIQ4NLKernel(PrefillSPHCInvocation inv)
    {
        __shared__ PrefillSPHCShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int global_live = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (global_live <= 0)
            return;

        if (phase0PeerPushReduceScatter(inv, smem.peer, global_live))
            return;

        const auto slice = computeQwen4ExpSPRowSlice(global_live, inv.rank, inv.participants);
        const int local_live = __builtin_amdgcn_readfirstlane(slice.row_count);
        if (local_live > 0)
        {
            auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
                return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
            };
            const unsigned norm_pad_blocks = ShortChunk ? 0u : 2u;

            // Phase 1: Optional HC write + BranchRMSNorm + SingleQ8(norm) + FP32 Injection partials
            {
                auto *inj_partials = reinterpret_cast<float *>(sp(kOffInjPartials));
                auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.local_row_capacity) * 16u;
                phase1HCWriteNormQ8Inj<false, ShortChunk, true>(
                    inv, smem, local_live, global_live, slice.row_start,
                    reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<float *>(sp(kOffNormScales)),
                    inj_partials, inv_rms_buf, true, norm_pad_blocks * 32u);
            }
            prefillGridSync<0u>(inv.scratch);

            // Phase 1b: Injection reduction / inline IQ4_NL (zero extra barrier!)
            const int k_blocks = (inv.hidden * 4) >> 5;
            const int norm_bpr_stride = k_blocks + static_cast<int>(norm_pad_blocks);
            phase1bReduceInjectFast<false, true>(
                inv, smem,
                reinterpret_cast<const float *>(sp(kOffInjPartials)),
                reinterpret_cast<const int8_t *>(sp(kOffNormQ8)),
                reinterpret_cast<const float *>(sp(kOffNormScales)),
                local_live, norm_bpr_stride);

            // Phase 2: Fast IQ4_NL HC Down [R, 4H]
            int down_sk = 6;
            if (down_sk > k_blocks) down_sk = (k_blocks > 0) ? k_blocks : 1;
            {
                auto *norm_q8 = reinterpret_cast<const int8_t *>(sp(kOffNormQ8));
                auto *norm_scales = reinterpret_cast<const float *>(sp(kOffNormScales));
                auto *down_partials = reinterpret_cast<float *>(sp(kOffDownPartials));
                if constexpr (ShortChunk)
                {
                    phaseIQ4NLDown32x32K2(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live);
                }
                else
                {
                    phaseQ8Down32x64SeqK<true>(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live, norm_bpr_stride);
                }
            }
            prefillGridSync<1u>(inv.scratch);

            // Phase 2b: Split-K Reduce + /4-SiLU + Two-Term Q8 Publication
            phase2bDownReducePublish<false>(
                inv,
                reinterpret_cast<const float *>(sp(kOffDownPartials)),
                local_live, down_sk,
                reinterpret_cast<int8_t *>(sp(kOffDownP)),
                reinterpret_cast<float *>(sp(kOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kOffDownR)),
                reinterpret_cast<float *>(sp(kOffDownRs)));
            prefillGridSync<2u>(inv.scratch);

            // Phase 3: Fused 32x32 4-Branch IQ4_NL HC_Up + ResidualRead -> local_mixed_out (0B spills at 3-CTA/CU!)
            {
                const auto *inv_rms_buf = reinterpret_cast<const float *>(sp(kOffInjPartials)) +
                    static_cast<std::size_t>(inv.local_row_capacity) * 16u;
                phase3HCUp4ReadToMixed<true>(
                    inv, smem, local_live,
                    reinterpret_cast<const int8_t *>(sp(kOffDownP)),
                    reinterpret_cast<const float *>(sp(kOffDownPs)),
                    reinterpret_cast<const int8_t *>(sp(kOffDownR)),
                    reinterpret_cast<const float *>(sp(kOffDownRs)),
                    inv_rms_buf);
            }
        }

        phase4PeerPushAllGather(inv, smem.peer, inv.local_mixed_out, global_live);
    }

    /**
     * @brief Dedicated 3-CTA/CU Q8_0 SP-HC kernel for BF16/FP16 hc_injection (all 5 low-bit Unsloth QFN
     *        models: UD-IQ1_M, UD-IQ1_S, UD-IQ2_XS, UD-Q2_0, UD-Q2_K_XL). Keeps SPHCQ8Kernel ultra-lean
     *        while giving all 96L of BF16-injection models 3-CTA/CU occupancy + L2-hot 4-col-fused 1-read!
     */
    template <bool QsaContract, bool ShortChunk>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillSPHCQ8FloatInjKernel(PrefillSPHCInvocation inv)
    {
        __shared__ PrefillSPHCShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int global_live = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (global_live <= 0)
            return;

        if (phase0PeerPushReduceScatter(inv, smem.peer, global_live))
            return;

        const auto slice = computeQwen4ExpSPRowSlice(global_live, inv.rank, inv.participants);
        const int local_live = __builtin_amdgcn_readfirstlane(slice.row_count);
        if (local_live > 0)
        {
            auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
                return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
            };
            const unsigned norm_pad_blocks = ShortChunk ? 0u : 2u;

            {
                auto *inj_partials = reinterpret_cast<float *>(sp(kOffInjPartials));
                auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.local_row_capacity) * 16u;
                phase1HCWriteNormQ8Inj<QsaContract, ShortChunk, true, true>(
                    inv, smem, local_live, global_live, slice.row_start,
                    reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<float *>(sp(kOffNormScales)),
                    inj_partials, inv_rms_buf, false, norm_pad_blocks * 32u);
            }
            prefillGridSync<0u>(inv.scratch);

            const int k_blocks = (inv.hidden * 4) >> 5;
            const int norm_bpr_stride = k_blocks + static_cast<int>(norm_pad_blocks);
            phase1bReduceInjectFast<QsaContract, false, true>(
                inv, smem,
                reinterpret_cast<const float *>(sp(kOffInjPartials)),
                reinterpret_cast<const int8_t *>(sp(kOffNormQ8)),
                reinterpret_cast<const float *>(sp(kOffNormScales)),
                local_live, norm_bpr_stride);

            int down_sk = QsaContract
                ? ((ShortChunk || global_live <= 128) ? 12 : 6)
                : 6;
            if (down_sk > k_blocks) down_sk = (k_blocks > 0) ? k_blocks : 1;
            {
                auto *norm_q8 = reinterpret_cast<const int8_t *>(sp(kOffNormQ8));
                auto *norm_scales = reinterpret_cast<const float *>(sp(kOffNormScales));
                auto *down_partials = reinterpret_cast<float *>(sp(kOffDownPartials));
                if constexpr (ShortChunk)
                {
                    if constexpr (QsaContract)
                        phaseQ8Down32x64K2(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                            down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live);
                    else
                        phaseQ8Down32x32K4(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                            down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live);
                }
                else
                {
                    phaseQ8Down32x64SeqK<false>(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live, norm_bpr_stride);
                }
            }
            prefillGridSync<1u>(inv.scratch);

            phase2bDownReducePublish<QsaContract>(
                inv,
                reinterpret_cast<const float *>(sp(kOffDownPartials)),
                local_live, down_sk,
                reinterpret_cast<int8_t *>(sp(kOffDownP)),
                reinterpret_cast<float *>(sp(kOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kOffDownR)),
                reinterpret_cast<float *>(sp(kOffDownRs)));
            prefillGridSync<2u>(inv.scratch);

            {
                const auto *inv_rms_buf = reinterpret_cast<const float *>(sp(kOffInjPartials)) +
                    static_cast<std::size_t>(inv.local_row_capacity) * 16u;
                phase3HCUp4ReadToMixed<false, !ShortChunk>(
                    inv, smem, local_live,
                    reinterpret_cast<const int8_t *>(sp(kOffDownP)),
                    reinterpret_cast<const float *>(sp(kOffDownPs)),
                    reinterpret_cast<const int8_t *>(sp(kOffDownR)),
                    reinterpret_cast<const float *>(sp(kOffDownRs)),
                    inv_rms_buf);
            }
        }

        phase4PeerPushAllGather(inv, smem.peer, inv.local_mixed_out, global_live);
    }
} // namespace

namespace detail
{
    const void *getSPHCIQ4NLKernelFn(bool short_chunk) noexcept
    {
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillSPHCIQ4NLKernel<true>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillSPHCIQ4NLKernel<false>);
    }

    const void *getSPHCQ8FloatInjKernelFn(bool qsa_contract, bool short_chunk) noexcept
    {
        if (qsa_contract)
        {
            return short_chunk
                ? reinterpret_cast<const void *>(rocmRetainedPrefillSPHCQ8FloatInjKernel<true, true>)
                : reinterpret_cast<const void *>(rocmRetainedPrefillSPHCQ8FloatInjKernel<true, false>);
        }
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillSPHCQ8FloatInjKernel<false, true>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillSPHCQ8FloatInjKernel<false, false>);
    }

    const void *getSPHCGenKernelFn(bool qsa_contract, bool short_chunk) noexcept
    {
        if (qsa_contract)
        {
            return short_chunk
                ? reinterpret_cast<const void *>(rocmRetainedPrefillSPHCGenKernel<true, true>)
                : reinterpret_cast<const void *>(rocmRetainedPrefillSPHCGenKernel<true, false>);
        }
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillSPHCGenKernel<false, true>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillSPHCGenKernel<false, false>);
    }
} // namespace detail
} // namespace llaminar2::rocm::retained_prefill_sp_hc
