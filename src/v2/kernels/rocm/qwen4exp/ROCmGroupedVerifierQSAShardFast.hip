/** @file ROCmGroupedVerifierQSAShardFast.hip — Fast 1024-thread codebook specializations for grouped verifier QSA. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA1024Common.hip.inc"

namespace llaminar2::rocm::grouped_verifier_qsa::detail
{
    const void *getQSAPreVerifierKernelFast(int hcd, int hcu, int qkv) noexcept
    {
        if (hcd == 19 && hcu == 19)
        {
            if (qkv == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 19>);
            if (qkv == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 8>);
            if (qkv == 7)  return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 7>);
            if (qkv == 5)  return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 5>);
        }
        if (hcd == 8 && hcu == 8 && qkv == 8)
            return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<8, 8>);
        if (hcd == 7 && hcu == 7 && qkv == 7)
            return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<7, 7>);
        if (hcd == 5 && hcu == 5 && qkv == 5)
            return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<5, 5>);
        if (hcd == 19 && hcu == 8)
        {
            if (qkv == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 19, 8>);
            if (qkv == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 8, 8>);
        }
        return nullptr;
    }

    const void *getQSAPostVerifierKernelFast(int wo) noexcept
    {
        if (wo == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPost1024Kernel<19>);
        if (wo == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPost1024Kernel<8>);
        if (wo == 7)  return reinterpret_cast<const void *>(groupedVerifierQSAPost1024Kernel<7>);
        if (wo == 5)  return reinterpret_cast<const void *>(groupedVerifierQSAPost1024Kernel<5>);
        return nullptr;
    }

    const void *getQSAPreVerifierCompact8KernelFast(int qkv) noexcept
    {
        if (qkv == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact8Kernel<19, 19>);
        if (qkv == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact8Kernel<19, 8>);
        if (qkv == 7)  return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact8Kernel<19, 7>);
        if (qkv == 5)  return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact8Kernel<19, 5>);
        return nullptr;
    }

    const void *getQSAPostVerifierCompact8KernelFast(int wo) noexcept
    {
        if (wo == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact8Kernel<19>);
        if (wo == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact8Kernel<8>);
        if (wo == 7)  return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact8Kernel<7>);
        if (wo == 5)  return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact8Kernel<5>);
        return nullptr;
    }

    const void *getQSAPreVerifierCompact8Kernel2048Fast(int qkv, int local_q) noexcept
    {
        if (local_q == 4)
        {
            if (qkv == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact8_2048Kernel<19, 19, 4, 1>);
            if (qkv == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact8_2048Kernel<19, 8, 4, 1>);
        }
        else if (local_q == 16)
        {
            if (qkv == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact8_2048Kernel<19, 19, 16, 2>);
            if (qkv == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact8_2048Kernel<19, 8, 16, 2>);
        }
        return nullptr;
    }

    const void *getQSAPostVerifierCompact8Kernel2048Fast(int wo, int feature_dim) noexcept
    {
        if (feature_dim == 1024)
        {
            if (wo == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact8_2048Kernel<19, 1024>);
            if (wo == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact8_2048Kernel<8, 1024>);
        }
        else if (feature_dim == 4096)
        {
            if (wo == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact8_2048Kernel<19, 4096>);
            if (wo == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact8_2048Kernel<8, 4096>);
        }
        return nullptr;
    }

    const void *getQSAPreVerifierCompact16KernelFast(int qkv) noexcept
    {
        if (qkv == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact16Kernel<19, 19>);
        if (qkv == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact16Kernel<19, 8>);
        return nullptr;
    }

    const void *getQSAPostVerifierCompact16KernelFast(int wo) noexcept
    {
        if (wo == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact16Kernel<19>);
        if (wo == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact16Kernel<8>);
        return nullptr;
    }

    const void *getQSAPreVerifierCompact1KernelFast(int qkv) noexcept
    {
        if (qkv == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact1Kernel<19, 19>);
        if (qkv == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact1Kernel<19, 8>);
        return nullptr;
    }

    const void *getQSAPreVerifierCompact1Kernel2048Fast(int qkv, int local_q) noexcept
    {
        if (local_q == 4)
        {
            if (qkv == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact1Kernel<19, 19, 2048, 256, 4, 1>);
            if (qkv == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact1Kernel<19, 8, 2048, 256, 4, 1>);
        }
        else if (local_q == 16)
        {
            if (qkv == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact1Kernel<19, 19, 2048, 256, 16, 2>);
            if (qkv == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact1Kernel<19, 8, 2048, 256, 16, 2>);
        }
        return nullptr;
    }

    const void *getQSAPostVerifierCompact1Q6KKernelFast() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact1Kernel<8>);
    }

    /**
     * @brief Persistent 60x1024 M=1 Q8_0 Fused MTPInputMix + DenseFA Pre + inline FP16 KV Append megakernel.
     *
     * Collapses `MTPInputMix` (`norm_hidden` + `norm_embedding` + `concat` + `eh_proj` across 4 branches)
     * directly ahead of `DenseFA Pre` (`hc_attn_norm/down/up/read/inject` + `QKV` + `QGateSplit` +
     * `QKNorm` + `RoPE` + inline FP16 `KV_CACHE_APPEND` with ring cursor advance) into ONE cooperative
     * launch on 60-CU GFX9 (`0-ULP` bit-identical to unfused stages, `0B` spills).
     */
    template <bool InlineEmbeddingPP>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierDenseFAM1WithInputMixKernel(GroupedVerifierQSAPreInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int kGrid = 56;
        __shared__ alignas(64) std::uint8_t lds_raw[22528];

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live == 0)
            return;

        int tid = static_cast<int>(threadIdx.x);
        asm volatile("" : "+v"(tid));
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        unsigned bp = 0u;

        // =====================================================================
        // Phase 0a+0b: MTPInputMix (norm_hidden + norm_embedding + eh_proj)
        //   - When inline_embedding_peer_push_enabled (TP=4 production):
        //     bid == 4 executes AR#0 (6.5 us) + norm_embedding (~0.8 us) CONCURRENTLY while
        //     bid != 4 (59 CTAs) execute norm_hidden (bid 0..3 -> 4-CTA flag) + W_eh_hid (~11.2 us),
        //     hiding 100% of AR#0 latency behind W_eh_hid (-8.16 us/hop, 0-ULP bit-exact!).
        //   - Otherwise (non-TP4 / standalone replay): 60-CTA Phase 0a + Phase 0b.
        // =====================================================================
        {
            auto *raw = static_cast<std::uint8_t *>(inv.scratch);
            auto *bar = reinterpret_cast<std::uint32_t *>(raw);
            auto *concat_q8 = reinterpret_cast<std::int8_t *>(raw + align64(kBarrierBytes));
            auto *concat_meta = reinterpret_cast<float2 *>(
                raw + align64(kBarrierBytes) + align64(4u * 2u * static_cast<std::size_t>(H) * sizeof(std::int8_t)));

            auto run_norm_hidden = [&]() __attribute__((always_inline)) {
                const std::size_t base = static_cast<std::size_t>(bid) * 2560u;
                const float *src = fast_cb::uniformPtr(inv.mtp_mix.hidden_in + base);
                const float *gain = fast_cb::uniformPtr(inv.mtp_mix.hidden_norm_gamma + base);
                float *nh_dst = inv.mtp_mix.norm_hidden_out + base;
                float *cc_hi = inv.mtp_mix.concat_out
                    ? (inv.mtp_mix.concat_out + (static_cast<std::size_t>(bid) * 2u + 1u) * 2560u)
                    : nullptr;
                std::int8_t *q8_hi = concat_q8 + static_cast<std::size_t>(bid + 1) * 2560u;
                float2 *meta_hi = concat_meta + static_cast<std::size_t>(bid + 1) * 80u;
                float *lds_red = reinterpret_cast<float *>(lds_raw);
                float *lds_vals = reinterpret_cast<float *>(lds_raw + 1024u);
                auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
                if (tid < 640)
                {
                    const uint4 pu = fast_cb::loadG4<false>(src + (tid << 2));
                    lds_vals4[tid] = make_float4(__uint_as_float(pu.x), __uint_as_float(pu.y),
                                                 __uint_as_float(pu.z), __uint_as_float(pu.w));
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
                    partial, lds_red, static_cast<unsigned>(tid), tid < 256);
                if (tid < 640)
                {
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(
                        lds_red[0], 2560, inv.mtp_mix.eps);
                    const float4 my_p4 = lds_vals4[tid];
                    const uint4 gu = fast_cb::loadG4<false>(gain + (tid << 2));
                    float4 n4;
                    n4.x = qwen4exp::branch_norm_native::normalizedElement(my_p4.x, inv_rms, __uint_as_float(gu.x));
                    n4.y = qwen4exp::branch_norm_native::normalizedElement(my_p4.y, inv_rms, __uint_as_float(gu.y));
                    n4.z = qwen4exp::branch_norm_native::normalizedElement(my_p4.z, inv_rms, __uint_as_float(gu.z));
                    n4.w = qwen4exp::branch_norm_native::normalizedElement(my_p4.w, inv_rms, __uint_as_float(gu.w));
                    reinterpret_cast<float4 *>(nh_dst)[tid] = n4;
                    if (cc_hi)
                        reinterpret_cast<float4 *>(cc_hi)[tid] = n4;
                    quantizeQuad8LaneExact(
                        n4, q8_hi + static_cast<std::size_t>(tid << 2),
                        meta_hi, static_cast<std::size_t>(tid >> 3), tid & 7);
                }
            };

            auto run_norm_embedding = [&]() __attribute__((always_inline)) {
                float *warp_sums = reinterpret_cast<float *>(lds_raw);
                auto *lds_vals4 = reinterpret_cast<float4 *>(lds_raw + 256u);
                if constexpr (InlineEmbeddingPP)
                {
                    inline_pp::rocmInlinePeerPushP4Small2560<false>(
                        inv.mtp_mix.inline_embedding_peer_push,
                        inv.mtp_mix.embedding_in,
                        inv.mtp_mix.embedding_in_out,
                        lds_raw,
                        lds_vals4);
                }
                else if (tid < 640)
                {
                    const uint4 vu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.mtp_mix.embedding_in) + (tid << 2));
                    lds_vals4[tid] = make_float4(__uint_as_float(vu.x), __uint_as_float(vu.y),
                                                 __uint_as_float(vu.z), __uint_as_float(vu.w));
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < 256)
                {
                    float sum_sq = 0.0f;
                    for (int i = tid; i < 640; i += 256)
                    {
                        const float4 v = lds_vals4[i];
                        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                    }
                    sum_sq += __shfl_xor(sum_sq, 32);
                    sum_sq += __shfl_xor(sum_sq, 16);
                    sum_sq += __shfl_xor(sum_sq, 8);
                    sum_sq += __shfl_xor(sum_sq, 4);
                    sum_sq += __shfl_xor(sum_sq, 2);
                    sum_sq += __shfl_xor(sum_sq, 1);
                    if ((tid & 63) == 0)
                        warp_sums[tid >> 6] = sum_sq;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < 4)
                {
                    float ts = warp_sums[tid];
                    ts += __shfl_xor(ts, 2);
                    ts += __shfl_xor(ts, 1);
                    if (tid == 0)
                        warp_sums[0] = ts;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const float inv_rms = rsqrtf(warp_sums[0] * (1.0f / 2560.0f) + inv.mtp_mix.eps);
                if (tid < 640)
                {
                    const float4 my_v4 = lds_vals4[tid];
                    const uint4 gu = fast_cb::loadG4<false>(
                        fast_cb::uniformPtr(inv.mtp_mix.embedding_norm_gamma) + (tid << 2));
                    const float4 res = make_float4(
                        my_v4.x * inv_rms * __uint_as_float(gu.x),
                        my_v4.y * inv_rms * __uint_as_float(gu.y),
                        my_v4.z * inv_rms * __uint_as_float(gu.z),
                        my_v4.w * inv_rms * __uint_as_float(gu.w));
                    reinterpret_cast<float4 *>(inv.mtp_mix.norm_embedding_out)[tid] = res;
                    quantizeQuad8LaneExact(
                        res, concat_q8 + static_cast<std::size_t>(tid << 2),
                        concat_meta, static_cast<std::size_t>(tid >> 3), tid & 7);
                    if (inv.mtp_mix.concat_out)
                    {
#pragma unroll
                        for (int br = 0; br < 4; ++br)
                        {
                            reinterpret_cast<float4 *>(
                                inv.mtp_mix.concat_out + static_cast<std::size_t>(br * 2) * 2560u)[tid] = res;
                        }
                    }
                }
            };

            auto dot4 = [](const int4 &a, const uint4 &w)
                __attribute__((always_inline)) -> int {
                int acc = rocm_integer_contract::signedDot4(a.x, static_cast<int>(w.x), 0);
                acc = rocm_integer_contract::signedDot4(a.y, static_cast<int>(w.y), acc);
                acc = rocm_integer_contract::signedDot4(a.z, static_cast<int>(w.z), acc);
                return rocm_integer_contract::signedDot4(a.w, static_cast<int>(w.w), acc);
            };

            if constexpr (InlineEmbeddingPP)
            {
                // Disjoint from gridBarrier1024 [0..63] AND prefillGridSync<0..7> (words 0,16,...,112)!
                auto *nh_arr = bar + inline_pp::kOverlapNormHiddenArrWordOffset;  // byte 272 (CL4)
                auto *emb_rdy = bar + inline_pp::kOverlapEmbReadyWordOffset;      // byte 336 (CL5)
                if (bid == 4)
                {
                    run_norm_embedding();
                    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    if (tid == 0)
                        __hip_atomic_store(emb_rdy, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
                else
                {
                    if (bid < 4)
                    {
                        run_norm_hidden();
                        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
                        if (tid == 0)
                            __hip_atomic_fetch_add(nh_arr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                    if (tid == 0)
                    {
                        while (__hip_atomic_load(nh_arr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 4u)
                            __builtin_amdgcn_s_sleep(1);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Stage norm_hidden[0..3] into LDS [2560..12800) & lds_sc [80..400).
                    auto *lds_u4 = reinterpret_cast<uint4 *>(lds_raw);
                    const auto *lds_i4 = reinterpret_cast<const int4 *>(lds_raw);
                    float *lds_sc = reinterpret_cast<float *>(lds_raw + 12800u);
                    float *lds_fold = reinterpret_cast<float *>(lds_raw + 14464u);
                    const auto *src_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(concat_q8));
                    if (tid < 640)
                        lds_u4[160 + tid] = fast_cb::loadG4<false>(src_u4 + 160 + tid);
                    const float2 *src_m = fast_cb::uniformPtr(concat_meta);
                    if (tid < 320)
                        lds_sc[80 + tid] = src_m[80 + tid].x;
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Partition all 2560 cols across the 55 worker CTAs (bid != 4), even-aligned (46..48 cols/CTA).
                    // Use all 16 waves (2 col-halves x 8 K-parts) with 2 lanes/col + Pipe=3 (0-ULP integer fold).
                    const int wbid = (bid < 4) ? bid : (bid - 1);
                    const int c0 = __builtin_amdgcn_readfirstlane(((wbid * (H >> 1)) / (kGrid - 1)) << 1);
                    const int c1 = __builtin_amdgcn_readfirstlane((((wbid + 1) * (H >> 1)) / (kGrid - 1)) << 1);
                    const int nc = c1 - c0;
                    const int half_nc = nc >> 1;
                    const int ch = wave >> 3;
                    const int hw = wave & 7;
                    const int cl = lane >> 1;
                    const int hp = lane & 1;
                    const int col_in = ch * half_nc + cl;

                    const auto up = fast_cb::hoistUniformPlanes(inv.mtp_mix.fc.quantised, static_cast<std::uint32_t>(H));
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                    const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + col_in);
                    const std::uint32_t pv0 = (col_u << 5u) | (static_cast<std::uint32_t>(hp) << 4u);
                    const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                    const bool odd = (col_u & 1u) != 0u;
                    auto ld = [&](int bk, uint4 &wv, std::uint32_t &s32) __attribute__((always_inline)) {
                        const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                        wv = loadBufL1D4Soff(r_wp, pv0, bku * (2560u << 5u));
                        s32 = loadBufL1D32Soff(r_ws, sv0, bku * (2560u << 1u));
                    };

                    // Part 1: W_eh_hid (bk 80..159) — 16/16 active waves, 100% overlapped with bid == 4 AR#0!
                    if (cl < half_nc)
                    {
                        const int b0 = 80 + hw * 10;
                        float ac0 = 0.0f, ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
                        auto cs4 = [&](int bk, const uint4 &wv, std::uint32_t s32) __attribute__((always_inline)) {
                            const int i0 = bk, i1 = bk + 80, i2 = bk + 160, i3 = bk + 240;
                            int d0 = dot4(lds_i4[(i0 << 1) | hp], wv);
                            int d1 = dot4(lds_i4[(i1 << 1) | hp], wv);
                            int d2 = dot4(lds_i4[(i2 << 1) | hp], wv);
                            int d3 = dot4(lds_i4[(i3 << 1) | hp], wv);
                            d0 += __shfl_xor(d0, 1, 64);
                            d1 += __shfl_xor(d1, 1, 64);
                            d2 += __shfl_xor(d2, 1, 64);
                            d3 += __shfl_xor(d3, 1, 64);
                            if (hp == 0)
                            {
                                const std::uint16_t sv = odd
                                    ? static_cast<std::uint16_t>(s32 >> 16u)
                                    : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                                const float wsf = __half2float(__ushort_as_half(sv));
                                ac0 = device_fp32_contract::add(ac0, device_native_quantised_contract::singleScaleBlock(d0, wsf, lds_sc[i0]));
                                ac1 = device_fp32_contract::add(ac1, device_native_quantised_contract::singleScaleBlock(d1, wsf, lds_sc[i1]));
                                ac2 = device_fp32_contract::add(ac2, device_native_quantised_contract::singleScaleBlock(d2, wsf, lds_sc[i2]));
                                ac3 = device_fp32_contract::add(ac3, device_native_quantised_contract::singleScaleBlock(d3, wsf, lds_sc[i3]));
                            }
                        };
                        uint4 wA{}, wB{}, wC{};
                        std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                        ld(b0 + 0, wA, sA); ld(b0 + 1, wB, sB); ld(b0 + 2, wC, sC);
                        cs4(b0 + 0, wA, sA); ld(b0 + 3, wA, sA);
                        cs4(b0 + 1, wB, sB); ld(b0 + 4, wB, sB);
                        cs4(b0 + 2, wC, sC); ld(b0 + 5, wC, sC);
                        cs4(b0 + 3, wA, sA); ld(b0 + 6, wA, sA);
                        cs4(b0 + 4, wB, sB); ld(b0 + 7, wB, sB);
                        cs4(b0 + 5, wC, sC); ld(b0 + 8, wC, sC);
                        cs4(b0 + 6, wA, sA); ld(b0 + 9, wA, sA);
                        cs4(b0 + 7, wB, sB); cs4(b0 + 8, wC, sC); cs4(b0 + 9, wA, sA);
                        if (hp == 0)
                        {
                            lds_fold[(8 + 0 * 8 + hw) * 48 + col_in] = ac0;
                            lds_fold[(8 + 1 * 8 + hw) * 48 + col_in] = ac1;
                            lds_fold[(8 + 2 * 8 + hw) * 48 + col_in] = ac2;
                            lds_fold[(8 + 3 * 8 + hw) * 48 + col_in] = ac3;
                        }
                    }

                    // Wait for bid == 4 AR#0 + norm_embedding (typically already ready -> 0 us wait!).
                    if (tid == 0)
                    {
                        while (__hip_atomic_load(emb_rdy, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u)
                            __builtin_amdgcn_s_sleep(1);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Stage norm_embedding (2.56 KB = 160 uint4, ~0.15 us).
                    if (tid < 160)
                        lds_u4[tid] = fast_cb::loadG4<false>(src_u4 + tid);
                    if (tid < 80)
                        lds_sc[tid] = src_m[tid].x;
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Part 2: W_eh_emb (bk 0..79) — 16/16 active waves, 2 lanes/col + Pipe=3.
                    if (cl < half_nc)
                    {
                        const int b0 = hw * 10;
                        float ac = 0.0f;
                        auto cs1 = [&](int bk, const uint4 &wv, std::uint32_t s32) __attribute__((always_inline)) {
                            int dm = dot4(lds_i4[(bk << 1) | hp], wv);
                            dm += __shfl_xor(dm, 1, 64);
                            if (hp == 0)
                            {
                                const std::uint16_t sv = odd
                                    ? static_cast<std::uint16_t>(s32 >> 16u)
                                    : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                                ac = device_fp32_contract::add(
                                    ac, device_native_quantised_contract::singleScaleBlock(
                                            dm, __half2float(__ushort_as_half(sv)), lds_sc[bk]));
                            }
                        };
                        uint4 wA{}, wB{}, wC{};
                        std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                        ld(b0 + 0, wA, sA); ld(b0 + 1, wB, sB); ld(b0 + 2, wC, sC);
                        cs1(b0 + 0, wA, sA); ld(b0 + 3, wA, sA);
                        cs1(b0 + 1, wB, sB); ld(b0 + 4, wB, sB);
                        cs1(b0 + 2, wC, sC); ld(b0 + 5, wC, sC);
                        cs1(b0 + 3, wA, sA); ld(b0 + 6, wA, sA);
                        cs1(b0 + 4, wB, sB); ld(b0 + 7, wB, sB);
                        cs1(b0 + 5, wC, sC); ld(b0 + 8, wC, sC);
                        cs1(b0 + 6, wA, sA); ld(b0 + 9, wA, sA);
                        cs1(b0 + 7, wB, sB); cs1(b0 + 8, wC, sC); cs1(b0 + 9, wA, sA);
                        if (hp == 0)
                            lds_fold[hw * 48 + col_in] = ac;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (wave < 4 && lane < nc)
                    {
                        const float *fp_emb = lds_fold + lane;
                        const float *fp_hid = lds_fold + (8 + wave * 8) * 48 + lane;
                        float s = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 8; ++pi)
                            s = device_fp32_contract::add(s, fp_emb[pi * 48]);
#pragma unroll
                        for (int pi = 0; pi < 8; ++pi)
                            s = device_fp32_contract::add(s, fp_hid[pi * 48]);
                        inv.mtp_mix.projected_out[static_cast<std::size_t>(wave) * static_cast<std::size_t>(H) +
                                                  static_cast<std::size_t>(c0 + lane)] = s;
                    }
                }
                gridBarrier1024<false>(bar, kGrid, bp, true);
                if (bid == 0 && tid == 0)
                {
                    __hip_atomic_store(nh_arr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(emb_rdy, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            else
            {
                if (bid < 4)
                    run_norm_hidden();
                else if (bid == 4)
                    run_norm_embedding();
                gridBarrier1024<false>(bar, kGrid, bp, bid < 5);

                auto *lds_u4 = reinterpret_cast<uint4 *>(lds_raw);
                const auto *lds_i4 = reinterpret_cast<const int4 *>(lds_raw);
                float *lds_sc = reinterpret_cast<float *>(lds_raw + 12800u);
                float *lds_fold = reinterpret_cast<float *>(lds_raw + 14464u);
                const auto *src_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(concat_q8));
                if (tid < 800)
                    lds_u4[tid] = fast_cb::loadG4<false>(src_u4 + tid);
                const float2 *src_m = fast_cb::uniformPtr(concat_meta);
                if (tid < 400)
                    lds_sc[tid] = src_m[tid].x;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                const int c0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / kGrid) << 1);
                const int c1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / kGrid) << 1);
                const int nc = c1 - c0;
                const int half_nc = nc >> 1;
                const int ch = wave >> 3;
                const int hw = wave & 7;
                const int cl = lane >> 1;
                const int hp = lane & 1;
                const int col_in = ch * half_nc + cl;
                if (cl < half_nc)
                {
                    const auto up = fast_cb::hoistUniformPlanes(inv.mtp_mix.fc.quantised, static_cast<std::uint32_t>(H));
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                    const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + col_in);
                    const std::uint32_t pv0 = (col_u << 5u) | (static_cast<std::uint32_t>(hp) << 4u);
                    const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                    const bool odd = (col_u & 1u) != 0u;
                    auto ld = [&](int bk, uint4 &wv, std::uint32_t &s32) __attribute__((always_inline)) {
                        const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                        wv = loadBufL1D4Soff(r_wp, pv0, bku * (2560u << 5u));
                        s32 = loadBufL1D32Soff(r_ws, sv0, bku * (2560u << 1u));
                    };

                    // Part 1: W_eh_emb (bk 0..79) — all 16 waves (2 col-halves x 8 K-parts), 2 lanes/col, Pipe=3.
                    {
                        const int b0 = hw * 10;
                        float ac = 0.0f;
                        auto cs1 = [&](int bk, const uint4 &wv, std::uint32_t s32) __attribute__((always_inline)) {
                            int dm = dot4(lds_i4[(bk << 1) | hp], wv);
                            dm += __shfl_xor(dm, 1, 64);
                            if (hp == 0)
                            {
                                const std::uint16_t sv = odd
                                    ? static_cast<std::uint16_t>(s32 >> 16u)
                                    : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                                ac = device_fp32_contract::add(
                                    ac, device_native_quantised_contract::singleScaleBlock(
                                            dm, __half2float(__ushort_as_half(sv)), lds_sc[bk]));
                            }
                        };
                        uint4 wA{}, wB{}, wC{};
                        std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                        ld(b0 + 0, wA, sA); ld(b0 + 1, wB, sB); ld(b0 + 2, wC, sC);
                        cs1(b0 + 0, wA, sA); ld(b0 + 3, wA, sA);
                        cs1(b0 + 1, wB, sB); ld(b0 + 4, wB, sB);
                        cs1(b0 + 2, wC, sC); ld(b0 + 5, wC, sC);
                        cs1(b0 + 3, wA, sA); ld(b0 + 6, wA, sA);
                        cs1(b0 + 4, wB, sB); ld(b0 + 7, wB, sB);
                        cs1(b0 + 5, wC, sC); ld(b0 + 8, wC, sC);
                        cs1(b0 + 6, wA, sA); ld(b0 + 9, wA, sA);
                        cs1(b0 + 7, wB, sB); cs1(b0 + 8, wC, sC); cs1(b0 + 9, wA, sA);
                        if (hp == 0)
                            lds_fold[hw * 48 + col_in] = ac;
                    }
                    // Part 2: W_eh_hid (bk 80..159) — all 16 waves (2 col-halves x 8 K-parts), 2 lanes/col, Pipe=3.
                    {
                        const int b0 = 80 + hw * 10;
                        float ac0 = 0.0f, ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
                        auto cs4 = [&](int bk, const uint4 &wv, std::uint32_t s32) __attribute__((always_inline)) {
                            const int i0 = bk, i1 = bk + 80, i2 = bk + 160, i3 = bk + 240;
                            int d0 = dot4(lds_i4[(i0 << 1) | hp], wv);
                            int d1 = dot4(lds_i4[(i1 << 1) | hp], wv);
                            int d2 = dot4(lds_i4[(i2 << 1) | hp], wv);
                            int d3 = dot4(lds_i4[(i3 << 1) | hp], wv);
                            d0 += __shfl_xor(d0, 1, 64);
                            d1 += __shfl_xor(d1, 1, 64);
                            d2 += __shfl_xor(d2, 1, 64);
                            d3 += __shfl_xor(d3, 1, 64);
                            if (hp == 0)
                            {
                                const std::uint16_t sv = odd
                                    ? static_cast<std::uint16_t>(s32 >> 16u)
                                    : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                                const float wsf = __half2float(__ushort_as_half(sv));
                                ac0 = device_fp32_contract::add(ac0, device_native_quantised_contract::singleScaleBlock(d0, wsf, lds_sc[i0]));
                                ac1 = device_fp32_contract::add(ac1, device_native_quantised_contract::singleScaleBlock(d1, wsf, lds_sc[i1]));
                                ac2 = device_fp32_contract::add(ac2, device_native_quantised_contract::singleScaleBlock(d2, wsf, lds_sc[i2]));
                                ac3 = device_fp32_contract::add(ac3, device_native_quantised_contract::singleScaleBlock(d3, wsf, lds_sc[i3]));
                            }
                        };
                        uint4 wA{}, wB{}, wC{};
                        std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                        ld(b0 + 0, wA, sA); ld(b0 + 1, wB, sB); ld(b0 + 2, wC, sC);
                        cs4(b0 + 0, wA, sA); ld(b0 + 3, wA, sA);
                        cs4(b0 + 1, wB, sB); ld(b0 + 4, wB, sB);
                        cs4(b0 + 2, wC, sC); ld(b0 + 5, wC, sC);
                        cs4(b0 + 3, wA, sA); ld(b0 + 6, wA, sA);
                        cs4(b0 + 4, wB, sB); ld(b0 + 7, wB, sB);
                        cs4(b0 + 5, wC, sC); ld(b0 + 8, wC, sC);
                        cs4(b0 + 6, wA, sA); ld(b0 + 9, wA, sA);
                        cs4(b0 + 7, wB, sB); cs4(b0 + 8, wC, sC); cs4(b0 + 9, wA, sA);
                        if (hp == 0)
                        {
                            lds_fold[(8 + 0 * 8 + hw) * 48 + col_in] = ac0;
                            lds_fold[(8 + 1 * 8 + hw) * 48 + col_in] = ac1;
                            lds_fold[(8 + 2 * 8 + hw) * 48 + col_in] = ac2;
                            lds_fold[(8 + 3 * 8 + hw) * 48 + col_in] = ac3;
                        }
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (wave < 4 && lane < nc)
                {
                    const float *fp_emb = lds_fold + lane;
                    const float *fp_hid = lds_fold + (8 + wave * 8) * 48 + lane;
                    float s = 0.0f;
#pragma unroll
                    for (int pi = 0; pi < 8; ++pi)
                        s = device_fp32_contract::add(s, fp_emb[pi * 48]);
#pragma unroll
                    for (int pi = 0; pi < 8; ++pi)
                        s = device_fp32_contract::add(s, fp_hid[pi * 48]);
                    inv.mtp_mix.projected_out[static_cast<std::size_t>(wave) * static_cast<std::size_t>(H) +
                                              static_cast<std::size_t>(c0 + lane)] = s;
                }
                gridBarrier1024<false>(bar, kGrid, bp, true);
            }
        }

        // Phases 1-5: Shared 60x1024 DenseFA Pre + inline FP16 KV append body
        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, inv.row_capacity, H, R, tail_off);
        runGroupedVerifierDenseFAM1Body(inv, hc_sc, lds_raw, bp, bid, tid, wave, lane);
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    const void *getDenseFAM1PreVerifierKernelFast() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierDenseFAM1Kernel);
    }

    const void *getDenseFAM1WithInputMixVerifierKernelFast(bool inline_embedding_pp) noexcept
    {
        return inline_embedding_pp
                   ? reinterpret_cast<const void *>(groupedVerifierDenseFAM1WithInputMixKernel<true>)
                   : reinterpret_cast<const void *>(groupedVerifierDenseFAM1WithInputMixKernel<false>);
    }

    const void *getDenseFAM1PostVerifierKernelFast() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierDenseFAPostM1Kernel);
    }
} // namespace llaminar2::rocm::grouped_verifier_qsa::detail
