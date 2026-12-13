/**
 * @file ROCmGroupedVerifierHCFFNPrefix.hip.inc
 * @brief HCFFN-local 1024-thread GFX9 HyperConnection Prefix (`Q8_0` & `IQ4_NL`, `M = 1..16`)
 *        with `WriteMixedHalf2` pre-pack (into dead `sc.hcDownPartials()` for `P4a_PrePackLDS_16`),
 *        unified 12-wave lockstep `SLC` + Scalar-K$ `IQ4_NL` `HC_Down`/`HC_Up` (`4x` fewer HBM
 *        weight reads on `M = 16`!), and optional `DeferFP32Injection` (`Compact8`).
 *
 * Kept strictly local to HCFFN so `ROCmGroupedVerifier1024Prefix.cuh` (shared with GDN/QSA)
 * stays 100% untouched. Non-canonical geometries and non-GFX9 targets delegate to the exact
 * portable prefix functions and return `false` (`wrote_mixed_h2 = false`).
 */
#pragma once

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    using namespace grouped_verifier;

#if defined(__HIPCC__)

    /**
     * @brief Execute canonical GFX9 `Q8_0 (19)` or `IQ4_NL (4)` HCFFN Prefix (`M = 1..16`, `H = 2560`,
     *        `R = 320`, `down_kb = 16`, `gdim = 60`).
     * @return `true` if fast path executed (and populated `sc.mixedHalf2()` when `WriteMixedHalf2 == true`);
     *         `false` if caller must fall back to the portable prefix (and `sc.mixedHalf2()` was NOT written).
     */
    template <int HcCB, bool WriteMixedHalf2 = true, bool DeferFP32Injection = false>
    __device__ __forceinline__ bool tryExecuteVerifierHCPrefix1024ForHCFFN(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        float *lds_buf,
        unsigned &barrier_phase) noexcept
    {
        static_assert(HcCB == 19 || HcCB == 4, "HCFFN fast prefix requires Q8_0 (19) or IQ4_NL (4)");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int kH = 2560;
        constexpr int kR = 320;
        constexpr int kGrid = 60;
        if constexpr (!DeferFP32Injection)
        {
            const int H = __builtin_amdgcn_readfirstlane(hc.hidden);
            const int R = __builtin_amdgcn_readfirstlane(hc.low_rank);
            const int gdim = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));
            const bool is_fast =
                (__builtin_amdgcn_readfirstlane(
                     static_cast<std::uint32_t>(H ^ kH) |
                     static_cast<std::uint32_t>(R ^ kR) |
                     static_cast<std::uint32_t>(gdim ^ kGrid) |
                     static_cast<std::uint32_t>(hc.hc_down.k_partitions ^ 16) |
                     ((static_cast<std::uint32_t>(live - 1) >= 16u) ? 1u : 0u)) == 0u);
            if (__builtin_expect(!is_fast, 0))
                return false;
        }

        using U2 = std::uint32_t __attribute__((ext_vector_type(2)));
        using U4 = std::uint32_t __attribute__((ext_vector_type(4)));
        using U8 = std::uint32_t __attribute__((ext_vector_type(8)));
        using SmemU2 = const U2 __attribute__((address_space(4))) *;
        using SmemU8 = const U8 __attribute__((address_space(4))) *;

        constexpr std::uint32_t kLdsBytes =
            static_cast<std::uint32_t>(kPrefix1024LdsFloats) * sizeof(float);
        constexpr std::uint32_t kP2MetaOff = 20480u;
        constexpr std::uint32_t kP2ScOff = 23040u;
        constexpr std::uint32_t kInjLdsOff = 26880u;
        constexpr std::uint32_t kP3OutOff = 11264u;
        constexpr std::uint32_t kP3ScOff = 22528u;
        static_assert((512u + 2u * static_cast<std::uint32_t>(kH)) * sizeof(float) <= kP2ScOff,
                      "P1 DualSq lv0/lv1 overlaps lds_p2sc");
        static_assert(16u * 40u * 32u <= kP2MetaOff, "P2 normQ8 overlaps normMeta");
        static_assert(kP2MetaOff + 16u * 40u * sizeof(float) <= kP2ScOff,
                      "P2 normMeta overlaps lds_p2sc");
        static_assert(kP2ScOff + 20u * 44u * 4u <= kInjLdsOff, "lds_p2sc overlaps lds_inj");
        static_assert(kInjLdsOff + 2u * 260u * sizeof(float) <= kLdsBytes,
                      "P2 lds_inj exceeds kPrefix1024LdsFloats");
        static_assert(16u * 4u * 44u * sizeof(float) <= kP3OutOff, "P3b lnorm overlaps lds_logits");
        static_assert(kP3OutOff + 16u * 4u * 44u * sizeof(float) <= kP3ScOff,
                      "P3b lds_logits overlaps lds_p3sc");
        static_assert(kP3ScOff + 40u * 22u * 4u <= kLdsBytes,
                      "P3b lds_p3sc exceeds kPrefix1024LdsFloats");

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        const int total_branches = live << 2;
        const unsigned phase_in = __builtin_amdgcn_readfirstlane(barrier_phase);
        unsigned local_bp = phase_in;
        auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
        auto *lds_p2sc = reinterpret_cast<std::uint16_t *>(lds_raw + kP2ScOff);
        auto *lds_p3sc = reinterpret_cast<std::uint16_t *>(lds_raw + kP3ScOff);

        // =====================================================================
        // Phase 1: Parallel 512+512 DualSq / Single-Pass BranchRMSNorm (waves 0..9)
        //          || Concurrent HC_Down Scale Preload (waves 10..15 & idle CTAs)
        // =====================================================================
        {
            const bool has_two = DeferFP32Injection
                ? false
                : (__builtin_amdgcn_readfirstlane((bid + kGrid < total_branches) ? 1 : 0) != 0);
            const bool do_norm = (__builtin_amdgcn_readfirstlane((bid < total_branches) ? 1 : 0) != 0);

            auto loadQuad = [&](int bi, int q, float *lv) __attribute__((always_inline)) {
                const std::size_t base = static_cast<std::size_t>(bi) * 2560u;
                float4 p4{};
                if (__builtin_amdgcn_readfirstlane(hc.has_previous_write ? 1 : 0) != 0)
                {
                    const uint4 rvu = fast_cb::loadG4<false>(
                        fast_cb::uniformPtr(hc.prev_write_residual + base) + (q << 2));
                    const uint4 bvu = fast_cb::loadG4<false>(
                        fast_cb::uniformPtr(hc.prev_write_block + static_cast<std::size_t>(bi >> 2) * 2560u) +
                        (q << 2));
                    const float gate = qwen4exp::branch_norm_native::residualGate(
                        __uint_as_float(__builtin_amdgcn_readfirstlane(
                            fast_cb::loadG32<false>(hc.prev_write_gates + bi))));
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
                    const uint4 svu = fast_cb::loadG4<false>(
                        fast_cb::uniformPtr(hc.trunk_out + base) + (q << 2));
                    p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                     __uint_as_float(svu.z), __uint_as_float(svu.w));
                }
                reinterpret_cast<float4 *>(lv)[q] = p4;
            };
            auto partial10 = [&](const float *lv, int t256) __attribute__((always_inline)) {
                float v0 = lv[t256 + 0 * 256], v1 = lv[t256 + 1 * 256];
                float v2 = lv[t256 + 2 * 256], v3 = lv[t256 + 3 * 256];
                float v4 = lv[t256 + 4 * 256], v5 = lv[t256 + 5 * 256];
                float v6 = lv[t256 + 6 * 256], v7 = lv[t256 + 7 * 256];
                float v8 = lv[t256 + 8 * 256], v9 = lv[t256 + 9 * 256];
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4),
                                  "+v"(v5), "+v"(v6), "+v"(v7), "+v"(v8), "+v"(v9));
                float p = 0.0f;
                p = fmaf(v0, v0, p); p = fmaf(v1, v1, p);
                p = fmaf(v2, v2, p); p = fmaf(v3, v3, p);
                p = fmaf(v4, v4, p); p = fmaf(v5, v5, p);
                p = fmaf(v6, v6, p); p = fmaf(v7, v7, p);
                p = fmaf(v8, v8, p); p = fmaf(v9, v9, p);
                return p;
            };
            auto storeQuad = [&](int bi, int q, const float4 &p4, const uint4 &gu,
                                 float ssum) __attribute__((always_inline)) {
                const std::size_t base = static_cast<std::size_t>(bi) * 2560u;
                const float inv = qwen4exp::branch_norm_native::normalizationInverse(ssum, kH, hc.hc_eps);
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
                const int q_step = has_two ? 512 : 1024;
                const int bi = bid + half * kGrid;
                float *lv = lds_buf + 512 + half * 2560;
                const float *bg = fast_cb::uniformPtr(
                    hc.norm_gain + static_cast<std::size_t>(bi & 3) * 2560u);
                uint4 gu_pre{};
                if (t_sub < 640)
                {
#pragma unroll 1
                    for (int q = t_sub; q < 640; q += q_step)
                        loadQuad(bi, q, lv);
                    if (!has_two)
                        gu_pre = fast_cb::loadG4<false>(bg + (t_sub << 2));
                }
                else if (!has_two)
                {
                    const int pc0 = __builtin_amdgcn_readfirstlane((bid * 5120) / kGrid);
                    const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 5120) / kGrid);
                    const int pc0_ev = pc0 & ~1;
                    const int n_pairs = ((pc1 + 1) >> 1) - (pc0_ev >> 1);
                    const int tot_p2p = n_pairs * 20;
                    const auto r_dws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                    auto *sc32 = reinterpret_cast<std::uint32_t *>(lds_p2sc);
#pragma unroll 1
                    for (int idx = tid - 640; idx < tot_p2p; idx += 384)
                    {
                        int jj = (n_pairs == 43) ? ((idx * 1525) >> 16) : ((idx * 1490) >> 16);
                        int pp = idx - jj * n_pairs;
                        if (pp < 0) { --jj; pp += n_pairs; }
                        const int pc = pc0_ev + (pp << 1);
                        const int part = ((pc >> 5) * 6554) >> 16;
                        const int col = pc - part * 320;
                        sc32[jj * 44 + pp] = fast_cb::loadBufSlc32(
                            r_dws, (static_cast<std::uint32_t>(part * 20 + jj) * 320u +
                                    static_cast<std::uint32_t>(col)) << 1u);
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (t_sub < 256)
                    lds_buf[half * 256 + t_sub] = partial10(lv, t_sub);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (wave == 0 || (has_two && wave == 8))
                {
                    float *rb = lds_buf + half * 256;
                    const float left = __fadd_rn(rb[lane], rb[lane + 128]);
                    const float right = __fadd_rn(rb[lane + 64], rb[lane + 192]);
                    float v = __fadd_rn(left, right);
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
                const float ssum = lds_buf[half * 256];
                if (!has_two)
                {
                    if (t_sub < 640)
                        storeQuad(bi, t_sub, reinterpret_cast<const float4 *>(lv)[t_sub], gu_pre, ssum);
                }
                else
                {
#pragma unroll 1
                    for (int q = t_sub; q < 640; q += q_step)
                    {
                        const float4 p4 = reinterpret_cast<const float4 *>(lv)[q];
                        const uint4 gu = fast_cb::loadG4<false>(bg + (q << 2));
                        storeQuad(bi, q, p4, gu, ssum);
                    }
                }
            }
            else
            {
                const int pc0 = __builtin_amdgcn_readfirstlane((bid * 5120) / kGrid);
                const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 5120) / kGrid);
                const int pc0_ev = pc0 & ~1;
                const int n_pairs = ((pc1 + 1) >> 1) - (pc0_ev >> 1);
                if (tid < n_pairs * 20)
                {
                    const auto r_dws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                    int jj = (n_pairs == 43) ? ((tid * 1525) >> 16) : ((tid * 1490) >> 16);
                    int pp = tid - jj * n_pairs;
                    if (pp < 0) { --jj; pp += n_pairs; }
                    const int pc = pc0_ev + (pp << 1);
                    const int part = ((pc >> 5) * 6554) >> 16;
                    const int col = pc - part * 320;
                    reinterpret_cast<std::uint32_t *>(lds_p2sc)[jj * 44 + pp] =
                        fast_cb::loadBufSlc32(
                            r_dws, (static_cast<std::uint32_t>(part * 20 + jj) * 320u +
                                    static_cast<std::uint32_t>(col)) << 1u);
                }
            }
            if constexpr (!DeferFP32Injection)
            {
                if (tid == 0)
                {
                    auto *li0 = reinterpret_cast<std::uint32_t *>(lds_raw + kInjLdsOff);
                    li0[128] = 0u;
                    li0[256] = 0u;
                    li0[260 + 128] = 0u;
                    li0[260 + 256] = 0u;
                }
            }
            const bool drain_p1 = (__builtin_amdgcn_readfirstlane((do_norm && (has_two || (wave < 10))) ? 1 : 0) != 0);
            gridBarrier1024<false, true>(sc.bar, kGrid, local_bp, drain_p1);
        }

        // =====================================================================
        // Phase 2: Pre-Join Weight Prefetch + Lockstep SLC Pipe=4 HC_Down
        //          (`Q8_0` 12-wave 2L/col or `IQ4_NL` 8-wave 1L/col)
        //          || Concurrent 2w-Parallel FP32 Injection (when `!DeferFP32Injection`)
        // =====================================================================
        {
            auto *lds_inj0 = reinterpret_cast<float *>(lds_raw + kInjLdsOff);
            auto *lds_inj1 = lds_inj0 + 260;
            const int pc0 = __builtin_amdgcn_readfirstlane((bid * 5120) / kGrid);
            const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 5120) / kGrid);
            const int pc_cnt = pc1 - pc0;
            const bool p1_preloaded_sc =
                (__builtin_amdgcn_readfirstlane((bid + kGrid >= total_branches) ? 1 : 0) != 0);
            const int p_min = __builtin_amdgcn_readfirstlane(((pc0 >> 5) * 6554) >> 16);
            const int p_max = __builtin_amdgcn_readfirstlane((((pc1 - 1) >> 5) * 6554) >> 16);
            const int blk_base = p_min * 20;
            const int blk_cnt = (p_max - p_min + 1) * 20;
            const int blk_u4 = blk_cnt << 1;
            const int total_u4 = live * blk_u4;
            const int total_sc = live * blk_cnt;
            const auto *nq_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.normQ8()));
            const float2 *nm_p = fast_cb::uniformPtr(sc.normMeta());
            auto dU = [&](int i) __attribute__((always_inline)) {
                const int r = (blk_cnt == 20) ? ((i * 1639) >> 16) : ((i * 820) >> 16);
                return (i - r * blk_u4 < 0) ? (r - 1) : r;
            };
            auto dS = [&](int i) __attribute__((always_inline)) {
                const int r = (blk_cnt == 20) ? ((i * 3277) >> 16) : ((i * 1639) >> 16);
                return (i - r * blk_cnt < 0) ? (r - 1) : r;
            };
            uint4 sq0{}, sq1{};
            std::uint32_t ssc = 0u, ws_u = 0u;
            int jj = 0, pp = 0;
            if (tid < total_u4)
            {
                const int r = dU(tid);
                sq0 = fast_cb::loadG4<false>(nq_u4 + r * 640 + (blk_base << 1) + (tid - r * blk_u4));
            }
            if constexpr (!DeferFP32Injection)
            {
                if (tid + 1024 < total_u4)
                {
                    const int i2 = tid + 1024;
                    const int r = dU(i2);
                    sq1 = fast_cb::loadG4<false>(nq_u4 + r * 640 + (blk_base << 1) + (i2 - r * blk_u4));
                }
            }
            if (tid < total_sc)
            {
                const int r = dS(tid);
                ssc = fast_cb::loadG32<false>(&(nm_p[r * 320 + blk_base + (tid - r * blk_cnt)].x));
            }
            const int pc0_ev = pc0 & ~1;
            const int n_pairs = ((pc1 + 1) >> 1) - (pc0_ev >> 1);
            const int tot_p2p = n_pairs * 20;
            if (!p1_preloaded_sc && tid < tot_p2p)
            {
                const auto r_dws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                jj = (n_pairs == 43) ? ((tid * 1525) >> 16) : ((tid * 1490) >> 16);
                pp = tid - jj * n_pairs;
                if (pp < 0) { --jj; pp += n_pairs; }
                const int pc = pc0_ev + (pp << 1);
                const int part = ((pc >> 5) * 6554) >> 16;
                const int col = pc - part * 320;
                ws_u = fast_cb::loadBufSlc32(
                    r_dws, (static_cast<std::uint32_t>(part * 20 + jj) * 320u +
                            static_cast<std::uint32_t>(col)) << 1u);
            }

            uint4 w0{}, w1{}, w2{}, w3{};
            const auto r_dwp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.payload));
            constexpr int kP2Waves = (HcCB == 19) ? 12 : 8;
            const int wc = __builtin_amdgcn_readfirstlane(wave >> 2);
            const int wr = __builtin_amdgcn_readfirstlane((live > 2) ? (wave & 3) : ((wave + wc) & 3));
            const int r0 = wr << 1;
            const int lc = (HcCB == 19) ? (lane >> 1) : lane;
            const int hp = (HcCB == 19) ? (lane & 1) : 0;
            const int pc_loc = (HcCB == 19) ? ((wc << 5) + lc) : ((wc << 6) + lc);
            const bool p2_active = (wave < kP2Waves) && (r0 < live) && (pc_loc < pc_cnt);
            int pc = 0, b_off = 0;
            std::uint32_t vb = 0u;
            if (p2_active)
            {
                pc = pc0 + pc_loc;
                const int part = ((pc >> 5) * 6554) >> 16;
                const int col = pc - part * 320;
                b_off = (part - p_min) * 20;
                if constexpr (HcCB == 19)
                {
                    vb = ((static_cast<std::uint32_t>(part * 20) * 320u +
                           static_cast<std::uint32_t>(col)) << 5u) |
                         (static_cast<std::uint32_t>(hp) << 4u);
                    const U4 v0 = __builtin_amdgcn_raw_buffer_load_b128(r_dwp, vb, 0u, 2);
                    const U4 v1 = __builtin_amdgcn_raw_buffer_load_b128(r_dwp, vb, 10240u, 2);
                    w0 = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                    w1 = make_uint4(v1[0], v1[1], v1[2], v1[3]);
                }
                else
                {
                    vb = (static_cast<std::uint32_t>(part * 20) * 320u +
                          static_cast<std::uint32_t>(col)) << 4u;
                    const U4 v0 = __builtin_amdgcn_raw_buffer_load_b128(r_dwp, vb, 0u, 2);
                    const U4 v1 = __builtin_amdgcn_raw_buffer_load_b128(r_dwp, vb, 5120u, 2);
                    w0 = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                    w1 = make_uint4(v1[0], v1[1], v1[2], v1[3]);
                }
            }

            if (tid < total_u4) reinterpret_cast<uint4 *>(lds_raw)[tid] = sq0;
            if constexpr (!DeferFP32Injection)
            {
                if (tid + 1024 < total_u4) reinterpret_cast<uint4 *>(lds_raw)[tid + 1024] = sq1;
            }
            if (tid < total_sc) reinterpret_cast<float *>(lds_raw + kP2MetaOff)[tid] = __uint_as_float(ssc);
            if (!p1_preloaded_sc && tid < tot_p2p) reinterpret_cast<std::uint32_t *>(lds_p2sc)[jj * 44 + pp] = ws_u;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            int inj_kind = 0;
            if constexpr (!DeferFP32Injection)
            {
                if (hc.injection_out != nullptr && hc.injection.n > 0)
                {
                    inj_kind = -1;
                    if (((static_cast<std::uint32_t>(hc.injection.n) ^ 4u) |
                         (static_cast<std::uint32_t>(hc.injection.k) ^ 10240u)) == 0u &&
                        hc.injection.encoding == WeightEncoding::FP32)
                    {
                        inj_kind = 1;
                    }
                }
                inj_kind = __builtin_amdgcn_readfirstlane(inj_kind);
            }

            const auto *lq = reinterpret_cast<const int4 *>(lds_raw);
            const float *ls = reinterpret_cast<const float *>(lds_raw + kP2MetaOff);
            if (wave < kP2Waves)
            {
                if (p2_active)
                {
                    const int p2_sc_bias = pc0 & 1;
                    const int sc_col = pc_loc + p2_sc_bias;
                    const int r1 = (r0 + 1 < live) ? (r0 + 1) : r0;
                    const int r2 = 8 + r0;
                    const bool has_hi = DeferFP32Injection
                        ? false
                        : (__builtin_amdgcn_readfirstlane((r2 < live) ? 1 : 0) != 0);
                    const int r3 = (r2 + 1 < live) ? (r2 + 1) : r2;
                    if constexpr (HcCB == 19)
                    {
                        const int rm_a = hp ? r1 : r0;
                        const int rm_b = hp ? r3 : r2;
                        auto ld = [&](int j, uint4 &wv) __attribute__((always_inline)) {
                            const U4 v = __builtin_amdgcn_raw_buffer_load_b128(
                                r_dwp, vb, static_cast<std::uint32_t>(j) * 10240u, 2);
                            wv = make_uint4(v[0], v[1], v[2], v[3]);
                        };
                        ld(2, w2); ld(3, w3);
                        float acc_a = 0.0f, acc_b = 0.0f;
                        auto cs = [&](int j, const uint4 &wv) __attribute__((always_inline)) {
                            const float wsf = __half2float(__ushort_as_half(lds_p2sc[j * 88 + sc_col]));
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
                        };
#pragma unroll 1
                        for (int j = 0; j < 20; j += 4)
                        {
                            const int jn = (j < 16) ? (j + 4) : 16;
                            cs(j + 0, w0); ld(jn + 0, w0);
                            cs(j + 1, w1); ld(jn + 1, w1);
                            cs(j + 2, w2); ld(jn + 2, w2);
                            cs(j + 3, w3); ld(jn + 3, w3);
                        }
                        if (r0 + hp < live) sc.hcDownPartials()[static_cast<std::size_t>(rm_a) * 5120u + pc] = acc_a;
                        if (r2 + hp < live) sc.hcDownPartials()[static_cast<std::size_t>(rm_b) * 5120u + pc] = acc_b;
                    }
                    else
                    {
                        auto ld = [&](int j, uint4 &wv) __attribute__((always_inline)) {
                            const U4 v = __builtin_amdgcn_raw_buffer_load_b128(
                                r_dwp, vb, static_cast<std::uint32_t>(j) * 5120u, 2);
                            wv = make_uint4(v[0], v[1], v[2], v[3]);
                        };
                        ld(2, w2); ld(3, w3);
                        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                        std::uint32_t c03020100 = 0x03020100u;
                        asm("" : "+v"(c03020100));
                        auto lutLo = [&](std::uint32_t w) __attribute__((always_inline)) -> int {
                            constexpr std::uint32_t kL0 = 0xbfad9881u, kL1 = 0xf6eaddcfu;
                            constexpr std::uint32_t kL2 = 0x26190d01u, kL3 = 0x71594535u;
                            const std::uint32_t li = w & 0x07070707u;
                            const std::uint32_t lp0 = __builtin_amdgcn_perm(kL1, kL0, li);
                            const std::uint32_t lp1 = __builtin_amdgcn_perm(kL3, kL2, li);
                            std::uint32_t lsel;
                            __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(lsel) : "s"(0x04040404u), "v"(w >> 1u), "v"(c03020100));
                            return static_cast<int>(__builtin_amdgcn_perm(lp1, lp0, lsel));
                        };
                        auto lutHi = [&](std::uint32_t w) __attribute__((always_inline)) -> int {
                            constexpr std::uint32_t kL0 = 0xbfad9881u, kL1 = 0xf6eaddcfu;
                            constexpr std::uint32_t kL2 = 0x26190d01u, kL3 = 0x71594535u;
                            const std::uint32_t hw = w >> 4u;
                            const std::uint32_t hi = hw & 0x07070707u;
                            const std::uint32_t hp0 = __builtin_amdgcn_perm(kL1, kL0, hi);
                            const std::uint32_t hp1 = __builtin_amdgcn_perm(kL3, kL2, hi);
                            std::uint32_t hsel;
                            __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(hsel) : "s"(0x04040404u), "v"(hw >> 1u), "v"(c03020100));
                            return static_cast<int>(__builtin_amdgcn_perm(hp1, hp0, hsel));
                        };
                        auto cs = [&](int j, const uint4 &wv) __attribute__((always_inline)) {
                            const float wsf = __half2float(__ushort_as_half(lds_p2sc[j * 88 + sc_col]));
                            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                            {
                                const int wx = lutLo(wv.x), wy = lutLo(wv.y), wz = lutLo(wv.z), ww = lutLo(wv.w);
                                const int4 a0 = lq[(r0 * blk_cnt + b_off + j) << 1];
                                d0 = rocm_integer_contract::signedDot4(a0.x, wx, 0);
                                d0 = rocm_integer_contract::signedDot4(a0.y, wy, d0);
                                d0 = rocm_integer_contract::signedDot4(a0.z, wz, d0);
                                d0 = rocm_integer_contract::signedDot4(a0.w, ww, d0);
                                if (r0 + 1 < live)
                                {
                                    const int4 a1 = lq[(r1 * blk_cnt + b_off + j) << 1];
                                    d1 = rocm_integer_contract::signedDot4(a1.x, wx, 0);
                                    d1 = rocm_integer_contract::signedDot4(a1.y, wy, d1);
                                    d1 = rocm_integer_contract::signedDot4(a1.z, wz, d1);
                                    d1 = rocm_integer_contract::signedDot4(a1.w, ww, d1);
                                }
                                if constexpr (!DeferFP32Injection)
                                {
                                    if (has_hi)
                                    {
                                        const int4 a2 = lq[(r2 * blk_cnt + b_off + j) << 1];
                                        d2 = rocm_integer_contract::signedDot4(a2.x, wx, 0);
                                        d2 = rocm_integer_contract::signedDot4(a2.y, wy, d2);
                                        d2 = rocm_integer_contract::signedDot4(a2.z, wz, d2);
                                        d2 = rocm_integer_contract::signedDot4(a2.w, ww, d2);
                                        if (r2 + 1 < live)
                                        {
                                            const int4 a3 = lq[(r3 * blk_cnt + b_off + j) << 1];
                                            d3 = rocm_integer_contract::signedDot4(a3.x, wx, 0);
                                            d3 = rocm_integer_contract::signedDot4(a3.y, wy, d3);
                                            d3 = rocm_integer_contract::signedDot4(a3.z, wz, d3);
                                            d3 = rocm_integer_contract::signedDot4(a3.w, ww, d3);
                                        }
                                    }
                                }
                            }
                            {
                                const int wx = lutHi(wv.x), wy = lutHi(wv.y), wz = lutHi(wv.z), ww = lutHi(wv.w);
                                const int4 a0 = lq[((r0 * blk_cnt + b_off + j) << 1) | 1];
                                d0 = rocm_integer_contract::signedDot4(a0.x, wx, d0);
                                d0 = rocm_integer_contract::signedDot4(a0.y, wy, d0);
                                d0 = rocm_integer_contract::signedDot4(a0.z, wz, d0);
                                d0 = rocm_integer_contract::signedDot4(a0.w, ww, d0);
                                acc0 = device_fp32_contract::add(
                                    acc0, device_native_quantised_contract::singleScaleBlock(
                                              d0, wsf, ls[r0 * blk_cnt + b_off + j]));
                                if (r0 + 1 < live)
                                {
                                    const int4 a1 = lq[((r1 * blk_cnt + b_off + j) << 1) | 1];
                                    d1 = rocm_integer_contract::signedDot4(a1.x, wx, d1);
                                    d1 = rocm_integer_contract::signedDot4(a1.y, wy, d1);
                                    d1 = rocm_integer_contract::signedDot4(a1.z, wz, d1);
                                    d1 = rocm_integer_contract::signedDot4(a1.w, ww, d1);
                                    acc1 = device_fp32_contract::add(
                                        acc1, device_native_quantised_contract::singleScaleBlock(
                                                  d1, wsf, ls[r1 * blk_cnt + b_off + j]));
                                }
                                if constexpr (!DeferFP32Injection)
                                {
                                    if (has_hi)
                                    {
                                        const int4 a2 = lq[((r2 * blk_cnt + b_off + j) << 1) | 1];
                                        d2 = rocm_integer_contract::signedDot4(a2.x, wx, d2);
                                        d2 = rocm_integer_contract::signedDot4(a2.y, wy, d2);
                                        d2 = rocm_integer_contract::signedDot4(a2.z, wz, d2);
                                        d2 = rocm_integer_contract::signedDot4(a2.w, ww, d2);
                                        acc2 = device_fp32_contract::add(
                                            acc2, device_native_quantised_contract::singleScaleBlock(
                                                      d2, wsf, ls[r2 * blk_cnt + b_off + j]));
                                        if (r2 + 1 < live)
                                        {
                                            const int4 a3 = lq[((r3 * blk_cnt + b_off + j) << 1) | 1];
                                            d3 = rocm_integer_contract::signedDot4(a3.x, wx, d3);
                                            d3 = rocm_integer_contract::signedDot4(a3.y, wy, d3);
                                            d3 = rocm_integer_contract::signedDot4(a3.z, wz, d3);
                                            d3 = rocm_integer_contract::signedDot4(a3.w, ww, d3);
                                            acc3 = device_fp32_contract::add(
                                                acc3, device_native_quantised_contract::singleScaleBlock(
                                                          d3, wsf, ls[r3 * blk_cnt + b_off + j]));
                                        }
                                    }
                                }
                            }
                        };
#pragma unroll 1
                        for (int j = 0; j < 20; j += 4)
                        {
                            const int jn = (j < 16) ? (j + 4) : 16;
                            cs(j + 0, w0); ld(jn + 0, w0);
                            cs(j + 1, w1); ld(jn + 1, w1);
                            cs(j + 2, w2); ld(jn + 2, w2);
                            cs(j + 3, w3); ld(jn + 3, w3);
                        }
                        sc.hcDownPartials()[static_cast<std::size_t>(r0) * 5120u + pc] = acc0;
                        if (r0 + 1 < live) sc.hcDownPartials()[static_cast<std::size_t>(r1) * 5120u + pc] = acc1;
                        if constexpr (!DeferFP32Injection)
                        {
                            if (has_hi)
                            {
                                sc.hcDownPartials()[static_cast<std::size_t>(r2) * 5120u + pc] = acc2;
                                if (r2 + 1 < live) sc.hcDownPartials()[static_cast<std::size_t>(r3) * 5120u + pc] = acc3;
                            }
                        }
                    }
                }
            }
            else if constexpr (!DeferFP32Injection)
            {
                if (wave >= 12 && inj_kind == 1)
                {
                    const int inj_tasks = total_branches;
                    const int shifted_bid = (bid >= 8) ? (bid - 8) : (bid + 52);
                    const int w_rel = wave - 12;
                    const int team = (w_rel >= 2) ? 1 : 0;
                    const int ti = team * kGrid + shifted_bid;
                    if (ti < inj_tasks)
                    {
                        const auto *fw = static_cast<const float *>(hc.injection.floating_weights);
                        fp32Injection2Wave1024(
                            fast_cb::uniformPtr(hc.normalized_out + static_cast<std::size_t>(ti >> 2) * 10240u),
                            fast_cb::uniformPtr(fw + static_cast<std::size_t>(ti & 3) * 10240u),
                            hc.injection_out + ti, w_rel & 1, lane, team ? lds_inj1 : lds_inj0);
                    }
                }
            }
            if constexpr (!DeferFP32Injection)
            {
                if (__builtin_expect(inj_kind < 0, 0))
                {
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    fallbackInjectionPrefix1024(hc, sc, live, lds_buf, tid);
                }
            }
            gridBarrier1024<false, true>(sc.bar, kGrid, local_bp, true);
        }

        // =====================================================================
        // Phase 3a + Bar3 + Phase 3b: Burst Fold + 64B Interleaved TwoTermQ8
        //                             + Scalar-K$ HC_Up + ResidualRead + WriteMixedHalf2
        // =====================================================================
        {
            const int ch0 = __builtin_amdgcn_readfirstlane((bid * kH) / kGrid);
            const int ch1 = __builtin_amdgcn_readfirstlane(((bid + 1) * kH) / kGrid);
            const int n_ch = ch1 - ch0;
            const int all_r_blks = live * 10;
            constexpr int kP3aWaves = DeferFP32Injection ? 2 : 3;

            if (wave < kP3aWaves)
            {
                const int b_idx = bid + wave * kGrid;
                if (b_idx < all_r_blks && lane < 32)
                {
                    int r = (b_idx * 6554) >> 16;
                    int rem = b_idx - r * 10;
                    if (rem < 0) { --r; rem += 10; }
                    const int col = rem * 32 + lane;
                    const std::size_t off = static_cast<std::size_t>(b_idx) * 32u + static_cast<std::size_t>(lane);
                    const float *dp = fast_cb::uniformPtr(sc.hcDownPartials()) + static_cast<std::size_t>(r) * 5120u + col;
                    float v0 = __uint_as_float(fast_cb::loadG32<false>(dp + 0 * 320));
                    float v1 = __uint_as_float(fast_cb::loadG32<false>(dp + 1 * 320));
                    float v2 = __uint_as_float(fast_cb::loadG32<false>(dp + 2 * 320));
                    float v3 = __uint_as_float(fast_cb::loadG32<false>(dp + 3 * 320));
                    float v4 = __uint_as_float(fast_cb::loadG32<false>(dp + 4 * 320));
                    float v5 = __uint_as_float(fast_cb::loadG32<false>(dp + 5 * 320));
                    float v6 = __uint_as_float(fast_cb::loadG32<false>(dp + 6 * 320));
                    float v7 = __uint_as_float(fast_cb::loadG32<false>(dp + 7 * 320));
                    float v8 = __uint_as_float(fast_cb::loadG32<false>(dp + 8 * 320));
                    float v9 = __uint_as_float(fast_cb::loadG32<false>(dp + 9 * 320));
                    float v10 = __uint_as_float(fast_cb::loadG32<false>(dp + 10 * 320));
                    float v11 = __uint_as_float(fast_cb::loadG32<false>(dp + 11 * 320));
                    float v12 = __uint_as_float(fast_cb::loadG32<false>(dp + 12 * 320));
                    float v13 = __uint_as_float(fast_cb::loadG32<false>(dp + 13 * 320));
                    float v14 = __uint_as_float(fast_cb::loadG32<false>(dp + 14 * 320));
                    float v15 = __uint_as_float(fast_cb::loadG32<false>(dp + 15 * 320));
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
                    if (hc.activated_down_out) hc.activated_down_out[off] = val;
                    if (__builtin_expect(!isfinite(val), 0)) __builtin_trap();
                    std::int8_t *pr_b = sc.normQ8();
                    quantizeTwoTermInterleaved64B(
                        val, pr_b,
                        reinterpret_cast<float2 *>(pr_b + ((live <= 8) ? 5120u : 10240u)),
                        b_idx, lane);
                }
            }
            else
            {
                const int ch0_ev = ch0 & ~1;
                const int ch_pairs = ((ch1 + 1) >> 1) - (ch0_ev >> 1);
                const auto r_uws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_up.quantised.scales));
                const int tot_p = 40 * ch_pairs;
                constexpr int kT0 = kP3aWaves * 64;
                constexpr int kTStride = 1024 - kT0;
                for (int idx = tid - kT0; idx < tot_p; idx += kTStride)
                {
                    int tb = (ch_pairs == 21) ? ((idx * 3121) >> 16) : ((idx * 2979) >> 16);
                    int pp_u = idx - tb * ch_pairs;
                    if (pp_u < 0) { --tb; pp_u += ch_pairs; }
                    reinterpret_cast<std::uint32_t *>(lds_p3sc)[tb * 22 + pp_u] =
                        fast_cb::loadBufSlc32(
                            r_uws, (static_cast<std::uint32_t>(tb >> 2) * 10240u +
                                    static_cast<std::uint32_t>((tb & 3) * kH + ch0_ev + (pp_u << 1))) << 1u);
                }
            }
            gridBarrier1024<true, true>(
                sc.bar, kGrid, local_bp, (wave < kP3aWaves) && (bid + wave * kGrid < all_r_blks));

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
                    const bool has_hi = DeferFP32Injection
                        ? false
                        : (__builtin_amdgcn_readfirstlane((r2 < live) ? 1 : 0) != 0);
                    const int r3 = (r2 + 1 < live) ? (r2 + 1) : r2;
                    const bool has_r3 = (__builtin_amdgcn_readfirstlane((r2 + 1 < live) ? 1 : 0) != 0);
                    int br = 0, c = k_idx;
                    if (c >= n_ch) { c -= n_ch; ++br; }
                    if (c >= n_ch) { c -= n_ch; ++br; }
                    if (c >= n_ch) { c -= n_ch; ++br; }
                    const std::uint16_t *sc_b = lds_p3sc + br * 44 + c + p3_sc_bias;
                    const auto *s_pr = toPrefixSmemPtr(sc.normQ8());
                    const auto *s_m = s_pr + __builtin_amdgcn_readfirstlane((live <= 8) ? 5120u : 10240u);
                    const std::uint32_t pb0 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(r0) * 640u);
                    const std::uint32_t mb0 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(r0) * 80u);
                    const std::uint32_t pb1 = __builtin_amdgcn_readfirstlane(pb0 + (has_r1 ? 640u : 0u));
                    const std::uint32_t mb1 = __builtin_amdgcn_readfirstlane(mb0 + (has_r1 ? 80u : 0u));
                    float sp0 = 0.0f, sr0 = 0.0f, sp1 = 0.0f, sr1 = 0.0f;
                    float sp2 = 0.0f, sr2 = 0.0f, sp3 = 0.0f, sr3 = 0.0f;
                    auto do2Words = [&](std::uint32_t oa, std::uint32_t ob,
                                        std::uint32_t ma, std::uint32_t mb,
                                        float wsf,
                                        std::uint32_t w0x, std::uint32_t w0y, std::uint32_t w0z, std::uint32_t w0w,
                                        std::uint32_t w1x, std::uint32_t w1y, std::uint32_t w1z, std::uint32_t w1w,
                                        float &spa, float &sra, float &spb, float &srb) __attribute__((always_inline)) {
                        const U8 ppa = *reinterpret_cast<SmemU8>(s_pr + oa);
                        const U8 ppb = *reinterpret_cast<SmemU8>(s_pr + ob);
                        const U2 msa = *reinterpret_cast<SmemU2>(s_m + ma);
                        const U2 msb = *reinterpret_cast<SmemU2>(s_m + mb);
                        int da = prefixSignedDot4SV(ppa[0], w0x, 0), db = prefixSignedDot4SV(ppb[0], w0x, 0);
                        da = prefixSignedDot4SV(ppa[1], w0y, da); db = prefixSignedDot4SV(ppb[1], w0y, db);
                        da = prefixSignedDot4SV(ppa[2], w0z, da); db = prefixSignedDot4SV(ppb[2], w0z, db);
                        da = prefixSignedDot4SV(ppa[3], w0w, da); db = prefixSignedDot4SV(ppb[3], w0w, db);
                        da = prefixSignedDot4SV(ppa[4], w1x, da); db = prefixSignedDot4SV(ppb[4], w1x, db);
                        da = prefixSignedDot4SV(ppa[5], w1y, da); db = prefixSignedDot4SV(ppb[5], w1y, db);
                        da = prefixSignedDot4SV(ppa[6], w1z, da); db = prefixSignedDot4SV(ppb[6], w1z, db);
                        da = prefixSignedDot4SV(ppa[7], w1w, da); db = prefixSignedDot4SV(ppb[7], w1w, db);
                        spa = device_fp32_contract::add(
                            spa, device_native_quantised_contract::singleScaleBlock(da, wsf, __uint_as_float(msa[0])));
                        spb = device_fp32_contract::add(
                            spb, device_native_quantised_contract::singleScaleBlock(db, wsf, __uint_as_float(msb[0])));
                        const U8 rra = *reinterpret_cast<SmemU8>(s_pr + oa + 32u);
                        const U8 rrb = *reinterpret_cast<SmemU8>(s_pr + ob + 32u);
                        int ea = prefixSignedDot4SV(rra[0], w0x, 0), eb = prefixSignedDot4SV(rrb[0], w0x, 0);
                        ea = prefixSignedDot4SV(rra[1], w0y, ea); eb = prefixSignedDot4SV(rrb[1], w0y, eb);
                        ea = prefixSignedDot4SV(rra[2], w0z, ea); eb = prefixSignedDot4SV(rrb[2], w0z, eb);
                        ea = prefixSignedDot4SV(rra[3], w0w, ea); eb = prefixSignedDot4SV(rrb[3], w0w, eb);
                        ea = prefixSignedDot4SV(rra[4], w1x, ea); eb = prefixSignedDot4SV(rrb[4], w1x, eb);
                        ea = prefixSignedDot4SV(rra[5], w1y, ea); eb = prefixSignedDot4SV(rrb[5], w1y, eb);
                        ea = prefixSignedDot4SV(rra[6], w1z, ea); eb = prefixSignedDot4SV(rrb[6], w1z, eb);
                        ea = prefixSignedDot4SV(rra[7], w1w, ea); eb = prefixSignedDot4SV(rrb[7], w1w, eb);
                        sra = device_fp32_contract::add(
                            sra, device_native_quantised_contract::singleScaleBlock(ea, wsf, __uint_as_float(msa[1])));
                        srb = device_fp32_contract::add(
                            srb, device_native_quantised_contract::singleScaleBlock(eb, wsf, __uint_as_float(msb[1])));
                    };
                    if constexpr (HcCB == 19)
                    {
                        const std::uint32_t v0 = static_cast<std::uint32_t>(br * kH + ch0 + c) << 5u;
                        const std::uint32_t v1 = v0 | 16u;
                        auto ld = [&](std::uint32_t bk, uint4 &w0, uint4 &w1) __attribute__((always_inline)) {
                            const std::uint32_t so = __builtin_amdgcn_readfirstlane(bk * 327680u);
                            const U4 x0 = __builtin_amdgcn_raw_buffer_load_b128(r_uwp, v0, so, 2);
                            const U4 x1 = __builtin_amdgcn_raw_buffer_load_b128(r_uwp, v1, so, 2);
                            w0 = make_uint4(x0[0], x0[1], x0[2], x0[3]);
                            w1 = make_uint4(x1[0], x1[1], x1[2], x1[3]);
                        };
                        auto cs = [&](std::uint32_t bk, const uint4 &w0, const uint4 &w1) __attribute__((always_inline)) {
                            const float wsf = __half2float(__ushort_as_half(sc_b[bk * 176u]));
                            const std::uint32_t bo = __builtin_amdgcn_readfirstlane(bk << 6u);
                            const std::uint32_t mo = __builtin_amdgcn_readfirstlane(bk << 3u);
                            do2Words(__builtin_amdgcn_readfirstlane(pb0 + bo),
                                     __builtin_amdgcn_readfirstlane(pb1 + bo),
                                     __builtin_amdgcn_readfirstlane(mb0 + mo),
                                     __builtin_amdgcn_readfirstlane(mb1 + mo),
                                     wsf, w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w,
                                     sp0, sr0, sp1, sr1);
                            if (has_hi)
                            {
                                const std::uint32_t pa_hi = __builtin_amdgcn_readfirstlane(pb0 + 5120u + bo);
                                const std::uint32_t ma_hi = __builtin_amdgcn_readfirstlane(mb0 + 640u + mo);
                                do2Words(pa_hi,
                                         __builtin_amdgcn_readfirstlane(pa_hi + (has_r3 ? 640u : 0u)),
                                         ma_hi,
                                         __builtin_amdgcn_readfirstlane(ma_hi + (has_r3 ? 80u : 0u)),
                                         wsf, w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w,
                                         sp2, sr2, sp3, sr3);
                            }
                        };
                        uint4 wA0{}, wA1{}, wB0{}, wB1{};
                        ld(0u, wA0, wA1);
                        ld(1u, wB0, wB1);
#pragma unroll 1
                        for (std::uint32_t b = 0u; b < 10u; b += 2u)
                        {
                            const std::uint32_t bn = (b < 8u) ? (b + 2u) : 8u;
                            cs(b, wA0, wA1);
                            ld(bn, wA0, wA1);
                            cs(b + 1u, wB0, wB1);
                            ld(bn + 1u, wB0, wB1);
                        }
                    }
                    else
                    {
                        const std::uint32_t v0 = static_cast<std::uint32_t>(br * kH + ch0 + c) << 4u;
                        auto ld = [&](std::uint32_t bk, uint4 &wv) __attribute__((always_inline)) {
                            const std::uint32_t so = __builtin_amdgcn_readfirstlane(bk * 163840u);
                            const U4 x0 = __builtin_amdgcn_raw_buffer_load_b128(r_uwp, v0, so, 2);
                            wv = make_uint4(x0[0], x0[1], x0[2], x0[3]);
                        };
                        auto lutLo = [&](std::uint32_t w) __attribute__((always_inline)) -> std::uint32_t {
                            constexpr std::uint32_t kL0 = 0xbfad9881u, kL1 = 0xf6eaddcfu;
                            constexpr std::uint32_t kL2 = 0x26190d01u, kL3 = 0x71594535u;
                            const std::uint32_t idx = w & 0x07070707u;
                            return __builtin_amdgcn_perm(
                                __builtin_amdgcn_perm(kL3, kL2, idx),
                                __builtin_amdgcn_perm(kL1, kL0, idx),
                                0x03020100u | ((w >> 1u) & 0x04040404u));
                        };
                        auto lutHi = [&](std::uint32_t w) __attribute__((always_inline)) -> std::uint32_t {
                            constexpr std::uint32_t kL0 = 0xbfad9881u, kL1 = 0xf6eaddcfu;
                            constexpr std::uint32_t kL2 = 0x26190d01u, kL3 = 0x71594535u;
                            const std::uint32_t idx = (w >> 4u) & 0x07070707u;
                            return __builtin_amdgcn_perm(
                                __builtin_amdgcn_perm(kL3, kL2, idx),
                                __builtin_amdgcn_perm(kL1, kL0, idx),
                                0x03020100u | ((w >> 5u) & 0x04040404u));
                        };
                        using SmemU4 = const U4 __attribute__((address_space(4))) *;
                        auto do2Split = [&](std::uint32_t oa, std::uint32_t ob,
                                            std::uint32_t ma, std::uint32_t mb,
                                            float wsf, const uint4 &wv,
                                            float &spa, float &sra, float &spb, float &srb) __attribute__((always_inline)) {
                            const U2 msa = *reinterpret_cast<SmemU2>(s_m + ma);
                            const U2 msb = *reinterpret_cast<SmemU2>(s_m + mb);
                            int da = 0, db = 0, ea = 0, eb = 0;
                            {
                                const std::uint32_t u0 = lutLo(wv.x), u1 = lutLo(wv.y), u2 = lutLo(wv.z), u3 = lutLo(wv.w);
                                {
                                    const U4 ppa = *reinterpret_cast<SmemU4>(s_pr + oa);
                                    const U4 ppb = *reinterpret_cast<SmemU4>(s_pr + ob);
                                    da = prefixSignedDot4SV(ppa[0], u0, 0); db = prefixSignedDot4SV(ppb[0], u0, 0);
                                    da = prefixSignedDot4SV(ppa[1], u1, da); db = prefixSignedDot4SV(ppb[1], u1, db);
                                    da = prefixSignedDot4SV(ppa[2], u2, da); db = prefixSignedDot4SV(ppb[2], u2, db);
                                    da = prefixSignedDot4SV(ppa[3], u3, da); db = prefixSignedDot4SV(ppb[3], u3, db);
                                }
                                {
                                    const U4 rra = *reinterpret_cast<SmemU4>(s_pr + oa + 32u);
                                    const U4 rrb = *reinterpret_cast<SmemU4>(s_pr + ob + 32u);
                                    ea = prefixSignedDot4SV(rra[0], u0, 0); eb = prefixSignedDot4SV(rrb[0], u0, 0);
                                    ea = prefixSignedDot4SV(rra[1], u1, ea); eb = prefixSignedDot4SV(rrb[1], u1, eb);
                                    ea = prefixSignedDot4SV(rra[2], u2, ea); eb = prefixSignedDot4SV(rrb[2], u2, eb);
                                    ea = prefixSignedDot4SV(rra[3], u3, ea); eb = prefixSignedDot4SV(rrb[3], u3, eb);
                                }
                            }
                            {
                                const std::uint32_t u4 = lutHi(wv.x), u5 = lutHi(wv.y), u6 = lutHi(wv.z), u7 = lutHi(wv.w);
                                {
                                    const U4 ppa = *reinterpret_cast<SmemU4>(s_pr + oa + 16u);
                                    const U4 ppb = *reinterpret_cast<SmemU4>(s_pr + ob + 16u);
                                    da = prefixSignedDot4SV(ppa[0], u4, da); db = prefixSignedDot4SV(ppb[0], u4, db);
                                    da = prefixSignedDot4SV(ppa[1], u5, da); db = prefixSignedDot4SV(ppb[1], u5, db);
                                    da = prefixSignedDot4SV(ppa[2], u6, da); db = prefixSignedDot4SV(ppb[2], u6, db);
                                    da = prefixSignedDot4SV(ppa[3], u7, da); db = prefixSignedDot4SV(ppb[3], u7, db);
                                }
                                {
                                    const U4 rra = *reinterpret_cast<SmemU4>(s_pr + oa + 48u);
                                    const U4 rrb = *reinterpret_cast<SmemU4>(s_pr + ob + 48u);
                                    ea = prefixSignedDot4SV(rra[0], u4, ea); eb = prefixSignedDot4SV(rrb[0], u4, eb);
                                    ea = prefixSignedDot4SV(rra[1], u5, ea); eb = prefixSignedDot4SV(rrb[1], u5, eb);
                                    ea = prefixSignedDot4SV(rra[2], u6, ea); eb = prefixSignedDot4SV(rrb[2], u6, eb);
                                    ea = prefixSignedDot4SV(rra[3], u7, ea); eb = prefixSignedDot4SV(rrb[3], u7, eb);
                                }
                            }
                            spa = device_fp32_contract::add(
                                spa, device_native_quantised_contract::singleScaleBlock(da, wsf, __uint_as_float(msa[0])));
                            spb = device_fp32_contract::add(
                                spb, device_native_quantised_contract::singleScaleBlock(db, wsf, __uint_as_float(msb[0])));
                            sra = device_fp32_contract::add(
                                sra, device_native_quantised_contract::singleScaleBlock(ea, wsf, __uint_as_float(msa[1])));
                            srb = device_fp32_contract::add(
                                srb, device_native_quantised_contract::singleScaleBlock(eb, wsf, __uint_as_float(msb[1])));
                        };
                        auto cs = [&](std::uint32_t bk, const uint4 &wv) __attribute__((always_inline)) {
                            const float wsf = __half2float(__ushort_as_half(sc_b[bk * 176u]));
                            const std::uint32_t bo = __builtin_amdgcn_readfirstlane(bk << 6u);
                            const std::uint32_t mo = __builtin_amdgcn_readfirstlane(bk << 3u);
                            do2Split(__builtin_amdgcn_readfirstlane(pb0 + bo),
                                     __builtin_amdgcn_readfirstlane(pb1 + bo),
                                     __builtin_amdgcn_readfirstlane(mb0 + mo),
                                     __builtin_amdgcn_readfirstlane(mb1 + mo),
                                     wsf, wv, sp0, sr0, sp1, sr1);
                            if constexpr (!DeferFP32Injection)
                            {
                                if (has_hi)
                                {
                                    const std::uint32_t pa_hi = __builtin_amdgcn_readfirstlane(pb0 + 5120u + bo);
                                    const std::uint32_t ma_hi = __builtin_amdgcn_readfirstlane(mb0 + 640u + mo);
                                    do2Split(pa_hi,
                                             __builtin_amdgcn_readfirstlane(pa_hi + (has_r3 ? 640u : 0u)),
                                             ma_hi,
                                             __builtin_amdgcn_readfirstlane(ma_hi + (has_r3 ? 80u : 0u)),
                                             wsf, wv, sp2, sr2, sp3, sr3);
                                }
                            }
                        };
                        uint4 wA{}, wB{};
                        ld(0u, wA);
                        ld(1u, wB);
#pragma unroll 1
                        for (std::uint32_t b = 0u; b < 10u; b += 2u)
                        {
                            const std::uint32_t bn = (b < 8u) ? (b + 2u) : 8u;
                            cs(b, wA);
                            ld(bn, wA);
                            cs(b + 1u, wB);
                            ld(bn + 1u, wB);
                        }
                    }
                    auto storeLogit = [&](int row, float v) __attribute__((always_inline)) {
                        if constexpr (!DeferFP32Injection)
                        {
                            if (__builtin_amdgcn_readfirstlane(hc.read_logits_out != nullptr ? 1 : 0) != 0)
                                hc.read_logits_out[static_cast<std::size_t>(row) * 10240u + static_cast<std::size_t>(br * kH + ch0 + c)] = v;
                        }
                        lds_logits[(row * 4 + br) * 44 + c] = v;
                    };
                    storeLogit(r0, device_fp32_contract::add(sp0, sr0));
                    if (r0 + 1 < live) storeLogit(r1, device_fp32_contract::add(sp1, sr1));
                    if constexpr (!DeferFP32Injection)
                    {
                        if (has_hi)
                        {
                            storeLogit(r2, device_fp32_contract::add(sp2, sr2));
                            if (r2 + 1 < live) storeLogit(r3, device_fp32_contract::add(sp3, sr3));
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
#pragma unroll 1
                    for (int k = 0; k < 4; ++k)
                    {
                        const int rr = iw + (k << 2);
                        if (rr < live)
                        {
                            const float *nr = nb + static_cast<std::size_t>(rr) * 10240u;
                            const std::uint32_t x0 = fast_cb::loadG32<false>(nr);
                            const std::uint32_t x1 = fast_cb::loadG32<false>(nr + 2560u);
                            const std::uint32_t x2 = fast_cb::loadG32<false>(nr + 5120u);
                            const std::uint32_t x3 = fast_cb::loadG32<false>(nr + 7680u);
                            lnorm[(rr * 4 + 0) * 44 + lane] = __uint_as_float(x0);
                            lnorm[(rr * 4 + 1) * 44 + lane] = __uint_as_float(x1);
                            lnorm[(rr * 4 + 2) * 44 + lane] = __uint_as_float(x2);
                            lnorm[(rr * 4 + 3) * 44 + lane] = __uint_as_float(x3);
                        }
                    }
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (wave < live && lane < n_ch)
            {
                float m = 0.0f;
                m = appendReadBranch0ULP(m, lds_logits[(wave * 4 + 0) * 44 + lane], lnorm[(wave * 4 + 0) * 44 + lane]);
                m = appendReadBranch0ULP(m, lds_logits[(wave * 4 + 1) * 44 + lane], lnorm[(wave * 4 + 1) * 44 + lane]);
                m = appendReadBranch0ULP(m, lds_logits[(wave * 4 + 2) * 44 + lane], lnorm[(wave * 4 + 2) * 44 + lane]);
                m = appendReadBranch0ULP(m, lds_logits[(wave * 4 + 3) * 44 + lane], lnorm[(wave * 4 + 3) * 44 + lane]);
                const float mv = m * 0.25f;
                const std::size_t mix_off = static_cast<std::size_t>(wave) * 2560u + static_cast<std::size_t>(ch0 + lane);
                hc.mixed_out[mix_off] = mv;
                if constexpr (WriteMixedHalf2)
                    reinterpret_cast<__half *>(sc.mixedHalf2())[mix_off] = __float2half_rn(mv);
            }
            gridBarrier1024<false, true>(sc.bar, kGrid, local_bp, wave < live);
        }
        barrier_phase = phase_in + 4u;
        return true;
#else
        (void)hc; (void)sc; (void)live; (void)lds_buf; (void)barrier_phase;
        return false;
#endif
    }

#endif // defined(__HIPCC__)

} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
