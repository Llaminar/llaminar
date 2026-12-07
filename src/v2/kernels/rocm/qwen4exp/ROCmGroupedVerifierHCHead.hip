/**
 * @file ROCmGroupedVerifierHCHead.hip
 * @brief Persistent 60x1024 cooperative ROCm terminal HC Head megakernel (TwoTermQ8 + SingleQ8)
 *        plus complete 19-codebook generic fallback for M = 1..16 live rows.
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCHead.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Prefix.cuh"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::grouped_verifier_hc_head
{
namespace
{
    using namespace grouped_verifier;

    /**
     * @brief L1I-resident (< 8 KB), 2-barrier, 100%-balanced M=1 Q8_0 terminal HC Head megakernel.
     *
     * Targets 60-CU GFX906 (`row_capacity == 1`, `H = 2560`, `R = 320`, `down_kb = 16`, `Q8_0`):
     *   - Phase 1: 4-CTA deferred-flush BranchRMSNorm (+ optional PrevWrite) -> `normQ8`.
     *   - Phase 2: Flush trunk/norm + 15-wave 5x3 Split-P `Pipe=3` `loadBufNt4` `HC_Down`.
     *   - Phase 3 (ZERO Bar 3!): Every CTA folds L2-hot 20 KB `down_partials` -> `/4-SiLU` +
     *     `TwoTermQ8` directly into 16 KB LDS, followed by 100%-balanced `42..43` ch/CTA 8-wave
     *     `Pipe=3` `loadBufNt4` `HC_Up` + exact `ResidualRead -> mixed_out`.
     */
    template <bool TwoTermUp>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCHead1024M1Q8Kernel(GroupedVerifierHCHeadInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int kGrid = 60;
        __shared__ alignas(64) std::uint8_t lds_raw[16384];

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        std::size_t tail_off = 0;
        const VerifierHCScratch sc = bindHCScratch(inv.scratch, 1, H, R, tail_off);
        unsigned bp = 0u;

        // Phase 1: 4-CTA deferred-flush BranchRMSNorm
        const bool do_norm = (bid < 4);
        const std::size_t norm_base = static_cast<std::size_t>(bid) * 2560u;
        float4 def_p4{};
        float4 def_n4{};
        if (do_norm)
        {
            const float *bg = fast_cb::uniformPtr(inv.hc.norm_gain + norm_base);
            float *lds_red = reinterpret_cast<float *>(lds_raw);
            float *lds_vals = reinterpret_cast<float *>(lds_raw + 1024u);
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
            float4 my_g4{};
            if (tid < 640)
            {
                const uint4 gu = fast_cb::loadG4<false>(bg + (tid << 2));
                my_g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                    __uint_as_float(gu.z), __uint_as_float(gu.w));
                if (inv.hc.has_previous_write)
                {
                    const float *rb = fast_cb::uniformPtr(inv.hc.prev_write_residual + norm_base);
                    const float *bb = fast_cb::uniformPtr(inv.hc.prev_write_block);
                    const uint4 rvu = fast_cb::loadG4<false>(rb + (tid << 2));
                    const uint4 bvu = fast_cb::loadG4<false>(bb + (tid << 2));
                    const float gate = qwen4exp::branch_norm_native::residualGate(
                        __uint_as_float(__builtin_amdgcn_readfirstlane(
                            fast_cb::loadG32<false>(inv.hc.prev_write_gates + bid))));
                    def_p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                    def_p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                    def_p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                    def_p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                }
                else
                {
                    const uint4 svu = fast_cb::loadG4<false>(
                        fast_cb::uniformPtr(inv.hc.trunk_out + norm_base) + (tid << 2));
                    def_p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                         __uint_as_float(svu.z), __uint_as_float(svu.w));
                }
                lds_vals4[tid] = def_p4;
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
                    lds_red[0], 2560, inv.hc.hc_eps);
                def_n4.x = qwen4exp::branch_norm_native::normalizedElement(def_p4.x, inv_rms, my_g4.x);
                def_n4.y = qwen4exp::branch_norm_native::normalizedElement(def_p4.y, inv_rms, my_g4.y);
                def_n4.z = qwen4exp::branch_norm_native::normalizedElement(def_p4.z, inv_rms, my_g4.z);
                def_n4.w = qwen4exp::branch_norm_native::normalizedElement(def_p4.w, inv_rms, my_g4.w);
                quantizeQuad8LaneExact(
                    def_n4, sc.normQ8() + norm_base + static_cast<std::size_t>(tid << 2),
                    sc.normMeta(), (norm_base >> 5) + static_cast<std::size_t>(tid >> 3), tid & 7);
            }
        }
        gridBarrier1024<false>(sc.bar, kGrid, bp, do_norm);

        // Phase 2: Flush deferred trunk/norm + 15-wave 5x3 Split-P Pipe=3 HC_Down
        if (do_norm && tid < 640)
        {
            if (inv.hc.has_previous_write)
                reinterpret_cast<float4 *>(inv.hc.trunk_out + norm_base)[tid] = def_p4;
            reinterpret_cast<float4 *>(inv.hc.normalized_out + norm_base)[tid] = def_n4;
        }
        {
            constexpr int kDownStride = 87;
            const int pc0 = __builtin_amdgcn_readfirstlane((bid * 5120) / kGrid);
            const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 5120) / kGrid);
            const int pc_cnt = pc1 - pc0;
            const int p_min = __builtin_amdgcn_readfirstlane(pc0 / 320);
            const int p_max = __builtin_amdgcn_readfirstlane((pc1 - 1) / 320);
            const int blk_base = p_min * 20;
            const int blk_cnt = (p_max - p_min + 1) * 20;
            auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_raw);
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            float *lds_sc = reinterpret_cast<float *>(lds_raw + 2048u);
            float *lds_terms = reinterpret_cast<float *>(lds_raw + 2560u);
            if (tid < (blk_cnt << 1))
                lds_q8_u4[tid] = fast_cb::loadG4<false>(
                    reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.normQ8())) + (blk_base << 1) + tid);
            if (tid < blk_cnt)
                lds_sc[tid] = fast_cb::uniformPtr(sc.normMeta())[blk_base + tid].x;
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
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.scales));
                auto ld = [&](int j, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(g_blk0 + j) * 320u + static_cast<std::uint32_t>(col);
                    wv = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u));
                    sv = fast_cb::loadBufSlc16(r_ws, lin << 1u);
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
                sc.hcDownPartials()[pc0 + tid] = s;
            }
        }
        gridBarrier1024<false>(sc.bar, kGrid, bp, true);

        // Phase 3 (ZERO Bar 3): In-CTA L2-hot 20 KB fold + /4-SiLU + TwoTermQ8 -> balanced 42..43 ch/CTA HC_Up + ResidualRead
        {
            auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);
            auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 320u);
            const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 320u);
            float *lds_ps = reinterpret_cast<float *>(lds_raw + 640u);
            float *lds_rs = reinterpret_cast<float *>(lds_raw + 704u);
            float *lds_logits = reinterpret_cast<float *>(lds_raw + 768u);

            const int sg = tid >> 5;
            const int wl = tid & 31;
            if (sg < 10)
            {
                const int col = (sg << 5) | wl;
                const float *dp = fast_cb::uniformPtr(sc.hcDownPartials()) + col;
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
                if (bid == 0 && inv.hc.raw_down_out)
                    inv.hc.raw_down_out[col] = raw;
                const float scaled = raw * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (__builtin_expect(!isfinite(val), 0))
                    __builtin_trap();
                if (bid == 0 && inv.hc.activated_down_out)
                    inv.hc.activated_down_out[col] = val;
                quantizeTwoTermBlock32ToLds(val, lds_p, lds_ps, lds_r, lds_rs, sg, wl);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int ch0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int ch1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            const int n_ch = ch1 - ch0; // 42 or 43
            const int br = __builtin_amdgcn_readfirstlane(wave >> 1);
            const int wc = __builtin_amdgcn_readfirstlane(wave & 1);
            const int lc = lane >> 1;
            const int hp = lane & 1;
            const int c_loc = wc * 22 + lc;
            if (wave < 8 && lc < 22 && c_loc < n_ch)
            {
                const int ch = ch0 + c_loc;
                const int col = br * H + ch;
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.scales));
                auto ld = [&](int bk, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 10240u + static_cast<std::uint32_t>(col);
                    wv = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u));
                    sv = fast_cb::loadBufSlc16(r_ws, lin << 1u);
                };
                float sp = 0.0f, sr = 0.0f;
                auto cs = [&](int bk, const uint4 &wv, std::uint16_t sv) __attribute__((always_inline)) {
                    const float wsf = __half2float(__ushort_as_half(sv));
                    const int w0 = static_cast<int>(wv.x), w1 = static_cast<int>(wv.y);
                    const int w2 = static_cast<int>(wv.z), w3 = static_cast<int>(wv.w);
                    const int4 pa = lds_p_i4[(bk << 1) + hp];
                    int dp = rocm_integer_contract::signedDot4(pa.x, w0, 0);
                    dp = rocm_integer_contract::signedDot4(pa.y, w1, dp);
                    dp = rocm_integer_contract::signedDot4(pa.z, w2, dp);
                    dp = rocm_integer_contract::signedDot4(pa.w, w3, dp);
                    const int dpm = pairSumXor1Prefix(dp);
                    if constexpr (TwoTermUp)
                    {
                        const int4 ra = lds_r_i4[(bk << 1) + hp];
                        int dq = rocm_integer_contract::signedDot4(ra.x, w0, 0);
                        dq = rocm_integer_contract::signedDot4(ra.y, w1, dq);
                        dq = rocm_integer_contract::signedDot4(ra.z, w2, dq);
                        dq = rocm_integer_contract::signedDot4(ra.w, w3, dq);
                        const int dqm = pairSumXor1Prefix(dq);
                        if (hp == 0)
                        {
                            sp = device_fp32_contract::add(sp, device_native_quantised_contract::singleScaleBlock(dpm, wsf, lds_ps[bk]));
                            sr = device_fp32_contract::add(sr, device_native_quantised_contract::singleScaleBlock(dqm, wsf, lds_rs[bk]));
                        }
                    }
                    else
                    {
                        if (hp == 0)
                            sp = device_fp32_contract::add(sp, device_native_quantised_contract::singleScaleBlock(dpm, wsf, lds_ps[bk]));
                    }
                };
                uint4 w0{}, w1{}, w2{};
                std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                ld(0, w0, s0); ld(1, w1, s1);
#pragma unroll 1
                for (int b = 0; b < 6; b += 3)
                {
                    ld(b + 2, w2, s2); cs(b + 0, w0, s0);
                    ld(b + 3, w0, s0); cs(b + 1, w1, s1);
                    ld(b + 4, w1, s1); cs(b + 2, w2, s2);
                }
                ld(8, w2, s2); cs(6, w0, s0);
                ld(9, w0, s0); cs(7, w1, s1);
                cs(8, w2, s2); cs(9, w0, s0);
                if (hp == 0)
                {
                    const float lg_v = TwoTermUp ? device_fp32_contract::add(sp, sr) : sp;
                    lds_logits[br * 44 + c_loc] = lg_v;
                    if (inv.hc.read_logits_out != nullptr)
                        inv.hc.read_logits_out[col] = lg_v;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < n_ch)
            {
                const int ch = ch0 + tid;
                const float *nr = inv.hc.normalized_out + ch;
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
                inv.hc.mixed_out[ch] = m * 0.25f;
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    template <bool TwoTermUp>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCHead1024Q8Kernel(GroupedVerifierHCHeadInvocation inv)
    {
        __shared__ float lds_prefix[kPrefix1024LdsFloats];
        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;
        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(
            inv.scratch, inv.row_capacity, inv.hc.hidden, inv.hc.low_rank, tail_off);
        unsigned barrier_phase = 0u;
        executeVerifierHCPrefix1024Q8<false, false, TwoTermUp>(
            inv.hc, hc_sc, live, lds_prefix, barrier_phase);
    }

    /** @brief Complete 19-codebook generic terminal HC Head kernel (TwoTermQ8 or SingleQ8). */
    __global__ __launch_bounds__(kThreads, 1)
    void groupedVerifierHCHeadGenericKernel(GroupedVerifierHCHeadInvocation inv)
    {
        __shared__ float lds_buf[4096];
        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;
        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(
            inv.scratch, inv.row_capacity, inv.hc.hidden, inv.hc.low_rank, tail_off);
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        if (inv.two_term_up)
        {
            executeVerifierHCPrefix<-1, -1, false>(inv.hc, hc_sc, live, decoder, lds_buf, barrier_phase);
            return;
        }

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(inv.hc.low_rank);
        const int blocks_r = R >> 5;

        // Phase 1: Optional PrevWrite + BranchRMSNorm + normQ8
        {
            const int total_branches = live * 4;
            for (int task = bid; task < total_branches; task += gdim)
            {
                const int row = task >> 2;
                const int branch = task & 3;
                const std::size_t base = static_cast<std::size_t>(task) * static_cast<std::size_t>(H);
                const float *branch_gain = inv.hc.norm_gain + static_cast<std::size_t>(branch) * static_cast<std::size_t>(H);
                float partial = 0.0f;
                if (inv.hc.has_previous_write)
                {
                    const float gate = qwen4exp::branch_norm_native::residualGate(inv.hc.prev_write_gates[task]);
                    const float *res = inv.hc.prev_write_residual + base;
                    const float *blk = inv.hc.prev_write_block + static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
                    for (int c = tid; c < H; c += kThreads)
                    {
                        const float x = qwen4exp::branch_norm_native::residualValue(res[c], gate, blk[c]);
                        inv.hc.trunk_out[base + static_cast<std::size_t>(c)] = x;
                        partial = fmaf(x, x, partial);
                    }
                }
                else
                {
                    const float *src = inv.hc.trunk_out + base;
                    for (int c = tid; c < H; c += kThreads)
                    {
                        const float x = src[c];
                        partial = fmaf(x, x, partial);
                    }
                }
                (void)qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, lds_buf, static_cast<unsigned>(tid), true);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], H, inv.hc.hc_eps);
                for (int c = tid; c < H; c += kThreads)
                {
                    inv.hc.normalized_out[base + static_cast<std::size_t>(c)] =
                        qwen4exp::branch_norm_native::normalizedElement(
                            inv.hc.trunk_out[base + static_cast<std::size_t>(c)], inv_rms, branch_gain[c]);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const int b_per_h = H >> 5;
                const int sg = tid >> 5;
                const int wl = tid & 31;
                for (int b = sg; b < b_per_h; b += 8)
                {
                    const std::size_t off = base + static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                    const std::size_t blk = static_cast<std::size_t>(task) * static_cast<std::size_t>(b_per_h) + static_cast<std::size_t>(b);
                    quantizeBlock32Exact<false>(inv.hc.normalized_out[off], hc_sc.normQ8(), hc_sc.normMeta(), off, blk);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier(hc_sc.bar, grid_size, barrier_phase);
        }

        // Phase 2: Complete 19-codebook hc_down [R, 4*H]
        float *raw_down_dst = inv.hc.raw_down_out ? inv.hc.raw_down_out : hc_sc.hcDownPartials();
        orderedQuantisedProjMultiRow<-1, false>(
            inv.hc.hc_down.quantised, inv.hc.hc_down.k_partitions, live, R, 4 * H,
            hc_sc.normQ8(), hc_sc.normMeta(), decoder, lds_buf,
            DirectRowMajorStore{raw_down_dst, R});
        gridBarrier(hc_sc.bar, grid_size, barrier_phase);

        // Phase 3a: /4-SiLU + SingleQ8
        {
            const int total_r_blks = live * blocks_r;
            const int sg = tid >> 5;
            const int wl = tid & 31;
            for (int b = bid * 8 + sg; b < total_r_blks; b += gdim * 8)
            {
                const std::size_t off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                const float scaled = raw_down_dst[off] * 0.25f;
                const float value = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (inv.hc.activated_down_out) inv.hc.activated_down_out[off] = value;
                if (!isfinite(value)) __builtin_trap();
                quantizeBlock32Exact<false>(value, hc_sc.downP(), hc_sc.downPMeta(), off, static_cast<std::size_t>(b));
            }
            gridBarrier(hc_sc.bar, grid_size, barrier_phase);
        }

        // Phase 3b: Complete 19-codebook SingleQ8 hc_up [4*H, R]
        orderedQuantisedProjMultiRow<-1, false>(
            inv.hc.hc_up.quantised, inv.hc.hc_up.k_partitions, live, 4 * H, R,
            hc_sc.downP(), hc_sc.downPMeta(), decoder, lds_buf,
            DirectRowMajorStore{inv.hc.read_logits_out, 4 * H});
        gridBarrier(hc_sc.bar, grid_size, barrier_phase);

        // Phase 3c: ResidualRead -> mixed_out
        const int total_out = live * H;
        for (int idx = bid * kThreads + tid; idx < total_out; idx += gdim * kThreads)
        {
            const int row = idx / H;
            const int ch = idx - row * H;
            const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
            float mixed = 0.0f;
            for (int br = 0; br < 4; ++br)
            {
                const std::size_t off = row4 + static_cast<std::size_t>(br * H + ch);
                mixed = appendReadBranch0ULP(mixed, inv.hc.read_logits_out[off], inv.hc.normalized_out[off]);
            }
            inv.hc.mixed_out[idx] = mixed * 0.25f;
        }
    }
} // namespace

std::size_t groupedVerifierHCHeadScratchBytes(int row_capacity, int hidden, int low_rank) noexcept
{
    return hcPrefixScratchBytes(row_capacity, hidden, low_rank);
}

hipError_t prepareROCmGroupedVerifierHCHead(
    const GroupedVerifierHCHeadInvocation &invocation,
    int device_ordinal,
    GroupedVerifierHCHeadAdmission &admission) noexcept
{
    if (device_ordinal < 0 || invocation.row_capacity < 1 || invocation.row_capacity > kMaxRows ||
        invocation.hc.hidden <= 0 || (invocation.hc.hidden % 64) != 0 ||
        invocation.hc.low_rank <= 0 || (invocation.hc.low_rank % 32) != 0 ||
        !invocation.hc.trunk_out || !invocation.hc.norm_gain || !invocation.hc.normalized_out ||
        !invocation.hc.mixed_out ||
        invocation.hc.hc_down.encoding != WeightEncoding::NativeQuantised ||
        invocation.hc.hc_up.encoding != WeightEncoding::NativeQuantised ||
        !invocation.scratch ||
        invocation.scratch_bytes < groupedVerifierHCHeadScratchBytes(
            invocation.row_capacity, invocation.hc.hidden, invocation.hc.low_rank))
    {
        return hipErrorInvalidValue;
    }

    int prev_device = -1;
    (void)hipGetDevice(&prev_device);
    hipError_t st = hipSetDevice(device_ordinal);
    if (st != hipSuccess) return st;

    int cu_count = 0;
    int arch_major = 0;
    int warp_size = 0;
    st = hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, device_ordinal);
    if (st == hipSuccess)
        st = hipDeviceGetAttribute(&arch_major, hipDeviceAttributeComputeCapabilityMajor, device_ordinal);
    if (st == hipSuccess)
        st = hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, device_ordinal);

    const bool fast_q8 =
        (invocation.hc.hc_down.quantised.codebook_id == 19) &&
        (invocation.hc.hc_up.quantised.codebook_id == 19);
    const bool fast_m1_q8 =
        fast_q8 && (arch_major == 9) && (warp_size == 64) && (cu_count == 60) &&
        (invocation.row_capacity == 1) &&
        (invocation.hc.hidden == 2560) && (invocation.hc.low_rank == 320) &&
        (invocation.hc.hc_down.k_partitions == 16) &&
        (invocation.two_term_up || invocation.hc.hc_up.k_partitions <= 1 ||
         invocation.hc.hc_up.k_partitions == (invocation.hc.low_rank >> 5));
    const void *fn = nullptr;
    int launch_threads = kThreads;
    if (fast_m1_q8)
    {
        fn = invocation.two_term_up
            ? reinterpret_cast<const void *>(&groupedVerifierHCHead1024M1Q8Kernel<true>)
            : reinterpret_cast<const void *>(&groupedVerifierHCHead1024M1Q8Kernel<false>);
        launch_threads = kThreads1024;
    }
    else if (fast_q8)
    {
        fn = invocation.two_term_up
            ? reinterpret_cast<const void *>(&groupedVerifierHCHead1024Q8Kernel<true>)
            : reinterpret_cast<const void *>(&groupedVerifierHCHead1024Q8Kernel<false>);
        launch_threads = kThreads1024;
    }
    else
    {
        if (!invocation.hc.read_logits_out)
        {
            if (prev_device >= 0 && prev_device != device_ordinal)
                (void)hipSetDevice(prev_device);
            return hipErrorInvalidValue;
        }
        fn = reinterpret_cast<const void *>(&groupedVerifierHCHeadGenericKernel);
        launch_threads = kThreads;
    }

    int max_blocks_per_cu = 0;
    if (st == hipSuccess && cu_count > 0)
        st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, fn, launch_threads, 0);
    if (prev_device >= 0 && prev_device != device_ordinal)
        (void)hipSetDevice(prev_device);
    if (st != hipSuccess || cu_count <= 0 || max_blocks_per_cu <= 0)
        return st != hipSuccess ? st : hipErrorLaunchOutOfResources;

    GroupedVerifierHCHeadInvocation bound = invocation;
    bound.hc.injection = {};
    bound.hc.injection_out = nullptr;
    if (bound.hc.optional_read_logits_omittable && fast_q8 && (bound.hc.low_rank >> 5) <= 10)
        bound.hc.read_logits_out = nullptr;
    if (!fast_q8)
    {
        if (!rocmNativeEmbeddingIQTableView(device_ordinal, &bound.iq_tables))
            return hipErrorInvalidDevice;
    }

    admission.invocation = bound;
    admission.function = fn;
    admission.block_dim = static_cast<unsigned>(launch_threads);
    admission.grid_dim = static_cast<unsigned>(cu_count * (fast_q8 ? 1 : std::min(max_blocks_per_cu, 4)));
    return hipSuccess;
}

hipError_t launchROCmGroupedVerifierHCHead(
    const GroupedVerifierHCHeadAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!stream || !admission.function || admission.grid_dim == 0u || admission.block_dim == 0u)
        return hipErrorInvalidValue;
    GroupedVerifierHCHeadInvocation arg = admission.invocation;
    void *params[] = {&arg};
    return hipLaunchKernel(
        admission.function,
        dim3(admission.grid_dim, 1u, 1u),
        dim3(admission.block_dim, 1u, 1u),
        params,
        0u,
        stream);
}
} // namespace llaminar2::rocm::grouped_verifier_hc_head
