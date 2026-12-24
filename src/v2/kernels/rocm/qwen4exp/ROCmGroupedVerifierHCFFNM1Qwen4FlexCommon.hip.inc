/**
 * @file ROCmGroupedVerifierHCFFNM1Qwen4FlexCommon.hip.inc
 * @brief Roofline M=1 persistent cooperative HC+FFN+MoE megakernel template for Qwen4-35B-A3B
 *        (`H=2048, R=256, E=256, topK=8, Fr=Fs in {128 (4xMI50 TP=4 + inline PeerPush AR), 512 (1xMI50)}`)
 *        supporting ANY `hc_up in {Q4_K, Q5_K, Q6_K, Q8_0}`, ANY `sh in {Q4_K, Q5_K, Q6_K, Q8_0}`,
 *        BOTH FP16 and FP32 routers, and ALL routed codebooks (`IQ1_S..Q8_0`) with 0B spills.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Qwen4Common.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierFastCodebookExtra.cuh"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    template <int RoutedGuCB, int RoutedDnCB, int Fr>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCFFNM1Qwen4FlexKernel(GroupedVerifierHCFFNInvocation inv)
    {
        static_assert(Fr == 128 || Fr == 512, "Qwen4 M1 Flex HCFFN supports Fr=Fs=128 (TP=4) and Fr=Fs=512 (1xMI50)");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2048;
        constexpr int R = 256;
        constexpr int E = 256;
        constexpr int kTopK = 8;
        constexpr int kGrid = 56;
        constexpr int Fs = Fr;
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
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned bp = 0u;

        // =====================================================================
        // Phase 1+2 (ZERO Bar 0): In-CTA BranchRMSNorm (H=2048) -> 16-wave L2-bypassed Q8_0 HC_Down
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
            const int pc0 = __builtin_amdgcn_readfirstlane((br << 10) + (((br_loc * 512) / 14) << 1));
            const int pc1 = __builtin_amdgcn_readfirstlane((br << 10) + ((((br_loc + 1) * 512) / 14) << 1));
            const int pc_cnt = pc1 - pc0;
            const int wg = __builtin_amdgcn_readfirstlane(wave >> 1);
            const int wc = __builtin_amdgcn_readfirstlane(wave & 1);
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
                for (int k = 0; k < 8; ++k)
                {
                    const float vk = lds_vals[tid + k * 256];
                    partial = fmaf(vk, vk, partial);
                }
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
                m = fmaxf(m, __shfl_xor(m, 4, 8));
                m = fmaxf(m, __shfl_xor(m, 2, 8));
                m = fmaxf(m, __shfl_xor(m, 1, 8));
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

            float *lds_terms = reinterpret_cast<float *>(lds_raw + 2304u);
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
                    lds_terms[pc_loc] = device_fp32_contract::add(t0, t1);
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
        gridBarrier1024<true, true>(sc.hc.bar, kGrid, bp, true);
        if (is_br_owner && inv.hc.has_previous_write && tid < 512)
            reinterpret_cast<float4 *>(inv.hc.trunk_out + norm_base)[tid] = def_p4;

        // =====================================================================
        // Phase 3: 16-Wave TwoTermQ8 HC_Up across {Q4_K, Q5_K, Q6_K, Q8_0} + ResidualRead
        // =====================================================================
        {
            auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);
            auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 256u);
            const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 256u);
            auto *lds_pm = reinterpret_cast<float2 *>(lds_raw + 512u); // 64 B
            auto *lds_rm = reinterpret_cast<float2 *>(lds_raw + 576u); // 64 B
            constexpr int kUpColStride = 40;
            float *lds_tp = reinterpret_cast<float *>(lds_raw + 640u);
            float *lds_tr = lds_tp + 4 * 7 * kUpColStride;

            if (wave < 4)
            {
                const int sg0 = tid >> 5;
                const int wl0 = tid & 31;
                const int col = (sg0 << 5) | wl0;
                const float *dp = fast_cb::uniformPtr(sc.hc.hcDownPartials()) + col;
                float raw = 0.0f;
#pragma unroll 1
                for (int pi = 0; pi < 16; ++pi)
                    raw = device_fp32_contract::add(raw, __uint_as_float(fast_cb::loadG32<false>(dp + pi * 256)));
                if (bid == 0 && inv.hc.raw_down_out)
                    inv.hc.raw_down_out[col] = raw;
                const float scaled = raw * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (__builtin_expect(!isfinite(val), 0))
                    __builtin_trap();
                if (bid == 0 && inv.hc.activated_down_out)
                    inv.hc.activated_down_out[col] = val;
                fast_cb_extra::quantizeTwoTermBlock32ToLdsWithMeta(val, lds_p, lds_pm, lds_r, lds_rm, sg0, wl0);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int ch0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / kGrid) << 1);
            const int ch1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / kGrid) << 1);
            const int n_ch = ch1 - ch0;
            const int up_br = __builtin_amdgcn_readfirstlane(wave >> 2);
            const int up_ks = __builtin_amdgcn_readfirstlane(wave & 3);
            const int up_bk0 = up_ks << 1;
            if (lane < n_ch)
            {
                const int col = up_br * H + ch0 + lane;
                float tp0 = 0.0f, tr0 = 0.0f, tp1 = 0.0f, tr1 = 0.0f;
                fast_cb_extra::evalQ4568TwoTermBlockRuntime(
                    inv.hc.hc_up.quantised, up_bk0, col, 8192u,
                    lds_p_i4, lds_pm, lds_r_i4, lds_rm, static_cast<std::size_t>(up_bk0),
                    decoder, tp0, tr0);
                fast_cb_extra::evalQ4568TwoTermBlockRuntime(
                    inv.hc.hc_up.quantised, up_bk0 + 1, col, 8192u,
                    lds_p_i4, lds_pm, lds_r_i4, lds_rm, static_cast<std::size_t>(up_bk0 + 1),
                    decoder, tp1, tr1);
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
                auto foldBranch = [&](int br) __attribute__((always_inline)) -> float {
                    const int base = br * 7 * kUpColStride + tid;
                    float sp = lds_tp[base], sr = lds_tr[base];
#pragma unroll
                    for (int s = 1; s < 7; ++s)
                    {
                        sp = device_fp32_contract::add(sp, lds_tp[base + s * kUpColStride]);
                        sr = device_fp32_contract::add(sr, lds_tr[base + s * kUpColStride]);
                    }
                    const float lgv = device_fp32_contract::add(sp, sr);
                    if (inv.hc.read_logits_out != nullptr)
                        inv.hc.read_logits_out[br * 2048 + ch] = lgv;
                    return lgv;
                };
                const float lg0 = foldBranch(0);
                const float lg1 = foldBranch(1);
                const float lg2 = foldBranch(2);
                const float lg3 = foldBranch(3);
                float m = 0.0f;
                m = appendReadBranch0ULP(m, lg0, ep_n0);
                m = appendReadBranch0ULP(m, lg1, ep_n1);
                m = appendReadBranch0ULP(m, lg2, ep_n2);
                m = appendReadBranch0ULP(m, lg3, ep_n3);
                inv.hc.mixed_out[ch] = m * 0.25f;
            }
            gridBarrier1024<true, true>(sc.hc.bar, kGrid, bp, true);
        }

        // =====================================================================
        // Phase 4a: Balanced 56-CTA Router (FP16 or FP32) || SharedGU ({Q4_K..Q8_0}) || Inj || SharedGate
        // =====================================================================
        auto *lds_mq8_u32 = reinterpret_cast<unsigned *>(lds_raw + 15360u);
        const auto *lds_mq8_i4 = reinterpret_cast<const int4 *>(lds_raw + 15360u);
        auto *lds_mmeta = reinterpret_cast<float2 *>(lds_raw + 17408u);
        {
            const bool r_fp16 = (__builtin_amdgcn_readfirstlane(
                inv.router_weights.encoding == WeightEncoding::FP16 ? 1 : 0) != 0);
            constexpr int kPartStride = 33;
            constexpr int kShGuCtas = (Fr == 128) ? 16 : 32;
            constexpr int kInjStart = kShGuCtas;
            constexpr int kInjEnd = kInjStart + 4;
            constexpr int kShGateBid = kInjEnd;
            const float *mixed_base = fast_cb::uniformPtr(inv.hc.mixed_out);
            const auto *x_src4 = reinterpret_cast<const uint4 *>(mixed_base);
            auto *lds_x4 = reinterpret_cast<float4 *>(lds_raw);
            auto *lds_xh2_u2 = reinterpret_cast<uint2 *>(lds_raw);
            const auto *lds_xh2 = reinterpret_cast<const uint4 *>(lds_raw);
            float *lds_aux = reinterpret_cast<float *>(lds_raw + (r_fp16 ? 10368u : 8192u));

            int e0 = 0, e_cnt = 0;
            if constexpr (Fr == 128)
            {
                if (bid < 21) { e0 = bid * 4; e_cnt = 4; }
                else if (bid < 53) { e0 = 84 + (bid - 21) * 5; e_cnt = 5; }
                else { e0 = 244 + (bid - 53) * 4; e_cnt = 4; }
            }
            else
            {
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
                if (r_fp16)
                {
                    const unsigned rp = static_cast<unsigned>(tid) >> 6u;
                    const unsigned jh2 = static_cast<unsigned>(tid) & 63u;
                    lds_xh2_u2[rp * (kPartStride * 2u) + jh2] = make_uint2(
                        packHalf2BitsExact(x4.x, x4.y),
                        packHalf2BitsExact(x4.z, x4.w));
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
                m = fmaxf(m, __shfl_xor(m, 4, 8));
                m = fmaxf(m, __shfl_xor(m, 2, 8));
                m = fmaxf(m, __shfl_xor(m, 1, 8));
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
                if (r_fp16)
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
                    for (int s = 0; s < 8; s += 2)
                    {
                        const uint4 w0 = fast_cb::loadBufSlc4(r_w, voff, static_cast<std::uint32_t>(s) * 1024u);
                        const uint4 w1 = fast_cb::loadBufSlc4(r_w, voff, static_cast<std::uint32_t>(s + 1) * 1024u);
                        accF4(sum0, s * 64 + lane, w0);
                        accF4(sum1, (s + 1) * 64 + lane, w1);
                    }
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
                const auto &w_sh = is_up ? inv.shared_up.quantised : inv.shared_gate.quantised;
                float acc = 0.0f;
                const int b0 = part << 2;
#pragma unroll 1
                for (int j = 0; j < 4; ++j)
                {
                    const int bk = b0 + j;
                    acc = device_fp32_contract::add(
                        acc, fast_cb_extra::evalQ4568BlockRuntime(
                                 w_sh, bk, col, static_cast<std::uint32_t>(Fs),
                                 lds_mq8_i4[bk << 1], lds_mq8_i4[(bk << 1) | 1], lds_mmeta[bk], decoder));
                }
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
                        for (int idx = t256; idx < 8192; idx += 256)
                            partial += __uint_as_float(fast_cb::loadG32<false>(x_g + idx)) *
                                       __uint_as_float(fast_cb::loadG32<false>(w_g + idx));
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
                    const uint4 xu = fast_cb::loadG4<false>(x_src4 + i);
                    const float4 gv = g4[i];
                    sum += __uint_as_float(xu.x) * gv.x + __uint_as_float(xu.y) * gv.y +
                           __uint_as_float(xu.z) * gv.z + __uint_as_float(xu.w) * gv.w;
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
                    else if (inv.hc.injection.encoding == WeightEncoding::NativeQuantised && lane < 16)
                    {
                        float psum = 0.0f;
                        const int b0 = lane << 4;
                        for (int j = 0; j < 16; ++j)
                            psum = device_fp32_contract::add(psum, lds_aux[b0 + j]);
                        lds_aux[lane] = psum;
                        __builtin_amdgcn_wave_barrier();
                        if (lane == 0)
                        {
                            float acc = 0.0f;
                            for (int p = 0; p < 16; ++p)
                                acc = device_fp32_contract::add(acc, lds_aux[p]);
                            inv.hc.injection_out[bid - kInjStart] = acc;
                        }
                    }
                }
                else if (bid == kShGateBid && tid == 0)
                {
                    const float tot = (lds_aux[0] + lds_aux[1]) + (lds_aux[2] + lds_aux[3]);
                    sc.sharedGateVals()[0] = 1.0f / (1.0f + expf(-tot));
                }
            }
            gridBarrier1024<true, true>(sc.hc.bar, kGrid, bp, true);
        }

        // =====================================================================
        // Phase 4b: In-CTA Wave-0 Top-K(E=256, K=8) || SharedSwiGLUQ8 (with exact sum32!)
        // =====================================================================
        auto *lds_eid = reinterpret_cast<std::int32_t *>(lds_raw + 17920u);
        auto *lds_wt = reinterpret_cast<float *>(lds_raw + 17952u);
        auto *lds_loc = reinterpret_cast<std::uint8_t *>(lds_raw + 17984u);
        auto *lds_sh_q8 = reinterpret_cast<std::int8_t *>(lds_raw + 18048u);
        auto *lds_sh_meta = reinterpret_cast<float2 *>(lds_raw + 18560u); // 16 * 8 = 128 B
        {
            if (wave == 0)
            {
                const float *logits = fast_cb::uniformPtr(sc.routerLogits());
                float v[4];
                float lmax = -3.402823466e+38f;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    v[i] = __uint_as_float(fast_cb::loadG32<false>(logits + i * 64 + lane));
                    lmax = fmaxf(lmax, v[i]);
                }
                lmax = fmaxf(lmax, __shfl_xor(lmax, 32, 64));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 16, 64));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 8, 64));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 64));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 64));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 64));
                float ex[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    ex[i] = expf(v[i] - lmax);
                float s0 = ex[0], s1 = ex[1], s2 = ex[2], s3 = ex[3];
                waveReduceSum4F32DppFast(s0, s1, s2, s3);
                const float sum = __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
                const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                unsigned k[4];
                bool any_nan = false;
                unsigned bk = 0u, bi = 0u;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const float pi = ex[i] * inv_sum;
                    any_nan = any_nan || (pi != pi);
                    const unsigned ki = router_native::orderedRouteKey32(pi);
                    k[i] = ki;
                    if (ki > bk) { bk = ki; bi = static_cast<unsigned>(i); }
                }
                if (__builtin_expect(__ballot(any_nan) != 0ull, 0))
                    __builtin_trap();
                int my_eid = 0;
                float my_wt = 0.0f, sel_sum = 0.0f;
#pragma unroll
                for (int slot = 0; slot < kTopK; ++slot)
                {
                    const unsigned best_k = waveMaxU32Fast(bk);
                    const std::uint64_t hit_mask = __ballot(bk == best_k);
                    int win_eid;
                    if (__builtin_expect((hit_mask & (hit_mask - 1ull)) == 0ull, 1))
                    {
                        const unsigned wl0 = static_cast<unsigned>(__ffsll(static_cast<long long>(hit_mask)) - 1);
                        const unsigned wb0 = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(bi), static_cast<int>(wl0)));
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
                    if (lane == slot) { my_eid = win_eid; my_wt = win_val; }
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
                const int qv = rocm::decode_equivalent::quantizeQ8FromScale(sw, d);
                lds_sh_q8[idx] = static_cast<std::int8_t>(qv);
                int qsum = qv;
                qsum += __shfl_xor(qsum, 16, 32);
                qsum += __shfl_xor(qsum, 8, 32);
                qsum += __shfl_xor(qsum, 4, 32);
                qsum += __shfl_xor(qsum, 2, 32);
                qsum += __shfl_xor(qsum, 1, 32);
                if (wl == 0)
                    lds_sh_meta[sub] = make_float2(d, static_cast<float>(qsum));
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // =====================================================================
        // Phase 5b: Fused RoutedGU<RoutedGuCB> || SharedDown ({Q4_K..Q8_0}) || Shard Validation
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
                const int slot = __builtin_amdgcn_readfirstlane(tile_idx >> 2);
                const int blk = __builtin_amdgcn_readfirstlane(tile_idx & 3);
                if (__builtin_amdgcn_readfirstlane(lds_loc[slot]) != 0u)
                {
                    const int is_up = __builtin_amdgcn_readfirstlane(wave >> 3);
                    const int kw = __builtin_amdgcn_readfirstlane(wave & 7);
                    const int k_half = lane >> 5;
                    const int col_loc = lane & 31;
                    const int col = (blk << 5) | col_loc;
                    const int eid = __builtin_amdgcn_readfirstlane(lds_eid[slot]);
                    const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                    auto *lds_f = reinterpret_cast<float *>(lds_raw);
                    const int b0_lane = ((kw << 1) | k_half) << 2;
                    const float acc = fast_cb_extra::evalFlexBlocksFromLds<RoutedGuCB, 128u, 4, false>(
                        is_up ? ed.up : ed.gate, static_cast<std::uint32_t>(col), b0_lane,
                        lds_mq8_i4, lds_mmeta, decoder);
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
                        const auto *lq_i4 = reinterpret_cast<const int4 *>(lds_sh_q8);
                        float acc = 0.0f;
#pragma unroll 1
                        for (int bk = 0; bk < 4; ++bk)
                            acc = device_fp32_contract::add(
                                acc, fast_cb_extra::evalQ4568BlockRuntime(
                                         inv.shared_down.quantised, bk, col, 2048u,
                                         lq_i4[bk << 1], lq_i4[(bk << 1) | 1], lds_sh_meta[bk], decoder));
                        sh_down_g[col] = acc;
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
            auto *lds_f = reinterpret_cast<float *>(lds_raw);
            const int my_passes = (bid < 32) ? 3 : 2;
#pragma unroll 1
            for (int pass = 0; pass < my_passes; ++pass)
            {
                int t_l = static_cast<int>(threadIdx.x);
                asm volatile("" : "+v"(t_l));
                const int w_l = __builtin_amdgcn_readfirstlane(t_l >> 6);
                const int l_l = t_l & 63;
                const int half = __builtin_amdgcn_readfirstlane(w_l >> 3);
                const int w_in = __builtin_amdgcn_readfirstlane(w_l & 7);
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
                        const float acc = fast_cb_extra::evalFlexBlocksFromLds<RoutedGuCB, 512u, 4, false>(
                            is_up ? ed.up : ed.gate, static_cast<std::uint32_t>(col), k_part << 2,
                            lds_mq8_i4, lds_mmeta, decoder);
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
                const int sh_bid = __builtin_amdgcn_readfirstlane(bid - 32);
                const int sc0 = __builtin_amdgcn_readfirstlane(((sh_bid * (H >> 1)) / 24) << 1);
                const int sc1 = __builtin_amdgcn_readfirstlane((((sh_bid + 1) * (H >> 1)) / 24) << 1);
                const int snc = sc1 - sc0;
                const int wg = __builtin_amdgcn_readfirstlane(wave >> 1);
                const int wc = __builtin_amdgcn_readfirstlane(wave & 1);
                const int half_snc = __builtin_amdgcn_readfirstlane((snc + 1) >> 1);
                const int c_loc = wc * half_snc + lane;
                constexpr int kShStride = 88;
                float *lds_shf = reinterpret_cast<float *>(lds_raw);
                if (lane < half_snc && c_loc < snc)
                {
                    const int col = sc0 + c_loc;
                    const auto *lq_i4 = reinterpret_cast<const int4 *>(lds_sh_q8);
                    const int bk0 = wg << 1;
                    const float t0 = fast_cb_extra::evalQ4568BlockRuntime(
                        inv.shared_down.quantised, bk0, col, 2048u,
                        lq_i4[bk0 << 1], lq_i4[(bk0 << 1) | 1], lds_sh_meta[bk0], decoder);
                    const float t1 = fast_cb_extra::evalQ4568BlockRuntime(
                        inv.shared_down.quantised, bk0 + 1, col, 2048u,
                        lq_i4[(bk0 + 1) << 1], lq_i4[((bk0 + 1) << 1) | 1], lds_sh_meta[bk0 + 1], decoder);
                    if (wg == 0)
                        lds_shf[c_loc] = device_fp32_contract::add(t0, t1);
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
        gridBarrier1024<true, true>(sc.hc.bar, kGrid, bp, true);

        // =====================================================================
        // Phase 6: Stage rt_q8 + rt_meta into LDS
        // =====================================================================
        auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);
        auto *lds_meta = reinterpret_cast<float2 *>(lds_raw + kRtQ8Bytes);
        {
            if constexpr (Fr == 128)
            {
                if (tid < 256)
                    reinterpret_cast<std::uint32_t *>(lds_q8)[tid] =
                        fast_cb::loadG32<false>(reinterpret_cast<const std::uint32_t *>(rt_q8_g) + tid);
                if (tid < 32)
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
        // Phase 7: Full 16-Wave RoutedDown<RoutedDnCB> + Ascending Fold + Inline PeerPush AR!
        // =====================================================================
        const int c0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / kGrid) << 1);
        const int c1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / kGrid) << 1);
        const int nc = c1 - c0;
        constexpr int kHiTerms = (Fr == 128) ? 2 : 8;
        constexpr std::size_t kHiOff = (Fr == 128) ? 2048u : (kRtQ8Bytes + kRtMetaBytes);
        float *lds_hi = reinterpret_cast<float *>(lds_raw + kHiOff);
        float *lds_exp = reinterpret_cast<float *>(lds_raw);
        const int w_exp = __builtin_amdgcn_readfirstlane(wave & 7);
        const bool w_hi = (__builtin_amdgcn_readfirstlane(wave >> 3) != 0);
        const bool active = (__builtin_amdgcn_readfirstlane(lds_loc[w_exp]) != 0u);
        float raw_lo = 0.0f;
        if (active && lane < nc)
        {
            const int eid = __builtin_amdgcn_readfirstlane(lds_eid[w_exp]);
            const auto &dn_desc = fast_cb::uniformPtr(&bank.experts[eid])->down;
            const auto *exp_q8 = reinterpret_cast<const int4 *>(lds_q8 + w_exp * Fr);
            const float2 *exp_meta = lds_meta + w_exp * (Fr >> 5);
            const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + lane);
            if constexpr (Fr == 128)
            {
                if (!w_hi)
                    raw_lo = fast_cb_extra::evalFlexBlocksFromLds<RoutedDnCB, 2048u, 2, false>(
                        dn_desc, col_u, 0, exp_q8, exp_meta, decoder, 0.0f);
                else
                    (void)fast_cb_extra::evalFlexBlocksFromLds<RoutedDnCB, 2048u, 2, true>(
                        dn_desc, col_u, 2, exp_q8, exp_meta, decoder, 0.0f,
                        lds_hi + (w_exp * 2) * 40 + lane, 40);
            }
            else
            {
                if (!w_hi)
                {
#pragma unroll 1
                    for (int b0 = 0; b0 < 8; b0 += 4)
                        raw_lo = fast_cb_extra::evalFlexBlocksFromLds<RoutedDnCB, 2048u, 4, false>(
                            dn_desc, col_u, b0, exp_q8, exp_meta, decoder, raw_lo);
                }
                else
                {
                    float *hi_dst = lds_hi + (w_exp * 8) * 40 + lane;
#pragma unroll 1
                    for (int bi = 0; bi < 8; bi += 4)
                        (void)fast_cb_extra::evalFlexBlocksFromLds<RoutedDnCB, 2048u, 4, true>(
                            dn_desc, col_u, 8 + bi, exp_q8, exp_meta, decoder, 0.0f,
                            hi_dst + bi * 40, 40);
                }
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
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
