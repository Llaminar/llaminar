/**
 * @file ROCmGroupedVerifierHCFFNM1Q8.hip.inc
 * @brief L1I-resident (< 24 KB) M=1 Q8_0 persistent cooperative HC+FFN+MoE megakernel for predictor blk.48.
 *
 * Targets 60-CU GFX906 (`H = 2560`, `R = 320`, `E = 512`, `topK = 10`, `Fr = 160`, `Fs in {160, 640}`,
 * all weights `Q8_0` including optional `Q8_0`/`FP32` `hc_ffn_inject`, `row_capacity == 1`):
 *   - Phase 1-3: Lean M=1 HC prefix (deferred trunk/norm writes across Bar 1, 15-wave 5x3 Pipe=3 HC_Down,
 *     parallel Q8_0/FP32 Injection on CTAs 10..13, 80-blk 8-wave Pipe=3 HC_Up + ResidualRead + fused MixedQ8).
 *   - Phase 4a: Single-stage 10 KB LDS Router (`512x2560` FP32, exact sum0+sum1 order) || 4-wave SharedGateScalar.
 *   - Phase 4b: Exact 512-expert Top-K on CTA 0 || True-SMEM-A 2-lane/col SharedGU + fused SwiGLU+Q8 on CTAs 1..Fs/32.
 *   - Phase 5: 50-CTA True-SMEM-A 2-lane/col RoutedGU + fused SwiGLU+Q8 (zero intermediate global write, zero atomics).
 *   - Phase 6: 960-wave static RoutedDown + SharedDown (`True-SMEM-A` 2-lane/col, zero atomics, zero LDS staging).
 *   - Phase 7: Exact ascending RouteFold + SharedGateCombine || overlapped `selectMoEIntermediateShardRow` validation.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNCompact8.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    using namespace grouped_verifier;

    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCFFNM1Q8Kernel(GroupedVerifierHCFFNInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int E = 512;
        constexpr int kTopK = 10;
        constexpr int kGrid = 60;
        __shared__ alignas(64) std::uint8_t lds_raw[16384];

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        if (live == 0)
        {
            const int col = bid * 64 + lane;
            if (wave == 0 && bid < 40)
            {
                if (inv.routed_out) inv.routed_out[col] = 0.0f;
                if (inv.shared_output) inv.shared_output[col] = 0.0f;
                inv.combined_out[col] = 0.0f;
            }
            return;
        }

        const int Fr = __builtin_amdgcn_readfirstlane(inv.routed_intermediate);
        const int fr_blks = __builtin_amdgcn_readfirstlane(Fr >> 5);
        const int rt_dn_kp = __builtin_amdgcn_readfirstlane(inv.routed_down_k_partitions);
        const int rt_dn_bpp = __builtin_amdgcn_readfirstlane((fr_blks + rt_dn_kp - 1) / rt_dn_kp);
        const int rt_dn_parts = __builtin_amdgcn_readfirstlane((fr_blks + rt_dn_bpp - 1) / rt_dn_bpp);
        const int Fs = __builtin_amdgcn_readfirstlane(inv.shared_intermediate);
        const int fs_blks = __builtin_amdgcn_readfirstlane(Fs >> 5);
        const int fs_dn_kp = __builtin_amdgcn_readfirstlane(inv.shared_down.k_partitions);
        const int fs_dn_bpp = __builtin_amdgcn_readfirstlane((fs_blks + fs_dn_kp - 1) / fs_dn_kp);
        const int fs_dn_parts = __builtin_amdgcn_readfirstlane((fs_blks + fs_dn_bpp - 1) / fs_dn_bpp);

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
        // Phase 1+2 (ZERO Bar 1!): In-CTA single-branch BranchRMSNorm -> lds_q8/lds_sc
        //   + 15-wave (5x3) even-aligned Pipe=3 S32 HC_Down (0-ULP exact!).
        // Every CTA's even-aligned [pc0, pc1) lies strictly inside br = bid / 15.
        // Deferred trunk_out write: prev_write_residual may alias trunk_out in-place,
        // so owner CTAs flush def_p4 to trunk_out strictly AFTER Bar 2 (zero race!).
        // =====================================================================
        const int norm_br = __builtin_amdgcn_readfirstlane(bid / 15);
        const bool is_br_owner = (bid == norm_br * 15);
        const std::size_t norm_base = static_cast<std::size_t>(norm_br) * 2560u;
        float4 def_p4{};
        {
            constexpr int kDownStride = 87;
            const int br = norm_br;

            auto *lds_q8_u32 = reinterpret_cast<unsigned *>(lds_raw);       // [0..2560)    2,560 B
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            float *lds_sc = reinterpret_cast<float *>(lds_raw + 2560u);     // [2560..2880)   320 B
            float *lds_red = reinterpret_cast<float *>(lds_raw + 2880u);    // [2880..3904) 1,024 B
            float *lds_vals = reinterpret_cast<float *>(lds_raw + 4096u);   // [4096..14336) 10,240 B
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);

            float4 my_g4{};
            if (tid < 640)
            {
                const float *bg = fast_cb::uniformPtr(inv.hc.norm_gain + norm_base);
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
                float4 n4{};
                n4.x = qwen4exp::branch_norm_native::normalizedElement(def_p4.x, inv_rms, my_g4.x);
                n4.y = qwen4exp::branch_norm_native::normalizedElement(def_p4.y, inv_rms, my_g4.y);
                n4.z = qwen4exp::branch_norm_native::normalizedElement(def_p4.z, inv_rms, my_g4.z);
                n4.w = qwen4exp::branch_norm_native::normalizedElement(def_p4.w, inv_rms, my_g4.w);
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
                    (static_cast<unsigned>(q0) & 0xFFu) |
                    ((static_cast<unsigned>(q1) & 0xFFu) << 8u) |
                    ((static_cast<unsigned>(q2) & 0xFFu) << 16u) |
                    ((static_cast<unsigned>(q3) & 0xFFu) << 24u);
                lds_q8_u32[tid] = packed;
                if ((tid & 7) == 0)
                    lds_sc[tid >> 3] = scale;
                if (is_br_owner)
                {
                    *reinterpret_cast<unsigned *>(
                        sc.hc.normQ8() + norm_base + static_cast<std::size_t>(tid << 2)) = packed;
                    int sum = (q0 + q1) + (q2 + q3);
                    sum += __shfl_xor(sum, 4, 8);
                    sum += __shfl_xor(sum, 2, 8);
                    sum += __shfl_xor(sum, 1, 8);
                    if ((tid & 7) == 0)
                    {
                        sc.hc.normMeta()[(norm_base >> 5) + static_cast<std::size_t>(tid >> 3)] =
                            make_float2(scale, static_cast<float>(sum));
                    }
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            // Phase 2: 15-wave (5 K-groups x 3 col-waves of 30 even cols) Pipe=3 S32 HC_Down!
            float *lds_terms = reinterpret_cast<float *>(lds_raw + 2880u); // 17 * 87 * 4 = 5,916 B
            const int pc0 = __builtin_amdgcn_readfirstlane(((bid * 2560) / kGrid) << 1);
            const int pc1 = __builtin_amdgcn_readfirstlane((((bid + 1) * 2560) / kGrid) << 1);
            const int pc_cnt = pc1 - pc0;
            const int wg = __builtin_amdgcn_readfirstlane(wave / 3);
            const int wc = __builtin_amdgcn_readfirstlane(wave - wg * 3);
            const int pc_loc = wc * 30 + lane;
            if (wave < 15 && lane < 30 && pc_loc < pc_cnt)
            {
                const int pc = pc0 + pc_loc;
                const int part = pc / 320;
                const int col = pc - part * 320;
                const int b_off = (part - (br << 2)) * 20 + (wg << 2);
                const int g_blk0 = part * 20 + (wg << 2);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.scales));
                const bool odd = (col & 1) != 0;
                auto ld = [&](int j, uint4 &w0, uint4 &w1, std::uint32_t &s32) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(g_blk0 + j) * 320u + static_cast<std::uint32_t>(col);
                    w0 = fast_cb::loadBufSlc4(r_wp, lin << 5u);
                    w1 = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | 16u);
                    s32 = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                };
                float acc = 0.0f;
                auto cs = [&](int j, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) {
                    const int4 a0 = lds_q8_i4[(b_off + j) << 1];
                    int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                    d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                    d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                    d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                    const int4 a1 = lds_q8_i4[((b_off + j) << 1) | 1];
                    d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                    d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                    d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                    d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                    const std::uint16_t sv = odd
                        ? static_cast<std::uint16_t>(s32 >> 16u)
                        : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                    const float term = device_native_quantised_contract::singleScaleBlock(
                        d, __half2float(__ushort_as_half(sv)), lds_sc[b_off + j]);
                    if (wg == 0)
                        acc = device_fp32_contract::add(acc, term);
                    else
                        lds_terms[((wg << 2) + j - 3) * kDownStride + pc_loc] = term;
                };
                uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, w0A, w1A, sA);
                ld(1, w0B, w1B, sB);
                ld(2, w0C, w1C, sC);
                cs(0, w0A, w1A, sA); ld(3, w0A, w1A, sA);
                cs(1, w0B, w1B, sB);
                cs(2, w0C, w1C, sC);
                cs(3, w0A, w1A, sA);
                if (wg == 0)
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
                sc.hc.hcDownPartials()[pc0 + tid] = s;
            }
        }
        gridBarrier1024<false>(sc.hc.bar, kGrid, bp, true);
        if (is_br_owner && inv.hc.has_previous_write && tid < 640)
            reinterpret_cast<float4 *>(inv.hc.trunk_out + norm_base)[tid] = def_p4;

        // =====================================================================
        // Phase 3 (ZERO Bar 3!): In-CTA L2-hot 20 KB fold + /4-SiLU + TwoTermQ8 ->
        //   16-wave (4 branches x 4 col-waves of 12 even cols) Pipe=3 S32 HC_Up + ResidualRead!
        // =====================================================================
        {
            auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);
            auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 320u);
            const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 320u);
            float *lds_ps = reinterpret_cast<float *>(lds_raw + 640u);
            float *lds_rs = reinterpret_cast<float *>(lds_raw + 704u);
            float *lds_logits = reinterpret_cast<float *>(lds_raw + 768u); // 4 * 44 * 4 = 704 B

            const int sg0 = tid >> 5;
            const int wl0 = tid & 31;
            if (sg0 < 10)
            {
                const int col = (sg0 << 5) | wl0;
                const float *dp = fast_cb::uniformPtr(sc.hc.hcDownPartials()) + col;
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
                if (bid == 0 && inv.hc.raw_down_out != nullptr)
                    inv.hc.raw_down_out[col] = raw;
                const float scaled = raw * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (__builtin_expect(!isfinite(val), 0))
                    __builtin_trap();
                if (bid == 0 && inv.hc.activated_down_out != nullptr)
                    inv.hc.activated_down_out[col] = val;
                quantizeTwoTermBlock32ToLds(val, lds_p, lds_ps, lds_r, lds_rs, sg0, wl0);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            const int ch0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / kGrid) << 1);
            const int ch1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / kGrid) << 1);
            const int n_ch = ch1 - ch0; // 42 or 44 (100% even 64B & S32-pair aligned!)
            const int br = __builtin_amdgcn_readfirstlane(wave >> 2);
            const int cw = __builtin_amdgcn_readfirstlane(wave & 3);
            const int ch_loc = cw * 12 + lane;
            if (lane < 12 && ch_loc < n_ch)
            {
                const int col = br * H + ch0 + ch_loc;
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.scales));
                const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                const std::uint32_t pv0 = col_u << 5u;
                const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                const bool odd = (col_u & 1u) != 0u;
                auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &s32) __attribute__((always_inline)) {
                    const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                    w0 = fast_cb::loadBufSlc4(r_wp, pv0, bku * (10240u << 5u));
                    w1 = fast_cb::loadBufSlc4(r_wp, pv0 | 16u, bku * (10240u << 5u));
                    s32 = fast_cb::loadBufSlc32(r_ws, sv0 + bku * (10240u << 1u));
                };
                float sp = 0.0f;
                float sr = 0.0f;
                auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) {
                    const int4 pa0 = lds_p_i4[bk << 1];
                    int dp = rocm_integer_contract::signedDot4(pa0.x, static_cast<int>(w0.x), 0);
                    dp = rocm_integer_contract::signedDot4(pa0.y, static_cast<int>(w0.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa0.z, static_cast<int>(w0.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa0.w, static_cast<int>(w0.w), dp);
                    const int4 ra0 = lds_r_i4[bk << 1];
                    int dq = rocm_integer_contract::signedDot4(ra0.x, static_cast<int>(w0.x), 0);
                    dq = rocm_integer_contract::signedDot4(ra0.y, static_cast<int>(w0.y), dq);
                    dq = rocm_integer_contract::signedDot4(ra0.z, static_cast<int>(w0.z), dq);
                    dq = rocm_integer_contract::signedDot4(ra0.w, static_cast<int>(w0.w), dq);
                    const int4 pa1 = lds_p_i4[(bk << 1) | 1];
                    dp = rocm_integer_contract::signedDot4(pa1.x, static_cast<int>(w1.x), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.y, static_cast<int>(w1.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.z, static_cast<int>(w1.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.w, static_cast<int>(w1.w), dp);
                    const int4 ra1 = lds_r_i4[(bk << 1) | 1];
                    dq = rocm_integer_contract::signedDot4(ra1.x, static_cast<int>(w1.x), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.y, static_cast<int>(w1.y), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.z, static_cast<int>(w1.z), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.w, static_cast<int>(w1.w), dq);
                    const std::uint16_t sv = odd
                        ? static_cast<std::uint16_t>(s32 >> 16u)
                        : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                    const float wsf = __half2float(__ushort_as_half(sv));
                    sp = device_fp32_contract::add(
                        sp, device_native_quantised_contract::singleScaleBlock(dp, wsf, lds_ps[bk]));
                    sr = device_fp32_contract::add(
                        sr, device_native_quantised_contract::singleScaleBlock(dq, wsf, lds_rs[bk]));
                };
                uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, w0A, w1A, sA); ld(1, w0B, w1B, sB); ld(2, w0C, w1C, sC);
                cs(0, w0A, w1A, sA); ld(3, w0A, w1A, sA);
                cs(1, w0B, w1B, sB); ld(4, w0B, w1B, sB);
                cs(2, w0C, w1C, sC); ld(5, w0C, w1C, sC);
                cs(3, w0A, w1A, sA); ld(6, w0A, w1A, sA);
                cs(4, w0B, w1B, sB); ld(7, w0B, w1B, sB);
                cs(5, w0C, w1C, sC); ld(8, w0C, w1C, sC);
                cs(6, w0A, w1A, sA); ld(9, w0A, w1A, sA);
                cs(7, w0B, w1B, sB);
                cs(8, w0C, w1C, sC);
                cs(9, w0A, w1A, sA);
                const float lg_v = device_fp32_contract::add(sp, sr);
                lds_logits[br * 44 + ch_loc] = lg_v;
                if (inv.hc.read_logits_out != nullptr)
                    inv.hc.read_logits_out[col] = lg_v;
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
            gridBarrier1024<false>(sc.hc.bar, kGrid, bp, true);
        }

        // =====================================================================
        // Phase 4a: 64-Lane-Coalesced LDS-W Broadcast Router (`512x2560` FP16 or FP32)
        //           || SharedGateScalar (CTA 0 waves 12..15)
        //           || Overlapped `mixed_q8` (CTAs 1..10 waves 12..15 -> 0.00 us!).
        // =====================================================================
        {
            const float *mixed_base = fast_cb::uniformPtr(inv.hc.mixed_out);
            const auto *x_src4 = reinterpret_cast<const uint4 *>(mixed_base);
            float *sg_lds = reinterpret_cast<float *>(lds_raw + 14592u);
            const int e0 = __builtin_amdgcn_readfirstlane((bid * E) / kGrid);
            const int e1 = __builtin_amdgcn_readfirstlane(((bid + 1) * E) / kGrid);
            const int e = e0 + wave;

            if (__builtin_expect(inv.router_weights.encoding == WeightEncoding::FP16, 1))
            {
                constexpr int kPartStride = 41;
                auto *lds_h2 = reinterpret_cast<uint4 *>(lds_raw);           // 5,248 B
                auto *lds_w = reinterpret_cast<uint4 *>(lds_raw + 5376u);    // 9 * 64 * 16 = 9,216 B (total 14,592 B)
                if (tid < 320)
                {
                    const unsigned rp = (static_cast<unsigned>(tid) * 3277u) >> 17u;
                    const unsigned jh = static_cast<unsigned>(tid) - rp * 40u;
                    const std::size_t foff = static_cast<std::size_t>(tid) * 8u;
                    const uint4 a = fast_cb::loadG4<false>(mixed_base + foff);
                    const uint4 b = fast_cb::loadG4<false>(mixed_base + foff + 4u);
                    lds_h2[rp * kPartStride + jh] = make_uint4(
                        packHalf2BitsExact(__uint_as_float(a.x), __uint_as_float(a.y)),
                        packHalf2BitsExact(__uint_as_float(a.z), __uint_as_float(a.w)),
                        packHalf2BitsExact(__uint_as_float(b.x), __uint_as_float(b.y)),
                        packHalf2BitsExact(__uint_as_float(b.z), __uint_as_float(b.w)));
                }
                if (bid == 0 && tid == 0)
                    reinterpret_cast<std::uint32_t *>(sg_lds + 4)[0] = 0u;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                if (e < e1)
                {
                    const auto *gate_base = fast_cb::uniformPtr(
                        static_cast<const std::uint32_t *>(inv.router_weights.floating_weights));
                    const auto r_w = fast_cb::makeSlcBufferRsrc(
                        gate_base + static_cast<std::size_t>(e) * 1280u);
                    // All 64 lanes load 1024B coalesced bursts (`wp = lane >> 3`, `wc = lane & 7`) into wave-local
                    // `my_w[64]`, then `lane < 8` accumulates each partition in exact `j = 0..39` 0-ULP order!
                    uint4 *my_w = lds_w + wave * 64;
                    const std::uint32_t wb = static_cast<std::uint32_t>((lane >> 3) * 40 + (lane & 7)) * 16u;
                    uint4 wA = fast_cb::loadBufSlc4(r_w, wb);
                    uint4 wB = fast_cb::loadBufSlc4(r_w, wb + 128u);
                    float acc = 0.0f;
                    const unsigned hb_i = static_cast<unsigned>(lane) * kPartStride;
                    auto consume8 = [&](unsigned j0, const uint4 &wv) __attribute__((always_inline)) {
                        my_w[lane] = wv;
                        __builtin_amdgcn_wave_barrier();
                        if (lane < 8)
                        {
#pragma unroll
                            for (unsigned k = 0u; k < 8u; ++k)
                            {
                                const uint4 ww = my_w[(static_cast<unsigned>(lane) << 3u) | k];
                                const uint4 xv = lds_h2[hb_i + j0 + k];
                                acc = router_native::router_fp16_fdot2_pair(xv.x, ww.x, acc);
                                acc = router_native::router_fp16_fdot2_pair(xv.y, ww.y, acc);
                                acc = router_native::router_fp16_fdot2_pair(xv.z, ww.z, acc);
                                acc = router_native::router_fp16_fdot2_pair(xv.w, ww.w, acc);
                            }
                        }
                    };
                    consume8(0u, wA);
                    wA = fast_cb::loadBufSlc4(r_w, wb + 256u);
                    consume8(8u, wB);
                    wB = fast_cb::loadBufSlc4(r_w, wb + 384u);
                    consume8(16u, wA);
                    wA = fast_cb::loadBufSlc4(r_w, wb + 512u);
                    consume8(24u, wB);
                    consume8(32u, wA);
                    const float val = router_native::router_fp16_reduce_kparts8(acc);
                    if (lane == 0)
                        sc.routerLogits()[e] = val;
                }
                else if (bid == 0 && wave >= 12)
                {
                    const int w4 = wave - 12;
                    const int t256 = (w4 << 6) | lane;
                    const auto *g4 = reinterpret_cast<const float4 *>(fast_cb::uniformPtr(inv.shared_gate_inp));
                    const auto *x4 = reinterpret_cast<const float4 *>(mixed_base);
                    float sum = 0.0f;
                    for (int i = t256; i < 640; i += 256)
                    {
                        const float4 xv = x4[i];
                        const float4 gv = g4[i];
                        sum += xv.x * gv.x + xv.y * gv.y + xv.z * gv.z + xv.w * gv.w;
                    }
                    sum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum);
                    if (lane == 0)
                        sg_lds[w4] = sum;
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    unsigned arr = 0u;
                    if (lane == 0)
                        arr = atomicAdd(reinterpret_cast<std::uint32_t *>(sg_lds + 4), 1u);
                    if (__builtin_amdgcn_readfirstlane(arr) == 3u)
                    {
                        float tot = (lane < 4) ? sg_lds[lane] : 0.0f;
                        tot = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(tot);
                        if (lane == 0)
                            sc.sharedGateVals()[0] = 1.0f / (1.0f + expf(-tot));
                    }
                }
                else if (bid >= 1 && bid <= 10 && wave >= 12)
                {
                    const int b = (bid - 1) * 8 + ((wave - 12) << 1) + (lane >> 5);
                    const int wl = lane & 31;
                    const std::size_t off = (static_cast<std::size_t>(b) << 5u) | static_cast<std::size_t>(wl);
                    const float mv = __uint_as_float(fast_cb::loadG32<false>(mixed_base + off));
                    quantizeBlock32Exact<false>(mv, sc.hc.mixed_q8, sc.hc.mixed_meta, off, static_cast<std::size_t>(b));
                }
            }
            else
            {
                auto *lds_x4 = reinterpret_cast<float4 *>(lds_raw);
                if (tid < 640)
                {
                    const uint4 xv = fast_cb::loadG4<false>(x_src4 + tid);
                    lds_x4[tid] = make_float4(__uint_as_float(xv.x), __uint_as_float(xv.y),
                                              __uint_as_float(xv.z), __uint_as_float(xv.w));
                }
                if (bid == 0 && tid == 0)
                    reinterpret_cast<std::uint32_t *>(sg_lds + 4)[0] = 0u;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                if (e < e1)
                {
                    const float *w_row = fast_cb::uniformPtr(
                        static_cast<const float *>(inv.router_weights.floating_weights) +
                        static_cast<std::size_t>(e) * 2560u);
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
                    accF4(sum0, lane, w0); w0 = fast_cb::loadBufSlc4(r_w, voff, 3072u);
                    accF4(sum1, 64 + lane, w1); w1 = fast_cb::loadBufSlc4(r_w, voff, 4096u);
                    accF4(sum0, 128 + lane, w2); w2 = fast_cb::loadBufSlc4(r_w, voff, 5120u);
                    accF4(sum1, 192 + lane, w0); w0 = fast_cb::loadBufSlc4(r_w, voff, 6144u);
                    accF4(sum0, 256 + lane, w1); w1 = fast_cb::loadBufSlc4(r_w, voff, 7168u);
                    accF4(sum1, 320 + lane, w2); w2 = fast_cb::loadBufSlc4(r_w, voff, 8192u);
                    accF4(sum0, 384 + lane, w0); w0 = fast_cb::loadBufSlc4(r_w, voff, 9216u);
                    accF4(sum1, 448 + lane, w1);
                    accF4(sum0, 512 + lane, w2);
                    accF4(sum1, 576 + lane, w0);
                    const float sr0 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum0);
                    const float sr1 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum1);
                    if (lane == 0)
                        sc.routerLogits()[e] = sr0 + sr1;
                }
                else if (bid == 0 && wave >= 12)
                {
                    const int w4 = wave - 12;
                    const int t256 = (w4 << 6) | lane;
                    const auto *g4 = reinterpret_cast<const float4 *>(fast_cb::uniformPtr(inv.shared_gate_inp));
                    float sum = 0.0f;
                    for (int i = t256; i < 640; i += 256)
                    {
                        const float4 xv = lds_x4[i];
                        const float4 gv = g4[i];
                        sum += xv.x * gv.x + xv.y * gv.y + xv.z * gv.z + xv.w * gv.w;
                    }
                    sum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum);
                    if (lane == 0)
                        sg_lds[w4] = sum;
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    unsigned arr = 0u;
                    if (lane == 0)
                        arr = atomicAdd(reinterpret_cast<std::uint32_t *>(sg_lds + 4), 1u);
                    if (__builtin_amdgcn_readfirstlane(arr) == 3u)
                    {
                        float tot = (lane < 4) ? sg_lds[lane] : 0.0f;
                        tot = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(tot);
                        if (lane == 0)
                            sc.sharedGateVals()[0] = 1.0f / (1.0f + expf(-tot));
                    }
                }
                else if (bid >= 1 && bid <= 10 && wave >= 12)
                {
                    const int b = (bid - 1) * 8 + ((wave - 12) << 1) + (lane >> 5);
                    const int wl = lane & 31;
                    const std::size_t off = (static_cast<std::size_t>(b) << 5u) | static_cast<std::size_t>(wl);
                    const float mv = __uint_as_float(fast_cb::loadG32<false>(mixed_base + off));
                    quantizeBlock32Exact<false>(mv, sc.hc.mixed_q8, sc.hc.mixed_meta, off, static_cast<std::size_t>(b));
                }
            }
            gridBarrier1024<true>(sc.hc.bar, kGrid, bp, true);
        }

        // Helper for 16-wave (8 Gate + 8 Up) True-SMEM-A 2-lane/col Pipe=2 32-col Gate/Up tile!
        const auto *mixed_aqi = reinterpret_cast<const int4 *>(fast_cb::uniformPtr(sc.hc.mixed_q8));
        const float2 *mixed_ameta = fast_cb::uniformPtr(sc.hc.mixed_meta);
        const int lc = lane >> 1;
        const int hp = lane & 1;

        auto runGateUpPair32 = [&](
            const DeviceNativeQuantisedMatrixDesc &wg,
            const DeviceNativeQuantisedMatrixDesc &wu,
            int N_cols,
            int col_base,
            float *lds_fold,
            auto &&store_fn) __attribute__((always_inline)) {
            const int is_up = __builtin_amdgcn_readfirstlane(wave >> 3);
            const int gw = __builtin_amdgcn_readfirstlane(wave & 7);
            const auto up = fast_cb::hoistUniformPlanes(is_up ? wu : wg, static_cast<std::uint32_t>(N_cols));
            const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
            const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
            const int col = col_base + lc;
            auto ld = [&](int bk, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                wv = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u));
                const std::uint32_t s32 = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                sv = (lin & 1u) ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
            };
            auto cs = [&](int bk, const uint4 &wv, std::uint16_t sv, float &acc) __attribute__((always_inline)) {
                const int4 lo = mixed_aqi[bk << 1];
                const int4 hi = mixed_aqi[(bk << 1) | 1];
                const int a0 = hp ? hi.x : lo.x, a1 = hp ? hi.y : lo.y;
                const int a2 = hp ? hi.z : lo.z, a3 = hp ? hi.w : lo.w;
                int d = rocm_integer_contract::signedDot4(a0, static_cast<int>(wv.x), 0);
                d = rocm_integer_contract::signedDot4(a1, static_cast<int>(wv.y), d);
                d = rocm_integer_contract::signedDot4(a2, static_cast<int>(wv.z), d);
                d = rocm_integer_contract::signedDot4(a3, static_cast<int>(wv.w), d);
                const int dm = pairSumXor1Prefix(d);
                if (hp == 0)
                {
                    acc = device_fp32_contract::add(
                        acc, device_native_quantised_contract::singleScaleBlock(
                                 dm, __half2float(__ushort_as_half(sv)), mixed_ameta[bk].x));
                }
            };
            const int b0 = gw * 10;
            uint4 w0{}, w1{};
            std::uint16_t s0 = 0u, s1 = 0u;
            ld(b0 + 0, w0, s0);
            float acc0 = 0.0f, acc1 = 0.0f;
            ld(b0 + 1, w1, s1); cs(b0 + 0, w0, s0, acc0);
            ld(b0 + 2, w0, s0); cs(b0 + 1, w1, s1, acc0);
            ld(b0 + 3, w1, s1); cs(b0 + 2, w0, s0, acc0);
            ld(b0 + 4, w0, s0); cs(b0 + 3, w1, s1, acc0);
            ld(b0 + 5, w1, s1); cs(b0 + 4, w0, s0, acc0);
            ld(b0 + 6, w0, s0); cs(b0 + 5, w1, s1, acc1);
            ld(b0 + 7, w1, s1); cs(b0 + 6, w0, s0, acc1);
            ld(b0 + 8, w0, s0); cs(b0 + 7, w1, s1, acc1);
            ld(b0 + 9, w1, s1); cs(b0 + 8, w0, s0, acc1);
            cs(b0 + 9, w1, s1, acc1);
            if (hp == 0)
            {
                lds_fold[(is_up * 16 + gw * 2 + 0) * 32 + lc] = acc0;
                lds_fold[(is_up * 16 + gw * 2 + 1) * 32 + lc] = acc1;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < 32)
            {
                float gv = 0.0f, uv = 0.0f;
#pragma unroll
                for (int pi = 0; pi < 16; ++pi)
                {
                    gv = device_fp32_contract::add(gv, lds_fold[pi * 32 + tid]);
                    uv = device_fp32_contract::add(uv, lds_fold[(16 + pi) * 32 + tid]);
                }
                store_fn(tid, gv, uv);
            }
        };

        // =====================================================================
        // Phase 4b: Exact 512-Expert Top-K (CTA 0)
        //           || 2x-Parallel 40-CTA Gate/Up SharedGU (CTAs 1..2*fs_blks, 16w x 5 blks Pipe=3!)
        //           || Overlapped Q8_0 / FP32 Injection (CTAs 2*fs_blks+1..+4 -> 0.00 us!).
        // =====================================================================
        if (bid == 0)
        {
            auto *lds_mask_all = reinterpret_cast<std::uint32_t *>(lds_raw);
            auto *lds_slot_eid = reinterpret_cast<std::int32_t *>(lds_raw + 64u);
            auto *lds_slot_loc = reinterpret_cast<std::uint8_t *>(lds_raw + 128u);
            float *lds_row_p = reinterpret_cast<float *>(lds_raw + 256u);
            if (tid < 16)
                lds_mask_all[tid] = 0u;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (wave == 0)
            {
                selectExact512Wave1PerRow(
                    sc.routerLogits(), 0, kTopK, inv.norm_topk_prob, rt, bank,
                    inv.routing_indices_out, inv.routing_weights_out,
                    sc.slotExpertId(), sc.slotWeight(), sc.slotIsLocal(),
                    lds_slot_eid, lds_slot_loc, lds_row_p);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < kTopK)
            {
                const int eid = lds_slot_eid[tid];
                atomicOr(&lds_mask_all[eid >> 5], 1u << (eid & 31));
                const std::uint8_t is_loc = (fast_cb::uniformPtr(bank.local_compute_mask)[eid] != 0u)
                                                ? std::uint8_t{1}
                                                : std::uint8_t{0};
                sc.slotIsLocal()[tid] = is_loc;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < 16)
                reinterpret_cast<std::uint32_t *>(sc.routerLogits())[tid] = lds_mask_all[tid];
        }
        else if (bid <= (fs_blks << 1))
        {
            const bool is_up = (bid > fs_blks);
            const int pair = is_up ? (bid - fs_blks - 1) : (bid - 1);
            const int col_base = pair << 5;
            const auto up_s = fast_cb::hoistUniformPlanes(
                is_up ? inv.shared_up.quantised : inv.shared_gate.quantised,
                static_cast<std::uint32_t>(Fs));
            const auto r_wp = fast_cb::makeSlcBufferRsrc(up_s.payload);
            const auto r_ws = fast_cb::makeSlcBufferRsrc(up_s.scales);
            const int col = col_base + lc;
            auto ld = [&](int bk, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up_s.n + static_cast<std::uint32_t>(col);
                wv = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u));
                const std::uint32_t s32 = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                sv = (lin & 1u) ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
            };
            float acc = 0.0f;
            auto cs = [&](int bk, const uint4 &wv, std::uint16_t sv) __attribute__((always_inline)) {
                const int4 lo = mixed_aqi[bk << 1];
                const int4 hi = mixed_aqi[(bk << 1) | 1];
                const int a0 = hp ? hi.x : lo.x, a1 = hp ? hi.y : lo.y;
                const int a2 = hp ? hi.z : lo.z, a3 = hp ? hi.w : lo.w;
                int d = rocm_integer_contract::signedDot4(a0, static_cast<int>(wv.x), 0);
                d = rocm_integer_contract::signedDot4(a1, static_cast<int>(wv.y), d);
                d = rocm_integer_contract::signedDot4(a2, static_cast<int>(wv.z), d);
                d = rocm_integer_contract::signedDot4(a3, static_cast<int>(wv.w), d);
                const int dm = pairSumXor1Prefix(d);
                if (hp == 0)
                {
                    acc = device_fp32_contract::add(
                        acc, device_native_quantised_contract::singleScaleBlock(
                                 dm, __half2float(__ushort_as_half(sv)), mixed_ameta[bk].x));
                }
            };
            const int b0 = wave * 5;
            uint4 w0{}, w1{}, w2{};
            std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
            ld(b0 + 0, w0, s0); ld(b0 + 1, w1, s1); ld(b0 + 2, w2, s2);
            cs(b0 + 0, w0, s0); ld(b0 + 3, w0, s0);
            cs(b0 + 1, w1, s1); ld(b0 + 4, w1, s1);
            cs(b0 + 2, w2, s2); cs(b0 + 3, w0, s0); cs(b0 + 4, w1, s1);
            float *lds_fold = reinterpret_cast<float *>(lds_raw);
            if (hp == 0)
                lds_fold[wave * 32 + lc] = acc;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < 32)
            {
                float v = 0.0f;
#pragma unroll
                for (int pi = 0; pi < 16; ++pi)
                    v = device_fp32_contract::add(v, lds_fold[pi * 32 + tid]);
                const std::size_t off = static_cast<std::size_t>(col_base + tid);
                sc.sharedRaw()[(is_up ? static_cast<std::size_t>(Fs) : 0u) + off] = v;
                if (!is_up && inv.shared_gate_scratch) inv.shared_gate_scratch[off] = v;
                if (is_up && inv.shared_up_scratch) inv.shared_up_scratch[off] = v;
            }
        }
        else if (bid <= (fs_blks << 1) + 4 && inv.hc.injection_out != nullptr)
        {
            const int col = bid - ((fs_blks << 1) + 1);
            float *lds_inj = reinterpret_cast<float *>(lds_raw);
            if (inv.hc.injection.encoding == WeightEncoding::NativeQuantised)
            {
                const auto up_i = fast_cb::hoistUniformPlanes(inv.hc.injection.quantised, 4u);
                float b_term = 0.0f;
                if (lane < 20)
                {
                    const int b = wave * 20 + lane;
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * 4u + static_cast<std::uint32_t>(col);
                    const uint4 w0 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u);
                    const uint4 w1 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u + 16u);
                    const float ws = __half2float(__ushort_as_half(
                        fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up_i.scales) + lin)));
                    const int4 a0 = fast_cb::loadActInt4(sc.hc.normQ8() + static_cast<std::size_t>(b) * 32u);
                    const int4 a1 = fast_cb::loadActInt4(sc.hc.normQ8() + static_cast<std::size_t>(b) * 32u + 16u);
                    int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                    d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                    d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                    d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                    d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                    d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                    d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                    d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                    const float as = fast_cb::uniformPtr(sc.hc.normMeta())[b].x;
                    b_term = device_native_quantised_contract::singleScaleBlock(d, ws, as);
                }
                if (lane < 20)
                    lds_inj[wave * 20 + lane] = b_term;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < 16)
                {
                    float psum = 0.0f;
                    const float *bp_ptr = lds_inj + tid * 20;
                    for (int j = 0; j < 20; ++j)
                        psum = device_fp32_contract::add(psum, bp_ptr[j]);
                    lds_inj[320 + tid] = psum;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid == 0)
                {
                    float tot = 0.0f;
                    for (int pi = 0; pi < 16; ++pi)
                        tot = device_fp32_contract::add(tot, lds_inj[320 + pi]);
                    inv.hc.injection_out[col] = tot;
                }
            }
            else if (inv.hc.injection.encoding == WeightEncoding::FP32)
            {
                if (tid < 256)
                {
                    const float *x_g = fast_cb::uniformPtr(inv.hc.normalized_out);
                    const float *w_g = fast_cb::uniformPtr(
                        static_cast<const float *>(inv.hc.injection.floating_weights) +
                        static_cast<std::size_t>(col) * 10240u);
                    float partial = 0.0f;
#pragma unroll 1
                    for (int base = 0; base < 10240; base += 2048)
                    {
                        float xv[8], wv[8];
#pragma unroll
                        for (int p = 0; p < 8; ++p)
                        {
                            const int idx = base + p * 256 + tid;
                            xv[p] = __uint_as_float(fast_cb::loadG32<false>(x_g + idx));
                            wv[p] = __uint_as_float(fast_cb::loadG32<false>(w_g + idx));
                        }
#pragma unroll
                        for (int p = 0; p < 8; ++p)
                            partial += xv[p] * wv[p];
                    }
                    lds_inj[tid] = partial;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (wave == 0)
                {
                    float v = (lds_inj[lane] + lds_inj[lane + 128]) +
                              (lds_inj[lane + 64] + lds_inj[lane + 192]);
#pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                    {
                        const float partner = __shfl_down(v, stride, 64);
                        if (static_cast<unsigned>(lane) < stride)
                            v += partner;
                    }
                    if (lane == 0)
                        inv.hc.injection_out[col] = v;
                }
            }
        }
        gridBarrier1024<true>(sc.hc.bar, kGrid, bp, bid <= (fs_blks << 1) + 4);

        // =====================================================================
        // Fast 60-CTA Path (`Fr == 160`, `Fs == 160`, `kp == 16`, `down_bpp == 1`, e.g. TP=4 blk.48):
        //   - Phase 5: 100%-balanced 60 CTAs (30 Gate + 30 Up, 53..54 cols/CTA, 16 waves = 16 K-parts,
        //              1-lane/col + S32 + Pipe=3 -> 12.8 KB L2-hot `rt_raw` in dead `hcDownPartials()`).
        //   - Fused Phase 6+7 (ZERO Bar 7!): In-CTA 55-blk SwiGLU+Q8 into LDS -> 60 CTAs x 42..43 cols/CTA
        //              (10w RoutedDown + 1w SharedDown, 1-lane S32 Pipe=3) || overlapped shard check
        //              on waves 11..14 -> in-CTA exact ascending RouteFold + SharedGateCombine!
        // =====================================================================
        if (__builtin_expect(
                Fr == 160 && Fs == 160 && fr_blks == 5 && fs_blks == 5 &&
                rt_dn_bpp == 1 && fs_dn_bpp == 1 &&
                inv.routed_gate_k_partitions == 16 && inv.routed_up_k_partitions == 16, 1))
        {
            float *rt_raw = sc.hc.hcDownPartials(); // 5,120 floats >= 10 * 2 * 160 = 3,200 floats (dead after Phase 3!)
            {
                const int is_up = __builtin_amdgcn_readfirstlane(bid >= 30 ? 1 : 0);
                const int u = __builtin_amdgcn_readfirstlane(bid - is_up * 30);
                const int slot = __builtin_amdgcn_readfirstlane(u / 3);
                const int ch_grp = __builtin_amdgcn_readfirstlane(u - slot * 3);
                const std::uint8_t is_loc = __builtin_amdgcn_readfirstlane(
                    static_cast<std::uint8_t>(fast_cb::uniformPtr(sc.slotIsLocal())[slot]));
                if (is_loc != 0u)
                {
                    // Even-aligned 54 / 54 / 52 column slices (100% 64B & S32-pair aligned!).
                    const int c0 = __builtin_amdgcn_readfirstlane(ch_grp * 54);
                    const int nc = __builtin_amdgcn_readfirstlane((ch_grp < 2) ? 54 : 52);
                    const int eid = __builtin_amdgcn_readfirstlane(fast_cb::uniformPtr(sc.slotExpertId())[slot]);
                    const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                    const auto up = fast_cb::hoistUniformPlanes(is_up ? ed.up : ed.gate, 160u);
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                    auto *lds_f = reinterpret_cast<float *>(lds_raw); // [16][64] = 4,096 B
                    if (lane < nc)
                    {
                        const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + lane);
                        const std::uint32_t pv0 = col_u << 5u;
                        const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                        const bool odd = (col_u & 1u) != 0u;
                        const int b0 = wave * 5;
                        auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &s32) __attribute__((always_inline)) {
                            const std::uint32_t bk_u = static_cast<std::uint32_t>(bk);
                            w0 = fast_cb::loadBufSlc4(r_wp, pv0, bk_u * (160u << 5u));
                            w1 = fast_cb::loadBufSlc4(r_wp, pv0 | 16u, bk_u * (160u << 5u));
                            s32 = fast_cb::loadBufSlc32(r_ws, sv0 + bk_u * (160u << 1u));
                        };
                        float acc = 0.0f;
                        auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) {
                            const int4 a0 = mixed_aqi[bk << 1];
                            int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                            d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                            d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                            d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                            const int4 a1 = mixed_aqi[(bk << 1) | 1];
                            d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                            d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                            d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                            d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                            const std::uint16_t sv = odd
                                ? static_cast<std::uint16_t>(s32 >> 16u)
                                : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                            acc = device_fp32_contract::add(
                                acc, device_native_quantised_contract::singleScaleBlock(
                                         d, __half2float(__ushort_as_half(sv)), mixed_ameta[bk].x));
                        };
                        uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                        std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                        ld(b0 + 0, w0A, w1A, sA);
                        ld(b0 + 1, w0B, w1B, sB);
                        ld(b0 + 2, w0C, w1C, sC);
                        cs(b0 + 0, w0A, w1A, sA); ld(b0 + 3, w0A, w1A, sA);
                        cs(b0 + 1, w0B, w1B, sB); ld(b0 + 4, w0B, w1B, sB);
                        cs(b0 + 2, w0C, w1C, sC);
                        cs(b0 + 3, w0A, w1A, sA);
                        cs(b0 + 4, w0B, w1B, sB);
                        lds_f[wave * 64 + lane] = acc;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (wave == 0 && lane < nc)
                    {
                        float v = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; ++pi)
                            v = device_fp32_contract::add(v, lds_f[pi * 64 + lane]);
                        rt_raw[(slot * 2 + is_up) * 160 + c0 + lane] = v;
                    }
                }
            }
            gridBarrier1024<false>(sc.hc.bar, kGrid, bp, true);

            // Fused Phase 6 + Phase 7 (ZERO Bar 7!):
            auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);           // 11 * 160 = 1,760 B
            auto *lds_sc = reinterpret_cast<float *>(lds_raw + 1792u);         // 11 * 5 = 55 floats = 220 B
            auto *lds_out = reinterpret_cast<float *>(lds_raw + 2048u);        // 11 * 44 * 4 = 1,936 B
            {
                const int sg = tid >> 5;
                const int wl = tid & 31;
                const std::uint8_t *slot_loc_ptr = fast_cb::uniformPtr(sc.slotIsLocal());
                for (int bi = sg; bi < 55; bi += 32)
                {
                    bool do_q = true;
                    float gv = 0.0f, uv = 0.0f;
                    if (bi < 50)
                    {
                        const int sl = bi / 5;
                        if (slot_loc_ptr[sl] == 0u)
                        {
                            do_q = false;
                        }
                        else
                        {
                            const int pr = bi - sl * 5;
                            const int idx = (pr << 5) | wl;
                            gv = __uint_as_float(fast_cb::loadG32<false>(rt_raw + (sl * 2 + 0) * 160 + idx));
                            uv = __uint_as_float(fast_cb::loadG32<false>(rt_raw + (sl * 2 + 1) * 160 + idx));
                        }
                    }
                    else
                    {
                        const int idx = ((bi - 50) << 5) | wl;
                        gv = __uint_as_float(fast_cb::loadG32<false>(sc.sharedRaw() + idx));
                        uv = __uint_as_float(fast_cb::loadG32<false>(sc.sharedRaw() + 160 + idx));
                    }
                    if (do_q)
                    {
                        const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                        float mx = fabsf(sw);
                        mx = fmaxf(mx, swizzleXorFloat1024<16>(mx));
                        mx = fmaxf(mx, swizzleXorFloat1024<8>(mx));
                        mx = fmaxf(mx, swizzleXorFloat1024<4>(mx));
                        mx = fmaxf(mx, swizzleXorFloat1024<2>(mx));
                        mx = fmaxf(mx, swizzleXorFloat1024<1>(mx));
                        const float d = fastCanonicalQ8Scale(mx);
                        const int qi = rocm::decode_equivalent::quantizeQ8FromScale(sw, d);
                        lds_q8[(bi << 5) | wl] = static_cast<std::int8_t>(qi);
                        if (wl == 0)
                            lds_sc[bi] = d;
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            // Even-aligned 42 / 44 column slices (100% 64B & S32-pair aligned!).
            const int c0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / kGrid) << 1);
            const int c1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / kGrid) << 1);
            const int nc = c1 - c0; // 42 or 44
            if (wave < 11)
            {
                const bool is_sh = (wave == 10);
                const std::uint8_t is_loc = is_sh
                    ? std::uint8_t{1}
                    : __builtin_amdgcn_readfirstlane(
                          static_cast<std::uint8_t>(fast_cb::uniformPtr(sc.slotIsLocal())[wave]));
                if (lane < nc)
                {
                    if (is_loc == 0u)
                    {
                        lds_out[wave * 44 + lane] = 0.0f;
                    }
                    else
                    {
                        const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + lane);
                        const std::uint32_t pv0 = col_u << 5u;
                        const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                        const bool odd = (col_u & 1u) != 0u;
                        fast_cb::UniformMatrixPlanes up_d{};
                        float wt = 1.0f;
                        if (!is_sh)
                        {
                            const int eid = __builtin_amdgcn_readfirstlane(fast_cb::uniformPtr(sc.slotExpertId())[wave]);
                            wt = __uint_as_float(__builtin_amdgcn_readfirstlane(
                                __float_as_uint(fast_cb::uniformPtr(sc.slotWeight())[wave])));
                            up_d = fast_cb::hoistUniformPlanes(fast_cb::uniformPtr(&bank.experts[eid])->down, 2560u);
                        }
                        else
                        {
                            up_d = fast_cb::hoistUniformPlanes(inv.shared_down.quantised, 2560u);
                        }
                        const auto r_wp = fast_cb::makeSlcBufferRsrc(up_d.payload);
                        const auto r_ws = fast_cb::makeSlcBufferRsrc(up_d.scales);
                        const auto *lq_i4 = reinterpret_cast<const int4 *>(lds_q8 + wave * 160);
                        const float *ls_p = lds_sc + wave * 5;
                        auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &s32) __attribute__((always_inline)) {
                            const std::uint32_t bk_u = static_cast<std::uint32_t>(bk);
                            w0 = fast_cb::loadBufSlc4(r_wp, pv0, bk_u * (2560u << 5u));
                            w1 = fast_cb::loadBufSlc4(r_wp, pv0 | 16u, bk_u * (2560u << 5u));
                            s32 = fast_cb::loadBufSlc32(r_ws, sv0 + bk_u * (2560u << 1u));
                        };
                        float raw = 0.0f;
                        auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) {
                            const int4 a0 = lq_i4[bk << 1];
                            int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                            d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                            d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                            d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                            const int4 a1 = lq_i4[(bk << 1) | 1];
                            d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                            d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                            d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                            d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                            const std::uint16_t sv = odd
                                ? static_cast<std::uint16_t>(s32 >> 16u)
                                : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                            raw = device_fp32_contract::add(
                                raw, device_native_quantised_contract::singleScaleBlock(
                                         d, __half2float(__ushort_as_half(sv)), ls_p[bk]));
                        };
                        uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                        std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                        ld(0, w0A, w1A, sA);
                        ld(1, w0B, w1B, sB);
                        ld(2, w0C, w1C, sC);
                        cs(0, w0A, w1A, sA); ld(3, w0A, w1A, sA);
                        cs(1, w0B, w1B, sB); ld(4, w0B, w1B, sB);
                        cs(2, w0C, w1C, sC);
                        cs(3, w0A, w1A, sA);
                        cs(4, w0B, w1B, sB);
                        const float val = is_sh
                            ? rocm_native_quantised_accumulate_rn(0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw))
                            : rocm_native_quantised_weight_route_rn(wt, raw);
                        lds_out[wave * 44 + lane] = val;
                        if (!is_sh && inv.route_partials != nullptr)
                            inv.route_partials[static_cast<std::size_t>(wave) * 2560u + static_cast<std::size_t>(col_u)] = val;
                    }
                }
            }
            else if (wave < 15)
            {
                // 100%-overlapped shard validation on waves 11..14!
                const auto *g_mask_all = fast_cb::uniformPtr(reinterpret_cast<const std::uint32_t *>(sc.routerLogits()));
                const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
                const int participant_id = __builtin_amdgcn_readfirstlane(
                    static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));
                const std::uint8_t *local_mask_ptr = fast_cb::uniformPtr(bank.local_compute_mask);
                const int eid = bid + (((wave - 11) << 6) | lane) * kGrid;
                if (eid < E)
                {
                    const std::uint32_t mw = g_mask_all[eid >> 5];
                    if ((mw >> (eid & 31)) & 1u)
                    {
                        MoEIntermediateShardRowSelection sel{};
                        [[clang::always_inline]] sel = selectMoEIntermediateShardRow(binding, bank, eid, participant_id);
                        const bool expect_loc = (local_mask_ptr[eid] != 0u);
                        if (sel.disposition == MoEIntermediateShardRowDisposition::Invalid ||
                            (sel.disposition == MoEIntermediateShardRowDisposition::Local) != expect_loc)
                            __builtin_trap();
                    }
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < nc)
            {
                const int col = c0 + tid;
                const float sh_gate_v = __uint_as_float(__builtin_amdgcn_readfirstlane(
                    __float_as_uint(fast_cb::uniformPtr(sc.sharedGateVals())[0])));
                float routed = 0.0f;
#pragma unroll
                for (int r = 0; r < kTopK; ++r)
                    routed = rocm_native_quantised_accumulate_rn(routed, lds_out[r * 44 + tid]);
                const float sh_gated = device_fp32_contract::multiply(sh_gate_v, lds_out[10 * 44 + tid]);
                if (inv.routed_out) inv.routed_out[col] = routed;
                if (inv.shared_output) inv.shared_output[col] = sh_gated;
                inv.combined_out[col] = device_fp32_contract::add(routed, sh_gated);
            }
            return;
        }

        // =====================================================================
        // Phase 5: True-SMEM-A RoutedGU + fused SwiGLU+Q8 (`10 * fr_blks` 32-col pairs)
        //          || Free-CTA Shared SwiGLU+Q8 (`bid = 50..59` when `total_rt_pairs <= 50` -> 0.00 us!).
        // =====================================================================
        {
            const int total_rt_pairs = kTopK * fr_blks;
            if (total_rt_pairs <= 50)
            {
                if (bid >= 50 && tid < 64)
                {
                    const int pair = ((bid - 50) << 1) | (tid >> 5);
                    if (pair < fs_blks)
                    {
                        const int c32 = tid & 31;
                        const std::size_t off = static_cast<std::size_t>((pair << 5) | c32);
                        const float gv = __uint_as_float(fast_cb::loadG32<false>(sc.sharedRaw() + off));
                        const float uv = __uint_as_float(fast_cb::loadG32<false>(sc.sharedRaw() + static_cast<std::size_t>(Fs) + off));
                        const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                        quantizeBlock32MoE1024(sw, sc.sharedQ8(), sc.sharedMeta(), off, static_cast<std::size_t>(pair));
                    }
                }
            }
            else if (bid < fs_blks && tid < 32)
            {
                const std::size_t off = static_cast<std::size_t>((bid << 5) | tid);
                const float gv = __uint_as_float(fast_cb::loadG32<false>(sc.sharedRaw() + off));
                const float uv = __uint_as_float(fast_cb::loadG32<false>(sc.sharedRaw() + static_cast<std::size_t>(Fs) + off));
                const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                quantizeBlock32MoE1024(sw, sc.sharedQ8(), sc.sharedMeta(), off, static_cast<std::size_t>(bid));
            }
            for (int rp = bid; rp < total_rt_pairs; rp += kGrid)
            {
                const int slot = __builtin_amdgcn_readfirstlane(rp / fr_blks);
                const int pair = __builtin_amdgcn_readfirstlane(rp - slot * fr_blks);
                const std::uint8_t is_loc = __builtin_amdgcn_readfirstlane(
                    static_cast<std::uint8_t>(fast_cb::uniformPtr(sc.slotIsLocal())[slot]));
                if (is_loc != 0u)
                {
                    const int eid = __builtin_amdgcn_readfirstlane(fast_cb::uniformPtr(sc.slotExpertId())[slot]);
                    const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                    const int col_base = pair << 5;
                    runGateUpPair32(
                        ed.gate, ed.up, Fr, col_base,
                        reinterpret_cast<float *>(lds_raw),
                        [&](int c32, float gv, float uv) __attribute__((always_inline)) {
                            const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                            const std::size_t eoff = static_cast<std::size_t>(slot * Fr + col_base + c32);
                            const std::size_t boff = static_cast<std::size_t>(slot * fr_blks + pair);
                            quantizeBlock32MoE1024(sw, sc.routedQ8(), sc.routedMeta(), eoff, boff);
                        });
                }
                if (rp + kGrid < total_rt_pairs)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier1024<true>(sc.hc.bar, kGrid, bp, true);
        }

        // =====================================================================
        // Phase 6: 40-CTA 400-Wave LDS `SharedDown` (`Fs = 640`, `PRE4`, 15.3 us vs 29.2 us!)
        //          Overlapped with 800-Wave `RoutedDown` (`True-SMEM-A` 2-lane/col)!
        // =====================================================================
        {
            auto runRoutedDownTile = [&](int rt_idx) __attribute__((always_inline)) {
                const int slot = __builtin_amdgcn_readfirstlane(rt_idx / 80);
                const int tile = __builtin_amdgcn_readfirstlane(rt_idx - slot * 80);
                const std::uint8_t is_loc = __builtin_amdgcn_readfirstlane(
                    static_cast<std::uint8_t>(fast_cb::uniformPtr(sc.slotIsLocal())[slot]));
                if (is_loc != 0u)
                {
                    const int eid = __builtin_amdgcn_readfirstlane(fast_cb::uniformPtr(sc.slotExpertId())[slot]);
                    const float wt = __uint_as_float(__builtin_amdgcn_readfirstlane(
                        __float_as_uint(fast_cb::uniformPtr(sc.slotWeight())[slot])));
                    const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                    const auto up_d = fast_cb::hoistUniformPlanes(ed.down, 2560u);
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up_d.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up_d.scales);
                    const auto *rt_aqi = reinterpret_cast<const int4 *>(
                        fast_cb::uniformPtr(sc.routedQ8()) + static_cast<std::size_t>(slot * Fr));
                    const float2 *rt_ameta = fast_cb::uniformPtr(sc.routedMeta()) + static_cast<std::size_t>(slot * fr_blks);
                    const int col = (tile << 5) + lc;
                    auto ld = [&](int bk, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 2560u + static_cast<std::uint32_t>(col);
                        wv = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u));
                        const std::uint32_t s32 = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                        sv = (lin & 1u) ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                    };
                    float raw = 0.0f;
                    auto cs = [&](int bk, const uint4 &wv, std::uint16_t sv, float &dst) __attribute__((always_inline)) {
                        const int4 lo = rt_aqi[bk << 1];
                        const int4 hi = rt_aqi[(bk << 1) | 1];
                        const int a0 = hp ? hi.x : lo.x, a1 = hp ? hi.y : lo.y;
                        const int a2 = hp ? hi.z : lo.z, a3 = hp ? hi.w : lo.w;
                        int d = rocm_integer_contract::signedDot4(a0, static_cast<int>(wv.x), 0);
                        d = rocm_integer_contract::signedDot4(a1, static_cast<int>(wv.y), d);
                        d = rocm_integer_contract::signedDot4(a2, static_cast<int>(wv.z), d);
                        d = rocm_integer_contract::signedDot4(a3, static_cast<int>(wv.w), d);
                        const int dm = pairSumXor1Prefix(d);
                        if (hp == 0)
                        {
                            dst = device_fp32_contract::add(
                                dst, device_native_quantised_contract::singleScaleBlock(
                                         dm, __half2float(__ushort_as_half(sv)), rt_ameta[bk].x));
                        }
                    };
                    if (__builtin_expect(fr_blks == 5 && rt_dn_bpp == 1, 1))
                    {
                        uint4 w0{}, w1{}, w2{};
                        std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                        ld(0, w0, s0); ld(1, w1, s1); ld(2, w2, s2);
                        cs(0, w0, s0, raw); ld(3, w0, s0);
                        cs(1, w1, s1, raw); ld(4, w1, s1);
                        cs(2, w2, s2, raw); cs(3, w0, s0, raw); cs(4, w1, s1, raw);
                    }
                    else
                    {
#pragma unroll 1
                        for (int pi = 0; pi < rt_dn_parts; ++pi)
                        {
                            const int b0 = pi * rt_dn_bpp;
                            const int b1 = (b0 + rt_dn_bpp < fr_blks) ? (b0 + rt_dn_bpp) : fr_blks;
                            float part = 0.0f;
                            for (int bk = b0; bk < b1; ++bk)
                            {
                                uint4 wv{}; std::uint16_t sv = 0u;
                                ld(bk, wv, sv);
                                cs(bk, wv, sv, part);
                            }
                            if (hp == 0)
                                raw = device_fp32_contract::add(raw, part);
                        }
                    }
                    if (hp == 0)
                    {
                        inv.route_partials[static_cast<std::size_t>(slot) * 2560u + static_cast<std::size_t>(col)] =
                            rocm_native_quantised_weight_route_rn(wt, raw);
                    }
                }
            };

            if (__builtin_expect(fs_blks == 20 && fs_dn_bpp == 2 && fs_dn_parts == 10, 1))
            {
                if (bid < 40)
                {
                    auto *lds_sh = reinterpret_cast<float *>(lds_raw); // [2][10][32] = 2,560 B
                    if (wave < 10)
                    {
                        const int tloc = __builtin_amdgcn_readfirstlane(wave >= 5 ? 1 : 0);
                        const int kc = __builtin_amdgcn_readfirstlane(wave - tloc * 5); // 0..4
                        const int col = ((bid * 2 + tloc) << 5) + lc;
                        const auto up_d = fast_cb::hoistUniformPlanes(inv.shared_down.quantised, 2560u);
                        const auto r_wp = fast_cb::makeSlcBufferRsrc(up_d.payload);
                        const auto r_ws = fast_cb::makeSlcBufferRsrc(up_d.scales);
                        const auto *sh_aqi = reinterpret_cast<const int4 *>(fast_cb::uniformPtr(sc.sharedQ8()));
                        const float2 *sh_ameta = fast_cb::uniformPtr(sc.sharedMeta());
                        auto ld = [&](int bk, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                            const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 2560u + static_cast<std::uint32_t>(col);
                            wv = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u));
                            const std::uint32_t s32 = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                            sv = (lin & 1u) ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        };
                        auto cs = [&](int bk, const uint4 &wv, std::uint16_t sv, float &dst) __attribute__((always_inline)) {
                            const int4 lo = sh_aqi[bk << 1];
                            const int4 hi = sh_aqi[(bk << 1) | 1];
                            const int a0 = hp ? hi.x : lo.x, a1 = hp ? hi.y : lo.y;
                            const int a2 = hp ? hi.z : lo.z, a3 = hp ? hi.w : lo.w;
                            int d = rocm_integer_contract::signedDot4(a0, static_cast<int>(wv.x), 0);
                            d = rocm_integer_contract::signedDot4(a1, static_cast<int>(wv.y), d);
                            d = rocm_integer_contract::signedDot4(a2, static_cast<int>(wv.z), d);
                            d = rocm_integer_contract::signedDot4(a3, static_cast<int>(wv.w), d);
                            const int dm = pairSumXor1Prefix(d);
                            if (hp == 0)
                            {
                                dst = device_fp32_contract::add(
                                    dst, device_native_quantised_contract::singleScaleBlock(
                                             dm, __half2float(__ushort_as_half(sv)), sh_ameta[bk].x));
                            }
                        };
                        const int b0 = kc * 4;
                        uint4 w0{}, w1{}, w2{}, w3{};
                        std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
                        ld(b0 + 0, w0, s0); ld(b0 + 1, w1, s1); ld(b0 + 2, w2, s2); ld(b0 + 3, w3, s3);
                        float p0 = 0.0f, p1 = 0.0f;
                        cs(b0 + 0, w0, s0, p0); cs(b0 + 1, w1, s1, p0);
                        cs(b0 + 2, w2, s2, p1); cs(b0 + 3, w3, s3, p1);
                        if (hp == 0)
                        {
                            lds_sh[(tloc * 10 + kc * 2 + 0) * 32 + lc] = p0;
                            lds_sh[(tloc * 10 + kc * 2 + 1) * 32 + lc] = p1;
                        }
                    }
                    else
                    {
                        runRoutedDownTile(bid * 6 + (wave - 10)); // tiles 0..239 overlapped with SharedDown!
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < 64)
                    {
                        const int tloc = tid >> 5;
                        const int c32 = tid & 31;
                        const float *fp = lds_sh + tloc * 320 + c32;
                        float raw = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 10; ++pi)
                            raw = device_fp32_contract::add(raw, fp[pi * 32]);
                        const int col = ((bid * 2 + tloc) << 5) + c32;
                        sc.sharedRaw()[col] = rocm_native_quantised_accumulate_rn(
                            0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                    }
                    if (wave < 6)
                        runRoutedDownTile(240 + bid * 6 + wave); // tiles 240..479
                }
                else
                {
                    runRoutedDownTile(480 + (bid - 40) * 16 + wave); // tiles 480..799
                }
            }
            else
            {
                const int w_gid = __builtin_amdgcn_readfirstlane(wave * kGrid + bid);
                if (w_gid < 80)
                {
                    const int col = (w_gid << 5) + lc;
                    const auto up_d = fast_cb::hoistUniformPlanes(inv.shared_down.quantised, 2560u);
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up_d.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up_d.scales);
                    const auto *sh_aqi = reinterpret_cast<const int4 *>(fast_cb::uniformPtr(sc.sharedQ8()));
                    const float2 *sh_ameta = fast_cb::uniformPtr(sc.sharedMeta());
                    float raw = 0.0f;
#pragma unroll 1
                    for (int pi = 0; pi < fs_dn_parts; ++pi)
                    {
                        const int b0 = pi * fs_dn_bpp;
                        const int b1 = (b0 + fs_dn_bpp < fs_blks) ? (b0 + fs_dn_bpp) : fs_blks;
                        float part = 0.0f;
                        for (int bk = b0; bk < b1; ++bk)
                        {
                            const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 2560u + static_cast<std::uint32_t>(col);
                            const uint4 wv = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u));
                            const std::uint32_t s32 = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                            const std::uint16_t sv = (lin & 1u) ? static_cast<std::uint16_t>(s32 >> 16u)
                                                                : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                            const int4 lo = sh_aqi[bk << 1];
                            const int4 hi = sh_aqi[(bk << 1) | 1];
                            const int a0 = hp ? hi.x : lo.x, a1 = hp ? hi.y : lo.y;
                            const int a2 = hp ? hi.z : lo.z, a3 = hp ? hi.w : lo.w;
                            int d = rocm_integer_contract::signedDot4(a0, static_cast<int>(wv.x), 0);
                            d = rocm_integer_contract::signedDot4(a1, static_cast<int>(wv.y), d);
                            d = rocm_integer_contract::signedDot4(a2, static_cast<int>(wv.z), d);
                            d = rocm_integer_contract::signedDot4(a3, static_cast<int>(wv.w), d);
                            const int dm = pairSumXor1Prefix(d);
                            if (hp == 0)
                            {
                                part = device_fp32_contract::add(
                                    part, device_native_quantised_contract::singleScaleBlock(
                                              dm, __half2float(__ushort_as_half(sv)), sh_ameta[bk].x));
                            }
                        }
                        if (hp == 0)
                            raw = device_fp32_contract::add(raw, part);
                    }
                    if (hp == 0)
                    {
                        sc.sharedRaw()[col] = rocm_native_quantised_accumulate_rn(
                            0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                    }
                }
                else if (w_gid < 880)
                {
                    runRoutedDownTile(w_gid - 80);
                }
            }
            gridBarrier1024<true>(sc.hc.bar, kGrid, bp, true);
        }

        // =====================================================================
        // Phase 7: Ascending RouteFold + SharedGateCombine (CTAs 0..39 wave 0) || shard check (waves 4..7).
        // =====================================================================
        if (wave >= 4 && wave < 8)
        {
            const auto *g_mask_all = fast_cb::uniformPtr(reinterpret_cast<const std::uint32_t *>(sc.routerLogits()));
            const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
            const int participant_id = __builtin_amdgcn_readfirstlane(
                static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));
            const std::uint8_t *local_mask_ptr = fast_cb::uniformPtr(bank.local_compute_mask);
            const int eid = bid + (((wave - 4) << 6) | lane) * kGrid;
            if (eid < E)
            {
                const std::uint32_t mw = g_mask_all[eid >> 5];
                if ((mw >> (eid & 31)) & 1u)
                {
                    MoEIntermediateShardRowSelection sel{};
                    [[clang::always_inline]] sel = selectMoEIntermediateShardRow(binding, bank, eid, participant_id);
                    const bool expect_loc = (local_mask_ptr[eid] != 0u);
                    if (sel.disposition == MoEIntermediateShardRowDisposition::Invalid ||
                        (sel.disposition == MoEIntermediateShardRowDisposition::Local) != expect_loc)
                        __builtin_trap();
                }
            }
        }
        else if (wave == 0 && bid < 40)
        {
            const int col = bid * 64 + lane;
            const std::uint8_t *slot_loc = fast_cb::uniformPtr(sc.slotIsLocal());
            const float sh_raw_v = __uint_as_float(fast_cb::loadG32<false>(fast_cb::uniformPtr(sc.sharedRaw()) + col));
            const float sh_gate_v = __uint_as_float(__builtin_amdgcn_readfirstlane(
                __float_as_uint(fast_cb::uniformPtr(sc.sharedGateVals())[0])));
            std::uint32_t loc_mask = 0u;
#pragma unroll
            for (int route = 0; route < kTopK; ++route)
            {
                if (__builtin_amdgcn_readfirstlane(slot_loc[route]) != 0u)
                    loc_mask |= (1u << static_cast<unsigned>(route));
            }
            const float *rp_base = inv.route_partials + static_cast<std::size_t>(col);
            auto loadRoute = [&](int rt_i) __attribute__((always_inline)) -> float {
                return ((loc_mask >> static_cast<unsigned>(rt_i)) & 1u)
                    ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(rt_i) * 2560u))
                    : 0.0f;
            };
            float routed = 0.0f;
            {
                float c0 = loadRoute(0), c1 = loadRoute(1), c2 = loadRoute(2), c3 = loadRoute(3);
                asm volatile("" : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3));
                routed = rocm_native_quantised_accumulate_rn(routed, c0);
                routed = rocm_native_quantised_accumulate_rn(routed, c1);
                routed = rocm_native_quantised_accumulate_rn(routed, c2);
                routed = rocm_native_quantised_accumulate_rn(routed, c3);
            }
            {
                float c4 = loadRoute(4), c5 = loadRoute(5), c6 = loadRoute(6), c7 = loadRoute(7);
                asm volatile("" : "+v"(c4), "+v"(c5), "+v"(c6), "+v"(c7));
                routed = rocm_native_quantised_accumulate_rn(routed, c4);
                routed = rocm_native_quantised_accumulate_rn(routed, c5);
                routed = rocm_native_quantised_accumulate_rn(routed, c6);
                routed = rocm_native_quantised_accumulate_rn(routed, c7);
            }
            {
                float c8 = loadRoute(8), c9 = loadRoute(9);
                asm volatile("" : "+v"(c8), "+v"(c9));
                routed = rocm_native_quantised_accumulate_rn(routed, c8);
                routed = rocm_native_quantised_accumulate_rn(routed, c9);
            }
            const float sh_gated = device_fp32_contract::multiply(sh_gate_v, sh_raw_v);
            if (inv.routed_out) inv.routed_out[col] = routed;
            if (inv.shared_output) inv.shared_output[col] = sh_gated;
            inv.combined_out[col] = device_fp32_contract::add(routed, sh_gated);
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
