/** @file ROCmGroupedVerifierHCFFNShardQ45b.hip — Q5_1/Q8_0 gate/up + Q5_1/Q8_0/Q6_K down fast shard + TP=4 blk.48 M=1 Q8_0 megakernel. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Q8.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmInlinePeerPushP4Small.cuh"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    __device__ __forceinline__ uint4 hcffnLoadBufL1D4Soff(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t voff, std::uint32_t soff) noexcept
    {
        using i32x4 = int __attribute__((ext_vector_type(4)));
        const i32x4 v = __builtin_amdgcn_raw_buffer_load_b128(
            rsrc, static_cast<int>(voff), static_cast<int>(soff), 0);
        return make_uint4(static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]),
                          static_cast<std::uint32_t>(v[2]), static_cast<std::uint32_t>(v[3]));
    }

    __device__ __forceinline__ std::uint32_t hcffnLoadBufL1D32Soff(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t voff, std::uint32_t soff) noexcept
    {
        return static_cast<std::uint32_t>(__builtin_amdgcn_raw_buffer_load_b32(
            rsrc, static_cast<int>(voff), static_cast<int>(soff), 0));
    }
#endif
    /**
     * @brief 100%-byte-balanced M=1 TP=4 (`Fr=Fs=160`, `FP16`/`FP32` router, `Q8_0` weights) persistent cooperative HC+FFN+MoE megakernel.
     *
     * Specializes the predictor `blk.48` `4xMI50` TP=4 decode hop (`row_capacity == 1`, `H = 2560`, `R = 320`, `E = 512`, `topK = 10`,
     * `Fr = Fs = 160`, `Q8_0` HC/Shared/Routed/Injection, `FP16` or `FP32` router, `routed/shared_down_k_partitions in {1, >=5}`):
     *   - Phase 1+2 (ZERO Bar 1): In-CTA single-branch `BranchRMSNorm` + 15-wave `Pipe=3` `HC_Down` + deferred `trunk_out` flush.
     *   - Phase 3: `2x8` batched fold + 16-wave `2-lane/col` `TwoTermQ8` `HC_Up` + `ResidualRead`.
     *   - Phase 4a: 100%-byte-balanced (`55..62 KB/CU` `FP16` or `~102 KB/CU` `FP32` across all 60 CUs) Router || SharedGU (`bid 0..19`)
     *               || Q8_0 Injection (`bid 20..23`) || SharedGateScalar (`bid 24`).
     *   - Phase 5a: 1-wave zero-barrier exact 512-expert Top-K into LDS || overlapped waves 4..6 SharedGU SwiGLU+Q8 (`0.00 us`).
     *   - Phase 5b: 60-CTA `1-lane/col` (`54` cols/wave, ZERO `pairSumXor1Prefix`, 16 K-waves x 5 blks `Pipe=2`) RoutedGU.
     *   - Phase 6: 50-block 1-burst preloaded Routed SwiGLU+Q8 (Shared already quantized in Phase 5a).
     *   - Phase 7: Zero-barrier 11-wave `Pipe=3` 1-expert/wave Routed+Shared Down + exact ascending `lds_out` fold
     *              || overlapped `selectMoEIntermediateShardRow` validation on free `wave 11` (`0.00 us`).
     */
    template <bool RouterFP16>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCFFNM1TP4RouterQ8Kernel(GroupedVerifierHCFFNInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int E = 512;
        constexpr int kTopK = 10;
        constexpr int kGrid = 60;
        constexpr int Fr = 160;
        constexpr int Fs = 160;
        // [0..17536): phase-local workspace (FP16 router: [0..5248) bank-free kPartStride=41 lds_xh2
        //             + [5248..17536) up to 12w*1KB swizzled lds_w / [14464..15744) lds_aux)
        // [17536..20096): persistent lds_mq8 (2,560 B)
        // [20096..20416): persistent lds_msc (320 B)
        // [20416..20544): persistent lds_eid[10], lds_wt[10], lds_loc[10]
        // [20544..20736): persistent lds_sh_q8[160 B] + lds_sh_sc[20 B] (overlapped with Phase 5a Top-K!)
        __shared__ alignas(64) std::uint8_t lds_raw[20736];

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
        // Phase 1+2 (ZERO Bar 1!): In-CTA single-branch BranchRMSNorm -> 15w Pipe=3 HC_Down
        // =====================================================================
        const int norm_br = __builtin_amdgcn_readfirstlane(bid / 15);
        const bool is_br_owner = (bid == norm_br * 15);
        const std::size_t norm_base = static_cast<std::size_t>(norm_br) * 2560u;
        float4 def_p4{};
        {
            constexpr int kDownStride = 87;
            const int br = norm_br;
            auto *lds_q8_u32 = reinterpret_cast<unsigned *>(lds_raw);
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            float *lds_sc = reinterpret_cast<float *>(lds_raw + 2560u);
            float *lds_red = reinterpret_cast<float *>(lds_raw + 2880u);
            float *lds_vals = reinterpret_cast<float *>(lds_raw + 4096u);
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);

            float4 my_g4{};
            if (tid < 640)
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
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_red[0], 2560, inv.hc.hc_eps);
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

            float *lds_terms = reinterpret_cast<float *>(lds_raw + 2880u);
            const int pc0 = __builtin_amdgcn_readfirstlane(((bid * 2560) / kGrid) << 1);
            const int pc1 = __builtin_amdgcn_readfirstlane((((bid + 1) * 2560) / kGrid) << 1);
            const int pc_cnt = pc1 - pc0;
            const int wg = __builtin_amdgcn_readfirstlane(wave / 3);
            const int wc = __builtin_amdgcn_readfirstlane(wave - wg * 3);
            const int lc2 = lane >> 1;
            const int hp2 = lane & 1;
            const int pc_loc = wc * 30 + lc2;
            if (wave < 15 && lc2 < 30 && pc_loc < pc_cnt)
            {
                const int pc = pc0 + pc_loc;
                const int part = pc / 320;
                const int col = pc - part * 320;
                const int b_off = (part - (br << 2)) * 20 + (wg << 2);
                const int g_blk0 = part * 20 + (wg << 2);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.scales));
                const bool odd = (col & 1) != 0;
                auto ld = [&](int j, uint4 &wv, std::uint32_t &s32) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(g_blk0 + j) * 320u + static_cast<std::uint32_t>(col);
                    wv = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp2) << 4u));
                    s32 = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                };
                float acc = 0.0f;
                auto cs = [&](int j, const uint4 &wv, std::uint32_t s32) __attribute__((always_inline)) {
                    const int4 av = lds_q8_i4[((b_off + j) << 1) | hp2];
                    int d = rocm_integer_contract::signedDot4(av.x, static_cast<int>(wv.x), 0);
                    d = rocm_integer_contract::signedDot4(av.y, static_cast<int>(wv.y), d);
                    d = rocm_integer_contract::signedDot4(av.z, static_cast<int>(wv.z), d);
                    d = rocm_integer_contract::signedDot4(av.w, static_cast<int>(wv.w), d);
                    const int dm = pairSumXor1Prefix(d);
                    if (hp2 == 0)
                    {
                        const std::uint16_t sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        const float term = device_native_quantised_contract::singleScaleBlock(
                            dm, __half2float(__ushort_as_half(sv)), lds_sc[b_off + j]);
                        if (wg == 0)
                            acc = device_fp32_contract::add(acc, term);
                        else
                            lds_terms[((wg << 2) + j - 3) * kDownStride + pc_loc] = term;
                    }
                };
                uint4 wA{}, wB{}, wC{};
                std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, wA, sA); ld(1, wB, sB); ld(2, wC, sC);
                cs(0, wA, sA); ld(3, wA, sA);
                cs(1, wB, sB); cs(2, wC, sC); cs(3, wA, sA);
                if (wg == 0 && hp2 == 0)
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
        // Phase 3: 2x8 batched fold + 16w 2-lane/col TwoTermQ8 HC_Up + Read
        // =====================================================================
        {
            auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);
            auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 320u);
            const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 320u);
            float *lds_ps = reinterpret_cast<float *>(lds_raw + 640u);
            float *lds_rs = reinterpret_cast<float *>(lds_raw + 704u);
            float *lds_logits_p = reinterpret_cast<float *>(lds_raw + 768u);
            float *lds_logits_r = reinterpret_cast<float *>(lds_raw + 1472u);
            float *lds_hi_p = reinterpret_cast<float *>(lds_raw + 2176u);
            float *lds_hi_r = reinterpret_cast<float *>(lds_raw + 5696u);

            const int sg0 = tid >> 5;
            const int wl0 = tid & 31;
            if (sg0 < 10)
            {
                const int col = (sg0 << 5) | wl0;
                const float *dp = fast_cb::uniformPtr(sc.hc.hcDownPartials()) + col;
                float v0 = __uint_as_float(fast_cb::loadG32<false>(dp + 0 * 320));
                float v1 = __uint_as_float(fast_cb::loadG32<false>(dp + 1 * 320));
                float v2 = __uint_as_float(fast_cb::loadG32<false>(dp + 2 * 320));
                float v3 = __uint_as_float(fast_cb::loadG32<false>(dp + 3 * 320));
                float v4 = __uint_as_float(fast_cb::loadG32<false>(dp + 4 * 320));
                float v5 = __uint_as_float(fast_cb::loadG32<false>(dp + 5 * 320));
                float v6 = __uint_as_float(fast_cb::loadG32<false>(dp + 6 * 320));
                float v7 = __uint_as_float(fast_cb::loadG32<false>(dp + 7 * 320));
                float w0 = __uint_as_float(fast_cb::loadG32<false>(dp + 8 * 320));
                float w1 = __uint_as_float(fast_cb::loadG32<false>(dp + 9 * 320));
                float w2 = __uint_as_float(fast_cb::loadG32<false>(dp + 10 * 320));
                float w3 = __uint_as_float(fast_cb::loadG32<false>(dp + 11 * 320));
                float w4 = __uint_as_float(fast_cb::loadG32<false>(dp + 12 * 320));
                float w5 = __uint_as_float(fast_cb::loadG32<false>(dp + 13 * 320));
                float w6 = __uint_as_float(fast_cb::loadG32<false>(dp + 14 * 320));
                float w7 = __uint_as_float(fast_cb::loadG32<false>(dp + 15 * 320));
                float raw = 0.0f;
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                raw = device_fp32_contract::add(raw, v0); raw = device_fp32_contract::add(raw, v1);
                raw = device_fp32_contract::add(raw, v2); raw = device_fp32_contract::add(raw, v3);
                raw = device_fp32_contract::add(raw, v4); raw = device_fp32_contract::add(raw, v5);
                raw = device_fp32_contract::add(raw, v6); raw = device_fp32_contract::add(raw, v7);
                asm volatile("" : "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3), "+v"(w4), "+v"(w5), "+v"(w6), "+v"(w7));
                raw = device_fp32_contract::add(raw, w0); raw = device_fp32_contract::add(raw, w1);
                raw = device_fp32_contract::add(raw, w2); raw = device_fp32_contract::add(raw, w3);
                raw = device_fp32_contract::add(raw, w4); raw = device_fp32_contract::add(raw, w5);
                raw = device_fp32_contract::add(raw, w6); raw = device_fp32_contract::add(raw, w7);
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

            const int ch0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / kGrid) << 1);
            const int ch1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / kGrid) << 1);
            const int n_ch = ch1 - ch0;
            const int lc2 = lane >> 1;
            const int hp2 = lane & 1;
            const int wp = __builtin_amdgcn_readfirstlane(wave >> 1);
            const int kg = __builtin_amdgcn_readfirstlane(wave & 1);
            const int br = __builtin_amdgcn_readfirstlane(wp >> 1);
            const int cw = __builtin_amdgcn_readfirstlane(wp & 1);
            const int ch_loc = cw * 22 + lc2;
            if (lc2 < 22 && ch_loc < n_ch)
            {
                const std::uint32_t col_u = static_cast<std::uint32_t>(br * H + ch0 + ch_loc);
                const std::uint32_t pv0 = (col_u << 5u) | (static_cast<std::uint32_t>(hp2) << 4u);
                const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                const bool odd = (col_u & 1u) != 0u;
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.scales));
                const int b0 = kg * 5;
                auto ld = [&](int j, uint4 &wv, std::uint32_t &s32) __attribute__((always_inline)) {
                    const std::uint32_t bku = static_cast<std::uint32_t>(b0 + j);
                    wv = fast_cb::loadBufSlc4(r_wp, pv0, bku * (10240u << 5u));
                    s32 = fast_cb::loadBufSlc32(r_ws, sv0 + bku * (10240u << 1u));
                };
                float sp = 0.0f, sr = 0.0f;
                auto cs = [&](int j, const uint4 &wv, std::uint32_t s32) __attribute__((always_inline)) {
                    const int bk = b0 + j;
                    const int4 pa = lds_p_i4[(bk << 1) | hp2];
                    int dp = rocm_integer_contract::signedDot4(pa.x, static_cast<int>(wv.x), 0);
                    dp = rocm_integer_contract::signedDot4(pa.y, static_cast<int>(wv.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa.z, static_cast<int>(wv.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa.w, static_cast<int>(wv.w), dp);
                    const int4 ra = lds_r_i4[(bk << 1) | hp2];
                    int dq = rocm_integer_contract::signedDot4(ra.x, static_cast<int>(wv.x), 0);
                    dq = rocm_integer_contract::signedDot4(ra.y, static_cast<int>(wv.y), dq);
                    dq = rocm_integer_contract::signedDot4(ra.z, static_cast<int>(wv.z), dq);
                    dq = rocm_integer_contract::signedDot4(ra.w, static_cast<int>(wv.w), dq);
                    const int dpm = pairSumXor1Prefix(dp);
                    const int dqm = pairSumXor1Prefix(dq);
                    if (hp2 == 0)
                    {
                        const std::uint16_t sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        const float wsf = __half2float(__ushort_as_half(sv));
                        const float tp = device_native_quantised_contract::singleScaleBlock(dpm, wsf, lds_ps[bk]);
                        const float tr = device_native_quantised_contract::singleScaleBlock(dqm, wsf, lds_rs[bk]);
                        if (kg == 0) { sp = device_fp32_contract::add(sp, tp); sr = device_fp32_contract::add(sr, tr); }
                        else { const int idx = j * 176 + br * 44 + ch_loc; lds_hi_p[idx] = tp; lds_hi_r[idx] = tr; }
                    }
                };
                uint4 wA{}, wB{}, wC{};
                std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, wA, sA); ld(1, wB, sB); ld(2, wC, sC);
                cs(0, wA, sA); ld(3, wA, sA);
                cs(1, wB, sB); ld(4, wB, sB);
                cs(2, wC, sC); cs(3, wA, sA); cs(4, wB, sB);
                if (kg == 0 && hp2 == 0)
                {
                    lds_logits_p[br * 44 + ch_loc] = sp;
                    lds_logits_r[br * 44 + ch_loc] = sr;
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
                auto fold_lg = [&](int br_i) __attribute__((always_inline)) -> float {
                    const int idx = br_i * 44 + tid;
                    float sp = lds_logits_p[idx], sr = lds_logits_r[idx];
                    sp = device_fp32_contract::add(sp, lds_hi_p[0 * 176 + idx]);
                    sp = device_fp32_contract::add(sp, lds_hi_p[1 * 176 + idx]);
                    sp = device_fp32_contract::add(sp, lds_hi_p[2 * 176 + idx]);
                    sp = device_fp32_contract::add(sp, lds_hi_p[3 * 176 + idx]);
                    sp = device_fp32_contract::add(sp, lds_hi_p[4 * 176 + idx]);
                    sr = device_fp32_contract::add(sr, lds_hi_r[0 * 176 + idx]);
                    sr = device_fp32_contract::add(sr, lds_hi_r[1 * 176 + idx]);
                    sr = device_fp32_contract::add(sr, lds_hi_r[2 * 176 + idx]);
                    sr = device_fp32_contract::add(sr, lds_hi_r[3 * 176 + idx]);
                    sr = device_fp32_contract::add(sr, lds_hi_r[4 * 176 + idx]);
                    return device_fp32_contract::add(sp, sr);
                };
                const float l0 = fold_lg(0), l1 = fold_lg(1), l2 = fold_lg(2), l3 = fold_lg(3);
                if (inv.hc.read_logits_out != nullptr)
                {
                    inv.hc.read_logits_out[0 * 2560 + ch] = l0;
                    inv.hc.read_logits_out[1 * 2560 + ch] = l1;
                    inv.hc.read_logits_out[2 * 2560 + ch] = l2;
                    inv.hc.read_logits_out[3 * 2560 + ch] = l3;
                }
                asm volatile("" : "+v"(n0), "+v"(n1), "+v"(n2), "+v"(n3));
                float m = 0.0f;
                m = appendReadBranch0ULP(m, l0, n0);
                m = appendReadBranch0ULP(m, l1, n1);
                m = appendReadBranch0ULP(m, l2, n2);
                m = appendReadBranch0ULP(m, l3, n3);
                inv.hc.mixed_out[ch] = m * 0.25f;
            }
            gridBarrier1024<false>(sc.hc.bar, kGrid, bp, true);
        }

        // =====================================================================
        // Phase 4a: 100%-byte-balanced Router || SharedGU (bid 0..19)
        //           || Q8_0/FP32 Injection (bid 20..23) || SharedGateScalar (bid 24)
        // =====================================================================
        auto *lds_mq8_u32 = reinterpret_cast<unsigned *>(lds_raw + 17536u);
        const auto *lds_mq8_i4 = reinterpret_cast<const int4 *>(lds_raw + 17536u);
        float *lds_msc = reinterpret_cast<float *>(lds_raw + 20096u);
        {
            constexpr int kPartStride = 41;
            const float *mixed_base = fast_cb::uniformPtr(inv.hc.mixed_out);
            const auto *x_src4 = reinterpret_cast<const uint4 *>(mixed_base);
            auto *lds_x4 = reinterpret_cast<float4 *>(lds_raw);
            auto *lds_xh2_u2 = reinterpret_cast<uint2 *>(lds_raw);
            const auto *lds_xh2 = reinterpret_cast<const uint4 *>(lds_raw);
            float *lds_aux = reinterpret_cast<float *>(lds_raw + (RouterFP16 ? 14464u : 10240u));

            if (tid < 640)
            {
                const uint4 xv = fast_cb::loadG4<false>(x_src4 + tid);
                const float4 x4 = make_float4(__uint_as_float(xv.x), __uint_as_float(xv.y),
                                              __uint_as_float(xv.z), __uint_as_float(xv.w));
                if constexpr (RouterFP16)
                {
                    const unsigned rp = (static_cast<unsigned>(tid) * 3277u) >> 18u;
                    const unsigned jh2 = static_cast<unsigned>(tid) - rp * 80u;
                    lds_xh2_u2[rp * (kPartStride * 2u) + jh2] = make_uint2(
                        packHalf2BitsExact(x4.x, x4.y),
                        packHalf2BitsExact(x4.z, x4.w));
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
                const float inv_s = 1.0f / scale;
                const int q0 = rocm::decode_equivalent::quantizeQ8(x4.x, inv_s);
                const int q1 = rocm::decode_equivalent::quantizeQ8(x4.y, inv_s);
                const int q2 = rocm::decode_equivalent::quantizeQ8(x4.z, inv_s);
                const int q3 = rocm::decode_equivalent::quantizeQ8(x4.w, inv_s);
                lds_mq8_u32[tid] = (static_cast<unsigned>(q0) & 0xFFu) | ((static_cast<unsigned>(q1) & 0xFFu) << 8u) |
                                   ((static_cast<unsigned>(q2) & 0xFFu) << 16u) | ((static_cast<unsigned>(q3) & 0xFFu) << 24u);
                if ((tid & 7) == 0)
                    lds_msc[tid >> 3] = scale;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            int e0 = 0, e_cnt = 0;
            if constexpr (RouterFP16)
            {
                // 56..64 KB/CU across ALL 60 CUs; every wave owns 1 expert (0 loops, 0 extra barriers!):
                //   bid 0..23  (24 CTAs): 4 rows (waves 0..3) + SharedGU/Inj (waves 8..15) = 96 rows
                //   bid 24     ( 1 CTA ): 9 rows (waves 0..8) + SharedGateDot (waves 9..12) = 9 rows
                //   bid 25..46 (22 CTAs): 12 rows (waves 0..11) = 264 rows
                //   bid 47..59 (13 CTAs): 11 rows (waves 0..10) = 143 rows  -> 96+9+264+143 = 512 exact!
                if (bid < 24) { e0 = bid * 4; e_cnt = 4; }
                else if (bid == 24) { e0 = 96; e_cnt = 9; }
                else if (bid < 47) { e0 = 105 + (bid - 25) * 12; e_cnt = 12; }
                else { e0 = 369 + (bid - 47) * 11; e_cnt = 11; }
            }
            else
            {
                if (bid < 24) { e0 = bid * 6; e_cnt = 6; }
                else if (bid == 24) { e0 = 144; e_cnt = 9; }
                else if (bid < 51) { e0 = 153 + (bid - 25) * 10; e_cnt = 10; }
                else { e0 = 413 + (bid - 51) * 11; e_cnt = 11; }
            }
            e0 = __builtin_amdgcn_readfirstlane(e0);
            e_cnt = __builtin_amdgcn_readfirstlane(e_cnt);

            if (wave < e_cnt)
            {
                const int e = e0 + wave;
                if constexpr (RouterFP16)
                {
                    const auto *gate_base = fast_cb::uniformPtr(
                        static_cast<const std::uint32_t *>(inv.router_weights.floating_weights));
                    const auto r_wbuf = fast_cb::makeSlcBufferRsrc(gate_base + static_cast<std::size_t>(e) * 1280u);
                    const unsigned p_loc = static_cast<unsigned>(lane >> 3);
                    const unsigned r_loc = static_cast<unsigned>(lane & 7);
                    const unsigned w_swz = (p_loc << 3u) | (r_loc ^ p_loc);
                    const std::uint32_t wb = static_cast<std::uint32_t>(p_loc * 40u + r_loc) * 16u;
                    uint4 wA = fast_cb::loadBufSlc4(r_wbuf, wb + 0u);
                    uint4 wB = fast_cb::loadBufSlc4(r_wbuf, wb + 128u);
                    uint4 wC = fast_cb::loadBufSlc4(r_wbuf, wb + 256u);
                    uint4 *my_w = reinterpret_cast<uint4 *>(lds_raw + 5248u) + wave * 64;
                    float acc = 0.0f;
                    const unsigned ul = static_cast<unsigned>(lane);
                    const unsigned hb_i = ul * static_cast<unsigned>(kPartStride);
                    auto run_chunk = [&](unsigned j0, const uint4 &wc) __attribute__((always_inline)) {
                        my_w[w_swz] = wc;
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
                    run_chunk(0u, wA);
                    wA = fast_cb::loadBufSlc4(r_wbuf, wb + 384u);
                    run_chunk(8u, wB);
                    wB = fast_cb::loadBufSlc4(r_wbuf, wb + 512u);
                    run_chunk(16u, wC);
                    run_chunk(24u, wA);
                    run_chunk(32u, wB);
                    const float tot = router_native::router_fp16_reduce_kparts8(acc);
                    if (lane == 0)
                        sc.routerLogits()[e] = tot;
                }
                else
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
                    uint4 w3 = fast_cb::loadBufSlc4(r_w, voff, 3072u);
                    accF4(sum0, lane, w0);       w0 = fast_cb::loadBufSlc4(r_w, voff, 4096u);
                    accF4(sum1, 64 + lane, w1);  w1 = fast_cb::loadBufSlc4(r_w, voff, 5120u);
                    accF4(sum0, 128 + lane, w2); w2 = fast_cb::loadBufSlc4(r_w, voff, 6144u);
                    accF4(sum1, 192 + lane, w3); w3 = fast_cb::loadBufSlc4(r_w, voff, 7168u);
                    accF4(sum0, 256 + lane, w0); w0 = fast_cb::loadBufSlc4(r_w, voff, 8192u);
                    accF4(sum1, 320 + lane, w1); w1 = fast_cb::loadBufSlc4(r_w, voff, 9216u);
                    accF4(sum0, 384 + lane, w2);
                    accF4(sum1, 448 + lane, w3);
                    accF4(sum0, 512 + lane, w0);
                    accF4(sum1, 576 + lane, w1);
                    const float sr0 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum0);
                    const float sr1 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum1);
                    if (lane == 0)
                        sc.routerLogits()[e] = sr0 + sr1;
                }
            }
            else if (bid < 20 && wave >= 8)
            {
                const bool is_up = (bid >= 10);
                const int tile16 = is_up ? (bid - 10) : bid;
                const int w8 = wave - 8;
                const int lc2 = lane >> 1;
                const int hp2 = lane & 1;
                if (lc2 < 16)
                {
                    const int col = tile16 * 16 + lc2;
                    const auto up_s = fast_cb::hoistUniformPlanes(
                        is_up ? inv.shared_up.quantised : inv.shared_gate.quantised, 160u);
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up_s.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up_s.scales);
                    const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                    const std::uint32_t pv0 = (col_u << 5u) | (static_cast<std::uint32_t>(hp2) << 4u);
                    const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                    const bool odd = (col_u & 1u) != 0u;
                    auto ld = [&](int bk, uint4 &wv, std::uint32_t &s32) __attribute__((always_inline)) {
                        const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                        wv = fast_cb::loadBufSlc4(r_wp, pv0, bku * (160u << 5u));
                        s32 = fast_cb::loadBufSlc32(r_ws, sv0 + bku * (160u << 1u));
                    };
                    auto cs = [&](int bk, const uint4 &wv, std::uint32_t s32, float &acc) __attribute__((always_inline)) {
                        const int4 av = lds_mq8_i4[(bk << 1) | hp2];
                        int d = rocm_integer_contract::signedDot4(av.x, static_cast<int>(wv.x), 0);
                        d = rocm_integer_contract::signedDot4(av.y, static_cast<int>(wv.y), d);
                        d = rocm_integer_contract::signedDot4(av.z, static_cast<int>(wv.z), d);
                        d = rocm_integer_contract::signedDot4(av.w, static_cast<int>(wv.w), d);
                        const int dm = pairSumXor1Prefix(d);
                        if (hp2 == 0)
                        {
                            const std::uint16_t sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                            acc = device_fp32_contract::add(
                                acc, device_native_quantised_contract::singleScaleBlock(
                                         dm, __half2float(__ushort_as_half(sv)), lds_msc[bk]));
                        }
                    };
                    const int b0 = w8 * 10;
                    float acc0 = 0.0f, acc1 = 0.0f;
                    uint4 wA{}, wB{}, wC{};
                    std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                    ld(b0 + 0, wA, sA); ld(b0 + 1, wB, sB); ld(b0 + 2, wC, sC);
                    cs(b0 + 0, wA, sA, acc0); ld(b0 + 3, wA, sA);
                    cs(b0 + 1, wB, sB, acc0); ld(b0 + 4, wB, sB);
                    cs(b0 + 2, wC, sC, acc0); ld(b0 + 5, wC, sC);
                    cs(b0 + 3, wA, sA, acc0); ld(b0 + 6, wA, sA);
                    cs(b0 + 4, wB, sB, acc0); ld(b0 + 7, wB, sB);
                    cs(b0 + 5, wC, sC, acc1); ld(b0 + 8, wC, sC);
                    cs(b0 + 6, wA, sA, acc1); ld(b0 + 9, wA, sA);
                    cs(b0 + 7, wB, sB, acc1); cs(b0 + 8, wC, sC, acc1); cs(b0 + 9, wA, sA, acc1);
                    if (hp2 == 0)
                    {
                        lds_aux[(w8 * 2 + 0) * 16 + lc2] = acc0;
                        lds_aux[(w8 * 2 + 1) * 16 + lc2] = acc1;
                    }
                }
            }
            else if (bid >= 20 && bid < 24 && wave >= 8 &&
                     inv.hc.injection_out != nullptr)
            {
                const int col = bid - 20;
                const int w8 = wave - 8;
                if (inv.hc.injection.encoding == WeightEncoding::NativeQuantised)
                {
                    if (lane < 40)
                    {
                        const int b = w8 * 40 + lane;
                        const auto up_i = fast_cb::hoistUniformPlanes(inv.hc.injection.quantised, 4u);
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * 4u + static_cast<std::uint32_t>(col);
                        const uint4 w0 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u);
                        const uint4 w1 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u + 16u);
                        const float ws = __half2float(__ushort_as_half(
                            fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up_i.scales) + lin)));
                        const int4 a0 = fast_cb::loadActInt4(sc.hc.normQ8() + static_cast<std::size_t>(b) * 32u);
                        const int4 a1 = fast_cb::loadActInt4(sc.hc.normQ8() + static_cast<std::size_t>(b) * 32u + 16u);
                        const float as = fast_cb::uniformPtr(sc.hc.normMeta())[b].x;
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
                else if (inv.hc.injection.encoding == WeightEncoding::FP32 && w8 < 4)
                {
                    const int t256 = (w8 << 6) | lane;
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
            else if (bid == 24 && wave >= 9 && wave < 13)
            {
                const int w4 = wave - 9;
                const int t256 = (w4 << 6) | lane;
                const auto *g4 = reinterpret_cast<const float4 *>(fast_cb::uniformPtr(inv.shared_gate_inp));
                float sum = 0.0f;
                for (int i = t256; i < 640; i += 256)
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
            if (bid < 25)
            {
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (bid < 20 && tid < 16)
                {
                    const bool is_up = (bid >= 10);
                    const int tile16 = is_up ? (bid - 10) : bid;
                    float v = 0.0f;
#pragma unroll
                    for (int pi = 0; pi < 16; ++pi)
                        v = device_fp32_contract::add(v, lds_aux[pi * 16 + tid]);
                    const std::size_t off = static_cast<std::size_t>(tile16 * 16 + tid);
                    sc.sharedRaw()[(is_up ? 160u : 0u) + off] = v;
                    if (!is_up && inv.shared_gate_scratch) inv.shared_gate_scratch[off] = v;
                    if (is_up && inv.shared_up_scratch) inv.shared_up_scratch[off] = v;
                }
                else if (bid >= 20 && bid < 24 && wave == 0 && inv.hc.injection_out != nullptr)
                {
                    if (inv.hc.injection.encoding == WeightEncoding::NativeQuantised)
                    {
                        float psum = 0.0f;
                        if (lane < 16)
                        {
                            const float *bp_p = lds_aux + lane * 20;
#pragma unroll
                            for (int j = 0; j < 20; ++j)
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
                            inv.hc.injection_out[bid - 20] = tot;
                    }
                    else if (inv.hc.injection.encoding == WeightEncoding::FP32)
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
                            inv.hc.injection_out[bid - 20] = v;
                    }
                }
                else if (bid == 24 && wave == 0)
                {
                    float tot = (lane < 4) ? lds_aux[lane] : 0.0f;
                    tot = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(tot);
                    if (lane == 0)
                        sc.sharedGateVals()[0] = 1.0f / (1.0f + expf(-tot));
                }
            }
            gridBarrier1024<false>(sc.hc.bar, kGrid, bp, true);
        }

        // =====================================================================
        // Phase 5a: 1-Wave Exact 512-Expert Top-K into LDS (wave 0)
        //        || Overlapped SharedGU SwiGLU+Q8 into persistent LDS (waves 4..6, 0.00 us!)
        // =====================================================================
        auto *lds_eid = reinterpret_cast<int *>(lds_raw + 20416u);
        auto *lds_wt = reinterpret_cast<float *>(lds_raw + 20464u);
        auto *lds_loc = reinterpret_cast<std::uint8_t *>(lds_raw + 20512u);
        auto *lds_sh_q8 = reinterpret_cast<std::int8_t *>(lds_raw + 20544u);
        auto *lds_sh_sc = reinterpret_cast<float *>(lds_raw + 20704u);
        {
            if (wave == 0)
            {
                auto *lds_ck = reinterpret_cast<unsigned *>(lds_raw + 64u);
                auto *lds_cid = reinterpret_cast<unsigned *>(lds_raw + 320u);
                const float *row_logits = sc.routerLogits();
                float v[8];
                float m = -FLT_MAX;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    v[i] = __uint_as_float(fast_cb::loadG32<false>(row_logits + i * 64 + lane));
                    m = fmaxf(m, v[i]);
                }
                float r_mx = m;
                asm volatile(
                    "s_nop 1\n\t"
                    "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                    "s_nop 1\n\t"
                    "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
                    "s_nop 1\n\t"
                    "v_max_f32_dpp %0, %0, %0 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
                    "s_nop 1\n\t"
                    "v_max_f32_dpp %0, %0, %0 row_shl:8 row_mask:0xf bank_mask:0x1"
                    : "+v"(r_mx));
                const float max_val = fmaxf(
                    fmaxf(__uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(r_mx), 0)),
                          __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(r_mx), 16))),
                    fmaxf(__uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(r_mx), 32)),
                          __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(r_mx), 48))));
                float e[8];
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    e[i] = expf(v[i] - max_val);
                const float s0 = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32((0.0f + e[0]) + e[4]), 0);
                const float s1 = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32((0.0f + e[1]) + e[5]), 0);
                const float s2 = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32((0.0f + e[2]) + e[6]), 0);
                const float s3 = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32((0.0f + e[3]) + e[7]), 0);
                const float s_in = (lane == 0) ? s0 : ((lane == 1) ? s1 : ((lane == 2) ? s2 : ((lane == 3) ? s3 : 0.0f)));
                const float sum = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32(s_in), 0);
                const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

                unsigned k[8];
                bool any_nan = false;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const float pi = e[i] * inv_sum;
                    any_nan = any_nan || (pi != pi);
                    k[i] = router_native::orderedRouteKey32(pi);
                }
                if (__builtin_expect(__ballot(any_nan) != 0ull, 0))
                    __builtin_trap();

                const unsigned kT0 = router_native::orderedRouteKey32(0.02f);
                const unsigned kT1 = router_native::orderedRouteKey32(0.01f);
                const unsigned kT2 = router_native::orderedRouteKey32(0.005f);
                const unsigned kT3 = router_native::orderedRouteKey32(0.002f);
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    c0 += __popcll(__ballot(k[i] >= kT0));
                    c1 += __popcll(__ballot(k[i] >= kT1));
                    c2 += __popcll(__ballot(k[i] >= kT2));
                    c3 += __popcll(__ballot(k[i] >= kT3));
                }
                unsigned chosen_T = 0u;
                int cnt = 0;
                if (c0 >= kTopK && c0 <= 64) { chosen_T = kT0; cnt = c0; }
                else if (c1 >= kTopK && c1 <= 64) { chosen_T = kT1; cnt = c1; }
                else if (c2 >= kTopK && c2 <= 64) { chosen_T = kT2; cnt = c2; }
                else if (c3 >= kTopK && c3 <= 64) { chosen_T = kT3; cnt = c3; }

                int my_eid = 0;
                float my_wt = 0.0f;
                float sel_sum = 0.0f;
                if (__builtin_expect(chosen_T != 0u, 1))
                {
                    unsigned off = 0u;
                    const unsigned long long low_mask = (1ull << static_cast<unsigned>(lane)) - 1ull;
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        const unsigned long long bm = __ballot(k[i] >= chosen_T);
                        if (bm)
                        {
                            if (k[i] >= chosen_T)
                            {
                                const unsigned pos = off + static_cast<unsigned>(__popcll(bm & low_mask));
                                lds_ck[pos] = k[i];
                                lds_cid[pos] = (static_cast<unsigned>(i) << 6u) | static_cast<unsigned>(lane);
                            }
                            off += static_cast<unsigned>(__popcll(bm));
                        }
                    }
                    __builtin_amdgcn_wave_barrier();
                    unsigned ck = (lane < cnt) ? lds_ck[lane] : 0u;
                    unsigned cid = (lane < cnt) ? lds_cid[lane] : 1024u;
#pragma unroll 1
                    for (int slot = 0; slot < kTopK; ++slot)
                    {
                        const unsigned best_k = waveMaxU32Fast(ck);
                        const unsigned long long hit_mask = __ballot(ck == best_k);
                        unsigned win_eid;
                        if (__builtin_expect((hit_mask & (hit_mask - 1ull)) == 0ull, 1))
                        {
                            const unsigned wl0 = static_cast<unsigned>(__ffsll(static_cast<long long>(hit_mask)) - 1);
                            win_eid = static_cast<unsigned>(
                                __builtin_amdgcn_readlane(static_cast<int>(cid), static_cast<int>(wl0)));
                        }
                        else
                        {
                            const unsigned cand_eid = (ck == best_k) ? cid : 1024u;
                            win_eid = ~waveMaxU32Fast(~cand_eid);
                        }
                        if (cid == win_eid)
                            ck = 0u;
                        const float win_val = router_native::orderedRouteKey32ToFloat(best_k);
                        if (lane == slot)
                        {
                            my_eid = static_cast<int>(win_eid);
                            my_wt = win_val;
                        }
                        sel_sum += win_val;
                    }
                }
                else
                {
                    unsigned bk = k[0], bi = 0u;
#pragma unroll
                    for (int i = 1; i < 8; ++i)
                        if (k[i] > bk) { bk = k[i]; bi = static_cast<unsigned>(i); }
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
                            for (int i = 0; i < 8; ++i)
                                if (win_i == i) k[i] = 0u;
                            unsigned nbk = k[0], nbi = 0u;
#pragma unroll
                            for (int i = 1; i < 8; ++i)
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
            else if (wave >= 4 && wave < 7)
            {
                // Overlapped SharedGU SwiGLU+Q8 (5 blocks = 160 elems) on 5 sub-warps!
                const int sub = (wave - 4) * 2 + (lane >> 5);
                const int wl = lane & 31;
                if (sub < 5)
                {
                    const int idx = (sub << 5) | wl;
                    const float gv = __uint_as_float(fast_cb::loadG32<false>(sc.sharedRaw() + idx));
                    const float uv = __uint_as_float(fast_cb::loadG32<false>(sc.sharedRaw() + 160 + idx));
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
                        lds_sh_sc[sub] = d;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // =====================================================================
        // Phase 5b: Wave-Uniform 64/64-Lane Fused RoutedGU + In-Register SwiGLU+Q8 (bid 0..49)
        //        || Overlapped SharedDown (bid 50..59, 0.00 us critical path!)
        //        || Overlapped selectMoEIntermediateShardRow validation (bid 50, wave 4, 0.00 us!)
        // Reuse dead hcDownPartials() (20,480 B) for:
        //   [0..1600):     rt_q8_g   (50 * 32 int8)
        //   [1600..1800):  rt_sc_g   (50 floats)
        //   [2048..12288): sh_down_g (2560 floats)
        // =====================================================================
        auto *rt_q8_g = reinterpret_cast<std::int8_t *>(sc.hc.hcDownPartials());
        auto *rt_sc_g = reinterpret_cast<float *>(reinterpret_cast<std::uint8_t *>(sc.hc.hcDownPartials()) + 1600u);
        auto *sh_down_g = reinterpret_cast<float *>(reinterpret_cast<std::uint8_t *>(sc.hc.hcDownPartials()) + 2048u);
        {
            if (bid < 50)
            {
                const int slot = __builtin_amdgcn_readfirstlane(bid / 5);
                const int blk = __builtin_amdgcn_readfirstlane(bid - slot * 5);
                const std::uint8_t is_loc = __builtin_amdgcn_readfirstlane(lds_loc[slot]);
                if (is_loc != 0u)
                {
                    // Wave-uniform gate (wave 0..7) vs up (wave 8..15) eliminates all 15 waterfall loops!
                    // Each wave covers 2 K-partitions x 5 blks (k_half = lane >> 5) across 32 cols (lane & 31)
                    // -> exact 16-partition ascending K-order (0-ULP bit-identical) with 1 uniform r_wp / r_ws.
                    const int is_up = __builtin_amdgcn_readfirstlane(wave >> 3);
                    const int kw = __builtin_amdgcn_readfirstlane(wave & 7);
                    const int k_half = lane >> 5;
                    const int col_loc = lane & 31;
                    const int col = blk * 32 + col_loc;
                    const int eid = __builtin_amdgcn_readfirstlane(lds_eid[slot]);
                    const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                    const auto up_m = fast_cb::hoistUniformPlanes(is_up ? ed.up : ed.gate, 160u);
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up_m.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up_m.scales);
                    auto *lds_f = reinterpret_cast<float *>(lds_raw); // 2 * 16 * 32 * 4 = 4,096 B
                    const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                    const std::uint32_t pv0 = (col_u << 5u) + (k_half ? (5u * (160u << 5u)) : 0u);
                    const std::uint32_t sv0 = ((col_u & ~1u) << 1u) + (k_half ? (5u * (160u << 1u)) : 0u);
                    const bool odd = (col_u & 1u) != 0u;
                    const int b0_wave = __builtin_amdgcn_readfirstlane(kw * 10);
                    auto ld = [&](int j, uint4 &w0, uint4 &w1, std::uint32_t &s32) __attribute__((always_inline)) {
                        const std::uint32_t bku = static_cast<std::uint32_t>(b0_wave + j);
                        const std::uint32_t p_off = bku * (160u << 5u);
                        const std::uint32_t s_off = bku * (160u << 1u);
                        w0 = hcffnLoadBufL1D4Soff(r_wp, pv0, p_off);
                        w1 = hcffnLoadBufL1D4Soff(r_wp, pv0 | 16u, p_off);
                        s32 = hcffnLoadBufL1D32Soff(r_ws, sv0, s_off);
                    };
                    float acc = 0.0f;
                    const int b0_lane = b0_wave + (k_half ? 5 : 0);
                    auto cs = [&](int j, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) {
                        const int bk = b0_lane + j;
                        const int4 a0 = lds_mq8_i4[bk << 1], a1 = lds_mq8_i4[(bk << 1) | 1];
                        int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                        d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                        d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                        d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                        d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                        d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                        d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                        d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                        const std::uint16_t sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        acc = device_fp32_contract::add(
                            acc, device_native_quantised_contract::singleScaleBlock(
                                     d, __half2float(__ushort_as_half(sv)), lds_msc[bk]));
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
                            rt_q8_g[(bid << 5) | lane] = static_cast<std::int8_t>(
                                rocm::decode_equivalent::quantizeQ8FromScale(sw, d));
                            if (lane == 0)
                                rt_sc_g[bid] = d;
                        }
                    }
                }
            }
            else
            {
                const int sh_bid = __builtin_amdgcn_readfirstlane(bid - 50);
                if (wave < 4)
                {
                    const int col = sh_bid * 256 + wave * 64 + lane;
                    const auto up_d = fast_cb::hoistUniformPlanes(inv.shared_down.quantised, 2560u);
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up_d.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up_d.scales);
                    const auto *lq_i4 = reinterpret_cast<const int4 *>(lds_sh_q8);
                    const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                    const std::uint32_t pv0 = col_u << 5u;
                    const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                    const bool odd = (col_u & 1u) != 0u;
                    auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &s32) __attribute__((always_inline)) {
                        const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                        const std::uint32_t p_off = bku * (2560u << 5u);
                        w0 = hcffnLoadBufL1D4Soff(r_wp, pv0, p_off);
                        w1 = hcffnLoadBufL1D4Soff(r_wp, pv0 | 16u, p_off);
                        s32 = hcffnLoadBufL1D32Soff(r_ws, sv0, bku * (2560u << 1u));
                    };
                    float acc = 0.0f;
                    auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) {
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
                        acc = device_fp32_contract::add(
                            acc, device_native_quantised_contract::singleScaleBlock(
                                     d, __half2float(__ushort_as_half(sv)), lds_sh_sc[bk]));
                    };
                    uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                    std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                    ld(0, w0A, w1A, sA); ld(1, w0B, w1B, sB); ld(2, w0C, w1C, sC);
                    cs(0, w0A, w1A, sA); ld(3, w0A, w1A, sA);
                    cs(1, w0B, w1B, sB); ld(4, w0B, w1B, sB);
                    cs(2, w0C, w1C, sC); cs(3, w0A, w1A, sA); cs(4, w0B, w1B, sB);
                    sh_down_g[col] = acc;
                }
                else if (sh_bid == 0 && wave == 4 && lane < kTopK)
                {
                    const int my_eid = lds_eid[lane];
                    const bool is_loc = (lds_loc[lane] != 0u);
                    const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
                    const int participant_id = __builtin_amdgcn_readfirstlane(
                        static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));
                    MoEIntermediateShardRowSelection sel{};
                    [[clang::always_inline]] sel = selectMoEIntermediateShardRow(binding, bank, my_eid, participant_id);
                    if (sel.disposition == MoEIntermediateShardRowDisposition::Invalid ||
                        (sel.disposition == MoEIntermediateShardRowDisposition::Local) != is_loc)
                        __builtin_trap();
                }
            }
            gridBarrier1024<false>(sc.hc.bar, kGrid, bp, true);
        }

        // =====================================================================
        // Phase 6: 0.6 us L2-hot load of 1,600 B rt_q8 + 200 B rt_sc into LDS (ZERO SwiGLU!)
        // =====================================================================
        auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);       // [0..1600)
        auto *lds_sc = reinterpret_cast<float *>(lds_raw + 1600u);     // [1600..1800)
        {
            if (tid < 400)
                reinterpret_cast<std::uint32_t *>(lds_q8)[tid] =
                    fast_cb::loadG32<false>(reinterpret_cast<const std::uint32_t *>(rt_q8_g) + tid);
            if (tid < 50)
                lds_sc[tid] = __uint_as_float(fast_cb::loadG32<false>(rt_sc_g + tid));
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // =====================================================================
        // Phase 7: 16-Wave 50-Block L1D Routed-Only Down + Ascending 0-ULP Fold + Optional Inline AR#2
        // =====================================================================
        const int c0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / kGrid) << 1);
        const int c1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / kGrid) << 1);
        const int nc = c1 - c0;
        float *lds_terms = reinterpret_cast<float *>(lds_raw + 2048u); // 50 * 44 * 4 = 8,800 B (ends 10,848 B < 17,536 B)
        if (lane < nc)
        {
            const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + lane);
            const std::uint32_t pv0 = col_u << 5u;
            const std::uint32_t sv0 = (col_u & ~1u) << 1u;
            const bool odd = (col_u & 1u) != 0u;
            const int it0 = __builtin_amdgcn_readfirstlane((wave < 2) ? (wave * 4) : (8 + (wave - 2) * 3));
            const int it_cnt = __builtin_amdgcn_readfirstlane((wave < 2) ? 4 : 3);
            auto do_item = [&](int item, uint4 &w0, uint4 &w1, std::uint32_t &s32, bool &active_out) __attribute__((always_inline)) {
                const int exp_i = __builtin_amdgcn_readfirstlane(item / 5);
                const int bk = __builtin_amdgcn_readfirstlane(item - exp_i * 5);
                active_out = (__builtin_amdgcn_readfirstlane(lds_loc[exp_i]) != 0u);
                if (!active_out) return;
                const auto up_d = fast_cb::hoistUniformPlanes(
                    fast_cb::uniformPtr(&bank.experts[__builtin_amdgcn_readfirstlane(lds_eid[exp_i])])->down, 2560u);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(up_d.payload);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(up_d.scales);
                const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                const std::uint32_t p_off = bku * (2560u << 5u);
                w0 = hcffnLoadBufL1D4Soff(r_wp, pv0, p_off);
                w1 = hcffnLoadBufL1D4Soff(r_wp, pv0 | 16u, p_off);
                s32 = hcffnLoadBufL1D32Soff(r_ws, sv0, bku * (2560u << 1u));
            };
            auto finish_item = [&](int item, const uint4 &w0, const uint4 &w1, std::uint32_t s32, bool active) __attribute__((always_inline)) {
                if (!active) { lds_terms[item * 44 + lane] = 0.0f; return; }
                const int exp_i = __builtin_amdgcn_readfirstlane(item / 5);
                const int bk = __builtin_amdgcn_readfirstlane(item - exp_i * 5);
                const auto *lq_i4 = reinterpret_cast<const int4 *>(lds_q8 + exp_i * 160);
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
                lds_terms[item * 44 + lane] = device_native_quantised_contract::singleScaleBlock(
                    d, __half2float(__ushort_as_half(sv)), lds_sc[item]);
            };
            uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{}, w0D{}, w1D{};
            std::uint32_t sA = 0u, sB = 0u, sC = 0u, sD = 0u;
            bool aA = false, aB = false, aC = false, aD = false;
            do_item(it0 + 0, w0A, w1A, sA, aA);
            do_item(it0 + 1, w0B, w1B, sB, aB);
            do_item(it0 + 2, w0C, w1C, sC, aC);
            if (it_cnt == 4) do_item(it0 + 3, w0D, w1D, sD, aD);
            finish_item(it0 + 0, w0A, w1A, sA, aA);
            finish_item(it0 + 1, w0B, w1B, sB, aB);
            finish_item(it0 + 2, w0C, w1C, sC, aC);
            if (it_cnt == 4) finish_item(it0 + 3, w0D, w1D, sD, aD);
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < nc)
        {
            const int col = c0 + tid;
            const float sh_gate_v = __uint_as_float(__builtin_amdgcn_readfirstlane(
                __float_as_uint(fast_cb::uniformPtr(sc.sharedGateVals())[0])));
            const float sh_raw = __uint_as_float(fast_cb::loadG32<false>(sh_down_g + col));
            float routed = 0.0f;
#pragma unroll
            for (int r = 0; r < kTopK; ++r)
            {
                const bool is_loc = (lds_loc[r] != 0u);
                float contrib = 0.0f;
                if (is_loc)
                {
                    float raw = 0.0f;
                    const float *tp = lds_terms + r * 5 * 44 + tid;
#pragma unroll
                    for (int k = 0; k < 5; ++k)
                        raw = device_fp32_contract::add(raw, tp[k * 44]);
                    contrib = rocm_native_quantised_weight_route_rn(lds_wt[r], raw);
                }
                routed = rocm_native_quantised_accumulate_rn(routed, contrib);
            }
            const float sh_acc = rocm_native_quantised_accumulate_rn(
                0.0f, rocm_native_quantised_weight_route_rn(1.0f, sh_raw));
            const float sh_gated = device_fp32_contract::multiply(sh_gate_v, sh_acc);
            if (inv.routed_out) inv.routed_out[col] = routed;
            if (inv.shared_output) inv.shared_output[col] = sh_gated;
            inv.combined_out[col] = device_fp32_contract::add(routed, sh_gated);
        }
        if (inv.inline_out_peer_push_enabled)
        {
            if (inline_pp::rocmRetireLastCTA(
                    sc.hc.bar + inline_pp::kRetireCounterWordOffset,
                    reinterpret_cast<std::uint32_t *>(lds_raw + inline_pp::kRetireLdsFlagByteOffset),
                    static_cast<unsigned>(kGrid), tid))
            {
                inline_pp::rocmInlinePeerPushP4Small2560<true>(
                    inv.inline_out_peer_push, inv.combined_out, inv.combined_out, lds_raw);
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    const void *getHCFFNVerifierM1Q8KernelFast() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Kernel<19>);
    }

    const void *getHCFFNVerifierM1TP4FP16RouterQ8KernelFast() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierHCFFNM1TP4RouterQ8Kernel<true>);
    }

    const void *getHCFFNVerifierM1TP4FP32RouterQ8KernelFast() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierHCFFNM1TP4RouterQ8Kernel<false>);
    }

    const void *getHCFFNVerifierKernelShardQ45b(int sh_gu, int sh_dn, int r_gu, int r_dn, bool compact8) noexcept
    {
        if (sh_gu == 19 && sh_dn == 19)
        {
            if (compact8)
            {
                if (r_gu == 7 && r_dn == 7)   return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 7, 7>);
                if (r_gu == 7 && r_dn == 19)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 7, 19>);
                if (r_gu == 7 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 7, 8>);
                if (r_gu == 19 && r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 19, 19>);
            }
            if (r_gu == 7 && r_dn == 7)   return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 7, 7>);
            if (r_gu == 7 && r_dn == 19)  return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 7, 19>);
            if (r_gu == 7 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 7, 8>);
            if (r_gu == 19 && r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 19, 19>);
        }
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
