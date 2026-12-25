/**
 * @file ROCmGroupedVerifierHCFFN1024FlexCommon.hip.inc
 * @brief Zero-spill 1024-thread persistent cooperative HC+Router+Shared+Routed MoE megakernel
 *        for M = 1..16 grouped verification across ANY `{Q4_K, Q5_K, Q6_K, Q8_0}` HC/Shared
 *        combination and ANY compile-time routed `(RoutedGuCB, RoutedDnCB)` pair (IQ1_S..Q8_0).
 *
 * Preserves 0-ULP serial-M1 equivalence, zero memory spills on gfx906 & gfx1100, and full
 * wave64/wave32 portability:
 *   - Phases 1..3: `executeVerifierHCPrefix1024FlexQ4568<true, true>` (supports ANY hc_down,
 *     hc_up, hc_injection in `{5, 7, 8, 19}` + FP32/FP16/BF16/Absent injection).
 *   - Phase 4a: 1024-thread Router (`computeRouterLogits1024`) + `SharedGateDot`.
 *   - Phase 4b: Parallel 1-wave64/row Top-K + compact ActiveDir on CTA 0, overlapped with
 *     LDS-staged 32-col x 16-Kpart Shared Gate+Up+SwiGLU+Q8 on CTAs 1..gdim-1.
 *   - Phase 5: Dynamic-claim 32-col x 16-Kpart x 2-mat (Gate+Up) Routed Gate+Up+SwiGLU+Q8
 *     with persistent LDS `mixed_q8/meta` (1.00x weight traffic across paired rows, scalar
 *     accumulators only -> 0B spills).
 *   - Phase 6: Zero-LDS wave-parallel Shared Down + Routed Down (1.00x weight traffic across
 *     paired rows, exact ascending K-partition fold).
 *   - Phase 7: Balanced all-CU deterministic ascending RouteFold + SharedGateAdd.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN1024Common.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierFastCodebookExtra.cuh"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    /**
     * @brief 1024-thread 32-col x 16-Kpart fused Gate+Up+SwiGLU+Q8 tile evaluator (0-ULP, 0B spills).
     *
     * Maps `grp = tid >> 6` (`0..15` K-partition lane), `is_up = (tid >> 5) & 1` (Gate=0, Up=1),
     * `cl = tid & 31` (column `0..31`). Decodes each weight block ONCE across up to 2 active slots,
     * writes partition partials to `lds_fold[2][2][16][32]` (8 KB), joins, and folds ascending
     * `0..actual_parts-1` -> exact `swigluValue` -> `quantizeBlock32MoE1024`.
     */
    template <bool IsRuntimeQ4568, int CB>
    __device__ __forceinline__ void runFlexGateUpTile1024(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int k_partitions,
        int col_base,
        int N_cols,
        int K_dim,
        int rc,
        const std::int16_t *slot_list, // nullptr => identity rows 0..rc-1 (Shared)
        int top_k,
        bool lds_has_mixed,
        const int4 *act_q8_i4,
        const float2 *act_meta,
        std::int8_t *out_q8,
        float2 *out_meta,
        float *lds_fold, // 2 * 2 * 16 * 32 = 2048 floats (8,192 B)
        rocm_q8_residual::NativeDecoder &decoder) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        // `is_up` uses bit 9 so waves 0..7 execute Gate and waves 8..15 execute Up (100% wave64-uniform!).
        const int is_up = __builtin_amdgcn_readfirstlane((tid >> 9) & 1);
        const int grp = (tid >> 5) & 15; // 0..15 K-partition lane
        const int cl = tid & 31;         // 0..31 column
        const int col = col_base + cl;
        const bool col_valid = (col < N_cols);
        const int blocks_k = K_dim >> 5;
        const int kb = __builtin_amdgcn_readfirstlane(
            (k_partitions > 0) ? ((k_partitions > blocks_k) ? blocks_k : k_partitions) : 1);
        const int stride = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(blocks_k, kb));
        const int actual_parts = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(blocks_k, stride));
        const int fold_parts = (actual_parts <= 16) ? actual_parts : 16;
        const int n_blks_out = N_cols >> 5;
        const int blk_out = col_base >> 5;
        (void)lds_has_mixed;

        if constexpr (!IsRuntimeQ4568 && CB == 17)
        {
            // Single-row loop for IQ1_M (17): pass gate_desc/up_desc via explicit branch
            // around ONLY the compute body (keeping workgroupJoin 100% uniform/convergent!) so
            // `my_desc` never consumes 8 extra live SGPRs across the loop (0B spills on gfx906 & gfx1100!).
            const auto evalRowPsum = [&](const DeviceNativeQuantisedMatrixDesc &desc, int sr0) __attribute__((always_inline)) -> float {
                if (!col_valid) return 0.0f;
                const std::uint32_t u_n = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N_cols));
                const std::uint8_t *pay_base = rocm::prefill_universal::readfirstlanePtrUniversal(desc.payload);
                const int p_begin = (actual_parts <= 16) ? grp : 0;
                const int p_end = (actual_parts <= 16)
                    ? ((grp < actual_parts) ? (grp + 1) : 0)
                    : ((grp == 0) ? actual_parts : 0);
                float psum0 = 0.0f;
#pragma unroll 1
                for (int p = p_begin; p < p_end; ++p)
                {
                    const int b0 = p * stride;
                    const int b1 = (b0 + stride < blocks_k) ? (b0 + stride) : blocks_k;
                    float loc0 = 0.0f;
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                    {
                        const std::size_t linear =
                            static_cast<std::size_t>(b) * static_cast<std::size_t>(u_n) +
                            static_cast<std::size_t>(col);
                        const auto rmeta = fast_cb_extra::resolveUniversalMetadataCB<17>(
                            decoder, desc, linear,
                            static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col), u_n);
                        const auto ublk = rocm::prefill_universal::decodeUniversalPayload<17, true>(
                            decoder,
                            pay_base + linear * static_cast<std::size_t>(
                                rocm_q8_residual::NativeDecoder::CodebookTraits<17>::payload_bytes),
                            rmeta);
                        const std::size_t m0 =
                            static_cast<std::size_t>(sr0) * static_cast<std::size_t>(blocks_k) +
                            static_cast<std::size_t>(b);
                        constexpr std::int32_t ones = 0x01010101;
                        const int4 a0 = act_q8_i4[m0 << 1];
                        std::int32_t dot_lo = rocm_integer_contract::signedDot4(a0.x, ublk.w[0], 0);
                        dot_lo = rocm_integer_contract::signedDot4(a0.y, ublk.w[1], dot_lo);
                        dot_lo = rocm_integer_contract::signedDot4(a0.z, ublk.w[2], dot_lo);
                        dot_lo = rocm_integer_contract::signedDot4(a0.w, ublk.w[3], dot_lo);
                        const std::int32_t sg0 = rocm_integer_contract::signedDot4(
                            a0.y, ones, rocm_integer_contract::signedDot4(a0.x, ones, 0));
                        const std::int32_t sg1 = rocm_integer_contract::signedDot4(
                            a0.w, ones, rocm_integer_contract::signedDot4(a0.z, ones, 0));
                        const int4 a1 = act_q8_i4[(m0 << 1) | 1];
                        std::int32_t dot_hi = rocm_integer_contract::signedDot4(a1.x, ublk.w[4], 0);
                        dot_hi = rocm_integer_contract::signedDot4(a1.y, ublk.w[5], dot_hi);
                        dot_hi = rocm_integer_contract::signedDot4(a1.z, ublk.w[6], dot_hi);
                        dot_hi = rocm_integer_contract::signedDot4(a1.w, ublk.w[7], dot_hi);
                        const std::int32_t sg2 = rocm_integer_contract::signedDot4(
                            a1.y, ones, rocm_integer_contract::signedDot4(a1.x, ones, 0));
                        const std::int32_t sg3 = rocm_integer_contract::signedDot4(
                            a1.w, ones, rocm_integer_contract::signedDot4(a1.z, ones, 0));
                        const float a_scale = act_meta[m0].x;
                        const float c = device_native_quantised_contract::dualScaleBlock(
                            dot_lo, dot_hi, ublk.s_lo, ublk.s_hi, a_scale);
                        constexpr float kIQ1MDelta = 0.125f;
                        const std::uint8_t qh0 = static_cast<std::uint8_t>(ublk.flags_qh & 0xFFu);
                        const std::uint8_t qh1 = static_cast<std::uint8_t>((ublk.flags_qh >> 8u) & 0xFFu);
                        const float d0 = (qh0 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta;
                        const float d1 = (qh0 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta;
                        const float d2 = (qh1 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta;
                        const float d3 = (qh1 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta;
                        const float t0 = device_native_quantised_contract::accumulate(
                            c, device_native_quantised_contract::iq1MDeltaCorrection(
                                   sg0, sg1, sg2, sg3, d0, d1, d2, d3, ublk.s_lo, ublk.s_hi, a_scale));
                        loc0 = rocm_native_quantised_accumulate_rn(loc0, t0);
                    }
                    psum0 = (actual_parts <= 16) ? loc0 : rocm_native_quantised_accumulate_rn(psum0, loc0);
                }
                return psum0;
            };
#pragma unroll 1
            for (int r0 = 0; r0 < rc; ++r0)
            {
                const int sl0 = __builtin_amdgcn_readfirstlane(
                    slot_list ? static_cast<int>(slot_list[r0]) : r0);
                const int sr0 = slot_list ? (sl0 / top_k) : sl0;
                const float psum0 = (is_up == 0) ? evalRowPsum(gate_desc, sr0) : evalRowPsum(up_desc, sr0);
                lds_fold[(is_up * 16 + grp) * 32 + cl] = psum0;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                const int fold_cnt = (actual_parts <= 16) ? fold_parts : 1;
                if (is_up == 0 && col_valid && grp == 0)
                {
                    float gv = 0.0f, uv = 0.0f;
#pragma unroll 1
                    for (int p = 0; p < fold_cnt; ++p)
                    {
                        gv = rocm_native_quantised_accumulate_rn(gv, lds_fold[(0 * 16 + p) * 32 + cl]);
                        uv = rocm_native_quantised_accumulate_rn(uv, lds_fold[(1 * 16 + p) * 32 + cl]);
                    }
                    const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                    const std::size_t elem_off = static_cast<std::size_t>(sl0) * static_cast<std::size_t>(N_cols) + static_cast<std::size_t>(col);
                    const std::size_t blk_off = static_cast<std::size_t>(sl0) * static_cast<std::size_t>(n_blks_out) + static_cast<std::size_t>(blk_out);
                    quantizeBlock32MoE1024(sw, out_q8, out_meta, elem_off, blk_off);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            return;
        }

        // Pass by value so clang never materializes an addrspace(5) select alloca from kernarg refs!
        const DeviceNativeQuantisedMatrixDesc my_desc = is_up ? up_desc : gate_desc;

        if constexpr (!IsRuntimeQ4568 && CB == 16)
        {
            // Single-row compact loop for IQ1_S (16) consuming exact precomputed sum32 in act_meta[m0].y.
            const std::uint32_t u_n = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N_cols));
            const std::uint8_t *pay_base = rocm::prefill_universal::readfirstlanePtrUniversal(my_desc.payload);
#pragma unroll 1
            for (int r0 = 0; r0 < rc; ++r0)
            {
                const int sl0 = __builtin_amdgcn_readfirstlane(
                    slot_list ? static_cast<int>(slot_list[r0]) : r0);
                const int sr0 = slot_list ? (sl0 / top_k) : sl0;
                float psum0 = 0.0f;
                if (col_valid)
                {
                    const int p_begin = (actual_parts <= 16) ? grp : 0;
                    const int p_end = (actual_parts <= 16)
                        ? ((grp < actual_parts) ? (grp + 1) : 0)
                        : ((grp == 0) ? actual_parts : 0);
#pragma unroll 1
                    for (int p = p_begin; p < p_end; ++p)
                    {
                        const int b0 = p * stride;
                        const int b1 = (b0 + stride < blocks_k) ? (b0 + stride) : blocks_k;
                        float loc0 = 0.0f;
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            const std::size_t linear =
                                static_cast<std::size_t>(b) * static_cast<std::size_t>(u_n) +
                                static_cast<std::size_t>(col);
                            const auto rmeta = fast_cb_extra::resolveUniversalMetadataCB<16>(
                                decoder, my_desc, linear,
                                static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col), u_n);
                            const auto ublk = rocm::prefill_universal::decodeUniversalPayload<16, true>(
                                decoder,
                                pay_base + linear * static_cast<std::size_t>(
                                    rocm_q8_residual::NativeDecoder::CodebookTraits<16>::payload_bytes),
                                rmeta);
                            const std::size_t m0 =
                                static_cast<std::size_t>(sr0) * static_cast<std::size_t>(blocks_k) +
                                static_cast<std::size_t>(b);
                            const int4 a0 = act_q8_i4[m0 << 1];
                            std::int32_t dot = rocm_integer_contract::signedDot4(a0.x, ublk.w[0], 0);
                            dot = rocm_integer_contract::signedDot4(a0.y, ublk.w[1], dot);
                            dot = rocm_integer_contract::signedDot4(a0.z, ublk.w[2], dot);
                            dot = rocm_integer_contract::signedDot4(a0.w, ublk.w[3], dot);
                            const int4 a1 = act_q8_i4[(m0 << 1) | 1];
                            dot = rocm_integer_contract::signedDot4(a1.x, ublk.w[4], dot);
                            dot = rocm_integer_contract::signedDot4(a1.y, ublk.w[5], dot);
                            dot = rocm_integer_contract::signedDot4(a1.z, ublk.w[6], dot);
                            dot = rocm_integer_contract::signedDot4(a1.w, ublk.w[7], dot);
                            const float2 meta = act_meta[m0];
                            const float c = device_native_quantised_contract::singleScaleBlock(
                                dot, ublk.s_lo, meta.x);
                            const float t0 = device_native_quantised_contract::accumulate(
                                c, device_native_quantised_contract::singleScaleCorrection(
                                       static_cast<std::int32_t>(meta.y), ublk.m_lo, meta.x));
                            loc0 = rocm_native_quantised_accumulate_rn(loc0, t0);
                        }
                        psum0 = (actual_parts <= 16) ? loc0 : rocm_native_quantised_accumulate_rn(psum0, loc0);
                    }
                }
                lds_fold[(is_up * 16 + grp) * 32 + cl] = psum0;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                const int fold_cnt = (actual_parts <= 16) ? fold_parts : 1;
                if (is_up == 0 && col_valid && grp == 0)
                {
                    float gv = 0.0f, uv = 0.0f;
#pragma unroll 1
                    for (int p = 0; p < fold_cnt; ++p)
                    {
                        gv = rocm_native_quantised_accumulate_rn(gv, lds_fold[(0 * 16 + p) * 32 + cl]);
                        uv = rocm_native_quantised_accumulate_rn(uv, lds_fold[(1 * 16 + p) * 32 + cl]);
                    }
                    const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                    const std::size_t elem_off = static_cast<std::size_t>(sl0) * static_cast<std::size_t>(N_cols) + static_cast<std::size_t>(col);
                    const std::size_t blk_off = static_cast<std::size_t>(sl0) * static_cast<std::size_t>(n_blks_out) + static_cast<std::size_t>(blk_out);
                    quantizeBlock32MoE1024(sw, out_q8, out_meta, elem_off, blk_off);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            return;
        }

#pragma unroll 1
        for (int r0 = 0; r0 < rc; r0 += 2)
        {
            const bool has_r1 = (r0 + 1 < rc);
            const int sl0 = __builtin_amdgcn_readfirstlane(
                slot_list ? static_cast<int>(slot_list[r0]) : r0);
            const int sl1 = has_r1
                ? __builtin_amdgcn_readfirstlane(slot_list ? static_cast<int>(slot_list[r0 + 1]) : (r0 + 1))
                : sl0;
            const int sr0 = slot_list ? (sl0 / top_k) : sl0;
            const int sr1 = has_r1 ? (slot_list ? (sl1 / top_k) : sl1) : sr0;

            float psum0 = 0.0f, psum1 = 0.0f;
            if (col_valid)
            {
                const int p_begin = (actual_parts <= 16) ? grp : 0;
                const int p_end = (actual_parts <= 16)
                    ? ((grp < actual_parts) ? (grp + 1) : 0)
                    : ((grp == 0) ? actual_parts : 0);
#pragma unroll 1
                for (int p = p_begin; p < p_end; ++p)
                {
                    const int b0 = p * stride;
                    const int b1 = (b0 + stride < blocks_k) ? (b0 + stride) : blocks_k;
                    float loc0 = 0.0f, loc1 = 0.0f;
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                    {
                        const std::size_t m0 = static_cast<std::size_t>(sr0) * static_cast<std::size_t>(blocks_k) + static_cast<std::size_t>(b);
                        const std::size_t m1 = static_cast<std::size_t>(sr1) * static_cast<std::size_t>(blocks_k) + static_cast<std::size_t>(b);
                        float t0 = 0.0f, t1 = 0.0f;
                        if constexpr (IsRuntimeQ4568)
                        {
                            fast_cb_extra::evalQ4568BlockPairRuntime(
                                my_desc, b, col, static_cast<std::uint32_t>(N_cols), has_r1,
                                act_q8_i4, act_meta, m0, m1, decoder, t0, t1);
                        }
                        else
                        {
                            fast_cb_extra::evalFlexBlockPairRows<CB>(
                                my_desc, b, col, static_cast<std::uint32_t>(N_cols), has_r1,
                                act_q8_i4, act_meta, m0, m1, decoder, t0, t1);
                        }
                        loc0 = rocm_native_quantised_accumulate_rn(loc0, t0);
                        if (has_r1)
                            loc1 = rocm_native_quantised_accumulate_rn(loc1, t1);
                    }
                    psum0 = (actual_parts <= 16) ? loc0 : rocm_native_quantised_accumulate_rn(psum0, loc0);
                    if (has_r1)
                        psum1 = (actual_parts <= 16) ? loc1 : rocm_native_quantised_accumulate_rn(psum1, loc1);
                }
            }
            lds_fold[((0 * 2 + is_up) * 16 + grp) * 32 + cl] = psum0;
            if (has_r1)
                lds_fold[((1 * 2 + is_up) * 16 + grp) * 32 + cl] = psum1;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            // Subwarps (grp == 0, is_up == 0) for r0 and (grp == 1, is_up == 0) for r1 fold ascending -> SwiGLU -> Q8!
            const int fold_cnt = (actual_parts <= 16) ? fold_parts : 1;
            if (is_up == 0 && col_valid && (grp == 0 || (grp == 1 && has_r1)))
            {
                const int ri = grp;
                const int sl = (ri == 0) ? sl0 : sl1;
                float gv = 0.0f, uv = 0.0f;
#pragma unroll 1
                for (int p = 0; p < fold_cnt; ++p)
                {
                    gv = rocm_native_quantised_accumulate_rn(gv, lds_fold[((ri * 2 + 0) * 16 + p) * 32 + cl]);
                    uv = rocm_native_quantised_accumulate_rn(uv, lds_fold[((ri * 2 + 1) * 16 + p) * 32 + cl]);
                }
                const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(N_cols) + static_cast<std::size_t>(col);
                const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(n_blks_out) + static_cast<std::size_t>(blk_out);
                quantizeBlock32MoE1024(sw, out_q8, out_meta, elem_off, blk_off);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
    }

    /**
     * @brief Persistent 1024-thread Grouped MTP Verifier HC+FFN+MoE megakernel for any
     *        `hc_down/hc_up/hc_inj/sh in {5, 7, 8, 19}` and compile-time `(RoutedGuCB, RoutedDnCB)`.
     */
    template <int RoutedGuCB, int RoutedDnCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCFFN1024FlexKernel(GroupedVerifierHCFFNInvocation inv)
    {
        __shared__ VerifierHCFFN1024Shared shared;
        static_assert(sizeof(shared) <= 65536u, "VerifierHCFFN1024Shared must fit in 64 KB LDS");

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(inv.hc.low_rank);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
        const int gdim = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));
        const unsigned grid_size = static_cast<unsigned>(gdim);

        if (live == 0)
        {
            const std::size_t total = static_cast<std::size_t>(cap) * static_cast<std::size_t>(H);
            for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                 idx < total;
                 idx += static_cast<std::size_t>(gdim) * kThreads1024)
            {
                if (inv.routed_out) inv.routed_out[idx] = 0.0f;
                if (inv.shared_output) inv.shared_output[idx] = 0.0f;
                inv.combined_out[idx] = 0.0f;
            }
            return;
        }

        std::size_t hc_tail = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, H, R, hc_tail);
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // Phases 1..3: Flex Q4_K/Q5_K/Q6_K/Q8_0 HC Prefix -> mixed_out + mixed_q8/meta (MoE reciprocal!)
        // Delay loading MoE geometry (`E, top_k, Fr, Fs, rt, bank, sc`) until AFTER Phase 3c so Phases 1..3c
        // free ~9 SGPRs on gfx906 (0B spills across ALL 20 routed pairs including IQ1_S!).
        fast_cb_extra::executeVerifierHCPrefix1024FlexQ4568<true, true, false>(
            inv.hc, hc_sc, live, decoder, shared.u.prefix, barrier_phase);

        const int E = __builtin_amdgcn_readfirstlane(inv.num_experts);
        const int top_k = __builtin_amdgcn_readfirstlane(inv.top_k);
        const int Fr = __builtin_amdgcn_readfirstlane(inv.routed_intermediate);
        const int Fs = __builtin_amdgcn_readfirstlane(inv.shared_intermediate);
        const HCFFN1024ScratchLayout sc{hc_sc, hc_tail, cap, H, E, top_k, Fr, Fs};

        // Phase 4a: Router Logits + SharedGateDot (canonical 256-lane order, barrier before reusing shared.u.prefix!)
        {
            const bool aux_done = computeRouterLogits1024(
                inv.router_weights, inv.hc.mixed_out, sc.routerLogits(),
                live, E, H, shared.u.prefix,
                inv.shared_gate_inp, sc.sharedGateVals(),
                nullptr, nullptr);
            if (!aux_done)
            {
                float *shared_gate_vals = sc.sharedGateVals();
                for (int row = bid; row < live; row += gdim)
                {
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const float *hx = fast_cb::uniformPtr(
                        inv.hc.mixed_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(H));
                    const float *gw = fast_cb::uniformPtr(inv.shared_gate_inp);
                    float sum = 0.0f;
                    if (tid < 256)
                    {
                        const int d4 = H >> 2;
                        const auto *x4 = reinterpret_cast<const float4 *>(hx);
                        const auto *g4 = reinterpret_cast<const float4 *>(gw);
                        for (int i = tid; i < d4; i += 256)
                        {
                            const float4 xv = x4[i];
                            const float4 gv = g4[i];
                            sum += xv.x * gv.x + xv.y * gv.y + xv.z * gv.z + xv.w * gv.w;
                        }
                    }
#if defined(__GFX9__)
                    const int w = tid >> 6;
                    const int wl_s = tid & 63;
                    if (tid < 256)
                    {
                        sum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum);
                        if (wl_s == 0) shared.u.prefix[w] = sum;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < 64)
                    {
                        float tot = (tid < 4) ? shared.u.prefix[tid] : 0.0f;
                        tot = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(tot);
                        if (tid == 0)
                            shared_gate_vals[row] = 1.0f / (1.0f + expf(-tot));
                    }
#else
                    const int ww = tid / warpSize;
                    const int wlane = tid % warpSize;
                    if (tid < 256)
                    {
                        sum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum);
                        if (wlane == 0) shared.u.prefix[ww] = sum;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < warpSize)
                    {
                        const int num_warps = (256 + warpSize - 1) / warpSize;
                        float tot = (tid < num_warps) ? shared.u.prefix[tid] : 0.0f;
                        tot = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(tot);
                        if (tid == 0)
                            shared_gate_vals[row] = 1.0f / (1.0f + expf(-tot));
                    }
#endif
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true);
        }

        const auto *rt = fast_cb::uniformPtr(reinterpret_cast<const DeviceMoELayerRuntimeView *>(inv.runtime_layer));
        const std::uint32_t exec_bank_idx = __builtin_amdgcn_readfirstlane(
            router_native::runtime_require_decode_execution_bank(rt));
        const DeviceMoEPlacementBankView *banks = fast_cb::uniformPtr(router_native::runtime_placement_banks(rt));
        if (!banks)
            __builtin_trap();
        const DeviceMoEPlacementBankView &bank = *fast_cb::uniformPtr(&banks[exec_bank_idx]);

        // Phase 4b: Exact Top-K + Compact ActiveDir (CTA 0) || Shared Gate+Up+SwiGLU+Q8 (CTAs 1..gdim-1)
        const std::size_t mixed_q8_bytes = align64(static_cast<std::size_t>(live) * static_cast<std::size_t>(H));
        const std::size_t mixed_meta_bytes = align64(static_cast<std::size_t>(live) * static_cast<std::size_t>(H >> 5) * sizeof(float2));
        const bool stage_mixed_lds = (mixed_q8_bytes + mixed_meta_bytes + 8192u <= kHCFFN1024ArenaBytes);
        const int sh_tiles = (Fs + 31) >> 5;

        auto stageMixedToLds = [&](const int4 *&q8_ptr, const float2 *&meta_ptr, float *&fold_ptr) __attribute__((always_inline)) {
            if (stage_mixed_lds)
            {
                auto *dst_q8 = reinterpret_cast<uint4 *>(shared.u.raw);
                auto *dst_meta = reinterpret_cast<float2 *>(shared.u.raw + mixed_q8_bytes);
                const auto *src_q8 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_q8));
                const float2 *src_meta = fast_cb::uniformPtr(sc.hc.mixed_meta);
                const int q8_u4 = (live * H) >> 4;
                for (int i = tid; i < q8_u4; i += kThreads1024)
                    dst_q8[i] = fast_cb::loadG4<false>(src_q8 + i);
                const int meta_cnt = live * (H >> 5);
                for (int i = tid; i < meta_cnt; i += kThreads1024)
                    dst_meta[i] = src_meta[i];
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                q8_ptr = reinterpret_cast<const int4 *>(shared.u.raw);
                meta_ptr = dst_meta;
                fold_ptr = reinterpret_cast<float *>(shared.u.raw + mixed_q8_bytes + mixed_meta_bytes);
            }
            else
            {
                q8_ptr = reinterpret_cast<const int4 *>(fast_cb::uniformPtr(sc.hc.mixed_q8));
                meta_ptr = fast_cb::uniformPtr(sc.hc.mixed_meta);
                fold_ptr = reinterpret_cast<float *>(shared.u.raw);
            }
        };

        if (bid == 0)
        {
            const float *router_logits = sc.routerLogits();
            std::int32_t *g_slot_eid = sc.slotExpertId();
            float *g_slot_wt = sc.slotWeight();
            std::uint8_t *g_slot_loc = sc.slotIsLocal();
            if (tid < 16)
            {
                shared.u.dir.mask_all[tid] = 0u;
                shared.u.dir.mask[tid] = 0u;
                shared.u.dir.mask_heavy[tid] = 0u;
            }
#if defined(__GFX9__)
            if (__builtin_expect((E == 512 || E == 256) && live <= 16 && top_k >= 1 && top_k <= 16, 1))
            {
                const int row = __builtin_amdgcn_readfirstlane(tid >> 6);
                if (row < live)
                {
                    selectExact512Wave1PerRow(
                        router_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(E),
                        row, E, top_k, inv.norm_topk_prob, rt, bank,
                        inv.routing_indices_out, inv.routing_weights_out,
                        g_slot_eid, g_slot_wt, g_slot_loc,
                        shared.u.dir.slot_eid, shared.u.dir.slot_loc, nullptr);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            else
#endif
            {
                for (int row = 0; row < live; ++row)
                {
                    selectExactPortable1024(
                        router_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(E),
                        row, E, top_k, inv.norm_topk_prob, rt, bank, shared,
                        inv.routing_indices_out, inv.routing_weights_out,
                        g_slot_eid, g_slot_wt, g_slot_loc);
                }
            }

            const int total_slots = live * top_k;
            std::int32_t *g_act_eid = sc.activeExpertIds();
            std::int32_t *g_act_cnt = sc.activeSlotCounts();
            std::int16_t *g_act_slots = sc.activeSlots();
            const std::uint8_t *local_mask_ptr = fast_cb::uniformPtr(bank.local_compute_mask);
            if (tid < total_slots)
            {
                const int eid = shared.u.dir.slot_eid[tid];
                const std::uint32_t bit = 1u << (eid & 31);
                atomicOr(&shared.u.dir.mask_all[eid >> 5], bit);
                const std::uint8_t is_loc = (local_mask_ptr[eid] != 0u) ? std::uint8_t{1} : std::uint8_t{0};
                g_slot_loc[tid] = is_loc;
                shared.u.dir.slot_loc[tid] = is_loc;
                if (is_loc)
                {
                    const std::uint32_t old = atomicOr(&shared.u.dir.mask[eid >> 5], bit);
                    if (old & bit)
                        atomicOr(&shared.u.dir.mask_heavy[eid >> 5], bit);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < 16)
            {
                const std::uint32_t mh = shared.u.dir.mask_heavy[tid];
                const std::uint32_t ms = shared.u.dir.mask[tid] & ~mh;
                const std::uint32_t ch = __popc(mh);
                const std::uint32_t cs = __popc(ms);
                std::uint32_t inc_h = ch, inc_s = cs;
#pragma unroll
                for (int d = 1; d < 16; d <<= 1)
                {
                    const std::uint32_t up_h = __shfl_up(inc_h, d, 16);
                    const std::uint32_t up_s = __shfl_up(inc_s, d, 16);
                    if (tid >= d) { inc_h += up_h; inc_s += up_s; }
                }
                const std::uint32_t n_heavy = __shfl(inc_h, 15, 16);
                shared.u.dir.word_off_heavy[tid] = inc_h - ch;
                shared.u.dir.word_off_single[tid] = n_heavy + (inc_s - cs);
                if (tid == 15) shared.u.dir.n_active = static_cast<int>(n_heavy + inc_s);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < E)
            {
                const int w_idx = tid >> 5;
                const std::uint32_t mh = shared.u.dir.mask_heavy[w_idx];
                const std::uint32_t ms = shared.u.dir.mask[w_idx] & ~mh;
                const int bit = tid & 31;
                const std::uint32_t below_mask = (1u << bit) - 1u;
                if ((mh >> bit) & 1u)
                {
                    const int b = static_cast<int>(shared.u.dir.word_off_heavy[w_idx]) + __popc(mh & below_mask);
                    shared.u.dir.expert_to_bucket[tid] = static_cast<std::int16_t>(b);
                    g_act_eid[b] = tid;
                    shared.u.dir.act_cnt[b] = 0u;
                }
                else if ((ms >> bit) & 1u)
                {
                    const int b = static_cast<int>(shared.u.dir.word_off_single[w_idx]) + __popc(ms & below_mask);
                    shared.u.dir.expert_to_bucket[tid] = static_cast<std::int16_t>(b);
                    g_act_eid[b] = tid;
                    shared.u.dir.act_cnt[b] = 0u;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < total_slots && shared.u.dir.slot_loc[tid])
            {
                const int b = static_cast<int>(shared.u.dir.expert_to_bucket[shared.u.dir.slot_eid[tid]]);
                const std::uint32_t pos = atomicAdd(&shared.u.dir.act_cnt[b], 1u);
                g_act_slots[b * cap + static_cast<int>(pos)] = static_cast<std::int16_t>(tid);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            const int na = shared.u.dir.n_active;
            if (tid < na)
                g_act_cnt[tid] = static_cast<std::int32_t>(shared.u.dir.act_cnt[tid]);
            if (tid == 0)
            {
                *sc.numActiveExperts() = static_cast<std::uint32_t>(na);
                *sc.phase5TileCounter() = 0u;
                *sc.phase6TileCounter() = 0u;
            }
            if (gdim == 1)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        const int4 *p5_q8 = nullptr;
        const float2 *p5_meta = nullptr;
        float *p5_fold = nullptr;
        if (bid > 0 || gdim == 1)
        {
            stageMixedToLds(p5_q8, p5_meta, p5_fold);
            const int sh_gdim = (gdim > 1) ? (gdim - 1) : 1;
            const int sh_start = (gdim > 1) ? (bid - 1) : 0;
#pragma unroll 1
            for (int t = sh_start; t < sh_tiles; t += sh_gdim)
            {
                runFlexGateUpTile1024<true, 19>(
                    inv.shared_gate.quantised, inv.shared_up.quantised,
                    inv.shared_gate.k_partitions, t * 32, Fs, H, live, nullptr, top_k,
                    stage_mixed_lds, p5_q8, p5_meta, sc.sharedQ8(), sc.sharedMeta(), p5_fold, decoder);
            }
        }
        gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true);
        if (bid == 0 && gdim > 1)
            stageMixedToLds(p5_q8, p5_meta, p5_fold);

        // Phase 5: Dynamic-claim 32-col x 16-Kpart Routed Gate+Up+SwiGLU+Q8
        const int n_active = static_cast<int>(__builtin_amdgcn_readfirstlane(*sc.numActiveExperts()));
        const int fr_tiles = (Fr + 31) >> 5;
        const int total_p5_tiles = n_active * fr_tiles;
        if (total_p5_tiles > 0)
        {
#pragma unroll 1
            while (true)
            {
                if (tid == 0)
                    shared.dyn_tile = atomicAdd(sc.phase5TileCounter(), 1u);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const int tile = static_cast<int>(__builtin_amdgcn_readfirstlane(shared.dyn_tile));
                if (tile >= total_p5_tiles)
                    break;
                const int u = tile / fr_tiles;
                const int ft = tile - u * fr_tiles;
                const int eid = __builtin_amdgcn_readfirstlane(sc.activeExpertIds()[u]);
                const int cnt = __builtin_amdgcn_readfirstlane(sc.activeSlotCounts()[u]);
                const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                runFlexGateUpTile1024<false, RoutedGuCB>(
                    ed.gate, ed.up, inv.routed_gate_k_partitions, ft * 32, Fr, H, cnt,
                    sc.activeSlots() + u * cap, top_k, stage_mixed_lds, p5_q8, p5_meta,
                    sc.routedQ8(), sc.routedMeta(), p5_fold, decoder);
            }
        }
        gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true);

        // Phase 6: Zero-LDS Wave-Uniform Shared Down + Routed Down (wave64 & wave32 portable!)
        {
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)
            constexpr int kSubW = 32;
            constexpr int kSubShift = 5;
            constexpr int kSubsPerCta = 32;
#else
            constexpr int kSubW = 64;
            constexpr int kSubShift = 6;
            constexpr int kSubsPerCta = 16;
#endif
            const int sub_in_cta = tid >> kSubShift;
            const int sub_lane = tid & (kSubW - 1);
            const int sub_gid = bid * kSubsPerCta + sub_in_cta;
            const int total_subs = gdim * kSubsPerCta;
            const int h_tiles = (H + kSubW - 1) >> kSubShift;
            const int fs_blks = Fs >> 5;
            const int fr_blks = Fr >> 5;
            const auto *sh_q8_i4 = reinterpret_cast<const int4 *>(fast_cb::uniformPtr(sc.sharedQ8()));
            const float2 *sh_meta = fast_cb::uniformPtr(sc.sharedMeta());
            const auto *rt_q8_i4 = reinterpret_cast<const int4 *>(fast_cb::uniformPtr(sc.routedQ8()));
            const float2 *rt_meta = fast_cb::uniformPtr(sc.routedMeta());
            const float *slot_wt = fast_cb::uniformPtr(sc.slotWeight());
            float *shared_raw = sc.sharedRaw();

            // Shared Down
            {
                const int sh_kb = __builtin_amdgcn_readfirstlane(
                    (inv.shared_down.k_partitions > 0)
                        ? ((inv.shared_down.k_partitions > fs_blks) ? fs_blks : inv.shared_down.k_partitions)
                        : 1);
                const int sh_stride = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(fs_blks, sh_kb));
                const int sh_parts = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(fs_blks, sh_stride));
                const int sh_row_pairs = (live + 1) >> 1;
                const int sh_dn_tiles = sh_row_pairs * h_tiles;
#pragma unroll 1
                for (int t = sub_gid; t < sh_dn_tiles; t += total_subs)
                {
                    const int rp = t / h_tiles;
                    const int ht = t - rp * h_tiles;
                    const int col = ht * kSubW + sub_lane;
                    if (col < H)
                    {
                        const int r0 = rp << 1;
                        const bool has_r1 = (r0 + 1 < live);
                        const int r1 = has_r1 ? (r0 + 1) : r0;
                        float tot0 = 0.0f, tot1 = 0.0f;
#pragma unroll 1
                        for (int p = 0; p < sh_parts; ++p)
                        {
                            const int b0 = p * sh_stride;
                            const int b1 = (b0 + sh_stride < fs_blks) ? (b0 + sh_stride) : fs_blks;
                            float part0 = 0.0f, part1 = 0.0f;
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                            {
                                const std::size_t m0 = static_cast<std::size_t>(r0) * static_cast<std::size_t>(fs_blks) + static_cast<std::size_t>(b);
                                const std::size_t m1 = static_cast<std::size_t>(r1) * static_cast<std::size_t>(fs_blks) + static_cast<std::size_t>(b);
                                float t0 = 0.0f, t1 = 0.0f;
                                fast_cb_extra::evalQ4568BlockPairRuntime(
                                    inv.shared_down.quantised, b, col, static_cast<std::uint32_t>(H), has_r1,
                                    sh_q8_i4, sh_meta, m0, m1, decoder, t0, t1);
                                part0 = rocm_native_quantised_accumulate_rn(part0, t0);
                                if (has_r1)
                                    part1 = rocm_native_quantised_accumulate_rn(part1, t1);
                            }
                            tot0 = rocm_native_quantised_accumulate_rn(tot0, part0);
                            if (has_r1)
                                tot1 = rocm_native_quantised_accumulate_rn(tot1, part1);
                        }
                        shared_raw[static_cast<std::size_t>(r0) * static_cast<std::size_t>(H) + static_cast<std::size_t>(col)] =
                            rocm_native_quantised_accumulate_rn(0.0f, rocm_native_quantised_weight_route_rn(1.0f, tot0));
                        if (has_r1)
                        {
                            shared_raw[static_cast<std::size_t>(r1) * static_cast<std::size_t>(H) + static_cast<std::size_t>(col)] =
                                rocm_native_quantised_accumulate_rn(0.0f, rocm_native_quantised_weight_route_rn(1.0f, tot1));
                        }
                    }
                }
            }

            // Routed Down
            if (n_active > 0)
            {
                const int rt_kb = __builtin_amdgcn_readfirstlane(
                    (inv.routed_down_k_partitions > 0)
                        ? ((inv.routed_down_k_partitions > fr_blks) ? fr_blks : inv.routed_down_k_partitions)
                        : 1);
                const int rt_stride = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(fr_blks, rt_kb));
                const int rt_parts = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(fr_blks, rt_stride));
                const std::int32_t *g_act_eid = sc.activeExpertIds();
                const std::int32_t *g_act_cnt = sc.activeSlotCounts();
                const std::int16_t *g_act_slots = sc.activeSlots();
                const int routed_tiles = n_active * h_tiles;
#pragma unroll 1
                for (int t = sub_gid; t < routed_tiles; t += total_subs)
                {
                    const int u = t / h_tiles;
                    const int ht = t - u * h_tiles;
                    const int col = ht * kSubW + sub_lane;
                    if (col < H)
                    {
                        const int eid = __builtin_amdgcn_readfirstlane(g_act_eid[u]);
                        const int cnt = __builtin_amdgcn_readfirstlane(g_act_cnt[u]);
                        const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
#pragma unroll 1
                        for (int r0 = 0; r0 < cnt; r0 += 2)
                        {
                            const bool has_r1 = (r0 + 1 < cnt);
                            const int sl0 = __builtin_amdgcn_readfirstlane(static_cast<int>(g_act_slots[u * cap + r0]));
                            const int sl1 = has_r1 ? __builtin_amdgcn_readfirstlane(static_cast<int>(g_act_slots[u * cap + r0 + 1])) : sl0;
                            float tot0 = 0.0f, tot1 = 0.0f;
#pragma unroll 1
                            for (int p = 0; p < rt_parts; ++p)
                            {
                                const int b0 = p * rt_stride;
                                const int b1 = (b0 + rt_stride < fr_blks) ? (b0 + rt_stride) : fr_blks;
                                float part0 = 0.0f, part1 = 0.0f;
#pragma unroll 1
                                for (int b = b0; b < b1; ++b)
                                {
                                    const std::size_t m0 = static_cast<std::size_t>(sl0) * static_cast<std::size_t>(fr_blks) + static_cast<std::size_t>(b);
                                    const std::size_t m1 = static_cast<std::size_t>(sl1) * static_cast<std::size_t>(fr_blks) + static_cast<std::size_t>(b);
                                    float t0 = 0.0f, t1 = 0.0f;
                                    fast_cb_extra::evalFlexBlockPairRows<RoutedDnCB>(
                                        ed.down, b, col, static_cast<std::uint32_t>(H), has_r1,
                                        rt_q8_i4, rt_meta, m0, m1, decoder, t0, t1);
                                    part0 = rocm_native_quantised_accumulate_rn(part0, t0);
                                    if (has_r1)
                                        part1 = rocm_native_quantised_accumulate_rn(part1, t1);
                                }
                                tot0 = rocm_native_quantised_accumulate_rn(tot0, part0);
                                if (has_r1)
                                    tot1 = rocm_native_quantised_accumulate_rn(tot1, part1);
                            }
                            const float w0 = __uint_as_float(fast_cb::loadG32<false>(slot_wt + sl0));
                            inv.route_partials[static_cast<std::size_t>(sl0) * static_cast<std::size_t>(H) + static_cast<std::size_t>(col)] =
                                rocm_native_quantised_weight_route_rn(w0, tot0);
                            if (has_r1)
                            {
                                const float w1 = __uint_as_float(fast_cb::loadG32<false>(slot_wt + sl1));
                                inv.route_partials[static_cast<std::size_t>(sl1) * static_cast<std::size_t>(H) + static_cast<std::size_t>(col)] =
                                    rocm_native_quantised_weight_route_rn(w1, tot1);
                            }
                        }
                    }
                }
            }
        }
        gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true);

        // Phase 7: Deterministic Ascending RouteFold + SharedGateAdd
        {
            const std::uint8_t *slot_loc = fast_cb::uniformPtr(sc.slotIsLocal());
            const float *shared_gate_vals = fast_cb::uniformPtr(sc.sharedGateVals());
            const float *shared_raw = fast_cb::uniformPtr(sc.sharedRaw());
            const int total_elems = cap * H;
            for (int idx = bid * kThreads1024 + tid; idx < total_elems; idx += gdim * kThreads1024)
            {
                const int row = idx / H;
                const int col = idx - row * H;
                if (row < live)
                {
                    const int slot_base = row * top_k;
                    const float sh_raw_v = __uint_as_float(fast_cb::loadG32<false>(shared_raw + idx));
                    const float sh_gate_v = __uint_as_float(fast_cb::loadG32<false>(shared_gate_vals + row));
                    const float *rp_base = inv.route_partials +
                        static_cast<std::size_t>(slot_base) * static_cast<std::size_t>(H) +
                        static_cast<std::size_t>(col);
                    float routed = 0.0f;
#pragma unroll 1
                    for (int route = 0; route < top_k; ++route)
                    {
                        const float c = (slot_loc[slot_base + route] != 0u)
                            ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(route) * static_cast<std::size_t>(H)))
                            : 0.0f;
                        routed = rocm_native_quantised_accumulate_rn(routed, c);
                    }
                    const float sh_gated = device_fp32_contract::multiply(sh_gate_v, sh_raw_v);
                    if (inv.routed_out) inv.routed_out[idx] = routed;
                    if (inv.shared_output) inv.shared_output[idx] = sh_gated;
                    inv.combined_out[idx] = device_fp32_contract::add(routed, sh_gated);
                }
                else
                {
                    if (inv.routed_out) inv.routed_out[idx] = 0.0f;
                    if (inv.shared_output) inv.shared_output[idx] = 0.0f;
                    inv.combined_out[idx] = 0.0f;
                }
            }
        }
    }

} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
