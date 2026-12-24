/**
 * @file ROCmRetainedPrefillHCFFNFlexCommon.hip.inc
 * @brief Shared 3-CTA/CU zero-spill persistent prefill HC+FFN+MoE kernel template supporting
 *        arbitrary `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}` HC & Shared codebooks paired with
 *        compile-time specialized fast routed `(GateUpCB, DownCB)` MoE kernels.
 */
#pragma once

#define LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_SHARED_DN_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_Q45K 1
#include "ROCmRetainedPrefillFastMix.cuh"
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFast.hip.inc"
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_EXTRA_MOE) && LLAMINAR_PREFILL_HCFFN_ENABLE_EXTRA_MOE
#include "ROCmRetainedPrefillHCFFNMoEFastExtra.hip.inc"
#endif
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

namespace
{
    template <bool ShortChunk>
    __device__ __forceinline__ void runHCFFNQ4568DownGemm(
        PrefillHCFFNShared &smem,
        const int8_t *__restrict__ norm_q8,
        const float *__restrict__ norm_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst,
        int M,
        int N,
        int K,
        int SK,
        int plane_stride_rows) noexcept
    {
        const int cb = __builtin_amdgcn_readfirstlane(static_cast<int>(W.codebook_id));
        const int m_t = q8MTiles<ShortChunk>(M);
        const int tiles64 = m_t * ((N + 63) >> 6) * SK;
        if (cb == 19)
        {
            const int tiles = m_t * q8NTiles<ShortChunk>(N) * SK;
            phaseQ8GemmDispatch<ShortChunk>(
                smem, norm_q8, norm_scales, W, dst, M, N, K, SK, 0, tiles, plane_stride_rows);
        }
        else if (cb == 8)
        {
            if constexpr (ShortChunk)
                prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                    &smem, norm_q8, norm_scales, W, dst, nullptr, M, N, K, SK, 0, tiles64, plane_stride_rows);
            else
                prefill_fast_q6k::phaseQ6KGemm64x64<false>(
                    &smem, norm_q8, norm_scales, W, dst, nullptr, M, N, K, SK, 0, tiles64, plane_stride_rows);
        }
        else if (cb == 7)
        {
            if constexpr (ShortChunk)
                prefill_fast_dense::phaseFastDenseGemm32x64K2<7, false>(
                    &smem, norm_q8, norm_scales, W, dst, nullptr, M, N, K, SK, 0, tiles64, plane_stride_rows);
            else
                prefill_fast_dense::phaseFastDenseGemm64x64<7, false>(
                    &smem, norm_q8, norm_scales, W, dst, nullptr, M, N, K, SK, 0, tiles64, plane_stride_rows);
        }
        else
        {
            if constexpr (ShortChunk)
                prefill_fast_dense::phaseFastDenseGemm32x64K2<5, false>(
                    &smem, norm_q8, norm_scales, W, dst, nullptr, M, N, K, SK, 0, tiles64, plane_stride_rows);
            else
                prefill_fast_dense::phaseFastDenseGemm64x64<5, false>(
                    &smem, norm_q8, norm_scales, W, dst, nullptr, M, N, K, SK, 0, tiles64, plane_stride_rows);
        }
    }

    template <bool ShortChunk, int GateUpCB, int DownCB>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillHCFFNFlexKernel(PrefillHCFFNInvocation inv)
    {
        __shared__ PrefillHCFFNShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0 && !inv.mapped_route_slots_mode)
            return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };

        if (live_rows > 0)
        {
            // Phases 1..3: SP-HC fast skip OR full mixed {Q4_K, Q5_K, Q6_K, Q8_0} HC prefix
            bool p3_fused = false;
            if (__builtin_amdgcn_readfirstlane(inv.skip_hc_prefix ? 1 : 0) != 0)
            {
                auto *skip_sh_sc = reinterpret_cast<float *>(sp(kOffSharedGateSc));
                auto *skip_gdot = skip_sh_sc + static_cast<std::size_t>(inv.row_capacity);
                p3_fused = phaseSkipHCPrefixQuantizeMixedSumGate<false, ShortChunk, false>(
                    inv, smem, live_rows,
                    reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                    reinterpret_cast<float *>(sp(kOffMixedScales)),
                    reinterpret_cast<std::int32_t *>(sp(kOffMixedSums)),
                    skip_sh_sc, skip_gdot,
                    reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts)),
                    reinterpret_cast<std::int32_t *>(sp(kOffCtrl)));
                prefillGridSync<3u>(inv.scratch);
            }
            else
            {
                {
                    auto *inj_partials = reinterpret_cast<float *>(sp(kOffInjPartials));
                    auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.row_capacity) * 16u;
                    phase1HCWriteNormQ8Inj<true, false>(
                        inv, smem, live_rows,
                        reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
                        reinterpret_cast<float *>(sp(kOffNormScales)),
                        inj_partials, inv_rms_buf, /*skip_norm_fp32_store=*/false, 0u);
                }
                prefillGridSync<0u>(inv.scratch);

                // Phase 1b (Injection) + Phase 2 (HC Down across {Q4_K, Q5_K, Q6_K, Q8_0})
                {
                    auto *norm_q8 = reinterpret_cast<const int8_t *>(sp(kOffNormQ8));
                    auto *norm_scales = reinterpret_cast<const float *>(sp(kOffNormScales));
                    if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised && inv.hc_injection_out)
                    {
                        prefill_fast_mix::phaseFastQ4568SmallN4(
                            norm_q8, norm_scales, inv.hc_injection.quantised,
                            inv.hc_injection_out, live_rows, inv.hidden * 4);
                    }
                    else
                    {
                        PrefillDecoder decoder(inv.iq_tables);
                        phase1bInjectExport<false, false>(
                            inv, decoder, reinterpret_cast<const float *>(sp(kOffInjPartials)),
                            norm_q8, norm_scales, live_rows, (inv.hidden * 4) >> 5);
                    }
                    const int down_sk = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
                    runHCFFNQ4568DownGemm<ShortChunk>(
                        smem, norm_q8, norm_scales, inv.hc_down.quantised,
                        reinterpret_cast<float *>(sp(kOffDownPartials)),
                        live_rows, inv.low_rank, inv.hidden * 4, down_sk, live_rows);
                }
                prefillGridSync<1u>(inv.scratch);

                // Phase 2b: Split-K Reduce + /4-SiLU + TwoTermQ8
                phase2bDownReducePublish(
                    inv, reinterpret_cast<const float *>(sp(kOffDownPartials)),
                    live_rows, selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5),
                    reinterpret_cast<int8_t *>(sp(kOffDownP)),
                    reinterpret_cast<float *>(sp(kOffDownPs)),
                    reinterpret_cast<int8_t *>(sp(kOffDownR)),
                    reinterpret_cast<float *>(sp(kOffDownRs)));
                prefillGridSync<2u>(inv.scratch);

                // Phase 3: TwoTermQ8 HC_Up across {Q4_K, Q5_K, Q6_K, Q8_0} + ResidualRead + Q8 + SharedGateDot
                prefill_fast_mix::phaseFastQ4568TwoTermHCUp(
                    &smem,
                    reinterpret_cast<const int8_t *>(sp(kOffDownP)),
                    reinterpret_cast<const float *>(sp(kOffDownPs)),
                    reinterpret_cast<const int8_t *>(sp(kOffDownR)),
                    reinterpret_cast<const float *>(sp(kOffDownRs)),
                    inv.hc_up.quantised, inv.hc_read_logits_out,
                    live_rows, inv.hidden * 4, inv.low_rank >> 5);
                prefillGridSync<3u>(inv.scratch);
                phase3bResidualReadQ8SumSharedGate(
                    inv, smem, live_rows,
                    reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                    reinterpret_cast<float *>(sp(kOffMixedScales)),
                    reinterpret_cast<std::int32_t *>(sp(kOffMixedSums)),
                    reinterpret_cast<float *>(sp(kOffSharedGateSc)),
                    reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts)),
                    reinterpret_cast<std::int32_t *>(sp(kOffCtrl)));
                prefillGridSync<4u>(inv.scratch);
            }

            // Phase 4a: Router + Shared Gate + Shared Up ({Q4_K, Q5_K, Q6_K, Q8_0})
            {
                const bool rt_is_q8 = (inv.router_weights.encoding == WeightEncoding::NativeQuantised);
                const int rt_k_tiles = (rt_is_q8 || inv.router_weights.encoding == WeightEncoding::FP16)
                    ? (inv.hidden / 32) : (inv.hidden / 16);
                const int router_sk = selectRouterSplitK(live_rows, rt_k_tiles, rt_is_q8 && ShortChunk);
                const int compact_plane_stride = splitKCompactPlaneStrideRows(live_rows);
                int router_tiles = 0;
                if (rt_is_q8)
                {
                    const int mTiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(live_rows));
                    const int nTiles = __builtin_amdgcn_readfirstlane(q8NTiles<ShortChunk>(inv.num_experts));
                    router_tiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles * router_sk);
                    phaseQ8GemmDispatch<ShortChunk>(
                        smem,
                        reinterpret_cast<const int8_t *>(sp(kOffMixedQ8)),
                        reinterpret_cast<const float *>(sp(kOffMixedScales)),
                        inv.router_weights.quantised,
                        reinterpret_cast<float *>(sp(kOffRouterPartials)),
                        live_rows, inv.num_experts, inv.hidden, router_sk, 0, router_tiles, compact_plane_stride);
                }
                else
                {
                    router_tiles = __builtin_amdgcn_readfirstlane(
                        ((live_rows + 63) >> 6) * ((inv.num_experts + 63) >> 6) * router_sk);
                    phase4aRouterGemm(
                        inv, smem, live_rows, router_sk,
                        reinterpret_cast<float *>(sp(kOffRouterPartials)));
                }

                const int g_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.shared_gate.quantised.codebook_id));
                const int u_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.shared_up.quantised.codebook_id));
                const bool sh_q6k_short = ShortChunk && (g_cb == 8 && u_cb == 8);
                const int sh_sk = selectSharedGateUpSplitK(live_rows, inv.hidden >> 5, inv.shared_intermediate, sh_q6k_short);
                const int m_tiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(live_rows));
                int tile_cursor = router_tiles;
                #pragma unroll 1
                for (int pass = 0; pass < 2; ++pass)
                {
                    auto *mixed_q8 = reinterpret_cast<const int8_t *>(sp(kOffMixedQ8));
                    auto *mixed_scales = reinterpret_cast<const float *>(sp(kOffMixedScales));
                    const auto &w = (pass == 0) ? inv.shared_gate.quantised : inv.shared_up.quantised;
                    float *out_p = reinterpret_cast<float *>(sp(pass == 0 ? kOffSharedGatePartials : kOffSharedUpPartials));
                    const int w_cb = (pass == 0) ? g_cb : u_cb;
                    const int n_tiles = __builtin_amdgcn_readfirstlane(
                        (w_cb == 19) ? q8NTiles<ShortChunk>(inv.shared_intermediate) : ((inv.shared_intermediate + 63) >> 6));
                    const int proj_tiles = __builtin_amdgcn_readfirstlane(m_tiles * n_tiles * sh_sk);
                    const int tb = tile_cursor;
                    const int te = tb + proj_tiles;
                    tile_cursor = te;
                    if (w_cb == 8)
                    {
                        if constexpr (ShortChunk)
                            prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                                &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                        else
                            prefill_fast_q6k::phaseQ6KGemm64x64<false>(
                                &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                    }
                    else if (w_cb == 7)
                    {
                        if constexpr (ShortChunk)
                            prefill_fast_dense::phaseFastDenseGemm32x64K2<7, false>(
                                &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                        else
                            prefill_fast_dense::phaseFastDenseGemm64x64<7, false>(
                                &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                    }
                    else if (w_cb == 5)
                    {
                        if constexpr (ShortChunk)
                            prefill_fast_dense::phaseFastDenseGemm32x64K2<5, false>(
                                &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                        else
                            prefill_fast_dense::phaseFastDenseGemm64x64<5, false>(
                                &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                    }
                    else
                    {
                        phaseQ8GemmDispatch<ShortChunk>(
                            smem, mixed_q8, mixed_scales, w, out_p,
                            live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                    }
                }
            }
            prefillGridSync<5u>(inv.scratch);

            // Phase 4b: Router Top-K + SharedGateDot Reduce + Shared SwiGLU-Q8
            {
                const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
                const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
                const bool rt_is_q8 = (inv.router_weights.encoding == WeightEncoding::NativeQuantised);
                const int rt_k_tiles = (rt_is_q8 || inv.router_weights.encoding == WeightEncoding::FP16)
                    ? (inv.hidden / 32) : (inv.hidden / 16);
                const int router_sk = selectRouterSplitK(live_rows, rt_k_tiles, rt_is_q8 && ShortChunk);
                auto *shared_gate_sc = reinterpret_cast<float *>(sp(kOffSharedGateSc));
                auto *gdot_partials = shared_gate_sc + static_cast<std::size_t>(inv.row_capacity);
                phase4bRouterTopKCount<ShortChunk, false>(
                    inv, smem, live_rows, router_sk,
                    reinterpret_cast<const float *>(sp(kOffRouterPartials)),
                    local_mask,
                    reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts)),
                    shared_gate_sc, gdot_partials, p3_fused, false);

                const int g_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.shared_gate.quantised.codebook_id));
                const int u_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.shared_up.quantised.codebook_id));
                const bool sh_q6k_short = ShortChunk && (g_cb == 8 && u_cb == 8);
                const int sh_sk = selectSharedGateUpSplitK(live_rows, inv.hidden >> 5, inv.shared_intermediate, sh_q6k_short);
                phase6aSharedSwiGLUQ8(
                    inv,
                    reinterpret_cast<const float *>(sp(kOffSharedGatePartials)),
                    reinterpret_cast<const float *>(sp(kOffSharedUpPartials)),
                    live_rows, sh_sk,
                    reinterpret_cast<int8_t *>(sp(kOffSharedActQ8)),
                    reinterpret_cast<float *>(sp(kOffSharedActScales)));
            }
            prefillGridSync<6u>(inv.scratch);
        }

        if (inv.mapped_route_slots_mode)
        {
            phase4bPublishMappedRuntimeRoutes(inv, live_rows);
            const auto *mixed_q8_wire = reinterpret_cast<const std::int8_t *>(sp(kOffMixedQ8));
            const auto *mixed_scales_wire = reinterpret_cast<const float *>(sp(kOffMixedScales));
            const DeviceMoEPlacementBank *disp_bank = resolveRuntimePlacementBank(inv.runtime_layer);
            const std::uint8_t *disp_local_mask = disp_bank ? disp_bank->local_compute_mask : nullptr;
            const bool has_ticket = inv.mapped_ticket_publish.valid();
            const bool has_batch =
                (inv.dispatch_batch_lanes != nullptr && inv.dispatch_batch_lane_count > 0u);
            const bool overlap_meta_and_ticket =
                has_ticket && has_batch && (inv.dispatch_batch_lane_count < gridDim.x);
            if (overlap_meta_and_ticket && blockIdx.x < inv.dispatch_batch_lane_count)
                packDispatchMetadataPrefillInline(inv.dispatch_batch_lanes[blockIdx.x].pack, smem);
            if (has_ticket)
            {
                ::llaminar2::rocm::mapped_overlay_device::cooperativePublishMappedDispatchTicket<true, true>(
                    inv.mapped_ticket_publish, live_rows,
                    [&]() { prefillGridSync<12u>(inv.scratch); },
                    mixed_q8_wire, mixed_scales_wire,
                    inv.mapped_ticket_wire_encoding_dst, disp_local_mask,
                    overlap_meta_and_ticket ? inv.dispatch_batch_lane_count : 0u,
                    overlap_meta_and_ticket ? (gridDim.x - inv.dispatch_batch_lane_count) : gridDim.x);
            }
            if (has_batch)
                inlinePublishPrefillDispatchBatch(inv, smem, mixed_q8_wire, mixed_scales_wire, overlap_meta_and_ticket);
            if (inv.routes_ready_flag != nullptr)
            {
                prefillGridSync<13u>(inv.scratch);
                if (blockIdx.x == 0u && threadIdx.x == 0u)
                {
                    __threadfence();
                    __hip_atomic_store(inv.routes_ready_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }

        if (live_rows > 0)
        {
            // Phase 4c + Shared Down in parallel ({Q4_K, Q5_K, Q6_K, Q8_0})
            {
                const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
                const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
                phase4cBuildCompactDirectory<ShortChunk>(
                    inv, smem, local_mask,
                    reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts)),
                    reinterpret_cast<std::int32_t *>(sp(kOffExpertOffsets)),
                    reinterpret_cast<std::int32_t *>(sp(kOffWriteHeads)),
                    reinterpret_cast<std::uint32_t *>(sp(kOffCompactTiles)),
                    reinterpret_cast<std::int32_t *>(sp(kOffCtrl)));
            }
            {
                auto *sh_act_q8 = reinterpret_cast<const int8_t *>(sp(kOffSharedActQ8));
                auto *sh_act_sc = reinterpret_cast<const float *>(sp(kOffSharedActScales));
                const int sd_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.shared_down.quantised.codebook_id));
                const int sd_m_tiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(live_rows));
                const int sd_64_tiles = __builtin_amdgcn_readfirstlane(sd_m_tiles * ((inv.hidden + 63) >> 6));
                if (sd_cb == 8)
                {
                    if constexpr (ShortChunk)
                        prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                            &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                            inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                            1, 1, 1 + sd_64_tiles, inv.row_capacity);
                    else
                        prefill_fast_q6k::phaseQ6KGemm64x64<false>(
                            &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                            inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                            1, 1, 1 + sd_64_tiles, inv.row_capacity);
                }
                else if (sd_cb == 7)
                {
                    if constexpr (ShortChunk)
                        prefill_fast_dense::phaseFastDenseGemm32x64K2<7, false>(
                            &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                            inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                            1, 1, 1 + sd_64_tiles, inv.row_capacity);
                    else
                        prefill_fast_dense::phaseFastDenseGemm64x64<7, false>(
                            &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                            inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                            1, 1, 1 + sd_64_tiles, inv.row_capacity);
                }
                else if (sd_cb == 5)
                {
                    if constexpr (ShortChunk)
                        prefill_fast_dense::phaseFastDenseGemm32x64K2<5, false>(
                            &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                            inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                            1, 1, 1 + sd_64_tiles, inv.row_capacity);
                    else
                        prefill_fast_dense::phaseFastDenseGemm64x64<5, false>(
                            &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                            inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                            1, 1, 1 + sd_64_tiles, inv.row_capacity);
                }
                else
                {
                    const int sh_dn_tiles = __builtin_amdgcn_readfirstlane(sd_m_tiles * q8NTiles<ShortChunk>(inv.hidden));
                    phaseQ8GemmDispatch<ShortChunk, true>(
                        smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                        inv.shared_output, live_rows, inv.hidden, inv.shared_intermediate,
                        1, 1, 1 + sh_dn_tiles, inv.row_capacity);
                }
            }
            prefillGridSync<7u>(inv.scratch);

            // Phase 5: Slot-Index Scatter
            {
                const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
                const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
                phase5aScatterSlotIds(inv, live_rows, local_mask);
            }
            prefillGridSync<8u>(inv.scratch);

            // Phase 6: Dynamic-Claimed Wave-Contiguous Routed Gate+Up
            bool p6_fused_act = false;
            {
                const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
                const DeviceMoEExpertDescriptor *bank_experts = bank ? bank->experts : nullptr;
                const auto *ctrl = reinterpret_cast<const std::int32_t *>(sp(kOffCtrl));
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_EXTRA_MOE) && LLAMINAR_PREFILL_HCFFN_ENABLE_EXTRA_MOE
                if constexpr (GateUpCB == 10 || GateUpCB == 17)
                    p6_fused_act = phase6bRoutedGateUpSpecial<ShortChunk, GateUpCB>(inv, smem, bank_experts, ctrl[2]);
                else
                    p6_fused_act = phase6bRoutedGateUpFast<ShortChunk, GateUpCB, DownCB>(inv, smem, bank_experts, ctrl[2]);
#else
                p6_fused_act = phase6bRoutedGateUpFast<ShortChunk, GateUpCB, DownCB>(inv, smem, bank_experts, ctrl[2]);
#endif
            }
            prefillGridSync<9u>(inv.scratch);

            if (!p6_fused_act)
            {
                const auto *ctrl = reinterpret_cast<const std::int32_t *>(sp(kOffCtrl));
                const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * inv.top_k;
                const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, inv.routed_intermediate);
                const std::size_t q8_bytes = align64(max_slots * inv.routed_intermediate);
                const std::size_t sc_bytes = align64(max_slots * (inv.routed_intermediate >> 5) * sizeof(float));
                auto *b2 = sp(kOffRoutedGateOut);
                phase7aRoutedSwiGLUQ8Sum(
                    inv, ctrl[3],
                    reinterpret_cast<const float *>(b2),
                    reinterpret_cast<const float *>(b2 + gu_bytes),
                    reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes),
                    reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes),
                    reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes));
                prefillGridSync<10u>(inv.scratch);
            }

            // Phase 8: Dynamic-Claimed Wave-Contiguous Routed Down -> route_partials
            {
                const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
                const DeviceMoEExpertDescriptor *bank_experts = bank ? bank->experts : nullptr;
                const auto *ctrl = reinterpret_cast<const std::int32_t *>(sp(kOffCtrl));
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_EXTRA_MOE) && LLAMINAR_PREFILL_HCFFN_ENABLE_EXTRA_MOE
                if constexpr (DownCB == 10 || DownCB == 17)
                    phase8RoutedDownSpecial<ShortChunk, DownCB>(inv, smem, bank_experts, ctrl[2], ctrl[4]);
                else
                    phase8RoutedDownFast<ShortChunk, DownCB>(inv, smem, bank_experts, ctrl[2], ctrl[4]);
#else
                phase8RoutedDownFast<ShortChunk, DownCB>(inv, smem, bank_experts, ctrl[2], ctrl[4]);
#endif
            }
            prefillGridSync<11u>(inv.scratch);
        }

        // Phase 9: Deterministic RouteFold + SharedGateAdd (or Mapped Finalize)
        {
            const DeviceMoEPlacementBank *bank =
                live_rows > 0 ? resolveRuntimePlacementBank(inv.runtime_layer) : nullptr;
            const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
            if (inv.mapped_route_slots_mode)
                phase9MappedFinalize(inv, live_rows, local_mask);
            else
                phase9FoldAndSharedGateAdd(
                    inv, smem, live_rows, local_mask,
                    reinterpret_cast<const float *>(sp(kOffSharedGateSc)));
        }
    }
} // namespace
} // namespace llaminar2::rocm::retained_prefill_hc_ffn
