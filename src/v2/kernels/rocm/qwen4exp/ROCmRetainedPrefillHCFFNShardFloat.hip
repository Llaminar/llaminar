/**
 * @file ROCmRetainedPrefillHCFFNShardFloat.hip
 * @brief 3-CTA/CU zero-spill BF16/FP16/FP32 + Q8_0 mixed shard for ROCm persistent
 *        prefill HC+Router+Shared+Routed MoE megakernel.
 *
 * Covers BOTH:
 *   - FloatingRouted == false: `UD-Q8_K_XL` layers 0..39 (BF16 HC_Up / Shared + Q8_0 HC_Down / Routed)
 *   - FloatingRouted == true : `UD-Q8_K_XL` blk.40 MTP0 & full `BF16` models (BF16/FP16/FP32 Routed MoE)
 */
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastFloat.cuh"
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFast.hip.inc"
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

namespace
{
    union alignas(16) PrefillHCFFNFloatShared
    {
        PrefillHCFFNShared base;
        prefill_fast_float::FloatGemm64x64Shared fgemm;
        prefill_fast_float::FloatRoutedGateUpShared rgu;
        prefill_fast_float::FloatRoutedDownShared rdn;
    };
    static_assert(sizeof(PrefillHCFFNFloatShared) <= 21504u,
                  "PrefillHCFFNFloatShared must fit 21,504 B (3 CTAs/CU on gfx906)");

    __device__ __forceinline__ prefill_fast_float::FloatWeightDtype toFloatDtype(WeightEncoding enc) noexcept
    {
        if (enc == WeightEncoding::FP32) return prefill_fast_float::FloatWeightDtype::FP32;
        if (enc == WeightEncoding::BF16) return prefill_fast_float::FloatWeightDtype::BF16;
        return prefill_fast_float::FloatWeightDtype::FP16;
    }

    __device__ __forceinline__ prefill_fast_float::FloatWeightDtype toRoutedFloatDtype(
        DeviceMoEWeightFormat fmt) noexcept
    {
        if (fmt == DeviceMoEWeightFormat::FP32) return prefill_fast_float::FloatWeightDtype::FP32;
        if (fmt == DeviceMoEWeightFormat::BF16) return prefill_fast_float::FloatWeightDtype::BF16;
        return prefill_fast_float::FloatWeightDtype::FP16;
    }

    template <bool ShortChunk, bool NTStore = false>
    __device__ __forceinline__ int runHCFFNMixedGemm(
        PrefillHCFFNFloatShared &smem,
        const float *__restrict__ a_fp32,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const MatrixOperand &op,
        float *__restrict__ dst,
        int M,
        int N,
        int K,
        int SK,
        int plane_stride_rows,
        int tile_begin = 0) noexcept
    {
        if (op.encoding == WeightEncoding::NativeQuantised)
        {
            const int tiles = q8MTiles<ShortChunk>(M) * q8NTiles<ShortChunk>(N) * SK;
            phaseQ8GemmDispatch<ShortChunk, NTStore>(
                smem.base, a_q8, a_scales, op.quantised,
                dst, M, N, K, SK, tile_begin, tile_begin + tiles, plane_stride_rows);
            return tiles;
        }
        else
        {
            const int tiles = prefill_fast_float::floatGemm64x64TileCount(M, N, SK);
            prefill_fast_float::phasePrefillFloatGemm64x64<false>(
                smem.fgemm, a_fp32, op.floating_weights, toFloatDtype(op.encoding),
                dst, nullptr, M, N, K, SK, tile_begin, tile_begin + tiles, plane_stride_rows);
            return tiles;
        }
    }

    /** @brief Reduce shared Gate+Up split-K partials -> FP32 SwiGLU written into plane-0 of gate_partials. */
    __device__ __forceinline__ void phase6aSharedSwiGLUFP32InPlace(
        const PrefillHCFFNInvocation &inv,
        float *__restrict__ gate_partials,
        const float *__restrict__ up_partials,
        int live_rows,
        int sh_sk) noexcept
    {
        const int tid = freshTid();
        const int Fs = __builtin_amdgcn_readfirstlane(inv.shared_intermediate);
        const int total = live_rows * Fs;
        const std::size_t sh_plane_stride =
            static_cast<std::size_t>(splitKCompactPlaneStrideRows(live_rows)) * static_cast<std::size_t>(Fs);
        const int gtid = static_cast<int>(blockIdx.x) * kThreads + tid;
        const int gstride = static_cast<int>(gridDim.x) * kThreads;
        for (int idx = gtid; idx < total; idx += gstride)
        {
            const std::size_t base_off = static_cast<std::size_t>(idx);
            float g = 0.0f, u = 0.0f;
            #pragma unroll 1
            for (int s = 0; s < sh_sk; ++s)
            {
                const std::size_t off = base_off + static_cast<std::size_t>(s) * sh_plane_stride;
                g += gate_partials[off];
                u += up_partials[off];
            }
            gate_partials[base_off] = (g / (1.0f + __expf(-g))) * u;
        }
    }

    template <bool ShortChunk, bool FloatingRouted>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillHCFFNFloatKernel(PrefillHCFFNInvocation inv)
    {
        __shared__ PrefillHCFFNFloatShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0 && !inv.mapped_route_slots_mode)
            return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };

        if (live_rows > 0)
        {
            // Phases 1..3: HC Prefix (or SP-HC fast skip)
            bool p3_fused = false;
            if (__builtin_amdgcn_readfirstlane(inv.skip_hc_prefix ? 1 : 0) != 0)
            {
                auto *skip_sh_sc = reinterpret_cast<float *>(sp(kOffSharedGateSc));
                auto *skip_gdot = skip_sh_sc + static_cast<std::size_t>(inv.row_capacity);
                p3_fused = phaseSkipHCPrefixQuantizeMixedSumGate<false, ShortChunk, false>(
                    inv, smem.base, live_rows,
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
                auto *inj_partials = reinterpret_cast<float *>(sp(kOffInjPartials));
                auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.row_capacity) * 16u;
                phase1HCWriteNormQ8Inj<ShortChunk, false>(
                    inv, smem.base, live_rows,
                    reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<float *>(sp(kOffNormScales)),
                    inj_partials, inv_rms_buf, /*skip_norm_fp32_store=*/false, 0u);
                prefillGridSync<0u>(inv.scratch);

                // Phase 1b (Injection) + Phase 2 (HC Down)
                const int down_sk = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
                {
                    PrefillDecoder decoder(inv.iq_tables);
                    auto *norm_q8 = reinterpret_cast<int8_t *>(sp(kOffNormQ8));
                    auto *norm_scales = reinterpret_cast<float *>(sp(kOffNormScales));
                    phase1bInjectExport<false, true>(
                        inv, decoder, inj_partials, norm_q8, norm_scales, live_rows, (inv.hidden * 4) >> 5);
                    runHCFFNMixedGemm<ShortChunk, false>(
                        smem, inv.hc_normalized_out, norm_q8, norm_scales,
                        inv.hc_down, reinterpret_cast<float *>(sp(kOffDownPartials)),
                        live_rows, inv.low_rank, inv.hidden * 4, down_sk, live_rows);
                }
                prefillGridSync<1u>(inv.scratch);

                // Phase 2b: HC Down Reduce + /4-SiLU + TwoTermQ8
                phase2bDownReducePublish(
                    inv, reinterpret_cast<const float *>(sp(kOffDownPartials)),
                    live_rows, down_sk,
                    reinterpret_cast<int8_t *>(sp(kOffDownP)),
                    reinterpret_cast<float *>(sp(kOffDownPs)),
                    reinterpret_cast<int8_t *>(sp(kOffDownR)),
                    reinterpret_cast<float *>(sp(kOffDownRs)));
                prefillGridSync<2u>(inv.scratch);

                // Phase 3: HC Up + ResidualRead + SingleQ8 + A_sum + SharedGateDot
                if (inv.hc_up.encoding == WeightEncoding::NativeQuantised && inv.hc_up_two_term)
                {
                    PrefillDecoder decoder(inv.iq_tables);
                    p3_fused = phase3FusedHCUpReadQ8Sum<false, ShortChunk, false>(inv, smem.base, decoder, live_rows);
                    prefillGridSync<3u>(inv.scratch);
                    if (!p3_fused)
                    {
                        phase3bResidualReadQ8SumSharedGate(
                            inv, smem.base, live_rows,
                            reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                            reinterpret_cast<float *>(sp(kOffMixedScales)),
                            reinterpret_cast<std::int32_t *>(sp(kOffMixedSums)),
                            reinterpret_cast<float *>(sp(kOffSharedGateSc)),
                            reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts)),
                            reinterpret_cast<std::int32_t *>(sp(kOffCtrl)));
                        prefillGridSync<4u>(inv.scratch);
                    }
                    else if (blockIdx.x == 0u)
                    {
                        const int ztid = freshTid();
                        auto *ec = reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts));
                        auto *ct = reinterpret_cast<std::int32_t *>(sp(kOffCtrl));
                        for (int e = ztid; e < inv.num_experts; e += kThreads) ec[e] = 0;
                        if (ztid < 6) ct[ztid] = 0;
                    }
                }
                else
                {
                    const int up_tiles = prefill_fast_float::floatGemm64x64TileCount(live_rows, inv.hidden * 4, 1);
                    prefill_fast_float::phasePrefillFloatGemm64x64<false>(
                        smem.fgemm, inv.hc_activated_down_out,
                        inv.hc_up.floating_weights, toFloatDtype(inv.hc_up.encoding),
                        inv.hc_read_logits_out, nullptr, live_rows, inv.hidden * 4, inv.low_rank,
                        1, 0, up_tiles, inv.row_capacity);
                    prefillGridSync<3u>(inv.scratch);
                    phase3bResidualReadQ8SumSharedGate(
                        inv, smem.base, live_rows,
                        reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                        reinterpret_cast<float *>(sp(kOffMixedScales)),
                        reinterpret_cast<std::int32_t *>(sp(kOffMixedSums)),
                        reinterpret_cast<float *>(sp(kOffSharedGateSc)),
                        reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts)),
                        reinterpret_cast<std::int32_t *>(sp(kOffCtrl)));
                    prefillGridSync<4u>(inv.scratch);
                }
            }

            // Phase 4a: Router + Shared Gate + Shared Up
            const bool rt_is_q8 = (inv.router_weights.encoding == WeightEncoding::NativeQuantised);
            const int rt_k_tiles = (rt_is_q8 || inv.router_weights.encoding == WeightEncoding::FP16)
                ? (inv.hidden / 32) : (inv.hidden / 16);
            const int router_sk = selectRouterSplitK(live_rows, rt_k_tiles, rt_is_q8 && ShortChunk);
            const int compact_plane_stride = splitKCompactPlaneStrideRows(live_rows);
            const int sh_sk = selectSharedGateUpSplitK(live_rows, inv.hidden >> 5, inv.shared_intermediate, false);
            {
                auto *mixed_q8 = reinterpret_cast<const int8_t *>(sp(kOffMixedQ8));
                auto *mixed_scales = reinterpret_cast<const float *>(sp(kOffMixedScales));
                if (rt_is_q8)
                {
                    const int router_tiles = q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.num_experts) * router_sk;
                    phaseQ8GemmDispatch<ShortChunk>(
                        smem.base, mixed_q8, mixed_scales, inv.router_weights.quantised,
                        reinterpret_cast<float *>(sp(kOffRouterPartials)),
                        live_rows, inv.num_experts, inv.hidden, router_sk, 0, router_tiles, compact_plane_stride);
                }
                else
                {
                    phase4aRouterGemm(
                        inv, smem.base, live_rows, router_sk,
                        reinterpret_cast<float *>(sp(kOffRouterPartials)));
                }
                const float *ffn_in_fp32 = inv.ffn_normalized_out ? inv.ffn_normalized_out : inv.hc_mixed_out;
                const int t_shg = runHCFFNMixedGemm<ShortChunk, false>(
                    smem, ffn_in_fp32, mixed_q8, mixed_scales, inv.shared_gate,
                    reinterpret_cast<float *>(sp(kOffSharedGatePartials)),
                    live_rows, inv.shared_intermediate, inv.hidden, sh_sk, compact_plane_stride, 0);
                (void)runHCFFNMixedGemm<ShortChunk, false>(
                    smem, ffn_in_fp32, mixed_q8, mixed_scales, inv.shared_up,
                    reinterpret_cast<float *>(sp(kOffSharedUpPartials)),
                    live_rows, inv.shared_intermediate, inv.hidden, sh_sk, compact_plane_stride, t_shg);
            }
            prefillGridSync<5u>(inv.scratch);

            // Phase 4b: Router Top-K + Shared SwiGLU (FP32 in-place if shared_down is float, else Q8)
            {
                const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
                const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
                auto *shared_gate_sc = reinterpret_cast<float *>(sp(kOffSharedGateSc));
                auto *gdot_partials = shared_gate_sc + static_cast<std::size_t>(inv.row_capacity);
                phase4bRouterTopKCount<ShortChunk, false>(
                    inv, smem.base, live_rows, router_sk,
                    reinterpret_cast<const float *>(sp(kOffRouterPartials)),
                    local_mask,
                    reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts)),
                    shared_gate_sc, gdot_partials, p3_fused, false);

                if (inv.shared_down.encoding == WeightEncoding::NativeQuantised)
                {
                    phase6aSharedSwiGLUQ8(
                        inv,
                        reinterpret_cast<const float *>(sp(kOffSharedGatePartials)),
                        reinterpret_cast<const float *>(sp(kOffSharedUpPartials)),
                        live_rows, sh_sk,
                        reinterpret_cast<int8_t *>(sp(kOffSharedActQ8)),
                        reinterpret_cast<float *>(sp(kOffSharedActScales)));
                }
                else
                {
                    phase6aSharedSwiGLUFP32InPlace(
                        inv,
                        reinterpret_cast<float *>(sp(kOffSharedGatePartials)),
                        reinterpret_cast<const float *>(sp(kOffSharedUpPartials)),
                        live_rows, sh_sk);
                }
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
            if (has_ticket)
            {
                rocm::mapped_overlay_device::cooperativePublishMappedDispatchTicket<true, true>(
                    inv.mapped_ticket_publish, live_rows,
                    [&]() { prefillGridSync<12u>(inv.scratch); },
                    mixed_q8_wire, mixed_scales_wire,
                    inv.mapped_ticket_wire_encoding_dst,
                    disp_local_mask, 0u, gridDim.x);
            }
            if (has_batch)
            {
                inlinePublishPrefillDispatchBatch(inv, smem.base, mixed_q8_wire, mixed_scales_wire, false);
            }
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
            // Phase 4c + Shared Down in parallel (tile_begin = 1 hides CTA 0 compact directory build!)
            {
                const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
                const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
                phase4cBuildCompactDirectory<ShortChunk>(
                    inv, smem.base, local_mask,
                    reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts)),
                    reinterpret_cast<std::int32_t *>(sp(kOffExpertOffsets)),
                    reinterpret_cast<std::int32_t *>(sp(kOffWriteHeads)),
                    reinterpret_cast<std::uint32_t *>(sp(kOffCompactTiles)),
                    reinterpret_cast<std::int32_t *>(sp(kOffCtrl)));
            }
            runHCFFNMixedGemm<ShortChunk, true>(
                smem,
                reinterpret_cast<const float *>(sp(kOffSharedGatePartials)),
                reinterpret_cast<const int8_t *>(sp(kOffSharedActQ8)),
                reinterpret_cast<const float *>(sp(kOffSharedActScales)),
                inv.shared_down, inv.shared_output,
                live_rows, inv.hidden, inv.shared_intermediate, 1, inv.row_capacity, /*tile_begin=*/1);
            prefillGridSync<7u>(inv.scratch);

            // Phase 5: Slot-Index Scatter
            {
                const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
                const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
                phase5aScatterSlotIds(inv, live_rows, local_mask);
            }
            prefillGridSync<8u>(inv.scratch);

            // Phases 6-8: Routed MoE Gate/Up + SwiGLU + Down
            const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
            const DeviceMoEExpertDescriptor *bank_experts = bank ? bank->experts : nullptr;
            auto *ctrl = reinterpret_cast<std::int32_t *>(sp(kOffCtrl));

            if constexpr (!FloatingRouted)
            {
                const bool p6_fused_act = phase6bRoutedGateUpFast<ShortChunk, 19, 19>(
                    inv, smem.base, bank_experts, ctrl[2]);
                prefillGridSync<9u>(inv.scratch);
                if (!p6_fused_act)
                {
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
                phase8RoutedDownFast<ShortChunk, 19>(inv, smem.base, bank_experts, ctrl[2], ctrl[4]);
                prefillGridSync<11u>(inv.scratch);
            }
            else
            {
                const float *ffn_in_fp32 = inv.ffn_normalized_out ? inv.ffn_normalized_out : inv.hc_mixed_out;
                const auto w_dtype = toRoutedFloatDtype(inv.routed_weight_format);
                auto *routed_act_fp32 = reinterpret_cast<float *>(sp(kOffRoutedGateOut));
                const auto *compact_tiles = reinterpret_cast<const std::uint32_t *>(sp(kOffCompactTiles));
                const auto *expert_offsets = reinterpret_cast<const std::int32_t *>(sp(kOffExpertOffsets));
                const auto *grouped_slot_ids = reinterpret_cast<const std::int32_t *>(sp(kOffGroupedSlotIds));
                auto *tile_ctr_gu = reinterpret_cast<std::uint32_t *>(ctrl + 0);
                auto *tile_ctr_dn = reinterpret_cast<std::uint32_t *>(ctrl + 1);

                auto getGatePtr = [&](int eid) __attribute__((always_inline)) -> const void * {
                    return bank_experts ? bank_experts[eid].floating_gate.data
                                        : inv.direct_floating_gate_descs[eid].data;
                };
                auto getUpPtr = [&](int eid) __attribute__((always_inline)) -> const void * {
                    return bank_experts ? bank_experts[eid].floating_up.data
                                        : inv.direct_floating_up_descs[eid].data;
                };
                auto getDownPtr = [&](int eid) __attribute__((always_inline)) -> const void * {
                    return bank_experts ? bank_experts[eid].floating_down.data
                                        : inv.direct_floating_down_descs[eid].data;
                };

                prefill_fast_float::phasePrefillFloatRoutedGateUp(
                    smem.rgu, ffn_in_fp32, getGatePtr, getUpPtr, w_dtype,
                    compact_tiles, expert_offsets, grouped_slot_ids, tile_ctr_gu,
                    routed_act_fp32, ctrl[2], inv.routed_intermediate, inv.hidden, inv.top_k);
                prefillGridSync<9u>(inv.scratch);

                const std::size_t tile_stride =
                    static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(inv.top_k) +
                    static_cast<std::size_t>(inv.num_experts);
                const bool unweighted = inv.mapped_route_slots_mode && inv.route_partials_unweighted;
                if constexpr (ShortChunk)
                {
                    prefill_fast_float::phasePrefillFloatRoutedDown<16>(
                        smem.rdn, routed_act_fp32, getDownPtr, w_dtype,
                        compact_tiles, expert_offsets, grouped_slot_ids,
                        inv.routing_weights_out, tile_ctr_dn, inv.route_partials,
                        ctrl[2], inv.hidden, inv.routed_intermediate, unweighted);
                }
                else
                {
                    prefill_fast_float::phasePrefillFloatRoutedDown<24>(
                        smem.rdn, routed_act_fp32, getDownPtr, w_dtype,
                        compact_tiles + tile_stride, expert_offsets, grouped_slot_ids,
                        inv.routing_weights_out, tile_ctr_dn, inv.route_partials,
                        ctrl[4], inv.hidden, inv.routed_intermediate, unweighted);
                }
                prefillGridSync<11u>(inv.scratch);
            }
        }

        // Phase 9: Deterministic RouteFold + SharedGateAdd (or Mapped Finalize)
        {
            const DeviceMoEPlacementBank *bank =
                live_rows > 0 ? resolveRuntimePlacementBank(inv.runtime_layer) : nullptr;
            const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
            if (inv.mapped_route_slots_mode)
            {
                phase9MappedFinalize(inv, live_rows, local_mask);
            }
            else
            {
                phase9FoldAndSharedGateAdd(
                    inv, smem.base, live_rows, local_mask,
                    reinterpret_cast<const float *>(sp(kOffSharedGateSc)));
            }
        }
    }
} // namespace

const void *prefillHCFFNShardFloatFunction(bool short_chunk, bool floating_routed) noexcept
{
    if (floating_routed)
    {
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillHCFFNFloatKernel<true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillHCFFNFloatKernel<false, true>);
    }
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillHCFFNFloatKernel<true, false>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillHCFFNFloatKernel<false, false>);
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
