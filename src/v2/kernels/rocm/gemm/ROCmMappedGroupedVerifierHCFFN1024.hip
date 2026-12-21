/**
 * @file ROCmMappedGroupedVerifierHCFFN1024.hip
 * @brief 1024-thread (56 CTAs = 1 CTA/CU on MI50) L1I-resident M=1 TP=4 (`Fr=Fs=160`, `Q8_0`)
 *        persistent cooperative ROCm mapped-overlay HC + Router + TopK + Inline Ticket/Dispatch + FFN megakernel.
 *
 * Derived directly from the proven ~40 us `groupedVerifierHCFFNM1TP4RouterQ8Kernel` architecture,
 * specialized for mapped continuation overlays (`route_contributions` + `shared_output` + early
 * inline CPU ticket & remote dispatch pack batch):
 *   - Phase 1+2 (ZERO Bar 1): In-CTA single-branch `BranchRMSNorm` + 10-wave `Pipe=3` `HC_Down`
 *     + deferred `trunk_out` flush.
 *   - Phase 3: `2x8` batched fold + 4-wave `1-lane/col` `Pipe=3` `TwoTermQ8` `HC_Up` + `ResidualRead`.
 *   - Phase 4a: 100%-byte-balanced 56-CTA exact `K_PART=8` `FP16`/`FP32` Router (64/64-lane SLC
 *     coalesced loads + bank-free LDS transpose, 0-ULP bit-identical to `M=2..16`) || SharedGU
 *     (`bid 0..19`) || Q8_0/FP32 Injection (`bid 20..23`).
 *   - Phase 5a: 1-wave zero-barrier exact 512-expert Top-K into LDS || overlapped SharedGU SwiGLU+Q8
 *     (`waves 4..6`) + runtime route publication + zero-node fused inline `ticket_publish` &
 *     `dispatch_batch_lanes` (`ROCm:0` only; 0 overhead on peers).
 *   - Phase 5b: 50-CTA wave-uniform 64/64-lane Fused RoutedGU + In-Register SwiGLU+Q8 (`bid 0..49`)
 *     || overlapped SharedDown directly into `shared_output` (`bid 50..55`, 0.00 us critical path!).
 *   - Phase 7: 10-wave 1-expert/wave `Pipe=3` L1D RoutedDown directly into `route_contributions`
 *     (unweighted or pre-weighted; remote slots zeroed; ZERO Phase 7 fold).
 *
 * Strictly enforces 56 CTAs (4 SE x 14 CUs) on Vega20 (gfx906 MI50) to respect the MEC/SPI CWSR
 * 59/60 SE-saturation guard, 0B memory register spills, and 0-ULP equivalence with M=2..16.
 */
#include "kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Q8.hip.inc"
#include "kernels/common/MoEOverlayNodeLocalRouteExchangeDevice.inl"
#include "execution/moe/MoEOverlaySharedDispatchSelection.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm
{
namespace
{
    using namespace grouped_verifier;
    using namespace grouped_verifier_hc_ffn::detail;
    using native_runtime_abi::DeviceMoELayerRuntimeView;
    using native_runtime_abi::DeviceMoEPlacementBankView;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    __device__ __forceinline__ uint4 mgv1024LoadBufL1D4Soff(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t voff, std::uint32_t soff) noexcept
    {
        using i32x4 = int __attribute__((ext_vector_type(4)));
        const i32x4 v = __builtin_amdgcn_raw_buffer_load_b128(
            rsrc, static_cast<int>(voff), static_cast<int>(soff), 0);
        return make_uint4(static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]),
                          static_cast<std::uint32_t>(v[2]), static_cast<std::uint32_t>(v[3]));
    }

    __device__ __forceinline__ std::uint32_t mgv1024LoadBufL1D32Soff(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t voff, std::uint32_t soff) noexcept
    {
        return static_cast<std::uint32_t>(__builtin_amdgcn_raw_buffer_load_b32(
            rsrc, static_cast<int>(voff), static_cast<int>(soff), 0));
    }

    /**
     * @brief Zero-call, zero-spill inline M=1 stage>=1 dispatch metadata pack for `M1-1024`.
     *
     * Runs on `tid == 0` of `bid < dispatch_batch_lane_count` right after Top-K so remote
     * CPU/GPU followers wake simultaneously with colocated CPU:0 while Phase 5b+7 execute.
     * Stage 0 (`stage_ordinal == 0`) uses standalone `DispatchPackBatch` for cold identity/digest
     * acquisition, keeping this 1024-thread kernel 100% free of stack frames and `__noinline__` calls.
     */
    __device__ __forceinline__ void packDispatchMetadataM1StageNInline(
        const MoEOverlayActivationDispatchPackLaunch &pack,
        const int *lds_eid = nullptr,
        const float *lds_wt = nullptr) noexcept
    {
        auto *control = pack.control;
        auto *grant = pack.grant;
        if (!control || !grant)
            return;
        constexpr auto kActive = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
        constexpr auto kAborted = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Aborted);
        constexpr auto kSuccess = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
        constexpr auto kCont = static_cast<std::uint32_t>(MoEOverlayActivationEndpoint::Continuation);
        auto failInline = [&](MoEOverlayActivationStatusCode code) __attribute__((always_inline)) {
            if (grant->state == kAborted)
                return;
            grant->state = kAborted;
            grant->code = static_cast<std::uint32_t>(code);
            auto &st = control->continuation_status;
            st.code = static_cast<std::uint32_t>(code);
            st.operation = static_cast<std::uint32_t>(MoEOverlayActivationOperation::PublishDispatch);
            st.last_model_layer = pack.model_layer_index;
            __threadfence_system();
            st.state = kAborted;
        };

        const DeviceMoEOverlayEpochTicket ticket{
            .epoch = pack.placement.ticket->epoch,
            .selector = pack.placement.ticket->selector,
        };
        const std::uint32_t pbank = static_cast<std::uint32_t>(ticket.selector & 1u);
        const std::uint64_t pgen = ticket.selector >> 1u;
        const auto &sel_bank = pack.placement.banks[pbank < kDeviceMoEOverlayEpochBankCount ? pbank : 0u];
        const bool grant_ok =
            pack.physical_rows == 1 && pack.stage_ordinal > 0u &&
            grant->digest.valid() && grant->generation != 0u && grant->placement_epoch != 0u &&
            grant->stage_count > pack.stage_ordinal && grant->physical_rows == 1 &&
            grant->endpoint == kCont && grant->graph_role != MoEOverlayInferenceGraphRole::None &&
            grant->state == kActive && grant->code == kSuccess &&
            ticket.epoch != 0u && pgen != 0u && ticket.epoch == grant->placement_epoch &&
            pack.joint_route_target.cohortTarget() == grant->channel_cohort_target &&
            pack.joint_route_target.enabled() ==
                (grant->channel_return_role != static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary)) &&
            pbank < kDeviceMoEOverlayEpochBankCount && sel_bank.valid() &&
            static_cast<std::uint64_t>(*sel_bank.epoch) == ticket.epoch;
        if (__builtin_expect(!grant_ok, 0))
        {
            failInline(MoEOverlayActivationStatusCode::InvalidControl);
            return;
        }
        const std::int32_t expected_prev = static_cast<std::int32_t>(pack.stage_ordinal - 1u);
        if (__builtin_expect(
                grant->last_published_stage != expected_prev ||
                    (pack.stage_ordinal >= kMoEOverlayActivationBufferCount &&
                     grant->last_consumed_stage <
                         static_cast<std::int32_t>(pack.stage_ordinal - kMoEOverlayActivationBufferCount)),
                0))
        {
            failInline(MoEOverlayActivationStatusCode::OutOfOrder);
            return;
        }
        const std::int32_t active_rows =
            pack.active_row_count_device ? *pack.active_row_count_device : 1;
        if (__builtin_expect(active_rows < 0 || active_rows > 1, 0))
        {
            failInline(MoEOverlayActivationStatusCode::PayloadMismatch);
            return;
        }

        const std::int32_t *route_participants = sel_bank.route_participants;
        std::uint64_t compact_rows = 0u;
        std::uint64_t compact_entries = 0u;
        pack.packet.entry_offsets[0] = 0;
        if (active_rows == 1)
        {
#pragma unroll 1
            for (std::int32_t slot = 0; slot < pack.packet.top_k; ++slot)
            {
                const float expert_fp32 = lds_eid ? static_cast<float>(lds_eid[slot]) : pack.route_expert_ids_fp32[slot];
                const float route_weight = lds_wt ? lds_wt[slot] : pack.route_weights[slot];
                if (__builtin_expect(
                        !isfinite(expert_fp32) || expert_fp32 < 0.0f ||
                            expert_fp32 >= static_cast<float>(pack.placement.expert_count) ||
                            truncf(expert_fp32) != expert_fp32 || !isfinite(route_weight),
                        0))
                {
                    failInline(MoEOverlayActivationStatusCode::PayloadMismatch);
                    return;
                }
                const std::int32_t expert_id = static_cast<std::int32_t>(expert_fp32);
                const std::int32_t raw_part = route_participants[expert_id];
                std::int32_t resolved_part = -1;
                if (MoEOverlayRouteTarget::fromWord(raw_part).isCohort() &&
                    moeOverlayJointRouteWeightIsZero(route_weight))
                {
                    resolved_part = -1;
                }
                else if (__builtin_expect(!pack.joint_route_target.resolve(expert_id, raw_part, &resolved_part), 0))
                {
                    failInline(MoEOverlayActivationStatusCode::PayloadMismatch);
                    return;
                }
                if (resolved_part != pack.target_participant_id)
                    continue;
                if (__builtin_expect(compact_entries >= pack.packet.entry_capacity, 0))
                {
                    failInline(MoEOverlayActivationStatusCode::PayloadMismatch);
                    return;
                }
                pack.packet.expert_ids[compact_entries] = expert_id;
                pack.packet.route_weights[compact_entries] = route_weight;
                pack.packet.original_route_slots[compact_entries] = slot;
                pack.packet.compact_route_slots[compact_entries] = static_cast<std::int32_t>(compact_entries);
                ++compact_entries;
            }
            if (compact_entries > 0u)
            {
                if (__builtin_expect(pack.packet.row_capacity == 0u, 0))
                {
                    failInline(MoEOverlayActivationStatusCode::PayloadMismatch);
                    return;
                }
                pack.packet.row_ids[0] = 0;
                pack.packet.entry_offsets[1] = static_cast<std::int32_t>(compact_entries);
                compact_rows = 1u;
            }
        }

        const std::uint64_t timeline =
            moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(pack.stage_ordinal));
        const std::uint32_t bidx = moeOverlayActivationBufferIndex(pack.stage_ordinal);
        if (__builtin_expect(timeline == 0u, 0))
        {
            failInline(MoEOverlayActivationStatusCode::StaleGeneration);
            return;
        }
        const std::uint64_t payload_bytes = moeOverlayDispatchPayloadBytes(
            compact_rows, compact_entries, static_cast<std::uint32_t>(pack.packet.d_model));
        grant->live_rows = static_cast<std::uint32_t>(compact_rows);
        grant->live_entries = static_cast<std::uint32_t>(compact_entries);
        grant->single_row_id = compact_rows == 1u ? 0 : -1;
        control->buffers[bidx].dispatch_descriptor = {
            .digest = grant->digest,
            .timeline = timeline,
            .placement_epoch = grant->placement_epoch,
            .live_rows = compact_rows,
            .live_entries = compact_entries,
            .payload_bytes = payload_bytes,
            .stage_ordinal = pack.stage_ordinal,
            .model_layer_index = pack.model_layer_index,
        };
        grant->last_published_stage = static_cast<std::int32_t>(pack.stage_ordinal);
        grant->published_payload_bytes += payload_bytes;
        grant->published_live_rows += compact_rows;
        grant->published_live_entries += compact_entries;
        ++grant->published_stage_count;
    }

    __device__ __forceinline__ void releaseDispatchTimelineM1Inline(
        const MoEOverlayActivationTimelinePublishDeviceBinding &pub) noexcept
    {
        if (pub.signal != nullptr)
        {
            __hip_atomic_store(
                pub.signal, pub.value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
#endif

    template <bool RouterFP16>
    __global__ __launch_bounds__(kThreads1024, 1)
    void mappedVerifierHCFFNM1TP4RouterQ8Kernel(MappedGroupedVerifierHCFFNArgs inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int E = 512;
        constexpr int kTopK = 10;
        constexpr int kGrid = 56;
        constexpr int Fr = 160;
        constexpr int Fs = 160;

        // Phase-local + persistent LDS layout:
        //   RouterFP16 == true:  [0..17536) phase-local, [17536..20736) persistent (20,736 B)
        //   RouterFP16 == false: [0..10240) lds_x4, [10240..22528) 12w*1KB swizzled lds_w,
        //                        [22528..23808) lds_aux, [23808..27008) persistent (27,008 B)
        constexpr std::size_t kPersistBase = RouterFP16 ? 17536u : 23808u;
        constexpr std::size_t kLdsBytes = kPersistBase + 3200u;
        __shared__ alignas(64) std::uint8_t lds_raw[kLdsBytes];

        const int live = readLiveRows(inv.live_rows, 1);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        std::size_t hc_tail = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, 1, H, R, hc_tail);
        const HCFFN1024ScratchLayout sc{hc_sc, hc_tail, 1, H, E, kTopK, Fr, Fs};
        auto *rt = const_cast<DeviceMoELayerRuntimeView *>(
            reinterpret_cast<const DeviceMoELayerRuntimeView *>(fast_cb::uniformPtr(inv.runtime)));
        if (!rt)
            __builtin_trap();
        const std::uint32_t exec_bank_idx = __builtin_amdgcn_readfirstlane(
            router_native::runtime_require_decode_execution_bank(rt));
        const DeviceMoEPlacementBankView *banks = fast_cb::uniformPtr(router_native::runtime_placement_banks(rt));
        if (!banks)
            __builtin_trap();
        const DeviceMoEPlacementBankView &bank = *fast_cb::uniformPtr(&banks[exec_bank_idx]);
        const int participant_id = __builtin_amdgcn_readfirstlane(
            static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));
        unsigned bp = 0u;

        // =====================================================================
        // Phase 0: Empty live batch (`live == 0`): zero outputs, write sentinels, wake CPU/remote!
        // =====================================================================
        if (__builtin_expect(live == 0, 0))
        {
            const std::size_t gtid = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
            const std::size_t gstride = static_cast<std::size_t>(kGrid) * kThreads1024;
            for (std::size_t idx = gtid; idx < static_cast<std::size_t>(kTopK) * H; idx += gstride)
                inv.route_contributions[idx] = 0.0f;
            for (std::size_t idx = gtid; idx < static_cast<std::size_t>(H); idx += gstride)
                inv.shared_output[idx] = 0.0f;
            if (bid == 0 && tid < kTopK)
            {
                if (rt->route_expert_ids) rt->route_expert_ids[tid] = -1;
                if (rt->route_weights) rt->route_weights[tid] = 0.0f;
                if (rt->route_participant_ids) rt->route_participant_ids[tid] = -1;
                if (static_cast<std::uint32_t>(tid) < rt->deferred_verifier_route_capacity)
                {
                    if (rt->deferred_verifier_route_expert_ids) rt->deferred_verifier_route_expert_ids[tid] = -1;
                    if (rt->deferred_verifier_route_participant_ids) rt->deferred_verifier_route_participant_ids[tid] = -1;
                }
                rt->topk_expert_ids[tid] = -1;
                rt->topk_weights[tid] = 0.0f;
                if (inv.router_indices && inv.router_weights_output)
                {
                    inv.router_indices[tid] = -1.0f;
                    inv.router_weights_output[tid] = 0.0f;
                }
            }
            gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);
            const bool has_dispatch =
                (inv.dispatch_batch_lanes != nullptr && inv.dispatch_batch_lane_count > 0u);
            if (has_dispatch)
            {
                if (tid == 0 && static_cast<std::uint32_t>(bid) < inv.dispatch_batch_lane_count)
                {
                    packDispatchMetadataM1StageNInline(inv.dispatch_batch_lanes[bid].pack);
                    __threadfence_system();
                }
            }
            if (inv.ticket_publish.valid())
            {
                mapped_overlay_device::cooperativePublishMappedDispatchTicket(
                    inv.ticket_publish, 0,
                    [&]() { gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true); });
            }
            else if (has_dispatch)
            {
                gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);
            }
            if (has_dispatch && bid == 0 && static_cast<std::uint32_t>(tid) < inv.dispatch_batch_lane_count)
            {
                __threadfence_system();
                releaseDispatchTimelineM1Inline(inv.dispatch_batch_lanes[tid].publish);
            }
            return;
        }

        // =====================================================================
        // Phase 1+2 (ZERO Bar 1!): In-CTA single-branch BranchRMSNorm -> 10w Pipe=3 HC_Down
        // =====================================================================
        const int norm_br = __builtin_amdgcn_readfirstlane(bid / 14);
        const bool is_br_owner = (bid == norm_br * 14);
        const std::size_t norm_base = static_cast<std::size_t>(norm_br) * 2560u;
        float4 def_p4{};
        {
            constexpr int kDownStride = 93;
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
            const int pair = lane >> 1;
            const int hp = lane & 1;
            const int pc_loc = (wc << 5) | pair;
            if (wave < 15 && pc_loc < pc_cnt)
            {
                const int pc = pc0 + pc_loc;
                const int part = pc / 320;
                const int col = pc - part * 320;
                const int b_off = (part - (br << 2)) * 20 + (wg << 2);
                const int g_blk0 = part * 20 + (wg << 2);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.scales));
                auto ld = [&](int j, uint4 &wv, std::uint16_t &s16) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(g_blk0 + j) * 320u + static_cast<std::uint32_t>(col);
                    wv = fast_cb::loadBufNt4(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u));
                    s16 = fast_cb::loadBufSlc16(r_ws, lin << 1u);
                };
                float acc = 0.0f;
                auto cs = [&](int j, const uint4 &wv, std::uint16_t s16) __attribute__((always_inline)) {
                    const int4 av = lds_q8_i4[((b_off + j) << 1) | hp];
                    int d = rocm_integer_contract::signedDot4(av.x, static_cast<int>(wv.x), 0);
                    d = rocm_integer_contract::signedDot4(av.y, static_cast<int>(wv.y), d);
                    d = rocm_integer_contract::signedDot4(av.z, static_cast<int>(wv.z), d);
                    d = rocm_integer_contract::signedDot4(av.w, static_cast<int>(wv.w), d);
                    const int full = d + __builtin_amdgcn_mov_dpp(d, 0xb1, 15, 15, false);
                    if (hp == 0)
                    {
                        const float term = device_native_quantised_contract::singleScaleBlock(
                            full, __half2float(__ushort_as_half(s16)), lds_sc[b_off + j]);
                        if (wg == 0)
                            acc = device_fp32_contract::add(acc, term);
                        else
                            lds_terms[((wg << 2) + j - 3) * kDownStride + pc_loc] = term;
                    }
                };
                uint4 wA{}, wB{}, wC{};
                std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, wA, sA); ld(1, wB, sB); ld(2, wC, sC);
                cs(0, wA, sA); ld(3, wA, sA);
                cs(1, wB, sB); cs(2, wC, sC); cs(3, wA, sA);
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
                sc.hc.hcDownPartials()[pc0 + tid] = s;
            }
        }
        gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);
        if (is_br_owner && inv.hc.has_previous_write && tid < 640)
            reinterpret_cast<float4 *>(inv.hc.trunk_out + norm_base)[tid] = def_p4;

        // =====================================================================
        // Phase 3: 2x8 batched fold + 4-wave 1-lane/col Pipe=3 TwoTermQ8 HC_Up + Read
        // =====================================================================
        {
            auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);
            auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 320u);
            const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 320u);
            float *lds_ps = reinterpret_cast<float *>(lds_raw + 640u);
            float *lds_rs = reinterpret_cast<float *>(lds_raw + 704u);
            auto *lds_up_terms = reinterpret_cast<float2 *>(lds_raw + 768u);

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
            {
                const int br = __builtin_amdgcn_readfirstlane(wave >> 2);
                const int k_half = __builtin_amdgcn_readfirstlane((wave >> 1) & 1);
                const int ch_half = __builtin_amdgcn_readfirstlane(wave & 1);
                const int pair = lane >> 1;
                const int hp = lane & 1;
                const int ch_loc = (ch_half << 5) | pair;
                if (ch_loc < n_ch)
                {
                    const std::uint32_t col_u = static_cast<std::uint32_t>(br * H + ch0 + ch_loc);
                    const std::uint32_t pv0 = (col_u << 5u) | (static_cast<std::uint32_t>(hp) << 4u);
                    const std::uint32_t sv0 = col_u << 1u;
                    const int bk0 = k_half * 5;
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.payload));
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.scales));
                    auto ld = [&](int j, uint4 &wv, std::uint16_t &s16) __attribute__((always_inline)) {
                        const std::uint32_t bku = static_cast<std::uint32_t>(bk0 + j);
                        wv = fast_cb::loadBufNt4(r_wp, pv0, bku * (10240u << 5u));
                        s16 = fast_cb::loadBufSlc16(r_ws, sv0, bku * (10240u << 1u));
                    };
                    float sp = 0.0f, sr = 0.0f;
                    auto cs = [&](int j, const uint4 &wv, std::uint16_t s16) __attribute__((always_inline)) {
                        const int bk = bk0 + j;
                        const int4 pa = lds_p_i4[(bk << 1) | hp];
                        int dp = rocm_integer_contract::signedDot4(pa.x, static_cast<int>(wv.x), 0);
                        dp = rocm_integer_contract::signedDot4(pa.y, static_cast<int>(wv.y), dp);
                        dp = rocm_integer_contract::signedDot4(pa.z, static_cast<int>(wv.z), dp);
                        dp = rocm_integer_contract::signedDot4(pa.w, static_cast<int>(wv.w), dp);
                        const int4 ra = lds_r_i4[(bk << 1) | hp];
                        int dq = rocm_integer_contract::signedDot4(ra.x, static_cast<int>(wv.x), 0);
                        dq = rocm_integer_contract::signedDot4(ra.y, static_cast<int>(wv.y), dq);
                        dq = rocm_integer_contract::signedDot4(ra.z, static_cast<int>(wv.z), dq);
                        dq = rocm_integer_contract::signedDot4(ra.w, static_cast<int>(wv.w), dq);
                        dp += __builtin_amdgcn_mov_dpp(dp, 0xb1, 15, 15, false);
                        dq += __builtin_amdgcn_mov_dpp(dq, 0xb1, 15, 15, false);
                        if (hp == 0)
                        {
                            const float wsf = __half2float(__ushort_as_half(s16));
                            const float tp = device_native_quantised_contract::singleScaleBlock(dp, wsf, lds_ps[bk]);
                            const float tq = device_native_quantised_contract::singleScaleBlock(dq, wsf, lds_rs[bk]);
                            if (k_half == 0)
                            {
                                sp = device_fp32_contract::add(sp, tp);
                                sr = device_fp32_contract::add(sr, tq);
                            }
                            else
                            {
                                lds_up_terms[((1 + j) * 4 + br) * 48 + ch_loc] = make_float2(tp, tq);
                            }
                        }
                    };
                    uint4 wA{}, wB{}, wC{};
                    std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                    ld(0, wA, sA); ld(1, wB, sB); ld(2, wC, sC);
                    cs(0, wA, sA); ld(3, wA, sA);
                    cs(1, wB, sB); ld(4, wB, sB);
                    cs(2, wC, sC); cs(3, wA, sA); cs(4, wB, sB);
                    if (k_half == 0 && hp == 0)
                        lds_up_terms[br * 48 + ch_loc] = make_float2(sp, sr);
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
                float l[4];
#pragma unroll
                for (int b = 0; b < 4; ++b)
                {
                    float2 a = lds_up_terms[b * 48 + tid];
#pragma unroll
                    for (int j = 0; j < 5; ++j)
                    {
                        const float2 t = lds_up_terms[((1 + j) * 4 + b) * 48 + tid];
                        a.x = device_fp32_contract::add(a.x, t.x);
                        a.y = device_fp32_contract::add(a.y, t.y);
                    }
                    l[b] = device_fp32_contract::add(a.x, a.y);
                }
                const float l0 = l[0], l1 = l[1], l2 = l[2], l3 = l[3];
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
            gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);
        }

        // =====================================================================
        // Phase 4a: 100%-byte-balanced exact K_PART=8 Router || SharedGU (bid 0..19)
        //           || Q8_0/FP32 Injection (bid 20..23)
        // =====================================================================
        auto *lds_mq8_u32 = reinterpret_cast<unsigned *>(lds_raw + kPersistBase);
        const auto *lds_mq8_i4 = reinterpret_cast<const int4 *>(lds_raw + kPersistBase);
        float *lds_msc = reinterpret_cast<float *>(lds_raw + kPersistBase + 2560u);
        {
            constexpr int kPartStride = 41;
            const float *mixed_base = fast_cb::uniformPtr(inv.hc.mixed_out);
            const auto *x_src4 = reinterpret_cast<const uint4 *>(mixed_base);
            auto *lds_x4 = reinterpret_cast<float4 *>(lds_raw);
            auto *lds_xh2_u2 = reinterpret_cast<uint2 *>(lds_raw);
            const auto *lds_xh2 = reinterpret_cast<const uint4 *>(lds_raw);
            float *lds_aux = reinterpret_cast<float *>(lds_raw + (RouterFP16 ? 14464u : 22528u));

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
                    lds_x4[tid + tid / 80] = x4;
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
                const float inv_s = device_fp32_contract::reciprocalPositive(scale);
                const int q0 = device_q8_activation_contract::quantizePreparedInverse(x4.x, inv_s);
                const int q1 = device_q8_activation_contract::quantizePreparedInverse(x4.y, inv_s);
                const int q2 = device_q8_activation_contract::quantizePreparedInverse(x4.z, inv_s);
                const int q3 = device_q8_activation_contract::quantizePreparedInverse(x4.w, inv_s);
                lds_mq8_u32[tid] = (static_cast<unsigned>(q0) & 0xFFu) | ((static_cast<unsigned>(q1) & 0xFFu) << 8u) |
                                   ((static_cast<unsigned>(q2) & 0xFFu) << 16u) | ((static_cast<unsigned>(q3) & 0xFFu) << 24u);
                if ((tid & 7) == 0)
                    lds_msc[tid >> 3] = scale;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            // Format-specific byte-balanced 56-CTA schedule (0 loops, e_cnt <= 12):
            //   RouterFP16 (5.12 KB/row): bid 0..15 = 6 rows (74.2 KB w/ NT SharedGU),
            //     bid 16..19 = 5 rows (69.1 KB w/ NT SharedGU), bid 20..23 = 3 rows (55.4 KB w/ FP32 Inj),
            //     bid 24..55 = 12 rows (61.4 KB) -> 96+20+12+384 = 512 exact!
            //   RouterFP32 (10.24 KB/row): bid 0..15 = 7 rows (115.2 KB), bid 16..23 = 6 rows,
            //     bid 24..55 = 11 rows (112.6 KB) -> 512 exact!
            int e0 = 0, e_cnt = 0;
            if constexpr (RouterFP16)
            {
                if (bid < 16) { e0 = bid * 6; e_cnt = 6; }
                else if (bid < 20) { e0 = 96 + (bid - 16) * 5; e_cnt = 5; }
                else if (bid < 24) { e0 = 116 + (bid - 20) * 3; e_cnt = 3; }
                else { e0 = 128 + (bid - 24) * 12; e_cnt = 12; }
            }
            else
            {
                if (bid < 16) { e0 = bid * 7; e_cnt = 7; }
                else if (bid < 24) { e0 = 112 + (bid - 16) * 6; e_cnt = 6; }
                else { e0 = 160 + (bid - 24) * 11; e_cnt = 11; }
            }
            e0 = __builtin_amdgcn_readfirstlane(e0);
            e_cnt = __builtin_amdgcn_readfirstlane(e_cnt);

            if (wave < e_cnt)
            {
                const int e = e0 + wave;
                const unsigned p_loc = static_cast<unsigned>(lane >> 3);
                const unsigned r_loc = static_cast<unsigned>(lane & 7);
                const unsigned w_swz = (p_loc << 3u) | (r_loc ^ p_loc);
                const unsigned ul = static_cast<unsigned>(lane);
                if constexpr (RouterFP16)
                {
                    const auto *gate_base = fast_cb::uniformPtr(
                        static_cast<const std::uint32_t *>(inv.router_weights));
                    const auto r_wbuf = fast_cb::makeSlcBufferRsrc(gate_base + static_cast<std::size_t>(e) * 1280u);
                    const std::uint32_t wb = static_cast<std::uint32_t>(p_loc * 40u + r_loc) * 16u;
                    uint4 wA = fast_cb::loadBufNt4(r_wbuf, wb + 0u);
                    uint4 wB = fast_cb::loadBufNt4(r_wbuf, wb + 128u);
                    uint4 wC = fast_cb::loadBufNt4(r_wbuf, wb + 256u);
                    uint4 *my_w = reinterpret_cast<uint4 *>(lds_raw + 5248u) + wave * 64;
                    float acc = 0.0f;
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
                    wA = fast_cb::loadBufNt4(r_wbuf, wb + 384u);
                    run_chunk(8u, wB);
                    wB = fast_cb::loadBufNt4(r_wbuf, wb + 512u);
                    run_chunk(16u, wC);
                    run_chunk(24u, wA);
                    run_chunk(32u, wB);
                    const float tot = router_native::router_fp16_reduce_kparts8(acc);
                    if (lane == 0)
                        sc.routerLogits()[e] = tot;
                }
                else
                {
                    // Exact K_PART=8 FP32 router (0-ULP bit-identical to M=2..16 `can_fast_fp32`!)
                    // with 64/64-lane 128B-coalesced NT loads + bank-free LDS transpose & +1-padded x4!
                    const float *w_row = fast_cb::uniformPtr(
                        static_cast<const float *>(inv.router_weights) +
                        static_cast<std::size_t>(e) * 2560u);
                    const auto r_wbuf = fast_cb::makeSlcBufferRsrc(w_row);
                    const std::uint32_t wb = static_cast<std::uint32_t>(p_loc * 80u + r_loc) * 16u;
                    uint4 *my_w = reinterpret_cast<uint4 *>(lds_raw + 10368u) + wave * 64;
                    const unsigned hb_i = ul * 81u;
                    float acc = 0.0f;
                    uint4 wA = fast_cb::loadBufNt4(r_wbuf, wb + 0u);
                    uint4 wB = fast_cb::loadBufNt4(r_wbuf, wb + 128u);
                    uint4 wC = fast_cb::loadBufNt4(r_wbuf, wb + 256u);
                    auto run_chunk = [&](unsigned j0, const uint4 &wc) __attribute__((always_inline)) {
                        my_w[w_swz] = wc;
                        __builtin_amdgcn_wave_barrier();
                        if (lane < 8)
                        {
#pragma unroll
                            for (unsigned k = 0u; k < 8u; ++k)
                            {
                                const uint4 ww = my_w[(ul << 3u) | (k ^ ul)];
                                const float4 xv = lds_x4[hb_i + j0 + k];
                                acc = fmaf(xv.x, __uint_as_float(ww.x), acc);
                                acc = fmaf(xv.y, __uint_as_float(ww.y), acc);
                                acc = fmaf(xv.z, __uint_as_float(ww.z), acc);
                                acc = fmaf(xv.w, __uint_as_float(ww.w), acc);
                            }
                        }
                        __builtin_amdgcn_wave_barrier();
                    };
                    run_chunk(0u, wA);  wA = fast_cb::loadBufNt4(r_wbuf, wb + 384u);
                    run_chunk(8u, wB);  wB = fast_cb::loadBufNt4(r_wbuf, wb + 512u);
                    run_chunk(16u, wC); wC = fast_cb::loadBufNt4(r_wbuf, wb + 640u);
                    run_chunk(24u, wA); wA = fast_cb::loadBufNt4(r_wbuf, wb + 768u);
                    run_chunk(32u, wB); wB = fast_cb::loadBufNt4(r_wbuf, wb + 896u);
                    run_chunk(40u, wC); wC = fast_cb::loadBufNt4(r_wbuf, wb + 1024u);
                    run_chunk(48u, wA); wA = fast_cb::loadBufNt4(r_wbuf, wb + 1152u);
                    run_chunk(56u, wB);
                    run_chunk(64u, wC);
                    run_chunk(72u, wA);
                    const float tot = router_native::router_fp16_reduce_kparts8(acc);
                    if (lane == 0)
                        sc.routerLogits()[e] = tot;
                }
            }
            else if (bid < 20 && wave >= 8 && wave < 12)
            {
                const bool is_up = (bid >= 10);
                const int tile16 = is_up ? (bid - 10) : bid;
                const int w4 = wave - 8;
                const int k2 = lane >> 5;
                const int col_loc = (lane >> 1) & 15;
                const int hp = lane & 1;
                const int partA = (w4 << 2) | (k2 << 1);
                const int col = tile16 * 16 + col_loc;
                const auto up_s = fast_cb::hoistUniformPlanes(
                    is_up ? inv.shared_up : inv.shared_gate, 160u);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(up_s.payload);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(up_s.scales);
                const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                const std::uint32_t pv0 = ((col_u << 5u) | (static_cast<std::uint32_t>(hp) << 4u)) +
                                          static_cast<std::uint32_t>(k2) * (10u * (160u << 5u));
                const std::uint32_t sv0 = (col_u << 1u) +
                                          static_cast<std::uint32_t>(k2 * 10 + hp * 5) * (160u << 1u);
                const int b0_w = __builtin_amdgcn_readfirstlane(w4 * 20);
                const int b0_l = b0_w + k2 * 10;
                auto ld = [&](int j, uint4 &w0, uint4 &w1, std::uint16_t &s16) __attribute__((always_inline)) {
                    const std::uint32_t bku = static_cast<std::uint32_t>(b0_w + j);
                    w0 = fast_cb::loadBufNt4(r_wp, pv0, bku * (160u << 5u));
                    w1 = fast_cb::loadBufNt4(r_wp, pv0, (bku + 5u) * (160u << 5u));
                    s16 = fast_cb::loadBufSlc16(r_ws, sv0, bku * (160u << 1u));
                };
                float acc = 0.0f;
                auto cs = [&](int j, const uint4 &w0, const uint4 &w1, std::uint16_t s16) __attribute__((always_inline)) {
                    const int b = b0_l + j;
                    const int4 a0 = lds_mq8_i4[(b << 1) | hp];
                    const int4 a1 = lds_mq8_i4[((b + 5) << 1) | hp];
                    int d0 = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                    d0 = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d0);
                    d0 = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d0);
                    d0 = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d0);
                    int d1 = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), 0);
                    d1 = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d1);
                    d1 = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d1);
                    d1 = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d1);
                    const int d = (hp ? d1 : d0) +
                                  __builtin_amdgcn_mov_dpp(hp ? d0 : d1, 0xb1, 15, 15, false);
                    acc = device_fp32_contract::add(
                        acc, device_native_quantised_contract::singleScaleBlock(
                                 d, __half2float(__ushort_as_half(s16)), lds_msc[b + (hp ? 5 : 0)]));
                };
                uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, w0A, w1A, sA); ld(1, w0B, w1B, sB); ld(2, w0C, w1C, sC);
                cs(0, w0A, w1A, sA); ld(3, w0A, w1A, sA);
                cs(1, w0B, w1B, sB); ld(4, w0B, w1B, sB);
                cs(2, w0C, w1C, sC); cs(3, w0A, w1A, sA); cs(4, w0B, w1B, sB);
                lds_aux[(partA + hp) * 16 + col_loc] = acc;
            }
            else if (bid >= 20 && bid < 24 && wave >= 8 && inv.hc.injection_out != nullptr)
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
                    // 2-stage A/B ping-pong NT buffer loads (0-ULP exact t256 order, zero loop stalls!)
                    const int t256 = (w8 << 6) | lane;
                    const float *x_g = fast_cb::uniformPtr(inv.hc.normalized_out);
                    const float *w_g = fast_cb::uniformPtr(
                        static_cast<const float *>(inv.hc.injection.floating_weights) +
                        static_cast<std::size_t>(col) * 10240u);
                    const auto r_wg = fast_cb::makeSlcBufferRsrc(w_g);
                    const std::uint32_t t_off = static_cast<std::uint32_t>(t256) << 2u;
                    float ax[4], aw[4], bx[4], bw[4];
                    auto load4 = [&](int base, float *xv, float *wv) __attribute__((always_inline)) {
                        const std::uint32_t bo = static_cast<std::uint32_t>(base) << 2u;
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                        {
                            xv[p] = __uint_as_float(fast_cb::loadG32<false>(x_g + base + p * 256 + t256));
                            wv[p] = __uint_as_float(fast_cb::loadBufNt32(r_wg, t_off, bo + static_cast<std::uint32_t>(p * 1024)));
                        }
                    };
                    float partial = 0.0f;
                    load4(0, ax, aw);
#pragma unroll 1
                    for (int base = 0; base < 10240; base += 2048)
                    {
                        load4(base + 1024, bx, bw);
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            partial += ax[p] * aw[p];
                        if (base + 2048 < 10240)
                            load4(base + 2048, ax, aw);
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            partial += bx[p] * bw[p];
                    }
                    lds_aux[t256] = partial;
                }
            }
            if (bid < 24)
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
            }
            gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);
        }

        // =====================================================================
        // Phase 5a: Lean 1-Wave Exact 512-Expert Top-K into LDS (wave 0)
        //        || Overlapped SharedGU SwiGLU+Q8 into persistent LDS (waves 4..6)
        //        + Runtime Route Slot Publication (bid == 0, wave == 0, lane < 10)
        // =====================================================================
        auto *lds_eid = reinterpret_cast<int *>(lds_raw + kPersistBase + 2880u);
        auto *lds_wt = reinterpret_cast<float *>(lds_raw + kPersistBase + 2928u);
        auto *lds_loc = reinterpret_cast<std::uint8_t *>(lds_raw + kPersistBase + 2976u);
        auto *lds_sh_q8 = reinterpret_cast<std::int8_t *>(lds_raw + kPersistBase + 3008u);
        auto *lds_sh_sc = reinterpret_cast<float *>(lds_raw + kPersistBase + 3168u);
        {
            if (wave == 0)
            {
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
                const float s0 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32((0.0f + e[0]) + e[4]);
                const float s1 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32((0.0f + e[1]) + e[5]);
                const float s2 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32((0.0f + e[2]) + e[6]);
                const float s3 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32((0.0f + e[3]) + e[7]);
                const float sum = (((s0 + s1) + (s2 + s3)) + 0.0f);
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

                unsigned idx[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
                auto cs_sort = [&](int a, int b) __attribute__((always_inline)) {
                    const bool swap = (k[b] > k[a]) || (k[b] == k[a] && idx[b] < idx[a]);
                    const unsigned ka = k[a], kb = k[b];
                    const unsigned ia = idx[a], ib = idx[b];
                    k[a] = swap ? kb : ka;
                    k[b] = swap ? ka : kb;
                    idx[a] = swap ? ib : ia;
                    idx[b] = swap ? ia : ib;
                };
                cs_sort(0, 2); cs_sort(1, 3); cs_sort(4, 6); cs_sort(5, 7);
                cs_sort(0, 4); cs_sort(1, 5); cs_sort(2, 6); cs_sort(3, 7);
                cs_sort(0, 1); cs_sort(2, 3); cs_sort(4, 5); cs_sort(6, 7);
                cs_sort(2, 4); cs_sort(3, 5);
                cs_sort(1, 4); cs_sort(3, 6);
                cs_sort(1, 2); cs_sort(3, 4); cs_sort(5, 6);
                unsigned order = 0u;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    order |= (idx[i] << (3 * i));

                int my_eid = 0;
                float my_wt = 0.0f;
                float sel_sum = 0.0f;
#pragma unroll 1
                for (int slot = 0; slot < kTopK; ++slot)
                {
                    const unsigned bk = k[0];
                    const unsigned bi = order & 7u;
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
                    const int wl = win_eid & 63;
                    const float win_val = router_native::orderedRouteKey32ToFloat(best_k);
                    if (lane == wl)
                    {
#pragma unroll
                        for (int i = 0; i < 7; ++i)
                            k[i] = k[i + 1];
                        k[7] = 0u;
                        order >>= 3u;
                    }
                    if (lane == slot)
                    {
                        my_eid = win_eid;
                        my_wt = win_val;
                    }
                    sel_sum += win_val;
                }
                if (bid == 55 && inv.ticket_publish.valid())
                {
                    bool hit = false;
                    if (lane < kTopK)
                        hit = (fast_cb::uniformPtr(bank.resident_participant_mask)[my_eid] == 0u);
                    const unsigned long long ext_mask = __ballot(hit);
                    if (lane == 0)
                        lds_loc[16] = static_cast<std::uint8_t>(ext_mask != 0ull ? 1u : 0u);
                }
                if (lane < kTopK)
                {
                    if (inv.normalize_router_weights && sel_sum > 0.0f)
                        my_wt *= 1.0f / sel_sum;
                    const bool local_compute =
                        (fast_cb::uniformPtr(bank.local_compute_mask)[my_eid] != 0u);
                    const int slot_participant = local_compute ? participant_id : -1;
                    lds_eid[lane] = my_eid;
                    lds_wt[lane] = my_wt;
                    lds_loc[lane] = local_compute ? std::uint8_t{1} : std::uint8_t{0};
                    if (bid == 0)
                    {
                        if (rt->route_expert_ids) rt->route_expert_ids[lane] = local_compute ? my_eid : -1;
                        if (rt->route_weights) rt->route_weights[lane] = local_compute ? my_wt : 0.0f;
                        if (rt->route_participant_ids) rt->route_participant_ids[lane] = slot_participant;
                        if (static_cast<std::uint32_t>(lane) < rt->deferred_verifier_route_capacity)
                        {
                            if (rt->deferred_verifier_route_expert_ids) rt->deferred_verifier_route_expert_ids[lane] = my_eid;
                            if (rt->deferred_verifier_route_participant_ids) rt->deferred_verifier_route_participant_ids[lane] = slot_participant;
                        }
                        rt->topk_expert_ids[lane] = local_compute ? my_eid : -1;
                        rt->topk_weights[lane] = local_compute ? my_wt : 0.0f;
                        inv.router_indices[lane] = static_cast<float>(my_eid);
                        inv.router_weights_output[lane] = my_wt;
                        if (inv.observe_histogram)
                        {
                            std::uint64_t *h_sel = rt->decode_histogram;
                            std::uint64_t *h_loc = rt->decode_local_histogram;
                            auto *hist_banks = rt->runtime_histogram_banks;
                            const std::uint32_t *hist_active = rt->runtime_histogram_active_bank;
                            if (hist_banks && hist_active)
                            {
                                const std::uint32_t st = *hist_active;
                                if ((st & llaminar2::moe_runtime_abi::kHistogramWriterQuarantineBit) != 0u)
                                {
                                    h_sel = nullptr; h_loc = nullptr;
                                }
                                else
                                {
                                    auto &w = hist_banks[st & llaminar2::moe_runtime_abi::kHistogramWriterBankMask];
                                    h_sel = w.selected[0];
                                    h_loc = w.local[0];
                                }
                            }
                            if (h_sel)
                                __hip_atomic_fetch_add(reinterpret_cast<unsigned long long *>(h_sel + my_eid),
                                                       1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                            if (local_compute && h_loc)
                                __hip_atomic_fetch_add(reinterpret_cast<unsigned long long *>(h_loc + my_eid),
                                                       1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                }
            }
            else if (bid >= 50 && bid < 54 && wave >= 4 && wave < 7)
            {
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
        // Zero-barrier single-CTA overlapped CPU ticket + remote dispatch_batch
        // publication (ROCm:0 only): bid 0..49 jump IMMEDIATELY into Phase 5b
        // GPU RoutedGU with 0 grid barriers and 0 system fences, while bid 54
        // (remote dispatch_batch) and bid 55 (colocated CPU:0 ticket) pack from
        // their own LDS Top-K, stream 640 float4 hidden vectors across 10 waves,
        // flush system scope, wake CPU:0 & CPU:1 concurrently, and still finish
        // their 6-tile SharedDown share inside Phase 5b's slack window!
        // =====================================================================
        {
            const bool has_ticket = inv.ticket_publish.valid();
            const bool has_dispatch =
                (inv.dispatch_batch_lanes != nullptr && inv.dispatch_batch_lane_count > 0u);
            if (has_dispatch && bid == 54)
            {
                // Phase-local LDS [0..kPersistBase) is 100% free in bid 54 (`lds_eid/wt/loc/sh_*` live at >= kPersistBase).
                // Coalesced parallel uint4 snapshot of `pack.grant` (uncached coherent VRAM) + `dispatch_descriptor`
                // collapses ~40 serial uncached round-trips (26.9 us!) into 2 parallel transactions (~2 us!),
                // waking CPU:1 25 us earlier AND unblocking all 55 other CUs at Phase 5b's grid barrier!
                static_assert((sizeof(MoEOverlayActivationDeviceEpochGrant) & 15u) == 0u);
                static_assert((sizeof(MoEOverlayActivationPayloadDescriptor) & 15u) == 0u);
                constexpr std::uint32_t kGrantU4 =
                    static_cast<std::uint32_t>(sizeof(MoEOverlayActivationDeviceEpochGrant) >> 4u);
                constexpr std::uint32_t kDescU4 =
                    static_cast<std::uint32_t>(sizeof(MoEOverlayActivationPayloadDescriptor) >> 4u);
                struct alignas(64) Bid54Scratch
                {
                    MoEOverlayActivationDeviceEpochGrant grant;
                    MoEOverlayActivationPayloadDescriptor desc;
                    DeviceMoEOverlayEpochTicket ticket;
                    std::int32_t active_rows;
                    std::uint32_t lane_flags; // bit 0: active, bit 1: need_copy, bit 2: write_ok
                    std::uint32_t bidx;
                    std::uint32_t compact_entries;
                    std::int32_t compact_eid[kTopK];
                    float compact_wt[kTopK];
                    std::int32_t compact_orig[kTopK];
                    std::int32_t sh_tgt[16];
                    std::int32_t sh_coh[16];
                    std::uint8_t sh_joint[16];
                };
                static_assert(sizeof(Bid54Scratch) <= kPersistBase);
                auto &b54 = *reinterpret_cast<Bid54Scratch *>(lds_raw);
                bool any_copied_fp32 = false;
                bool any_copied_q8 = false;
                for (std::uint32_t li = 0u; li < inv.dispatch_batch_lane_count; ++li)
                {
                    const auto &pack = inv.dispatch_batch_lanes[li].pack;
                    const bool compact =
                        (pack.hidden_payload_layout == MoEOverlayActivationHiddenPayloadLayout::CompactRows);
                    auto *const grant_ptr = pack.grant;
                    auto *const ctrl_ptr = pack.control;
                    if (!grant_ptr || !ctrl_ptr)
                        continue;

                    const bool preload_shared =
                        !compact && pack.shared_row_writer &&
                        !(pack.shared_row_target_count == 0u ||
                          (pack.shared_row_target_count == 1u && pack.shared_row_controls == pack.control));
                    const std::uint32_t sh_n =
                        preload_shared ? (pack.shared_row_target_count < 16u ? pack.shared_row_target_count : 16u) : 0u;

                    // Step 1: Single parallel wave load of `pack.grant`, ticket, active_rows, AND
                    //         all `shared_row_controls[m].channel` (eliminates serial PCIe reads in Step 3!).
                    if (static_cast<std::uint32_t>(tid) < kGrantU4)
                    {
                        reinterpret_cast<uint4 *>(&b54.grant)[tid] =
                            reinterpret_cast<const uint4 *>(grant_ptr)[tid];
                    }
                    else if (static_cast<std::uint32_t>(tid) == kGrantU4)
                    {
                        b54.ticket.epoch = pack.placement.ticket->epoch;
                    }
                    else if (static_cast<std::uint32_t>(tid) == kGrantU4 + 1u)
                    {
                        b54.ticket.selector = pack.placement.ticket->selector;
                    }
                    else if (static_cast<std::uint32_t>(tid) == kGrantU4 + 2u)
                    {
                        b54.active_rows = pack.active_row_count_device ? *pack.active_row_count_device : 1;
                    }
                    else if (static_cast<std::uint32_t>(tid) >= 16u &&
                             static_cast<std::uint32_t>(tid) < 16u + sh_n)
                    {
                        const std::uint32_t m = static_cast<std::uint32_t>(tid) - 16u;
                        const auto &ch = pack.shared_row_controls[m].channel;
                        b54.sh_tgt[m] = ch.target_participant_id;
                        b54.sh_coh[m] = ch.cohort_target;
                        b54.sh_joint[m] =
                            (ch.return_role !=
                             static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary))
                                ? std::uint8_t{1}
                                : std::uint8_t{0};
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Step 2+3 fused in Wave 0 ONLY (1 fewer workgroupJoin!):
                    //   - Lanes 0..9: parallel route_participants lookup, ballot+popcll compaction,
                    //                 AND parallel shared_row_controls match!
                    //   - Lane 10: load sel_bank.epoch -> shfl to lane 0!
                    //   - Lane 0: 100% register/LDS validation + grant/descriptor update!
                    if (wave == 0)
                    {
                        const std::uint32_t pbank = static_cast<std::uint32_t>(b54.ticket.selector & 1u);
                        const auto &sel_bank =
                            pack.placement.banks[pbank < kDeviceMoEOverlayEpochBankCount ? pbank : 0u];
                        const std::int32_t active_rows = b54.active_rows;
                        const int limit = (pack.packet.top_k < kTopK) ? pack.packet.top_k : kTopK;

                        bool bad = false;
                        bool keep = false;
                        bool sh_hit = false;
                        int my_eid = 0;
                        float my_wt = 0.0f;
                        if (lane < limit)
                        {
                            my_eid = lds_eid[lane];
                            my_wt = lds_wt[lane];
                            const bool ok_e =
                                (my_eid >= 0) &&
                                (static_cast<std::uint32_t>(my_eid) < pack.placement.expert_count) &&
                                isfinite(my_wt);
                            std::int32_t resolved = -1;
                            std::int32_t raw_part = -1;
                            bool ok_r = ok_e && sel_bank.valid();
                            if (ok_r)
                            {
                                raw_part = sel_bank.route_participants[my_eid];
                                const auto target = MoEOverlayRouteTarget::fromWord(raw_part);
                                if (target.isCohort() && moeOverlayJointRouteWeightIsZero(my_wt))
                                {
                                    resolved = -1;
                                }
                                else
                                {
                                    ok_r = pack.joint_route_target.resolve(my_eid, raw_part, &resolved);
                                }
                                if (preload_shared &&
                                    !(target.isCohort() && moeOverlayJointRouteWeightIsZero(my_wt)))
                                {
                                    for (std::uint32_t m = 0u; m < sh_n; ++m)
                                    {
                                        if ((target.isWhole() && raw_part == b54.sh_tgt[m]) ||
                                            (b54.sh_joint[m] != 0u && raw_part == b54.sh_coh[m]))
                                        {
                                            sh_hit = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (active_rows == 1)
                            {
                                bad = !ok_r;
                                keep = ok_r && (resolved == pack.target_participant_id);
                            }
                        }
                        std::uint32_t ep_lo = 0u, ep_hi = 0u;
                        if (lane == kTopK)
                        {
                            const std::uint64_t ep =
                                (sel_bank.valid() && sel_bank.epoch)
                                    ? static_cast<std::uint64_t>(*sel_bank.epoch)
                                    : 0u;
                            ep_lo = static_cast<std::uint32_t>(ep);
                            ep_hi = static_cast<std::uint32_t>(ep >> 32u);
                        }
                        const unsigned long long bad_mask = __ballot(bad);
                        const unsigned long long keep_mask = __ballot(keep);
                        const unsigned long long sh_mask = __ballot(sh_hit);
                        const std::uint32_t compact_entries_u = static_cast<std::uint32_t>(__popcll(keep_mask));
                        if (keep && bad_mask == 0ull && compact_entries_u <= pack.packet.entry_capacity)
                        {
                            const unsigned pos = static_cast<unsigned>(
                                __popcll(keep_mask & ((1ull << static_cast<unsigned>(lane)) - 1ull)));
                            b54.compact_eid[pos] = my_eid;
                            b54.compact_wt[pos] = my_wt;
                            b54.compact_orig[pos] = lane;
                        }
                        const std::uint32_t sel_ep_lo = static_cast<std::uint32_t>(
                            __builtin_amdgcn_readlane(static_cast<int>(ep_lo), kTopK));
                        const std::uint32_t sel_ep_hi = static_cast<std::uint32_t>(
                            __builtin_amdgcn_readlane(static_cast<int>(ep_hi), kTopK));
                        const std::uint64_t sel_bank_epoch =
                            (static_cast<std::uint64_t>(sel_ep_hi) << 32u) | static_cast<std::uint64_t>(sel_ep_lo);

                        if (lane == 0)
                        {
                            constexpr auto kActive = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
                            constexpr auto kAborted = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Aborted);
                            constexpr auto kSuccess = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
                            constexpr auto kCont = static_cast<std::uint32_t>(MoEOverlayActivationEndpoint::Continuation);
                            auto &g = b54.grant;
                            auto failLds = [&](MoEOverlayActivationStatusCode code) __attribute__((always_inline)) {
                                if (g.state != kAborted)
                                {
                                    g.state = kAborted;
                                    g.code = static_cast<std::uint32_t>(code);
                                    grant_ptr->state = kAborted;
                                    grant_ptr->code = static_cast<std::uint32_t>(code);
                                    auto &st = ctrl_ptr->continuation_status;
                                    st.code = static_cast<std::uint32_t>(code);
                                    st.operation = static_cast<std::uint32_t>(MoEOverlayActivationOperation::PublishDispatch);
                                    st.last_model_layer = pack.model_layer_index;
                                    __threadfence_system();
                                    st.state = kAborted;
                                }
                                b54.lane_flags = 0u;
                            };
                            const std::uint64_t pgen = b54.ticket.selector >> 1u;
                            const bool grant_ok =
                                pack.physical_rows == 1 && pack.stage_ordinal > 0u &&
                                g.digest.valid() && g.generation != 0u && g.placement_epoch != 0u &&
                                g.stage_count > pack.stage_ordinal && g.physical_rows == 1 &&
                                g.endpoint == kCont && g.graph_role != MoEOverlayInferenceGraphRole::None &&
                                g.state == kActive && g.code == kSuccess &&
                                b54.ticket.epoch != 0u && pgen != 0u && b54.ticket.epoch == g.placement_epoch &&
                                pack.joint_route_target.cohortTarget() == g.channel_cohort_target &&
                                pack.joint_route_target.enabled() ==
                                    (g.channel_return_role != static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary)) &&
                                pbank < kDeviceMoEOverlayEpochBankCount && sel_bank.valid() &&
                                sel_bank_epoch == b54.ticket.epoch;
                            const std::int32_t expected_prev = static_cast<std::int32_t>(pack.stage_ordinal - 1u);
                            const bool order_ok =
                                (g.last_published_stage == expected_prev) &&
                                (pack.stage_ordinal < kMoEOverlayActivationBufferCount ||
                                 g.last_consumed_stage >=
                                     static_cast<std::int32_t>(pack.stage_ordinal - kMoEOverlayActivationBufferCount));
                            if (__builtin_expect(!grant_ok, 0))
                            {
                                failLds(MoEOverlayActivationStatusCode::InvalidControl);
                            }
                            else if (__builtin_expect(!order_ok, 0))
                            {
                                failLds(MoEOverlayActivationStatusCode::OutOfOrder);
                            }
                            else if (__builtin_expect(active_rows < 0 || active_rows > 1, 0))
                            {
                                failLds(MoEOverlayActivationStatusCode::PayloadMismatch);
                            }
                            else
                            {
                                const std::uint32_t compact_entries = (active_rows == 1) ? compact_entries_u : 0u;
                                bool payload_ok = (bad_mask == 0ull) && (compact_entries <= pack.packet.entry_capacity);
                                std::uint64_t compact_rows = 0u;
                                if (payload_ok && compact_entries > 0u)
                                {
                                    if (__builtin_expect(pack.packet.row_capacity == 0u, 0))
                                        payload_ok = false;
                                    else
                                        compact_rows = 1u;
                                }
                                const std::uint64_t timeline =
                                    moeOverlayActivationLeasedTimelineValue(
                                        moeOverlayActivationBufferVisit(pack.stage_ordinal));
                                const std::uint32_t bidx = moeOverlayActivationBufferIndex(pack.stage_ordinal);
                                if (__builtin_expect(!payload_ok, 0))
                                {
                                    failLds(MoEOverlayActivationStatusCode::PayloadMismatch);
                                }
                                else if (__builtin_expect(timeline == 0u, 0))
                                {
                                    failLds(MoEOverlayActivationStatusCode::StaleGeneration);
                                }
                                else
                                {
                                    const std::uint64_t payload_bytes = moeOverlayDispatchPayloadBytes(
                                        compact_rows, compact_entries, static_cast<std::uint32_t>(pack.packet.d_model));
                                    g.live_rows = static_cast<std::uint32_t>(compact_rows);
                                    g.live_entries = compact_entries;
                                    g.single_row_id = (compact_rows == 1u) ? 0 : -1;
                                    g.last_published_stage = static_cast<std::int32_t>(pack.stage_ordinal);
                                    g.published_payload_bytes += payload_bytes;
                                    g.published_live_rows += compact_rows;
                                    g.published_live_entries += compact_entries;
                                    ++g.published_stage_count;

                                    bool need_copy = false;
                                    if (compact || compact_rows == 1u)
                                    {
                                        need_copy = (compact_rows == 1u);
                                    }
                                    else if (preload_shared)
                                    {
                                        need_copy = (sh_mask != 0ull);
                                        if (!need_copy && __builtin_expect(pack.shared_row_target_count > 16u, 0))
                                        {
                                            const auto *proutes = sel_bank.route_participants;
                                            for (std::uint32_t member = 16u;
                                                 !need_copy && member < pack.shared_row_target_count;
                                                 ++member)
                                            {
                                                const auto &ch = pack.shared_row_controls[member].channel;
                                                const bool joint =
                                                    (ch.return_role !=
                                                     static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary));
                                                const std::int32_t tgt = ch.target_participant_id;
                                                const std::int32_t coh = ch.cohort_target;
                                                for (int slot = 0; slot < kTopK; ++slot)
                                                {
                                                    const std::int32_t rp = proutes[lds_eid[slot]];
                                                    const auto target = MoEOverlayRouteTarget::fromWord(rp);
                                                    if (target.isCohort() && moeOverlayJointRouteWeightIsZero(lds_wt[slot]))
                                                        continue;
                                                    if ((target.isWhole() && rp == tgt) || (joint && rp == coh))
                                                    {
                                                        need_copy = true;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    const bool use_q8 =
                                        moeOverlayUsesExactQ8DispatchWire(
                                            pack.prefill_wire_policy, g.graph_role, pack.physical_rows) &&
                                        ((reinterpret_cast<std::uintptr_t>(pack.packet.hidden_rows_fp32) & 15u) == 0u);
                                    if (need_copy && !compact)
                                    {
                                        const std::uint64_t row_bytes = use_q8
                                            ? static_cast<std::uint64_t>(2560u + 80u * sizeof(float))
                                            : static_cast<std::uint64_t>(2560u * sizeof(float));
                                        g.published_shared_hidden_bytes += row_bytes;
                                    }

                                    b54.desc = MoEOverlayActivationPayloadDescriptor{
                                        .digest = g.digest,
                                        .timeline = timeline,
                                        .placement_epoch = g.placement_epoch,
                                        .live_rows = compact_rows,
                                        .live_entries = compact_entries,
                                        .payload_bytes = payload_bytes,
                                        .stage_ordinal = pack.stage_ordinal,
                                        .model_layer_index = pack.model_layer_index,
                                    };
                                    b54.bidx = bidx;
                                    b54.compact_entries = compact_entries;
                                    b54.lane_flags = 5u | (need_copy ? 2u : 0u) | (use_q8 ? 8u : 0u);
                                }
                            }
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Step 4: Single coalesced parallel writeback of `pack.grant`, `dispatch_descriptor`,
                    //         compact entries, AND optional 10 KB hidden row (ALL in ONE parallel wave!).
                    const std::uint32_t flags = b54.lane_flags;
                    if ((flags & 4u) == 0u)
                        continue;
                    const std::uint32_t n_ent = b54.compact_entries;
                    if (static_cast<std::uint32_t>(tid) < kGrantU4)
                    {
                        reinterpret_cast<uint4 *>(grant_ptr)[tid] =
                            reinterpret_cast<const uint4 *>(&b54.grant)[tid];
                    }
                    else if (static_cast<std::uint32_t>(tid) < kGrantU4 + kDescU4)
                    {
                        const std::uint32_t di = static_cast<std::uint32_t>(tid) - kGrantU4;
                        reinterpret_cast<uint4 *>(&ctrl_ptr->buffers[b54.bidx].dispatch_descriptor)[di] =
                            reinterpret_cast<const uint4 *>(&b54.desc)[di];
                    }
                    else if (static_cast<std::uint32_t>(tid) == kGrantU4 + kDescU4)
                    {
                        pack.packet.entry_offsets[0] = 0;
                        if (n_ent > 0u)
                        {
                            pack.packet.row_ids[0] = 0;
                            pack.packet.entry_offsets[1] = static_cast<std::int32_t>(n_ent);
                        }
                    }
                    else if (static_cast<std::uint32_t>(tid) >= kGrantU4 + kDescU4 + 1u &&
                             static_cast<std::uint32_t>(tid) < kGrantU4 + kDescU4 + 1u + n_ent)
                    {
                        const std::uint32_t ei = static_cast<std::uint32_t>(tid) - (kGrantU4 + kDescU4 + 1u);
                        pack.packet.expert_ids[ei] = b54.compact_eid[ei];
                        pack.packet.route_weights[ei] = b54.compact_wt[ei];
                        pack.packet.original_route_slots[ei] = b54.compact_orig[ei];
                        pack.packet.compact_route_slots[ei] = static_cast<std::int32_t>(ei);
                    }
                    if ((flags & 2u) != 0u)
                    {
                        if ((flags & 8u) != 0u)
                        {
                            // Zero-ALU 0-ULP ExactQ8 wire copy straight from persistent LDS
                            // (`lds_mq8[2560 B] | lds_msc[320 B]` = 2,880 B = 180 x uint4 vs 10,240 B FP32).
                            any_copied_q8 = true;
                            constexpr int kExactQ8U4 = (2560 + (2560 / 32) * 4) / 16; // 180
                            const auto *__restrict__ src_q8_4 =
                                reinterpret_cast<const uint4 *>(lds_raw + kPersistBase);
                            auto *__restrict__ dst_q8_4 =
                                reinterpret_cast<uint4 *>(pack.packet.hidden_rows_fp32);
                            if (tid < kExactQ8U4)
                                dst_q8_4[tid] = src_q8_4[tid];
                        }
                        else
                        {
                            any_copied_fp32 = true;
                            const auto *__restrict__ s4 = reinterpret_cast<const float4 *>(pack.hidden_rows_fp32);
                            auto *__restrict__ d4 = reinterpret_cast<float4 *>(pack.packet.hidden_rows_fp32);
                            if (tid < (2560 >> 2))
                                d4[tid] = s4[tid];
                        }
                    }
                }
                constexpr std::uint32_t kMetaFenceThreads = kGrantU4 + kDescU4 + 1u + kTopK;
                const std::uint32_t fence_threads = any_copied_fp32
                    ? (2560u >> 2u)
                    : (any_copied_q8 ? 180u : kMetaFenceThreads);
                if (static_cast<std::uint32_t>(tid) < fence_threads)
                    __threadfence_system();
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (static_cast<std::uint32_t>(tid) < inv.dispatch_batch_lane_count)
                    releaseDispatchTimelineM1Inline(inv.dispatch_batch_lanes[tid].publish);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            if (has_ticket && bid == 55)
            {
                const auto &targs = inv.ticket_publish;
                // Consumes parallel wave-0 Top-K lookup (`lds_loc[16]`, zero serialized loads!).
                const bool any_external_slot = (lds_loc[16] != 0u);
                std::uint32_t *const wire_enc_dst = targs.hiddenWireEncodingDst();
                const bool use_exact_q8 =
                    (wire_enc_dst != nullptr) &&
                    (targs.d_model == 2560) &&
                    ((reinterpret_cast<std::uintptr_t>(targs.hidden_rows_dst) & 15u) == 0u);
                if (tid == 0)
                {
                    if (targs.logical_row_count_dst)
                    {
                        *targs.logical_row_count_dst =
                            targs.logical_row_count_src ? *targs.logical_row_count_src : std::int32_t{1};
                    }
                    if (targs.residency_epoch_dst && targs.residency_epoch_src)
                        *targs.residency_epoch_dst = *targs.residency_epoch_src;
                    if (wire_enc_dst)
                        *wire_enc_dst = use_exact_q8 ? 1u : 0u;
                }
                if (tid < kTopK && tid < targs.top_k)
                {
                    targs.routing_indices_dst[tid] = static_cast<float>(lds_eid[tid]);
                    targs.routing_weights_dst[tid] = lds_wt[tid];
                }
                if (any_external_slot)
                {
                    if (use_exact_q8)
                    {
                        // Zero-ALU 0-ULP ExactQ8 wire copy straight from persistent LDS
                        // (`lds_mq8[2560 B] | lds_msc[320 B]` = 2,880 B = 180 x uint4 vs 10,240 B FP32).
                        constexpr int kExactQ8U4 = (2560 + (2560 / 32) * 4) / 16; // 180
                        const auto *__restrict__ src_q8_4 =
                            reinterpret_cast<const uint4 *>(lds_raw + kPersistBase);
                        auto *__restrict__ dst_q8_4 =
                            reinterpret_cast<uint4 *>(targs.hidden_rows_dst);
                        if (tid < kExactQ8U4)
                            dst_q8_4[tid] = src_q8_4[tid];
                    }
                    else
                    {
                        const bool vec4_ok =
                            ((targs.d_model & 3) == 0) &&
                            (((reinterpret_cast<std::uintptr_t>(targs.hidden_rows_src) |
                               reinterpret_cast<std::uintptr_t>(targs.hidden_rows_dst)) & 15u) == 0u);
                        if (vec4_ok)
                        {
                            const int vecs = targs.d_model >> 2;
                            const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(targs.hidden_rows_src);
                            auto *__restrict__ dst4 = reinterpret_cast<float4 *>(targs.hidden_rows_dst);
                            for (int v = tid; v < vecs; v += kThreads1024)
                                dst4[v] = src4[v];
                        }
                        else
                        {
                            for (int i = tid; i < targs.d_model; i += kThreads1024)
                                targs.hidden_rows_dst[i] = targs.hidden_rows_src[i];
                        }
                    }
                }
                const int fence_limit = any_external_slot
                    ? (use_exact_q8 ? 180 : (targs.d_model >> 2))
                    : kTopK;
                if (tid < fence_limit || tid < kTopK)
                    __threadfence_system();
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid == 0)
                {
                    __hip_atomic_store(
                        targs.publication_signal_dst,
                        std::uint64_t{1u},
                        __ATOMIC_RELEASE,
                        __HIP_MEMORY_SCOPE_SYSTEM);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }

        // =====================================================================
        // Phase 5b: Wave-Uniform 64/64-Lane Fused RoutedGU + In-Register SwiGLU+Q8 (bid 0..49)
        //        || Overlapped SharedDown directly into `inv.shared_output` (bid 50..55, 0.00 us!)
        //        || Overlapped selectMoEIntermediateShardRow validation (bid 50, wave 7, 0.00 us!)
        // =====================================================================
        auto *rt_q8_g = reinterpret_cast<std::int8_t *>(sc.hc.hcDownPartials());
        auto *rt_sc_g = reinterpret_cast<float *>(reinterpret_cast<std::uint8_t *>(sc.hc.hcDownPartials()) + 1600u);
        {
            if (bid < 50)
            {
                const int slot = __builtin_amdgcn_readfirstlane(bid / 5);
                const int blk = __builtin_amdgcn_readfirstlane(bid - slot * 5);
                const std::uint8_t is_loc = __builtin_amdgcn_readfirstlane(lds_loc[slot]);
                if (is_loc != 0u)
                {
                    const int is_up = __builtin_amdgcn_readfirstlane(wave >> 3);
                    const int kw = __builtin_amdgcn_readfirstlane(wave & 7);
                    const int c = lane >> 1;
                    const int h = lane & 1;
                    const int col = blk * 32 + c;
                    const int eid = __builtin_amdgcn_readfirstlane(lds_eid[slot]);
                    const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                    const auto up_m = fast_cb::hoistUniformPlanes(is_up ? ed.up : ed.gate, 160u);
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up_m.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up_m.scales);
                    auto *lds_f = reinterpret_cast<float *>(lds_raw);
                    const std::uint32_t pv0 = static_cast<std::uint32_t>(blk * 1024 + lane * 16);
                    const std::uint32_t sv0 = static_cast<std::uint32_t>(col) * 2u + (h ? (5u * (160u << 1u)) : 0u);
                    const int b0_wave = __builtin_amdgcn_readfirstlane(kw * 10);
                    auto ld = [&](int j, uint4 &w0, uint4 &w1, std::uint16_t &s16) __attribute__((always_inline)) {
                        const std::uint32_t bku = static_cast<std::uint32_t>(b0_wave + j);
                        w0 = fast_cb::loadBufNt4(r_wp, pv0, bku * (160u << 5u));
                        w1 = fast_cb::loadBufNt4(r_wp, pv0, (bku + 5u) * (160u << 5u));
                        s16 = fast_cb::loadBufSlc16(r_ws, sv0, bku * (160u << 1u));
                    };
                    float acc = 0.0f;
                    auto cs = [&](int j, const uint4 &w0, const uint4 &w1, std::uint16_t s16) __attribute__((always_inline)) {
                        const int b = b0_wave + j;
                        const int4 a0 = lds_mq8_i4[(b << 1) | h];
                        const int4 a1 = lds_mq8_i4[((b + 5) << 1) | h];
                        int d0 = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                        d0 = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d0);
                        d0 = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d0);
                        d0 = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d0);
                        int d1 = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), 0);
                        d1 = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d1);
                        d1 = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d1);
                        d1 = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d1);
                        const int d = (h ? d1 : d0) +
                                      __builtin_amdgcn_mov_dpp(h ? d0 : d1, 0xb1, 15, 15, false);
                        acc = device_fp32_contract::add(
                            acc, device_native_quantised_contract::singleScaleBlock(
                                     d, __half2float(__ushort_as_half(s16)), lds_msc[b + (h ? 5 : 0)]));
                    };
                    uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                    std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                    ld(0, w0A, w1A, sA);
                    ld(1, w0B, w1B, sB);
                    ld(2, w0C, w1C, sC);
                    cs(0, w0A, w1A, sA); ld(3, w0A, w1A, sA);
                    cs(1, w0B, w1B, sB); ld(4, w0B, w1B, sB);
                    cs(2, w0C, w1C, sC);
                    cs(3, w0A, w1A, sA);
                    cs(4, w0B, w1B, sB);
                    lds_f[((is_up << 4) | (kw << 1) | h) * 32 + (c ^ (h << 4))] = acc;
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (wave == 0)
                    {
                        const int col_loc = lane & 31;
                        const float *fp = lds_f + ((lane >> 5) ? (16 * 32) : 0);
                        float v = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; ++pi)
                            v = device_fp32_contract::add(v, fp[pi * 32 + (col_loc ^ ((pi & 1) << 4))]);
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
            else if (bid < 54)
            {
                // Dedicated 4-CTA x 10-wave = 40-tile SharedDown (bid 50..53), leaving bid 54 (dispatch_batch)
                // and bid 55 (ticket_publish) 100% free of SharedDown work so they never straggle Phase 5b!
                const int sh_bid = __builtin_amdgcn_readfirstlane(bid - 50);
                if (wave < 10)
                {
                    const int tile64 = sh_bid * 10 + wave;
                    if (tile64 < 40)
                    {
                        const int col = tile64 * 64 + lane;
                        const auto up_d = fast_cb::hoistUniformPlanes(inv.shared_down, 2560u);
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
                            w0 = fast_cb::loadBufSlc4(r_wp, pv0, p_off);
                            w1 = fast_cb::loadBufSlc4(r_wp, pv0 | 16u, p_off);
                            s32 = fast_cb::loadBufSlc32(r_ws, sv0, bku * (2560u << 1u));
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
                        inv.shared_output[col] = acc;
                    }
                }
                else if (sh_bid == 0 && wave == 10 && lane < kTopK && inv.intermediate_shard_runtime)
                {
                    const int my_eid = lds_eid[lane];
                    const bool is_loc = (lds_loc[lane] != 0u);
                    const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
                    MoEIntermediateShardRowSelection sel{};
                    [[clang::always_inline]] sel = selectMoEIntermediateShardRow(binding, bank, my_eid, participant_id);
                    if (sel.disposition == MoEIntermediateShardRowDisposition::Invalid ||
                        (sel.disposition == MoEIntermediateShardRowDisposition::Local) != is_loc)
                        __builtin_trap();
                }
            }
            gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);
        }

        // =====================================================================
        // Phase 6: 0.6 us L2-hot load of 1,600 B rt_q8 + 200 B rt_sc into LDS
        // =====================================================================
        auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);
        auto *lds_sc = reinterpret_cast<float *>(lds_raw + 1600u);
        {
            if (tid < 400)
                reinterpret_cast<std::uint32_t *>(lds_q8)[tid] =
                    fast_cb::loadG32<false>(reinterpret_cast<const std::uint32_t *>(rt_q8_g) + tid);
            if (tid < 50)
                lds_sc[tid] = __uint_as_float(fast_cb::loadG32<false>(rt_sc_g + tid));
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // =====================================================================
        // Phase 7: 10-Wave 1-Expert/Wave Pipe=3 L1D RoutedDown directly into
        //          `inv.route_contributions[slot * 2560 + col]` (Root) OR fused
        //          in-LDS 0-ULP prefolded cohort + shared P2P publish (Peers)!
        // =====================================================================
        const int c0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / kGrid) << 1);
        const int c1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / kGrid) << 1);
        const int nc = c1 - c0;
        const bool unweighted = inv.route_partials_unweighted;
        if (wave < kTopK)
        {
            const int pair = lane >> 1;
            const int hp = lane & 1;
            const bool active = (__builtin_amdgcn_readfirstlane(lds_loc[wave]) != 0u);
            const std::size_t out_base = static_cast<std::size_t>(wave) * 2560u + static_cast<std::size_t>(c0);
            if (active)
            {
                const int eid = __builtin_amdgcn_readfirstlane(lds_eid[wave]);
                const auto up_d = fast_cb::hoistUniformPlanes(
                    fast_cb::uniformPtr(&bank.experts[eid])->down, 2560u);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(up_d.payload);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(up_d.scales);
                const auto *lq_i4 = reinterpret_cast<const int4 *>(lds_q8 + wave * 160);
                const float *lsc = lds_sc + wave * 5;
                const float wt = lds_wt[wave];
                auto run_pass = [&](int col_off, bool valid_col) __attribute__((always_inline)) {
                    if (!valid_col)
                        return;
                    const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + col_off + pair);
                    const std::uint32_t pv0 = (col_u << 5u) | (static_cast<std::uint32_t>(hp) << 4u);
                    const std::uint32_t sv0 = col_u << 1u;
                    auto ld = [&](int bk, uint4 &wv, std::uint16_t &s16) __attribute__((always_inline)) {
                        const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                        wv = fast_cb::loadBufNt4(r_wp, pv0, bku * (2560u << 5u));
                        s16 = fast_cb::loadBufSlc16(r_ws, sv0, bku * (2560u << 1u));
                    };
                    float raw = 0.0f;
                    auto cs = [&](int bk, const uint4 &wv, std::uint16_t s16) __attribute__((always_inline)) {
                        const int4 av = lq_i4[(bk << 1) | hp];
                        int d = rocm_integer_contract::signedDot4(av.x, static_cast<int>(wv.x), 0);
                        d = rocm_integer_contract::signedDot4(av.y, static_cast<int>(wv.y), d);
                        d = rocm_integer_contract::signedDot4(av.z, static_cast<int>(wv.z), d);
                        d = rocm_integer_contract::signedDot4(av.w, static_cast<int>(wv.w), d);
                        const int full = d + __builtin_amdgcn_mov_dpp(d, 0xb1, 15, 15, false);
                        if (hp == 0)
                        {
                            raw = device_fp32_contract::add(
                                raw, device_native_quantised_contract::singleScaleBlock(
                                         full, __half2float(__ushort_as_half(s16)), lsc[bk]));
                        }
                    };
                    uint4 wA{}, wB{}, wC{};
                    std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                    ld(0, wA, sA); ld(1, wB, sB); ld(2, wC, sC);
                    cs(0, wA, sA); ld(3, wA, sA);
                    cs(1, wB, sB); ld(4, wB, sB);
                    cs(2, wC, sC); cs(3, wA, sA); cs(4, wB, sB);
                    if (hp == 0)
                    {
                        inv.route_contributions[out_base + static_cast<std::size_t>(col_off + pair)] =
                            unweighted ? raw : device_fp32_contract::multiply(wt, raw);
                    }
                };
                run_pass(0, true);
                run_pass(32, pair < (nc - 32));
            }
            else if (hp == 0)
            {
                inv.route_contributions[out_base + static_cast<std::size_t>(pair)] = 0.0f;
                if (pair < (nc - 32))
                    inv.route_contributions[out_base + static_cast<std::size_t>(32 + pair)] = 0.0f;
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }
} // namespace

    const void *fastMappedGroupedVerifierHCFFNM1TP4Q8Function(bool router_fp16) noexcept
    {
        return router_fp16
                   ? reinterpret_cast<const void *>(&mappedVerifierHCFFNM1TP4RouterQ8Kernel<true>)
                   : reinterpret_cast<const void *>(&mappedVerifierHCFFNM1TP4RouterQ8Kernel<false>);
    }

} // namespace llaminar2::rocm
