/**
 * @file ROCmMappedGroupedVerifierHCFFNCompact8.hip
 * @brief 1024-thread (56 CTAs = 1 CTA/CU on MI50) L1I-compact, 0-spill persistent cooperative
 *        ROCm mapped-overlay HC + Router + TopK + Inline Ticket/Dispatch + FFN megakernel
 *        for grouped MTP verification (`M in [2, 8]`, `H = 2560`, `R = 320`, `E = 512`,
 *        `top_k = 10`, `Fr = Fs = 160`, all `Q8_0`, `FP16`/`FP32` router).
 *
 * Reuses the proven 0-ULP, 0-spill Compact8 building blocks from
 * `ROCmGroupedVerifierHCFFNCompact8.hip.inc` and adapts them for mapped continuation overlays:
 *   - Phases 1..3: `executeVerifierHCPrefix1024Compact8` (`Q8_0` HC prefix + deferred FP32 injection).
 *   - Phase 4a: Exact 0-ULP `K_PART=8` `FP16` or 2-pass `FP32` Router (64/64-lane SLC coalesced
 *     loads + bank-free LDS transpose, 0-ULP bit-identical to `M1-1024`) || deferred FP32
 *     injection || `mixed_q8/meta` quantization || `rt -> bank -> local_compute_mask` prefetch.
 *   - Phase 4bc: 8-CTA 1-wave/row exact 512-expert Top-K (`bid 48..48+live-1`) + runtime route
 *     publication + LDS `mixed_q8/meta` staging || 40-CTA `Pipe=3` L1D `Q8_0` SharedGU (`bid 0..39`).
 *   - Phase 4d: Zero-spill early inline `ticket_publish` (wakes `CPU:0`) + call-free inline
 *     stage `>= 1` `dispatch_batch_lanes` (wakes `CPU:1` simultaneously with `CPU:0` while GPU
 *     routed compute runs; deletes 47 HIP graph nodes per `M=2..8` verifier graph) + Shared
 *     SwiGLU->Q8 quantization + 3-bucket deterministic LPT LDS ActiveDir.
 *   - Phase 5: Double-buffered 1-barrier/tile `Q8_0` Routed Gate+Up+SwiGLU+Q8 (`fusedGateUpCompact8OneBar<19, 8>`).
 *   - Phase 6: 4-wave Sub-CTA `Pipe=3` L1D `Q8_0` SharedDown directly into `inv.shared_output`
 *     and RoutedDown directly into `inv.route_contributions` (unweighted or pre-weighted; remote
 *     and inactive slots zeroed; ZERO Phase 7 fold).
 *
 * Strictly enforces 56 CTAs (4 SE x 14 CUs) on Vega20 (gfx906 MI50) to respect the MEC/SPI CWSR
 * 59/60 SE-saturation guard, 0B memory register spills, and 0-ULP serial-vs-grouped equivalence.
 */
#include "kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNCompact8.hip.inc"
#include "execution/moe/MoEOverlaySharedDispatchSelection.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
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
    /**
     * @brief Zero-call, zero-spill inline `M in [1, 8]` stage `>= 1` dispatch metadata pack.
     *
     * Runs on `tid == 0` of `bid < dispatch_batch_lane_count` right after Phase 4bc Top-K so
     * remote CPU/GPU followers wake simultaneously with colocated `CPU:0` while GPU Phase 5+6
     * execute. Stage 0 (`stage_ordinal == 0`) uses standalone `DispatchPackBatch` for cold
     * identity/digest acquisition, keeping this 1024-thread kernel free of stack frames and
     * `__noinline__` calls.
     */
    __device__ __forceinline__ void packDispatchMetadataCompact8StageNInline(
        const MoEOverlayActivationDispatchPackLaunch &pack) noexcept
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
            pack.physical_rows >= 1 && pack.physical_rows <= 8 && pack.stage_ordinal > 0u &&
            grant->digest.valid() && grant->generation != 0u && grant->placement_epoch != 0u &&
            grant->stage_count > pack.stage_ordinal && grant->physical_rows == pack.physical_rows &&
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
            pack.active_row_count_device ? *pack.active_row_count_device : pack.physical_rows;
        if (__builtin_expect(active_rows < 0 || active_rows > pack.physical_rows, 0))
        {
            failInline(MoEOverlayActivationStatusCode::PayloadMismatch);
            return;
        }

        const std::int32_t *route_participants = sel_bank.route_participants;
        std::uint64_t compact_rows = 0u;
        std::uint64_t compact_entries = 0u;
        pack.packet.entry_offsets[0] = 0;

#pragma unroll 1
        for (std::int32_t row = 0; row < active_rows; ++row)
        {
            const std::uint64_t row_entry_start = compact_entries;
            const std::int32_t slot_base = row * pack.packet.top_k;
#pragma unroll 1
            for (std::int32_t r = 0; r < pack.packet.top_k; ++r)
            {
                const std::int32_t slot = slot_base + r;
                const float expert_fp32 = pack.route_expert_ids_fp32[slot];
                const float route_weight = pack.route_weights[slot];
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
                pack.packet.compact_route_slots[compact_entries] =
                    static_cast<std::int32_t>(
                        compact_rows * static_cast<std::uint64_t>(pack.packet.top_k) +
                        (compact_entries - row_entry_start));
                ++compact_entries;
            }
            if (compact_entries > row_entry_start)
            {
                if (__builtin_expect(compact_rows >= pack.packet.row_capacity, 0))
                {
                    failInline(MoEOverlayActivationStatusCode::PayloadMismatch);
                    return;
                }
                pack.packet.row_ids[compact_rows] = row;
                ++compact_rows;
                pack.packet.entry_offsets[compact_rows] = static_cast<std::int32_t>(compact_entries);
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
        grant->single_row_id = (compact_rows == 1u) ? pack.packet.row_ids[0] : -1;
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

    __device__ __forceinline__ void releaseDispatchTimelineCompact8Inline(
        const MoEOverlayActivationTimelinePublishDeviceBinding &pub) noexcept
    {
        if (pub.signal != nullptr)
        {
            __hip_atomic_store(
                pub.signal, pub.value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
#endif

    template <bool RouterFP16, int RoutedGuCB = 19>
    __global__ __launch_bounds__(kThreads1024, 1)
    void mappedVerifierHCFFNCompact8TP4Q8Kernel(MappedGroupedVerifierHCFFNArgs inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int E = 512;
        constexpr int kTopK = 10;
        constexpr int kGrid = 56;
        constexpr int Fr = 160;
        constexpr int Fs = 160;
        constexpr std::size_t kArenaBytes = kHCFFN1024ArenaBytes; // 64,000 B
        __shared__ VerifierHCFFN1024Shared shared;

        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int live = readLiveRows(inv.live_rows, cap);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int wlane = tid & 63;

        std::size_t hc_tail = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, H, R, hc_tail);
        const HCFFN1024ScratchLayout sc{hc_sc, hc_tail, cap, H, E, kTopK, Fr, Fs};
        unsigned barrier_phase = 0u;

        if (live == 0)
        {
            const std::size_t rt_total = static_cast<std::size_t>(cap) * static_cast<std::size_t>(kTopK) * 2560u;
            for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                 idx < rt_total;
                 idx += static_cast<std::size_t>(kGrid) * kThreads1024)
            {
                inv.route_contributions[idx] = 0.0f;
            }
            const std::size_t sh_total = static_cast<std::size_t>(cap) * 2560u;
            for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                 idx < sh_total;
                 idx += static_cast<std::size_t>(kGrid) * kThreads1024)
            {
                inv.shared_output[idx] = 0.0f;
            }
            if (bid == 0 && tid < cap * kTopK)
            {
                auto *rt0 = const_cast<DeviceMoELayerRuntimeView *>(fast_cb::uniformPtr(
                    reinterpret_cast<const DeviceMoELayerRuntimeView *>(inv.runtime)));
                if (rt0->route_expert_ids) rt0->route_expert_ids[tid] = -1;
                if (rt0->route_weights) rt0->route_weights[tid] = 0.0f;
                if (rt0->route_participant_ids) rt0->route_participant_ids[tid] = -1;
                if (cap == 1)
                {
                    rt0->topk_expert_ids[tid] = -1;
                    rt0->topk_weights[tid] = 0.0f;
                }
                if (static_cast<std::uint32_t>(tid) < rt0->deferred_verifier_route_capacity)
                {
                    if (rt0->deferred_verifier_route_expert_ids) rt0->deferred_verifier_route_expert_ids[tid] = -1;
                    if (rt0->deferred_verifier_route_participant_ids) rt0->deferred_verifier_route_participant_ids[tid] = -1;
                }
                inv.router_indices[tid] = 0.0f;
                inv.router_weights_output[tid] = 0.0f;
            }
            if (inv.ticket_publish.valid() ||
                (inv.dispatch_batch_lanes != nullptr && inv.dispatch_batch_lane_count > 0u))
            {
                gridBarrier1024<false, true>(sc.hc.bar, kGrid, barrier_phase, true);
                if (inv.dispatch_batch_lanes != nullptr &&
                    static_cast<std::uint32_t>(bid) < inv.dispatch_batch_lane_count &&
                    tid == 0)
                {
                    packDispatchMetadataCompact8StageNInline(inv.dispatch_batch_lanes[bid].pack);
                    __threadfence_system();
                    releaseDispatchTimelineCompact8Inline(inv.dispatch_batch_lanes[bid].publish);
                }
                if (inv.ticket_publish.valid())
                {
                    mapped_overlay_device::cooperativePublishMappedDispatchTicket(
                        inv.ticket_publish, 0,
                        [&]() { gridBarrier1024<false, true>(sc.hc.bar, kGrid, barrier_phase, true); });
                }
            }
            return;
        }

        const NativeEmbeddingIQTables empty_iq{};
        const rocm_q8_residual::NativeDecoder decoder(empty_iq);

        // Tail LDS slots preserved across Bar4a (ptr prefetch) and ActDir->P5 (selected-expert bitmask).
        constexpr std::size_t kP4aInjLdsOff = 51264u;
        constexpr std::size_t kPtrPrefetchLdsOff = 63872u;   // 3 x uintptr_t = 24 B ({rt, bank, local_mask})
        constexpr std::size_t kSavedMaskAllLdsOff = 63936u;  // 16 x uint32_t = 64 B (dir0.mask_all[0..15])
        static_assert(51200u + 5u * sizeof(float) <= kP4aInjLdsOff);
        static_assert((kP4aInjLdsOff & 15u) == 0u && kP4aInjLdsOff + 10240u <= kPtrPrefetchLdsOff);
        static_assert((kPtrPrefetchLdsOff & 15u) == 0u &&
                          kPtrPrefetchLdsOff + 3u * sizeof(std::uintptr_t) <= kSavedMaskAllLdsOff);
        static_assert(kSavedMaskAllLdsOff + 16u * sizeof(std::uint32_t) <= kArenaBytes);

        // =====================================================================
        // Phases 1..3: Compact8 Q8_0 HC Prefix (concurrent Q8_0 injection in
        //              Phase 2 idle wave 12; deferred FP32 injection in Phase 4a;
        //              mixed_h2 pre-packed only when RouterFP16 == true)
        // =====================================================================
        executeVerifierHCPrefix1024Compact8<false, true, true, RouterFP16, true>(
            inv.hc, sc.hc, live, shared.u.prefix, barrier_phase);

        // =====================================================================
        // Phase 4a: Exact 0-ULP K_PART=8 FP16 or 2-Pass FP32 Router
        //        || Deferred FP32 Injection (`bid < live*4`, `waves 4..7`)
        //        || FP32 mixed_q8 Quant || LDS `rt -> bank -> local_mask` prefetch
        // =====================================================================
        {
            const int e_begin = __builtin_amdgcn_readfirstlane((bid * E) / kGrid);
            const int e_end = __builtin_amdgcn_readfirstlane(((bid + 1) * E) / kGrid);
            const int nl = __builtin_amdgcn_readfirstlane(e_end - e_begin); // 9 or 10 <= 10
            const float *mixed_base = fast_cb::uniformPtr(inv.hc.mixed_out);
            auto *lds_w = reinterpret_cast<uint4 *>(shared.u.raw + 40960u);
            float *lds_aux = reinterpret_cast<float *>(shared.u.raw + 51200u);
            float *lds_inj = reinterpret_cast<float *>(shared.u.raw + kP4aInjLdsOff);

            if (tid == 0)
            {
                reinterpret_cast<std::uint32_t *>(lds_aux + 4)[0] = 0u;
                reinterpret_cast<std::uint32_t *>(lds_inj + 256)[0] = 0u;
                if (bid == 0)
                {
                    *sc.phase5TileCounter() = 0u;
                    *sc.phase6TileCounter() = 0u;
                }
            }

            const int n_inj = live << 2;
            const bool inj_cta = (bid < n_inj);
            const int r_w = inj_cta
                ? ((wave < 4) ? wave : ((wave >= 8) ? (wave - 4) : -1))
                : wave;

            if constexpr (RouterFP16)
            {
                const auto *mixed_h2_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixedHalf2()));
                const auto *gate_base = fast_cb::uniformPtr(
                    static_cast<const std::uint32_t *>(inv.router_weights));
                auto *lds_h2 = reinterpret_cast<uint4 *>(shared.u.raw);
                {
                    const int r = __builtin_amdgcn_readfirstlane(wave >> 1);
                    const int h = __builtin_amdgcn_readfirstlane(wave & 1);
                    if (r < live)
                    {
                        const uint4 *mr = mixed_h2_u4 + static_cast<std::size_t>(r) * 320u;
                        const int k_end = h * 160 + 160;
#pragma unroll
                        for (int step = 0; step < 3; ++step)
                        {
                            const int k = h * 160 + step * 64 + wlane;
                            if (k < k_end)
                                lds_h2[k * 8 + ((r ^ k) & 7)] = fast_cb::loadG4<false>(mr + k);
                        }
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                if (r_w >= 0 && r_w < nl)
                {
                    const int p_loc = wlane >> 3;
                    const int r_loc = wlane & 7;
                    const int r_safe = (r_loc < live) ? r_loc : 0;
                    uint4 *my_w = lds_w + r_w * 64;
                    const int k_base = p_loc * 40;
                    const int w_swz = (p_loc << 3) | (r_loc ^ p_loc);
                    const auto r_wbuf = fast_cb::makeSlcBufferRsrc(
                        gate_base + static_cast<std::size_t>(e_begin + r_w) * 1280u);
                    const std::uint32_t wb = static_cast<std::uint32_t>(k_base + r_loc) * 16u;
                    uint4 w0 = fast_cb::loadBufSlc4(r_wbuf, wb + 0u);
                    uint4 w1 = fast_cb::loadBufSlc4(r_wbuf, wb + 128u);
                    uint4 w2 = fast_cb::loadBufSlc4(r_wbuf, wb + 256u);
                    float acc = 0.0f;
#pragma unroll
                    for (int c = 0; c < 5; ++c)
                    {
                        if (c == 0) { my_w[w_swz] = w0; w0 = fast_cb::loadBufSlc4(r_wbuf, wb + 384u); }
                        else if (c == 1) { my_w[w_swz] = w1; w1 = fast_cb::loadBufSlc4(r_wbuf, wb + 512u); }
                        else if (c == 2) { my_w[w_swz] = w2; }
                        else if (c == 3) { my_w[w_swz] = w0; }
                        else { my_w[w_swz] = w1; }
                        __builtin_amdgcn_wave_barrier();
                        const int j0 = c * 8;
#pragma unroll
                        for (int k = 0; k < 8; ++k)
                        {
                            const int kj = k_base + j0 + k;
                            const uint4 ww = my_w[(p_loc << 3) | (k ^ p_loc)];
                            const uint4 xv = lds_h2[kj * 8 + ((r_safe ^ kj) & 7)];
                            acc = router_native::router_fp16_fdot2_pair(xv.x, ww.x, acc);
                            acc = router_native::router_fp16_fdot2_pair(xv.y, ww.y, acc);
                            acc = router_native::router_fp16_fdot2_pair(xv.z, ww.z, acc);
                            acc = router_native::router_fp16_fdot2_pair(xv.w, ww.w, acc);
                        }
                    }
                    float tot = acc;
#pragma unroll
                    for (int p = 1; p < 8; ++p)
                        tot = __fadd_rn(tot, __shfl(acc, (p << 3) | r_loc, 64));
                    if (p_loc == 0 && r_loc < live)
                    {
                        sc.routerLogits()[static_cast<std::size_t>(r_loc) * 512u +
                                          static_cast<std::size_t>(e_begin + r_w)] = tot;
                    }
                }
            }
            else
            {
                // Exact 0-ULP K_PART=8 FP32 Router in 2 x 40 KB bank-free LDS strips
                // (strip 0 = first 40 float4s of each of 8 partitions; strip 1 = second 40 float4s).
                // Preserves exact ascending k=0..319 fmaf order per partition and p=0..7 __fadd_rn
                // reduction -> 0-ULP bit-identical to M1-1024 and Shard0 `can_fast_fp32`!
                const auto *mixed_f4 = reinterpret_cast<const float4 *>(mixed_base);
                const float *gate_fp32 = fast_cb::uniformPtr(
                    static_cast<const float *>(inv.router_weights));
                auto *lds_x4 = reinterpret_cast<float4 *>(shared.u.raw); // 320 * 8 * 16 B = 40,960 B

                auto loadStrip = [&](int strip_half) __attribute__((always_inline)) {
                    const int r = __builtin_amdgcn_readfirstlane(wave >> 1);
                    const int h = __builtin_amdgcn_readfirstlane(wave & 1);
                    if (r < live)
                    {
                        const float4 *mr = mixed_f4 + static_cast<std::size_t>(r) * 640u;
                        const int k_end = h * 160 + 160;
#pragma unroll
                        for (int step = 0; step < 3; ++step)
                        {
                            const int idx320 = h * 160 + step * 64 + wlane;
                            if (idx320 < k_end)
                            {
                                const int p = (idx320 * 1639) >> 16; // exact idx320 / 40 for 0..319
                                const int j = idx320 - p * 40;
                                lds_x4[idx320 * 8 + ((r ^ idx320) & 7)] =
                                    mr[p * 80 + strip_half * 40 + j];
                            }
                        }
                    }
                };

                loadStrip(0);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                float acc = 0.0f;
                const int p_loc = wlane >> 3;
                const int r_loc = wlane & 7;
                const int r_safe = (r_loc < live) ? r_loc : 0;
                const int w_swz = (p_loc << 3) | (r_loc ^ p_loc);
                uint4 *my_w = (r_w >= 0 && r_w < nl) ? (lds_w + r_w * 64) : lds_w;

                auto runStrip = [&](int strip_half) __attribute__((always_inline)) {
                    if (r_w >= 0 && r_w < nl)
                    {
                        const auto r_wbuf = fast_cb::makeSlcBufferRsrc(
                            gate_fp32 + static_cast<std::size_t>(e_begin + r_w) * 2560u);
                        const std::uint32_t wb =
                            static_cast<std::uint32_t>(p_loc * 80 + strip_half * 40 + r_loc) * 16u;
                        uint4 w0 = fast_cb::loadBufSlc4(r_wbuf, wb + 0u);
                        uint4 w1 = fast_cb::loadBufSlc4(r_wbuf, wb + 128u);
                        uint4 w2 = fast_cb::loadBufSlc4(r_wbuf, wb + 256u);
#pragma unroll
                        for (int c = 0; c < 5; ++c)
                        {
                            if (c == 0) { my_w[w_swz] = w0; w0 = fast_cb::loadBufSlc4(r_wbuf, wb + 384u); }
                            else if (c == 1) { my_w[w_swz] = w1; w1 = fast_cb::loadBufSlc4(r_wbuf, wb + 512u); }
                            else if (c == 2) { my_w[w_swz] = w2; }
                            else if (c == 3) { my_w[w_swz] = w0; }
                            else { my_w[w_swz] = w1; }
                            __builtin_amdgcn_wave_barrier();
                            const int j0 = p_loc * 40 + c * 8;
#pragma unroll
                            for (int k = 0; k < 8; ++k)
                            {
                                const int kj = j0 + k;
                                const uint4 ww = my_w[(p_loc << 3) | (k ^ p_loc)];
                                const float4 xv = lds_x4[kj * 8 + ((r_safe ^ kj) & 7)];
                                acc = fmaf(xv.x, __uint_as_float(ww.x), acc);
                                acc = fmaf(xv.y, __uint_as_float(ww.y), acc);
                                acc = fmaf(xv.z, __uint_as_float(ww.z), acc);
                                acc = fmaf(xv.w, __uint_as_float(ww.w), acc);
                            }
                        }
                    }
                };

                runStrip(0);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                loadStrip(1);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                runStrip(1);

                if (r_w >= 0 && r_w < nl)
                {
                    float tot = acc;
#pragma unroll
                    for (int p = 1; p < 8; ++p)
                        tot = __fadd_rn(tot, __shfl(acc, (p << 3) | r_loc, 64));
                    if (p_loc == 0 && r_loc < live)
                    {
                        sc.routerLogits()[static_cast<std::size_t>(r_loc) * 512u +
                                          static_cast<std::size_t>(e_begin + r_w)] = tot;
                    }
                }
            }

            // Deferred FP32 Injection (`bid < live*4`, `waves 4..7`) || mixed_q8 quant + ptr prefetch
            if (inj_cta && wave >= 4 && wave < 8)
            {
                runDeferredFP32Injection4Wave1024(inv.hc, live, lds_inj);
            }
            else if (!(r_w >= 0 && r_w < nl))
            {
                int my_w = -1;
                int base_w = 0;
                if (bid < n_inj)
                {
                    if (wave >= 14) my_w = wave - 14;
                    base_w = bid * 2;
                }
                else
                {
                    if (wave >= 10) my_w = wave - 10;
                    base_w = n_inj * 2 + (bid - n_inj) * 6;
                }
                if (my_w >= 0)
                {
                    const int tot_sw = (n_inj * 2 + (kGrid - n_inj) * 6) * 2;
                    const int sw_id = (base_w + my_w) * 2 + (wlane >> 5);
                    const int wl32 = wlane & 31;
                    const int total_h_blks = live * 80;
                    if (my_w == 0 && wlane == 0)
                    {
                        const auto *rt_p = fast_cb::uniformPtr(
                            reinterpret_cast<const DeviceMoELayerRuntimeView *>(inv.runtime));
                        const std::uint32_t b_idx = __builtin_amdgcn_readfirstlane(
                            router_native::runtime_require_decode_execution_bank(rt_p));
                        const DeviceMoEPlacementBankView *bs = fast_cb::uniformPtr(
                            router_native::runtime_placement_banks(rt_p));
                        if (!bs)
                            __builtin_trap();
                        const DeviceMoEPlacementBankView *bk = &bs[b_idx];
                        auto *ptr_lds = reinterpret_cast<std::uintptr_t *>(shared.u.raw + kPtrPrefetchLdsOff);
                        ptr_lds[0] = reinterpret_cast<std::uintptr_t>(rt_p);
                        ptr_lds[1] = reinterpret_cast<std::uintptr_t>(bk);
                        ptr_lds[2] = reinterpret_cast<std::uintptr_t>(bk->local_compute_mask);
                    }
                    for (int b = sw_id; b < total_h_blks; b += tot_sw)
                    {
                        const std::size_t eoff = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl32);
                        const float mv = __uint_as_float(fast_cb::loadG32<false>(mixed_base + eoff));
                        quantizeBlock32MoE1024(mv, sc.hc.mixed_q8, sc.hc.mixed_meta, eoff, static_cast<std::size_t>(b));
                    }
                }
            }
        }
        gridBarrier1024<false>(sc.hc.bar, kGrid, barrier_phase, true);

        // =====================================================================
        // Phase 4bc: 8-CTA Zero-Barrier 1-Wave Exact 512-Expert Top-K + Runtime
        //            Route Publication (`bid 48..48+live-1`, `wave 0`) + LDS
        //            `mixed_q8/meta` staging || 40-CTA `Pipe=3` L1D `Q8_0` SharedGU
        // =====================================================================
        constexpr std::size_t kMixedQ8Bytes = 20480u;
        constexpr std::size_t kFoldOff = 25600u;
        constexpr std::size_t kActDirOff = 61440u;
        constexpr std::size_t kActCntOff = 320u;
        constexpr std::size_t kActSlotsOff = 640u;
        static_assert(kFoldOff + 32768u <= kActDirOff);

        auto *p5_mixed_q8 = reinterpret_cast<std::int8_t *>(shared.u.raw);
        auto *p5_mixed_meta = reinterpret_cast<float2 *>(shared.u.raw + kMixedQ8Bytes);
        float *p5_fold = reinterpret_cast<float *>(shared.u.raw + kFoldOff);

        const auto *ptr_lds_p4 = reinterpret_cast<const std::uintptr_t *>(shared.u.raw + kPtrPrefetchLdsOff);
        auto *rt = const_cast<DeviceMoELayerRuntimeView *>(fast_cb::uniformPtr(
            reinterpret_cast<const DeviceMoELayerRuntimeView *>(ptr_lds_p4[0])));
        const DeviceMoEPlacementBankView &bank = *fast_cb::uniformPtr(
            reinterpret_cast<const DeviceMoEPlacementBankView *>(ptr_lds_p4[1]));
        const std::uint8_t *local_mask_ptr = fast_cb::uniformPtr(
            reinterpret_cast<const std::uint8_t *>(ptr_lds_p4[2]));
        const int participant_id = __builtin_amdgcn_readfirstlane(
            static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));

        auto stageMixedToLds = [&]() __attribute__((always_inline)) {
            const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_q8));
            const auto *src_meta_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_meta));
            const int q8_u4_cnt = live * 160;
            const int meta_u4_cnt = live * 40;
            uint4 st_q0{}, st_q1{}, st_m0{};
            if (tid < q8_u4_cnt)
                st_q0 = fast_cb::loadG4<false>(src_q8_u4 + tid);
            if (tid + kThreads1024 < q8_u4_cnt)
                st_q1 = fast_cb::loadG4<false>(src_q8_u4 + tid + kThreads1024);
            if (tid < meta_u4_cnt)
                st_m0 = fast_cb::loadG4<false>(src_meta_u4 + tid);
            auto *dst_q8_u4 = reinterpret_cast<uint4 *>(p5_mixed_q8);
            if (tid < q8_u4_cnt)
                dst_q8_u4[tid] = st_q0;
            if (tid + kThreads1024 < q8_u4_cnt)
                dst_q8_u4[tid + kThreads1024] = st_q1;
            auto *dst_meta_u4 = reinterpret_cast<uint4 *>(p5_mixed_meta);
            if (tid < meta_u4_cnt)
                dst_meta_u4[tid] = st_m0;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        };

        std::int8_t *shared_q8 = sc.sharedQ8();
        float2 *shared_meta = sc.sharedMeta();
        float *shared_sw_tmp = sc.sharedRaw();

        constexpr int kTopKBase = kGrid - 8; // 48
        bool p4bc_wrote = false;
        if (bid >= kTopKBase && (bid - kTopKBase) < live)
        {
            p4bc_wrote = true;
            const int my_row = bid - kTopKBase;
            const int t768 = tid - 256;
            const int q8_u4_cnt = live * 160;
            const int meta_u4_cnt = live * 40;
            if (wave == 0)
            {
                selectExact512Wave1PerRow(
                    sc.routerLogits() + static_cast<std::size_t>(my_row) * 512u,
                    my_row, kTopK, inv.normalize_router_weights,
                    local_mask_ptr,
                    inv.router_indices, inv.router_weights_output,
                    sc.slotExpertId(), sc.slotWeight(), sc.slotIsLocal(),
                    reinterpret_cast<std::uint32_t *>(p5_fold),
                    reinterpret_cast<std::uint16_t *>(p5_fold + 64));
                if (wlane < kTopK)
                {
                    const int slot = my_row * kTopK + wlane;
                    const int my_eid = sc.slotExpertId()[slot];
                    const float my_wt = sc.slotWeight()[slot];
                    const bool local_compute = (sc.slotIsLocal()[slot] != 0u);
                    const int slot_participant = local_compute ? participant_id : -1;
                    if (rt->route_expert_ids) rt->route_expert_ids[slot] = local_compute ? my_eid : -1;
                    if (rt->route_weights) rt->route_weights[slot] = local_compute ? my_wt : 0.0f;
                    if (rt->route_participant_ids) rt->route_participant_ids[slot] = slot_participant;
                    if (cap == 1 && my_row == 0)
                    {
                        rt->topk_expert_ids[slot] = local_compute ? my_eid : -1;
                        rt->topk_weights[slot] = local_compute ? my_wt : 0.0f;
                    }
                    if (static_cast<std::uint32_t>(slot) < rt->deferred_verifier_route_capacity)
                    {
                        if (rt->deferred_verifier_route_expert_ids) rt->deferred_verifier_route_expert_ids[slot] = my_eid;
                        if (rt->deferred_verifier_route_participant_ids) rt->deferred_verifier_route_participant_ids[slot] = slot_participant;
                    }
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
            else if (wave >= 4)
            {
                const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_q8));
                const auto *src_meta_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_meta));
                uint4 st_q8_0{}, st_q8_1{}, st_mt_0{};
                if (t768 < q8_u4_cnt)
                    st_q8_0 = fast_cb::loadG4<false>(src_q8_u4 + t768);
                if (t768 + 768 < q8_u4_cnt)
                    st_q8_1 = fast_cb::loadG4<false>(src_q8_u4 + t768 + 768);
                if (t768 < meta_u4_cnt)
                    st_mt_0 = fast_cb::loadG4<false>(src_meta_u4 + t768);
                auto *dst_q8_u4 = reinterpret_cast<uint4 *>(p5_mixed_q8);
                if (t768 < q8_u4_cnt)
                    dst_q8_u4[t768] = st_q8_0;
                if (t768 + 768 < q8_u4_cnt)
                    dst_q8_u4[t768 + 768] = st_q8_1;
                auto *dst_meta_u4 = reinterpret_cast<uint4 *>(p5_mixed_meta);
                if (t768 < meta_u4_cnt)
                    dst_meta_u4[t768] = st_mt_0;
            }
        }
        else if (bid < 40)
        {
            stageMixedToLds();
            p4bc_wrote = true;
            fusedSharedGateUp4ColQ8Pipe3(
                inv.shared_gate, inv.shared_up,
                bid << 2, Fs, live, p5_mixed_q8, p5_mixed_meta,
                p5_fold, shared_sw_tmp, nullptr, nullptr);
        }
        else
        {
            stageMixedToLds();
            if (bid == 40 && tid < (cap - live) * kTopK)
            {
                p4bc_wrote = true;
                const int sl = live * kTopK + tid;
                if (rt->route_expert_ids) rt->route_expert_ids[sl] = -1;
                if (rt->route_weights) rt->route_weights[sl] = 0.0f;
                if (rt->route_participant_ids) rt->route_participant_ids[sl] = -1;
                if (static_cast<std::uint32_t>(sl) < rt->deferred_verifier_route_capacity)
                {
                    if (rt->deferred_verifier_route_expert_ids) rt->deferred_verifier_route_expert_ids[sl] = -1;
                    if (rt->deferred_verifier_route_participant_ids) rt->deferred_verifier_route_participant_ids[sl] = -1;
                }
                inv.router_indices[sl] = 0.0f;
                inv.router_weights_output[sl] = 0.0f;
            }
        }
        gridBarrier1024<false>(sc.hc.bar, kGrid, barrier_phase, p4bc_wrote);

        // =====================================================================
        // Phase 4d-0: Zero-grid-barrier single-CTA overlapped CPU ticket +
        //             remote dispatch_batch publication (ROCm:0 only).
        //             bid 0..53 jump IMMEDIATELY into Phase 4d-1 + Phase 5
        //             dynamic work stealing (0.00 us critical-path stall!),
        //             while bid 54 (CPU:1) uses coalesced uint4 grant/descriptor
        //             snapshots + parallel 80-slot LDS compaction and bid 55
        //             (CPU:0) streams 0-ULP ExactQ8 rows straight from LDS
        //             p5_mixed_q8/meta, waking BOTH CPUs concurrently in ~6 us
        //             before joining Phase 5 dynamic work stealing!
        // =====================================================================
        {
            const bool has_ticket = inv.ticket_publish.valid();
            const bool has_dispatch =
                (inv.dispatch_batch_lanes != nullptr && inv.dispatch_batch_lane_count > 0u);
            if (has_dispatch && bid == 54)
            {
                static_assert((sizeof(MoEOverlayActivationDeviceEpochGrant) & 15u) == 0u);
                static_assert((sizeof(MoEOverlayActivationPayloadDescriptor) & 15u) == 0u);
                constexpr std::uint32_t kGrantU4 =
                    static_cast<std::uint32_t>(sizeof(MoEOverlayActivationDeviceEpochGrant) >> 4u);
                constexpr std::uint32_t kDescU4 =
                    static_cast<std::uint32_t>(sizeof(MoEOverlayActivationPayloadDescriptor) >> 4u);
                struct alignas(64) Bid54Compact8Scratch
                {
                    MoEOverlayActivationDeviceEpochGrant grant;
                    MoEOverlayActivationPayloadDescriptor desc;
                    DeviceMoEOverlayEpochTicket ticket;
                    std::uint64_t sel_bank_epoch;
                    std::int32_t active_rows;
                    std::uint32_t lane_flags; // bit0: ok, bit1: use_q8, bit2: compact
                    std::uint32_t bidx;
                    std::uint32_t compact_rows;
                    std::uint32_t compact_entries;
                    std::uint32_t bad_flag;
                    std::uint32_t sh_row_mask;
                    std::uint32_t copy_row_mask;
                    std::int32_t sh_tgt[16];
                    std::int32_t sh_coh[16];
                    std::uint8_t sh_joint[16];
                    std::int32_t s_eid[80];
                    float s_wt[80];
                    std::uint8_t s_keep[80];
                    std::int32_t compact_row_ids[8];
                    std::int32_t compact_entry_offsets[9];
                    std::int32_t compact_eid[80];
                    float compact_wt[80];
                    std::int32_t compact_orig[80];
                    std::int32_t compact_slot[80];
                };
                static_assert(kFoldOff + sizeof(Bid54Compact8Scratch) <= kActDirOff);
                auto &b54 = *reinterpret_cast<Bid54Compact8Scratch *>(shared.u.raw + kFoldOff);
                bool any_copied = false;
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

                    // Step 1: Single coalesced parallel load of grant, ticket, active_rows, and shared targets.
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
                        b54.active_rows =
                            pack.active_row_count_device ? *pack.active_row_count_device : pack.physical_rows;
                        b54.bad_flag = 0u;
                        b54.sh_row_mask = 0u;
                        b54.lane_flags = 0u;
                    }
                    else if (static_cast<std::uint32_t>(tid) >= 32u &&
                             static_cast<std::uint32_t>(tid) < 32u + sh_n)
                    {
                        const std::uint32_t m = static_cast<std::uint32_t>(tid) - 32u;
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

                    const std::uint32_t pbank = static_cast<std::uint32_t>(b54.ticket.selector & 1u);
                    const auto &sel_bank =
                        pack.placement.banks[pbank < kDeviceMoEOverlayEpochBankCount ? pbank : 0u];
                    const std::int32_t active_rows = b54.active_rows;
                    const int slot_cap = (active_rows > 0 && active_rows <= 8) ? (active_rows * pack.packet.top_k) : 0;

                    // Step 2: Parallel scan of all <= 80 route slots + sel_bank.epoch prefetch.
                    if (tid == 128)
                    {
                        b54.sel_bank_epoch =
                            (sel_bank.valid() && sel_bank.epoch)
                                ? static_cast<std::uint64_t>(*sel_bank.epoch)
                                : 0u;
                    }
                    else if (tid < slot_cap && tid < 80)
                    {
                        const float expert_fp32 = pack.route_expert_ids_fp32[tid];
                        const float route_weight = pack.route_weights[tid];
                        const bool ok_e =
                            isfinite(expert_fp32) && expert_fp32 >= 0.0f &&
                            expert_fp32 < static_cast<float>(pack.placement.expert_count) &&
                            truncf(expert_fp32) == expert_fp32 && isfinite(route_weight);
                        std::int32_t eid = ok_e ? static_cast<std::int32_t>(expert_fp32) : 0;
                        std::int32_t resolved = -1;
                        bool ok_r = ok_e && sel_bank.valid();
                        if (ok_r)
                        {
                            const std::int32_t raw_part = sel_bank.route_participants[eid];
                            const auto target = MoEOverlayRouteTarget::fromWord(raw_part);
                            if (target.isCohort() && moeOverlayJointRouteWeightIsZero(route_weight))
                            {
                                resolved = -1;
                            }
                            else
                            {
                                ok_r = pack.joint_route_target.resolve(eid, raw_part, &resolved);
                            }
                            if (preload_shared &&
                                !(target.isCohort() && moeOverlayJointRouteWeightIsZero(route_weight)))
                            {
                                for (std::uint32_t m = 0u; m < sh_n; ++m)
                                {
                                    if ((target.isWhole() && raw_part == b54.sh_tgt[m]) ||
                                        (b54.sh_joint[m] != 0u && raw_part == b54.sh_coh[m]))
                                    {
                                        const int r_idx = (tid * 6554) >> 16; // exact tid / 10 for tid < 80
                                        atomicOr(&b54.sh_row_mask, 1u << static_cast<unsigned>(r_idx));
                                        break;
                                    }
                                }
                            }
                        }
                        if (!ok_r)
                            atomicOr(&b54.bad_flag, 1u);
                        b54.s_eid[tid] = eid;
                        b54.s_wt[tid] = route_weight;
                        b54.s_keep[tid] = (ok_r && resolved == pack.target_participant_id) ? std::uint8_t{1} : std::uint8_t{0};
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Step 3: Thread 0 compacts <= 80 matched entries in LDS and updates grant/desc in LDS.
                    if (tid == 0)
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
                            pack.physical_rows >= 1 && pack.physical_rows <= 8 && pack.stage_ordinal > 0u &&
                            g.digest.valid() && g.generation != 0u && g.placement_epoch != 0u &&
                            g.stage_count > pack.stage_ordinal && g.physical_rows == pack.physical_rows &&
                            g.endpoint == kCont && g.graph_role != MoEOverlayInferenceGraphRole::None &&
                            g.state == kActive && g.code == kSuccess &&
                            b54.ticket.epoch != 0u && pgen != 0u && b54.ticket.epoch == g.placement_epoch &&
                            pack.joint_route_target.cohortTarget() == g.channel_cohort_target &&
                            pack.joint_route_target.enabled() ==
                                (g.channel_return_role != static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary)) &&
                            pbank < kDeviceMoEOverlayEpochBankCount && sel_bank.valid() &&
                            b54.sel_bank_epoch == b54.ticket.epoch;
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
                        else if (__builtin_expect(active_rows < 0 || active_rows > pack.physical_rows || b54.bad_flag != 0u, 0))
                        {
                            failLds(MoEOverlayActivationStatusCode::PayloadMismatch);
                        }
                        else
                        {
                            std::uint32_t c_rows = 0u;
                            std::uint32_t c_ent = 0u;
                            std::uint32_t own_row_mask = 0u;
                            b54.compact_entry_offsets[0] = 0;
                            bool payload_ok = true;
#pragma unroll 1
                            for (std::int32_t row = 0; row < active_rows; ++row)
                            {
                                const std::uint32_t row_start = c_ent;
                                const int base_sl = row * pack.packet.top_k;
#pragma unroll 1
                                for (int r = 0; r < pack.packet.top_k; ++r)
                                {
                                    const int sl = base_sl + r;
                                    if (b54.s_keep[sl] == 0u)
                                        continue;
                                    if (c_ent >= pack.packet.entry_capacity || c_ent >= 80u)
                                    {
                                        payload_ok = false;
                                        break;
                                    }
                                    b54.compact_eid[c_ent] = b54.s_eid[sl];
                                    b54.compact_wt[c_ent] = b54.s_wt[sl];
                                    b54.compact_orig[c_ent] = sl;
                                    b54.compact_slot[c_ent] = static_cast<std::int32_t>(
                                        c_rows * static_cast<std::uint32_t>(pack.packet.top_k) + (c_ent - row_start));
                                    ++c_ent;
                                }
                                if (!payload_ok)
                                    break;
                                if (c_ent > row_start)
                                {
                                    if (c_rows >= pack.packet.row_capacity || c_rows >= 8u)
                                    {
                                        payload_ok = false;
                                        break;
                                    }
                                    b54.compact_row_ids[c_rows] = row;
                                    own_row_mask |= (1u << static_cast<unsigned>(row));
                                    ++c_rows;
                                    b54.compact_entry_offsets[c_rows] = static_cast<std::int32_t>(c_ent);
                                }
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
                                const bool use_q8 =
                                    moeOverlayUsesExactQ8DispatchWire(
                                        pack.prefill_wire_policy, g.graph_role, pack.physical_rows) &&
                                    ((reinterpret_cast<std::uintptr_t>(pack.packet.hidden_rows_fp32) & 15u) == 0u);
                                const std::uint64_t payload_bytes = moeOverlayDispatchPayloadBytes(
                                    c_rows, c_ent, static_cast<std::uint32_t>(pack.packet.d_model));
                                g.live_rows = c_rows;
                                g.live_entries = c_ent;
                                g.single_row_id = (c_rows == 1u) ? b54.compact_row_ids[0] : -1;
                                g.last_published_stage = static_cast<std::int32_t>(pack.stage_ordinal);
                                g.published_payload_bytes += payload_bytes;
                                g.published_live_rows += c_rows;
                                g.published_live_entries += c_ent;
                                ++g.published_stage_count;

                                std::uint32_t copy_mask = 0u;
                                if (compact)
                                {
                                    copy_mask = (c_rows > 0u) ? ((1u << c_rows) - 1u) : 0u;
                                }
                                else if (pack.shared_row_writer)
                                {
                                    copy_mask = own_row_mask | b54.sh_row_mask;
                                    if (__builtin_expect(pack.shared_row_target_count > 16u, 0))
                                    {
                                        const auto *proutes = sel_bank.route_participants;
                                        for (std::int32_t r = 0; r < active_rows; ++r)
                                        {
                                            if (((copy_mask >> static_cast<unsigned>(r)) & 1u) != 0u)
                                                continue;
                                            if (selectMoEOverlaySharedRow(pack, proutes, g.placement_epoch, r) ==
                                                MoEOverlaySharedRowDecision::Needed)
                                            {
                                                copy_mask |= (1u << static_cast<unsigned>(r));
                                            }
                                        }
                                    }
                                    const std::uint32_t n_sh_rows = static_cast<std::uint32_t>(__popc(copy_mask));
                                    if (n_sh_rows > 0u)
                                    {
                                        const std::uint64_t row_bytes = use_q8
                                            ? static_cast<std::uint64_t>(2560u + 80u * sizeof(float))
                                            : static_cast<std::uint64_t>(2560u * sizeof(float));
                                        g.published_shared_hidden_bytes +=
                                            static_cast<std::uint64_t>(n_sh_rows) * row_bytes;
                                    }
                                }
                                b54.desc = MoEOverlayActivationPayloadDescriptor{
                                    .digest = g.digest,
                                    .timeline = timeline,
                                    .placement_epoch = g.placement_epoch,
                                    .live_rows = c_rows,
                                    .live_entries = c_ent,
                                    .payload_bytes = payload_bytes,
                                    .stage_ordinal = pack.stage_ordinal,
                                    .model_layer_index = pack.model_layer_index,
                                };
                                b54.bidx = bidx;
                                b54.compact_rows = c_rows;
                                b54.compact_entries = c_ent;
                                b54.copy_row_mask = copy_mask;
                                b54.lane_flags = 1u | (use_q8 ? 2u : 0u) | (compact ? 4u : 0u);
                            }
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Step 4: Coalesced parallel writeback of grant, descriptor, CSR arrays, and hidden rows!
                    const std::uint32_t flags = b54.lane_flags;
                    if ((flags & 1u) == 0u)
                        continue;
                    const std::uint32_t c_rows = b54.compact_rows;
                    const std::uint32_t c_ent = b54.compact_entries;
                    const std::uint32_t copy_mask = b54.copy_row_mask;
                    const bool use_q8 = ((flags & 2u) != 0u);
                    const bool is_compact = ((flags & 4u) != 0u);
                    if (static_cast<std::uint32_t>(tid) < kGrantU4)
                    {
                        reinterpret_cast<uint4 *>(grant_ptr)[tid] =
                            reinterpret_cast<const uint4 *>(&b54.grant)[tid];
                    }
                    else if (static_cast<std::uint32_t>(tid) < kGrantU4 + kDescU4)
                    {
                        const std::uint32_t j = static_cast<std::uint32_t>(tid) - kGrantU4;
                        reinterpret_cast<uint4 *>(&ctrl_ptr->buffers[b54.bidx].dispatch_descriptor)[j] =
                            reinterpret_cast<const uint4 *>(&b54.desc)[j];
                    }
                    else if (tid >= 64 && tid < 64 + static_cast<int>(c_rows) + 1)
                    {
                        const int j = tid - 64;
                        pack.packet.entry_offsets[j] = b54.compact_entry_offsets[j];
                        if (j < static_cast<int>(c_rows))
                            pack.packet.row_ids[j] = b54.compact_row_ids[j];
                    }
                    else if (tid >= 128 && tid < 128 + static_cast<int>(c_ent))
                    {
                        const int j = tid - 128;
                        pack.packet.expert_ids[j] = b54.compact_eid[j];
                        pack.packet.route_weights[j] = b54.compact_wt[j];
                        pack.packet.original_route_slots[j] = b54.compact_orig[j];
                        pack.packet.compact_route_slots[j] = b54.compact_slot[j];
                    }
                    if (copy_mask != 0u)
                    {
                        any_copied = true;
                        const std::uint32_t n_copy = static_cast<std::uint32_t>(__popc(copy_mask));
                        if (use_q8)
                        {
                            // Zero-ALU ExactQ8 copy straight from LDS p5_mixed_q8 / p5_mixed_meta!
                            for (std::uint32_t ci = 0u; ci < n_copy; ++ci)
                            {
                                // Extract ci-th set bit of copy_mask (<= 8 bits).
                                std::uint32_t rem = copy_mask;
                                for (std::uint32_t skip = 0u; skip < ci; ++skip)
                                    rem &= (rem - 1u);
                                const std::uint32_t dst_r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                                const std::uint32_t src_r = is_compact
                                    ? static_cast<std::uint32_t>(b54.compact_row_ids[dst_r])
                                    : dst_r;
                                auto *__restrict__ dst_bytes = reinterpret_cast<std::uint8_t *>(
                                    pack.packet.hidden_rows_fp32 + static_cast<std::size_t>(dst_r) * 2560u);
                                if (tid < 160)
                                {
                                    reinterpret_cast<uint4 *>(dst_bytes)[tid] =
                                        reinterpret_cast<const uint4 *>(p5_mixed_q8 + static_cast<std::size_t>(src_r) * 2560u)[tid];
                                }
                                else if (tid >= 192 && tid < 272)
                                {
                                    const int s = tid - 192;
                                    reinterpret_cast<float *>(dst_bytes + 2560u)[s] =
                                        p5_mixed_meta[static_cast<std::size_t>(src_r) * 80u + s].x;
                                }
                            }
                        }
                        else
                        {
                            // All 1024 threads stream 640 float4/row in parallel across <= 8 copied rows!
                            const std::uint32_t total_v = n_copy * 640u;
                            for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < total_v; idx += kThreads1024)
                            {
                                const std::uint32_t ci = idx / 640u;
                                const std::uint32_t vec = idx - ci * 640u;
                                std::uint32_t rem = copy_mask;
                                for (std::uint32_t skip = 0u; skip < ci; ++skip)
                                    rem &= (rem - 1u);
                                const std::uint32_t dst_r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                                const std::uint32_t src_r = is_compact
                                    ? static_cast<std::uint32_t>(b54.compact_row_ids[dst_r])
                                    : dst_r;
                                const auto *__restrict__ s4 = reinterpret_cast<const float4 *>(
                                    pack.hidden_rows_fp32 + static_cast<std::size_t>(src_r) * 2560u);
                                auto *__restrict__ d4 = reinterpret_cast<float4 *>(
                                    pack.packet.hidden_rows_fp32 + static_cast<std::size_t>(dst_r) * 2560u);
                                d4[vec] = s4[vec];
                            }
                        }
                    }
                }
                if (any_copied || tid < 256)
                    __threadfence_system();
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (static_cast<std::uint32_t>(tid) < inv.dispatch_batch_lane_count)
                    releaseDispatchTimelineCompact8Inline(inv.dispatch_batch_lanes[tid].publish);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            if (has_ticket && bid == 55)
            {
                const auto &targs = inv.ticket_publish;
                const int clamped_rows = live > targs.bucket_rows ? targs.bucket_rows : live;
                const int route_elems = clamped_rows * targs.top_k;
                std::uint32_t *const enc_dst = targs.hiddenWireEncodingDst();
                const bool use_exact_q8 =
                    (enc_dst != nullptr) &&
                    (targs.d_model == 2560) &&
                    (clamped_rows >= 1) &&
                    ((reinterpret_cast<std::uintptr_t>(targs.hidden_rows_dst) & 15u) == 0u);
                auto *s_ext_mask = reinterpret_cast<std::uint32_t *>(shared.u.raw + kFoldOff);
                if (tid == 0)
                {
                    *s_ext_mask = 0u;
                    if (targs.logical_row_count_dst)
                    {
                        *targs.logical_row_count_dst =
                            targs.logical_row_count_src ? *targs.logical_row_count_src
                                                        : static_cast<std::int32_t>(clamped_rows);
                    }
                    if (targs.residency_epoch_dst && targs.residency_epoch_src)
                        *targs.residency_epoch_dst = *targs.residency_epoch_src;
                    if (enc_dst)
                        *enc_dst = use_exact_q8 ? 1u : 0u;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < route_elems)
                {
                    const float eid_f = targs.routing_indices_src[tid];
                    const float rw = targs.routing_weights_src[tid];
                    targs.routing_indices_dst[tid] = eid_f;
                    targs.routing_weights_dst[tid] = rw;
                    if (rw != 0.0f && local_mask_ptr[static_cast<int>(eid_f)] == 0u)
                    {
                        const int r = (tid * 6554) >> 16; // exact tid / 10 for tid < 80
                        atomicOr(s_ext_mask, 1u << static_cast<unsigned>(r));
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const std::uint32_t ext_mask = *s_ext_mask;
                if (ext_mask != 0u)
                {
                    const std::uint32_t n_ext = static_cast<std::uint32_t>(__popc(ext_mask));
                    if (use_exact_q8)
                    {
                        // Zero-ALU ExactQ8 copy straight from LDS p5_mixed_q8 / p5_mixed_meta for external rows only!
                        const std::uint32_t total_q8_u4 = n_ext * 160u;
                        const std::uint32_t total_sc = n_ext * 80u;
                        for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < total_q8_u4; idx += kThreads1024)
                        {
                            const std::uint32_t ci = idx / 160u;
                            const std::uint32_t v = idx - ci * 160u;
                            std::uint32_t rem = ext_mask;
                            for (std::uint32_t skip = 0u; skip < ci; ++skip)
                                rem &= (rem - 1u);
                            const std::uint32_t r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                            auto *__restrict__ dst_q8 = reinterpret_cast<uint4 *>(
                                reinterpret_cast<std::uint8_t *>(
                                    targs.hidden_rows_dst + static_cast<std::size_t>(r) * 2560u));
                            const auto *__restrict__ src_q8 = reinterpret_cast<const uint4 *>(
                                p5_mixed_q8 + static_cast<std::size_t>(r) * 2560u);
                            dst_q8[v] = src_q8[v];
                        }
                        if (static_cast<std::uint32_t>(tid) < total_sc)
                        {
                            const std::uint32_t ci = static_cast<std::uint32_t>(tid) / 80u;
                            const std::uint32_t s = static_cast<std::uint32_t>(tid) - ci * 80u;
                            std::uint32_t rem = ext_mask;
                            for (std::uint32_t skip = 0u; skip < ci; ++skip)
                                rem &= (rem - 1u);
                            const std::uint32_t r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                            auto *__restrict__ dst_sc = reinterpret_cast<float *>(
                                reinterpret_cast<std::uint8_t *>(
                                    targs.hidden_rows_dst + static_cast<std::size_t>(r) * 2560u) + 2560u);
                            dst_sc[s] = p5_mixed_meta[static_cast<std::size_t>(r) * 80u + s].x;
                        }
                    }
                    else
                    {
                        const std::uint32_t total_v = n_ext * 640u;
                        for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < total_v; idx += kThreads1024)
                        {
                            const std::uint32_t ci = idx / 640u;
                            const std::uint32_t v = idx - ci * 640u;
                            std::uint32_t rem = ext_mask;
                            for (std::uint32_t skip = 0u; skip < ci; ++skip)
                                rem &= (rem - 1u);
                            const std::uint32_t r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                            const auto *__restrict__ s4 = reinterpret_cast<const float4 *>(
                                targs.hidden_rows_src + static_cast<std::size_t>(r) * 2560u);
                            auto *__restrict__ d4 = reinterpret_cast<float4 *>(
                                targs.hidden_rows_dst + static_cast<std::size_t>(r) * 2560u);
                            d4[v] = s4[v];
                        }
                    }
                }
                if (ext_mask != 0u || tid < 128)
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
        // Phase 4d-1: Shared SwiGLU -> Q8 Quant + 3-Bucket LPT LDS ActiveDir
        // =====================================================================
        const auto *scratch_origin = fast_cb::uniformPtr(static_cast<const std::uint8_t *>(inv.scratch));
        const auto r_scratch = fast_cb::makeSlcBufferRsrc(scratch_origin);
        auto scLoad32 = [&](const void *ptr, std::uint32_t idx) __attribute__((always_inline)) -> std::uint32_t {
            return fast_cb::loadBufL1D32(
                r_scratch, static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(ptr) - scratch_origin) + (idx << 2u));
        };
        auto scLoad8 = [&](const void *ptr, std::uint32_t idx) __attribute__((always_inline)) -> std::uint8_t {
            return fast_cb::loadBufL1D8(
                r_scratch, static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(ptr) - scratch_origin) + idx);
        };

        auto *lds_act_eid = reinterpret_cast<std::int32_t *>(shared.u.raw + kActDirOff);
        auto *lds_act_cnt = reinterpret_cast<std::int32_t *>(shared.u.raw + kActDirOff + kActCntOff);
        auto *lds_act_slots = reinterpret_cast<std::int16_t *>(shared.u.raw + kActDirOff + kActSlotsOff);
        int n_active = 0;
        {
            auto &dir0 = *reinterpret_cast<decltype(shared.u.dir) *>(shared.u.raw + kFoldOff);
            auto *cnt32 = dir0.red_keys;
            auto *mask4 = reinterpret_cast<std::uint32_t *>(dir0.red_prob);
            auto *word_off4 = reinterpret_cast<std::uint32_t *>(dir0.red_prob) + 16u;
            auto *lds_saved_mask_all = reinterpret_cast<std::uint32_t *>(shared.u.raw + kSavedMaskAllLdsOff);
            const int total_slots = live * kTopK;
            if (tid < E)
                cnt32[tid] = 0u;
            if (tid < 16)
            {
                dir0.mask_all[tid] = 0u;
                dir0.mask[tid] = 0u;
                dir0.mask_heavy[tid] = 0u;
                mask4[tid] = 0u;
            }
            int s_eid = 0;
            std::uint8_t s_loc = 0u;
            if (tid < total_slots)
            {
                s_eid = static_cast<int>(scLoad32(sc.slotExpertId(), static_cast<std::uint32_t>(tid)));
                s_loc = scLoad8(sc.slotIsLocal(), static_cast<std::uint32_t>(tid));
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < total_slots)
            {
                dir0.slot_eid[tid] = s_eid;
                dir0.slot_loc[tid] = s_loc;
                const std::uint32_t bit = 1u << (s_eid & 31);
                atomicOr(&dir0.mask_all[s_eid >> 5], bit);
                if (s_loc)
                {
                    const int r = (tid * 6554) >> 16; // exact tid / 10 for tid < 80
                    const std::uint32_t prev_rm = atomicOr(&cnt32[s_eid], 1u << r);
                    const int prev_c = __popc(prev_rm);
                    if (prev_c == 0)
                        atomicOr(&dir0.mask[s_eid >> 5], bit);
                    else if (prev_c == 1)
                        atomicOr(&dir0.mask_heavy[s_eid >> 5], bit);
                    else if (prev_c == 3)
                        atomicOr(&mask4[s_eid >> 5], bit);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < 16)
            {
                const std::uint32_t ma = dir0.mask_all[tid];
                lds_saved_mask_all[tid] = ma;
                const std::uint32_t m4 = mask4[tid];
                const std::uint32_t m23 = dir0.mask_heavy[tid] & ~m4;
                const std::uint32_t m1 = dir0.mask[tid] & ~dir0.mask_heavy[tid];
                const std::uint32_t c4 = __popc(m4), c23 = __popc(m23), c1 = __popc(m1);
                std::uint32_t inc4 = c4, inc23 = c23, inc1 = c1;
#pragma unroll
                for (int d = 1; d < 16; d <<= 1)
                {
                    const std::uint32_t u4 = __shfl_up(inc4, d, 16);
                    const std::uint32_t u23 = __shfl_up(inc23, d, 16);
                    const std::uint32_t u1 = __shfl_up(inc1, d, 16);
                    if (tid >= d) { inc4 += u4; inc23 += u23; inc1 += u1; }
                }
                const std::uint32_t n4 = __shfl(inc4, 15, 16);
                const std::uint32_t n23 = __shfl(inc23, 15, 16);
                word_off4[tid] = inc4 - c4;
                dir0.word_off_heavy[tid] = n4 + (inc23 - c23);
                dir0.word_off_single[tid] = n4 + n23 + (inc1 - c1);
                if (tid == 15)
                    dir0.n_active = static_cast<int>(n4 + n23 + inc1);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            n_active = __builtin_amdgcn_readfirstlane(dir0.n_active);
            if (tid < E)
            {
                const std::uint32_t rm = cnt32[tid];
                if (rm != 0u)
                {
                    const int w_idx = tid >> 5;
                    const std::uint32_t m4 = mask4[w_idx];
                    const std::uint32_t m23 = dir0.mask_heavy[w_idx] & ~m4;
                    const std::uint32_t m1 = dir0.mask[w_idx] & ~dir0.mask_heavy[w_idx];
                    const int bit = tid & 31;
                    const std::uint32_t below_mask = (1u << bit) - 1u;
                    const int b = ((m4 >> bit) & 1u)
                        ? (static_cast<int>(word_off4[w_idx]) + __popc(m4 & below_mask))
                        : (((m23 >> bit) & 1u)
                            ? (static_cast<int>(dir0.word_off_heavy[w_idx]) + __popc(m23 & below_mask))
                            : (static_cast<int>(dir0.word_off_single[w_idx]) + __popc(m1 & below_mask)));
                    lds_act_eid[b] = tid;
                    lds_act_cnt[b] = __popc(rm);
                }
            }
            else if (tid >= 512 && (tid - 512) < total_slots)
            {
                const int sl = tid - 512;
                if (dir0.slot_loc[sl])
                {
                    const int eid = dir0.slot_eid[sl];
                    const int w_idx = eid >> 5;
                    const int bit = eid & 31;
                    const std::uint32_t below_mask = (1u << bit) - 1u;
                    const std::uint32_t m4 = mask4[w_idx];
                    const std::uint32_t m23 = dir0.mask_heavy[w_idx] & ~m4;
                    const int b = ((m4 >> bit) & 1u)
                        ? (static_cast<int>(word_off4[w_idx]) + __popc(m4 & below_mask))
                        : (((m23 >> bit) & 1u)
                            ? (static_cast<int>(dir0.word_off_heavy[w_idx]) + __popc(m23 & below_mask))
                            : (static_cast<int>(dir0.word_off_single[w_idx]) + __popc(dir0.mask[w_idx] & ~dir0.mask_heavy[w_idx] & below_mask)));
                    const int r = (sl * 6554) >> 16;
                    const int pos = __popc(cnt32[eid] & ((1u << r) - 1u));
                    lds_act_slots[b * 8 + pos] = static_cast<std::int16_t>(sl);
                }
            }
            // Overlap 5 KB Shared SwiGLU -> Q8 quantization on CTAs 0..1 while ActiveDir builds!
            if (bid < 2)
            {
                const int total_sh_blks = live * 5; // Fs = 160 -> 5 blocks/row <= 40 blocks
                const int blk = bid * 32 + (tid >> 5);
                if (blk < total_sh_blks)
                {
                    const int l32 = tid & 31;
                    const std::size_t eoff = static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(l32);
                    const float sv = __uint_as_float(fast_cb::loadG32<false>(shared_sw_tmp + eoff));
                    quantizeBlock32MoE1024(sv, shared_q8, shared_meta, eoff, static_cast<std::size_t>(blk));
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // Validate intermediate shard row selection on CTA 55 waves 0..7.
        if (bid == kGrid - 1 && wave < 8 && inv.intermediate_shard_runtime)
        {
            const auto *lds_saved_mask_all = reinterpret_cast<const std::uint32_t *>(shared.u.raw + kSavedMaskAllLdsOff);
            const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
            const int eid = (wave << 6) | wlane;
            const std::uint32_t mw = lds_saved_mask_all[eid >> 5];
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

        // =====================================================================
        // Phase 5: Double-Buffered 1-Barrier/Tile Q8_0 Routed Gate+Up+SwiGLU+Q8
        // =====================================================================
        {
            constexpr int fr_blocks = Fr >> 5; // 5
            const int routed_tiles = n_active * fr_blocks;
            std::int8_t *routed_q8 = sc.routedQ8();
            float2 *routed_meta = sc.routedMeta();
            std::uint32_t *p5_ctr = sc.phase5TileCounter();
            const int init_routed = (routed_tiles < kGrid) ? routed_tiles : kGrid;
            int rt_tile = (bid < init_routed) ? bid : -1;
            int buf_sel = 0;
            int prev_cnt = 0;
#pragma unroll 1
            while (rt_tile >= 0)
            {
                const int u = rt_tile / fr_blocks;
                const int blk = rt_tile - u * fr_blocks;
                const int col_base = blk << 5;
                const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_eid[u]));
                const int count = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_cnt[u]));
                const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                if constexpr (RoutedGuCB == 19)
                {
                    int src_rows[8]{};
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        if (r < count)
                        {
                            const int sl = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_slots[u * 8 + r]));
                            src_rows[r] = (sl * 6554) >> 16; // exact sl / 10 for sl < 80
                        }
                    }
                    float *cur_fold = (count <= 4) ? (p5_fold + buf_sel * 4096) : p5_fold;
                    const bool need_pre_bar = (prev_cnt > 4) || (count > 4 && prev_cnt > 0);
                    fusedGateUpCompact8OneBar<19, 8>(
                        ed.gate, ed.up, 16, col_base, Fr,
                        count, src_rows, p5_mixed_q8, p5_mixed_meta,
                        decoder, nullptr, nullptr, cur_fold, need_pre_bar,
                        [&]() __attribute__((always_inline)) {
                            if (routed_tiles > init_routed && tid == 0)
                                shared.dyn_tile_pair[buf_sel] = atomicAdd(p5_ctr, 1u);
                        },
                        [&](int lane_r, int cl, float gv, float uv) __attribute__((always_inline)) {
                            const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                            const int sl = static_cast<int>(lds_act_slots[u * 8 + lane_r]);
                            const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) + col_base + cl;
                            const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) + blk;
                            quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                        });
                    if (routed_tiles <= init_routed)
                    {
                        rt_tile = -1;
                    }
                    else
                    {
                        const int nxt = __builtin_amdgcn_readfirstlane(static_cast<int>(shared.dyn_tile_pair[buf_sel]));
                        prev_cnt = count;
                        buf_sel ^= 1;
                        rt_tile = (init_routed + nxt < routed_tiles) ? (init_routed + nxt) : -1;
                    }
                }
                else
                {
                    constexpr int kP5RMax = 4;
#pragma unroll 1
                    for (int r0 = 0; r0 < count; r0 += kP5RMax)
                    {
                        const int rc = (count - r0 < kP5RMax) ? (count - r0) : kP5RMax;
                        int src_rows[kP5RMax]{};
#pragma unroll
                        for (int r = 0; r < kP5RMax; ++r)
                        {
                            if (r < rc)
                            {
                                const int sl = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_slots[u * 8 + r0 + r]));
                                src_rows[r] = (sl * 6554) >> 16; // exact sl / 10 for sl < 80
                            }
                        }
                        fusedGateUpCompact8OneBar<RoutedGuCB, kP5RMax>(
                            ed.gate, ed.up, 16, col_base, Fr,
                            rc, src_rows, p5_mixed_q8, p5_mixed_meta,
                            decoder, nullptr, nullptr, p5_fold, false,
                            []() __attribute__((always_inline)) {},
                            [&](int lane_r, int cl, float gv, float uv) __attribute__((always_inline)) {
                                const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                                const int sl = static_cast<int>(lds_act_slots[u * 8 + r0 + lane_r]);
                                const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) + col_base + cl;
                                const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) + blk;
                                quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                            });
                        if (r0 + kP5RMax < count)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    if (routed_tiles <= init_routed)
                    {
                        rt_tile = -1;
                    }
                    else
                    {
                        if (tid == 0)
                            shared.dyn_tile = atomicAdd(p5_ctr, 1u);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        const int nxt = __builtin_amdgcn_readfirstlane(static_cast<int>(shared.dyn_tile));
                        rt_tile = (init_routed + nxt < routed_tiles) ? (init_routed + nxt) : -1;
                    }
                }
            }
        }
        gridBarrier1024<true>(sc.hc.bar, kGrid, barrier_phase, true);

        // =====================================================================
        // Phase 6: 4-Wave Sub-CTA Pipe=3 L1D Q8_0 SharedDown -> inv.shared_output
        //          & RoutedDown -> inv.route_contributions (ZERO Phase 7 fold!)
        // =====================================================================
        {
            const float *slot_wt = fast_cb::uniformPtr(sc.slotWeight());
            const auto *s_slot_wt = toPrefixSmemPtr(slot_wt);
            const std::int8_t *routed_q8 = fast_cb::uniformPtr(sc.routedQ8());
            const float2 *routed_meta = fast_cb::uniformPtr(sc.routedMeta());
            const bool unweighted = inv.route_partials_unweighted;

            constexpr int kP6Waves = 16;
            constexpr int kHTiles = 40;
            constexpr std::size_t kP6WaveLdsBytes = 2688u;
            constexpr int kTotalWaves = kGrid * kP6Waves; // 896
            std::uint8_t *my_wave_lds = shared.u.raw + static_cast<std::size_t>(wave) * kP6WaveLdsBytes;
            const int sh_dn_tiles = kHTiles; // live <= 8 fits in 1 row-group (kP6ShRMax == 8)
            const int routed_tiles = n_active * kHTiles;
            const int total_p6_tiles = sh_dn_tiles + routed_tiles;
            const int wave_gid = (wave >> 2) * (kGrid * 4) + bid * 4 + (wave & 3);
            const bool use_static_pair = (total_p6_tiles <= 2 * kTotalWaves);
            std::uint32_t *p6_ctr = sc.phase6TileCounter();
            auto claimP6 = [&]() __attribute__((always_inline)) -> int {
                unsigned claimed = 0u;
                if (wlane == 0)
                    claimed = atomicAdd(p6_ctr, 1u);
                return kTotalWaves + __builtin_amdgcn_readfirstlane(static_cast<int>(claimed));
            };

            int g_tile = wave_gid;
            if (wave_gid < sh_dn_tiles)
            {
                const int col = wave_gid * 64 + wlane;
                int rows_sh[8]{0, 1, 2, 3, 4, 5, 6, 7};
                directDownCompact8<19, 8, true>(
                    inv.shared_down, col, Fs, live, rows_sh, shared_q8, shared_meta,
                    wlane, my_wave_lds, decoder,
                    [&](int r, int c, float raw) __attribute__((always_inline)) {
                        inv.shared_output[static_cast<std::size_t>(r) * 2560u + c] = raw;
                    },
                    nullptr);
                for (int r = live; r < cap; ++r)
                    inv.shared_output[static_cast<std::size_t>(r) * 2560u + col] = 0.0f;
                g_tile = use_static_pair ? ((2 * kTotalWaves - 1) - wave_gid) : claimP6();
            }
            bool did_first_rt = (wave_gid < sh_dn_tiles);
#pragma unroll 1
            while (g_tile < total_p6_tiles)
            {
                const int rt_tile = g_tile - sh_dn_tiles;
                const int u = rt_tile / kHTiles;
                const int ht = rt_tile - u * kHTiles;
                const int col = ht * 64 + wlane;
                const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_eid[u]));
                const int count = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_cnt[u]));
                const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                int slots_k[8]{};
#pragma unroll
                for (int r = 0; r < 8; ++r)
                {
                    if (r < count)
                        slots_k[r] = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_slots[u * 8 + r]));
                }
                directDownCompact8<19, 8, true>(
                    ed.down, col, Fr, count, slots_k, routed_q8, routed_meta,
                    wlane, my_wave_lds, decoder,
                    [&](int r, int c, float raw) __attribute__((always_inline)) {
                        const int sl = slots_k[r];
                        float out_v = raw;
                        if (!unweighted)
                        {
                            const float wt = __uint_as_float(
                                *reinterpret_cast<const std::uint32_t __attribute__((address_space(4))) *>(
                                    s_slot_wt + static_cast<std::uint32_t>(sl) * 4u));
                            out_v = rocm_native_quantised_weight_route_rn(wt, raw);
                        }
                        inv.route_contributions[static_cast<std::size_t>(sl) * 2560u + c] = out_v;
                    },
                    nullptr);
                if (total_p6_tiles <= kTotalWaves)
                    break;
                if (use_static_pair)
                {
                    if (did_first_rt)
                        break;
                    did_first_rt = true;
                    g_tile = (2 * kTotalWaves - 1) - wave_gid;
                }
                else
                {
                    g_tile = claimP6();
                }
            }

            // Zero remote slots (`sl < live*10 && !slotIsLocal`) and inactive slots (`sl >= live*10`).
            const int total_cap_slots = cap * kTopK;
            const int live_slots = live * kTopK;
            const std::uint8_t *slot_loc = fast_cb::uniformPtr(sc.slotIsLocal());
            const int total_zero_tiles = total_cap_slots * kHTiles;
            for (int zt = wave_gid; zt < total_zero_tiles; zt += kTotalWaves)
            {
                const int sl = zt / kHTiles;
                const bool is_local =
                    (sl < live_slots) && (__builtin_amdgcn_readfirstlane(slot_loc[sl]) != 0u);
                if (!is_local)
                {
                    const int ht = zt - sl * kHTiles;
                    const int col = ht * 64 + wlane;
                    inv.route_contributions[static_cast<std::size_t>(sl) * 2560u + col] = 0.0f;
                }
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }
} // namespace

    const void *fastMappedGroupedVerifierHCFFNCompact8TP4Q8Function(bool router_fp16) noexcept
    {
        return router_fp16
                   ? reinterpret_cast<const void *>(&mappedVerifierHCFFNCompact8TP4Q8Kernel<true, 19>)
                   : reinterpret_cast<const void *>(&mappedVerifierHCFFNCompact8TP4Q8Kernel<false, 19>);
    }

    const void *fastMappedGroupedVerifierHCFFNCompact8TP4Q6KFunction(bool router_fp16) noexcept
    {
        return router_fp16
                   ? reinterpret_cast<const void *>(&mappedVerifierHCFFNCompact8TP4Q8Kernel<true, 8>)
                   : reinterpret_cast<const void *>(&mappedVerifierHCFFNCompact8TP4Q8Kernel<false, 8>);
    }

} // namespace llaminar2::rocm
