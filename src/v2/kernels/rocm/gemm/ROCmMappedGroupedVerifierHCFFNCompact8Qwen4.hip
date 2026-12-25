/**
 * @file ROCmMappedGroupedVerifierHCFFNCompact8Qwen4.hip
 * @brief 1024-thread (56 CTAs = 1 CTA/CU on MI50) L1I-compact, 0-spill persistent cooperative
 *        ROCm mapped-overlay HC + Router + Top-8 + Inline Ticket/Dispatch + FFN megakernel
 *        for Qwen4-35B-A3B grouped MTP verification (`M in [2, 8]`, `H = 2048`, `R = 256`,
 *        `E = 256`, `top_k = 8`, `Fr = Fs = 128`, all `Q8_0`, `FP16`/`FP32` router).
 *
 * Strictly preserves 0-ULP serial-vs-grouped equivalence with `ROCmMappedGroupedVerifierHCFFN1024Qwen4`
 * while reusing loaded HBM weight blocks across all `live <= 8` verification rows:
 *   - Phase 1: 1-CTA/branch BranchRMSNorm (`H=2048`, `live*4 <= 32 <= 56` CTAs) + `normQ8/meta`.
 *   - Phase 2: 52-CTA 16-lane-per-partition `HC_Down` (`K=8192`, `16` K-partitions x `16` blocks,
 *     1 weight load reused across all `live` rows, exact left-to-right `__shfl` 0-ULP sum)
 *     || 4-CTA concurrent `Q8_0`/`FP32` Injection (`bid 52..55`, `0.00 us` critical path).
 *   - Phase 3: `HC_Down` 16-part fold -> `0.25*x * sigmoid(0.25*x)` -> TwoTermQ8 -> 56-CTA
 *     64-tile (32-col/tile) `TwoTermQ8` `HC_Up` (`K=256`, 8 blocks reused across all `live` rows)
 *     + `ResidualRead` -> `mixed_out` + `mixed_q8/meta` + `mixed_h2`.
 *   - Phase 4a: 56-CTA exact `K_PART=8` `FP16`/`FP32` Router (`E=256`, `4..5` experts/CTA,
 *     all `live <= 8` rows in 1 single LDS bank).
 *   - Phase 4bc: 8-CTA 1-wave exact 256-expert Top-8 (`bid 48..48+live-1`) + runtime route
 *     publication + LDS `mixed_q8/meta` staging || 32-CTA `Fs=128` L1D `Q8_0` SharedGU (`bid 0..31`).
 *   - Phase 4d: Zero-barrier inline `dispatch_batch_lanes` (`bid 54`) + `ticket_publish` (`bid 55`,
 *     2,304 B/row ExactQ8 wire) || Shared SwiGLU->Q8 (`bid 0`) + 3-bucket LPT LDS ActiveDir.
 *   - Phase 5: 1024-thread (`32 cols x 16 parts x 2 mats`) 1-barrier/tile `Q8_0` Routed
 *     Gate+Up+SwiGLU+Q8 (`Fr=128`, 4 tiles/expert, 4 blocks/part reused across all `count <= 8` rows).
 *   - Phase 6: 32-wave/expert (`64 cols/wave`) `Q8_0` SharedDown (`inv.shared_output`) &
 *     RoutedDown (`inv.route_contributions`, unweighted or pre-weighted; remote/inactive zeroed).
 *
 * Strictly enforces 56 CTAs (4 SE x 14 CUs) on Vega20 (gfx906 MI50) and 0B memory spills.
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
    __device__ __forceinline__ void packDispatchMetadataCompact8Qwen4StageNInline(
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
            pack.physical_rows >= 1 && pack.physical_rows <= 16 && pack.stage_ordinal > 0u &&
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
                pack.packet.compact_route_slots[compact_entries] = static_cast<std::int32_t>(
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
        if (__builtin_expect(timeline == 0u, 0))
        {
            failInline(MoEOverlayActivationStatusCode::StaleGeneration);
            return;
        }
        const std::uint64_t payload_bytes = moeOverlayDispatchPayloadBytes(
            compact_rows, compact_entries, static_cast<std::uint32_t>(pack.packet.d_model));
        grant->live_rows = compact_rows;
        grant->live_entries = compact_entries;
        grant->single_row_id = (compact_rows == 1u) ? pack.packet.row_ids[0] : -1;
        grant->last_published_stage = static_cast<std::int32_t>(pack.stage_ordinal);
        grant->published_payload_bytes += payload_bytes;
        grant->published_live_rows += compact_rows;
        grant->published_live_entries += compact_entries;
        ++grant->published_stage_count;
        const std::uint32_t bidx = moeOverlayActivationBufferIndex(pack.stage_ordinal);
        control->buffers[bidx].dispatch_descriptor = MoEOverlayActivationPayloadDescriptor{
            .digest = grant->digest,
            .timeline = timeline,
            .placement_epoch = grant->placement_epoch,
            .live_rows = compact_rows,
            .live_entries = compact_entries,
            .payload_bytes = payload_bytes,
            .stage_ordinal = pack.stage_ordinal,
            .model_layer_index = pack.model_layer_index,
        };
    }

    __device__ __forceinline__ void releaseDispatchTimelineCompact8Qwen4Inline(
        const MoEOverlayActivationTimelinePublishDeviceBinding &pub) noexcept
    {
        if (pub.valid())
        {
            __hip_atomic_store(
                pub.signal, pub.value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    /** @brief Inline Stage-N dispatch_batch_lanes helper for Compact8Qwen4 chunk-2 (`cap = 9..16`). */
    __device__ __forceinline__ void runChunk2DispatchBatchInline(
        const MappedGroupedVerifierHCFFNArgs &inv,
        int bid,
        int tid) noexcept
    {
        if (inv.dispatch_batch_lanes == nullptr ||
            static_cast<std::uint32_t>(bid) >= inv.dispatch_batch_lane_count)
            return;
        const auto &lane = inv.dispatch_batch_lanes[bid];
        const auto &pack = lane.pack;
        if (tid == 0)
            packDispatchMetadataCompact8Qwen4StageNInline(pack);
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        auto *const grant = pack.grant;
        constexpr auto kActive = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
        if (grant != nullptr && grant->state == kActive)
        {
            const bool compact =
                (pack.hidden_payload_layout == MoEOverlayActivationHiddenPayloadLayout::CompactRows);
            const std::uint64_t n_rows = compact
                ? grant->live_rows
                : (pack.shared_row_writer
                       ? static_cast<std::uint64_t>(
                             pack.active_row_count_device ? *pack.active_row_count_device : pack.physical_rows)
                       : 0u);
            if (n_rows > 0u)
            {
                const bool use_q8 =
                    moeOverlayUsesExactQ8DispatchWire(
                        pack.prefill_wire_policy, grant->graph_role, pack.physical_rows) &&
                    ((reinterpret_cast<std::uintptr_t>(pack.packet.hidden_rows_fp32) & 15u) == 0u);
                const std::size_t width = static_cast<std::size_t>(pack.packet.d_model);
#pragma unroll 1
                for (std::uint64_t r = 0u; r < n_rows; ++r)
                {
                    const std::uint64_t src_r = compact ? static_cast<std::uint64_t>(pack.packet.row_ids[r]) : r;
                    const float *src = pack.hidden_rows_fp32 + src_r * width;
                    float *dst = pack.packet.hidden_rows_fp32 + r * width;
                    if (use_q8 && width == 2048u)
                    {
                        if (tid < 512)
                        {
                            const float4 n4 = reinterpret_cast<const float4 *>(src)[tid];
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
                                (static_cast<unsigned>(q0) & 0xFFu) |
                                ((static_cast<unsigned>(q1) & 0xFFu) << 8u) |
                                ((static_cast<unsigned>(q2) & 0xFFu) << 16u) |
                                ((static_cast<unsigned>(q3) & 0xFFu) << 24u);
                            auto *dst_b = reinterpret_cast<std::uint8_t *>(dst);
                            reinterpret_cast<unsigned *>(dst_b)[tid] = packed;
                            if ((tid & 7) == 0)
                                reinterpret_cast<float *>(dst_b + 2048u)[tid >> 3] = scale;
                        }
                    }
                    else
                    {
                        const auto *s4 = reinterpret_cast<const float4 *>(src);
                        auto *d4 = reinterpret_cast<float4 *>(dst);
                        for (std::size_t v = static_cast<std::size_t>(tid); v < (width >> 2u); v += 1024u)
                            d4[v] = s4[v];
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }
        __threadfence_system();
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid == 0)
            releaseDispatchTimelineCompact8Qwen4Inline(lane.publish);
    }

    /** @brief Exact 1-wave 256-expert softmax + Top-8 with ascending tie-break (0-ULP vs M1-1024Qwen4, 0B stack). */
    __device__ __forceinline__ void selectExact256Wave1PerRowQwen4(
        const float *__restrict__ row_logits,
        int row,
        bool normalize_weights,
        const std::uint8_t *__restrict__ local_mask_ptr,
        float *__restrict__ out_indices,
        float *__restrict__ out_weights,
        std::int32_t *__restrict__ slot_eid,
        float *__restrict__ slot_wt,
        std::uint8_t *__restrict__ slot_loc,
        int *__restrict__ lds_sel_eid,
        float *__restrict__ lds_sel_wt) noexcept
    {
        const int lane = static_cast<int>(threadIdx.x) & 63;
        float v0 = __uint_as_float(fast_cb::loadG32<false>(row_logits + 0 * 64 + lane));
        float v1 = __uint_as_float(fast_cb::loadG32<false>(row_logits + 1 * 64 + lane));
        float v2 = __uint_as_float(fast_cb::loadG32<false>(row_logits + 2 * 64 + lane));
        float v3 = __uint_as_float(fast_cb::loadG32<false>(row_logits + 3 * 64 + lane));
        float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
#pragma unroll
        for (int off = 32; off > 0; off >>= 1)
            mx = fmaxf(mx, __shfl_xor(mx, off, 64));
        v0 = expf(v0 - mx);
        v1 = expf(v1 - mx);
        v2 = expf(v2 - mx);
        v3 = expf(v3 - mx);
        // Exact 0-ULP match with 256-thread ROCmOriginalRouterPhase / M1-1024Qwen4 softmax sum!
        const float s0 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(0.0f + v0);
        const float s1 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(0.0f + v1);
        const float s2 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(0.0f + v2);
        const float s3 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(0.0f + v3);
        const float psum = (((s0 + s1) + (s2 + s3)) + 0.0f);
        const float inv_s = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
        v0 *= inv_s; v1 *= inv_s; v2 *= inv_s; v3 *= inv_s;

        float top_sum = 0.0f;
#pragma unroll 1
        for (int k = 0; k < 8; ++k)
        {
            float bv = v0; int bi = 0 * 64 + lane;
            if (v1 > bv || (v1 == bv && (1 * 64 + lane) < bi)) { bv = v1; bi = 1 * 64 + lane; }
            if (v2 > bv || (v2 == bv && (2 * 64 + lane) < bi)) { bv = v2; bi = 2 * 64 + lane; }
            if (v3 > bv || (v3 == bv && (3 * 64 + lane) < bi)) { bv = v3; bi = 3 * 64 + lane; }
#pragma unroll
            for (int off = 32; off > 0; off >>= 1)
            {
                const float ov = __shfl_xor(bv, off, 64);
                const int oi = __shfl_xor(bi, off, 64);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0)
            {
                lds_sel_eid[k] = bi;
                lds_sel_wt[k] = bv;
            }
            top_sum += bv;
            if ((bi & 63) == lane)
            {
                const int blk = bi >> 6;
                if (blk == 0) v0 = -FLT_MAX;
                else if (blk == 1) v1 = -FLT_MAX;
                else if (blk == 2) v2 = -FLT_MAX;
                else v3 = -FLT_MAX;
            }
        }
        __builtin_amdgcn_wave_barrier();
        if (lane < 8)
        {
            const int eid = lds_sel_eid[lane];
            const float w = (normalize_weights && top_sum > 0.0f)
                ? (lds_sel_wt[lane] * (1.0f / top_sum))
                : lds_sel_wt[lane];
            const int slot = row * 8 + lane;
            out_indices[slot] = static_cast<float>(eid);
            out_weights[slot] = w;
            slot_eid[slot] = eid;
            slot_wt[slot] = w;
            slot_loc[slot] = local_mask_ptr[eid];
        }
    }

    /** @brief Exact 32-CTA 8-wave (`4` row-pairs x `2` mats) `Q8_0` SharedGU for `H=2048, Fs=128` (`bpp=4`). */
    __device__ __forceinline__ void fusedSharedGateUp4ColQ8Qwen4(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int col_base,
        int Fs,
        int live,
        const std::int8_t *act_q8,
        const float2 *act_meta,
        float *lds_fold,
        float *shared_raw_sw) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        if (wave < 8)
        {
            const int rg = __builtin_amdgcn_readfirstlane(wave >> 1); // 0..3 (rows 2*rg, 2*rg+1)
            const bool is_up = __builtin_amdgcn_readfirstlane(wave & 1) != 0;
            const int p_lane = lane >> 2;                             // 0..15
            const int c_local = lane & 3;                             // 0..3
            const int col = __builtin_amdgcn_readfirstlane(col_base) + c_local;
            const int r0 = rg << 1;
            if (r0 < live)
            {
                const int rc = (live - r0 < 2) ? (live - r0) : 2;
                const auto up = fast_cb::hoistUniformPlanes(is_up ? up_desc : gate_desc, static_cast<std::uint32_t>(Fs));
                const auto *q8_i4 = reinterpret_cast<const int4 *>(act_q8 + static_cast<std::size_t>(r0) * 2048u);
                const float2 *rm = act_meta + static_cast<std::size_t>(r0) * 64u;
                const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                const int b_base = p_lane << 2; // 4 blocks per partition (64 / 16)
                float a0 = 0.0f, a1 = 0.0f;
                auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                    w0 = fast_cb::loadBufL1D4(r_wp, lin << 5u);
                    w1 = fast_cb::loadBufL1D4(r_wp, (lin << 5u) | 16u);
                    const std::uint32_t sw = fast_cb::loadBufL1D32(r_ws, (lin & ~1u) << 1u);
                    sv = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u) : static_cast<std::uint16_t>(sw & 0xFFFFu);
                };
                auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                    const float wsf = __half2float(__ushort_as_half(sv));
                    const int4 x00 = q8_i4[bk * 2], x01 = q8_i4[bk * 2 + 1];
                    int d0 = rocm_integer_contract::signedDot4(x00.x, static_cast<int>(w0.x), 0);
                    d0 = rocm_integer_contract::signedDot4(x00.y, static_cast<int>(w0.y), d0);
                    d0 = rocm_integer_contract::signedDot4(x00.z, static_cast<int>(w0.z), d0);
                    d0 = rocm_integer_contract::signedDot4(x00.w, static_cast<int>(w0.w), d0);
                    d0 = rocm_integer_contract::signedDot4(x01.x, static_cast<int>(w1.x), d0);
                    d0 = rocm_integer_contract::signedDot4(x01.y, static_cast<int>(w1.y), d0);
                    d0 = rocm_integer_contract::signedDot4(x01.z, static_cast<int>(w1.z), d0);
                    d0 = rocm_integer_contract::signedDot4(x01.w, static_cast<int>(w1.w), d0);
                    a0 = device_fp32_contract::add(a0, device_native_quantised_contract::singleScaleBlock(d0, wsf, rm[bk].x));
                    if (1 < rc)
                    {
                        const int4 x10 = q8_i4[128 + bk * 2], x11 = q8_i4[128 + bk * 2 + 1];
                        int d1 = rocm_integer_contract::signedDot4(x10.x, static_cast<int>(w0.x), 0);
                        d1 = rocm_integer_contract::signedDot4(x10.y, static_cast<int>(w0.y), d1);
                        d1 = rocm_integer_contract::signedDot4(x10.z, static_cast<int>(w0.z), d1);
                        d1 = rocm_integer_contract::signedDot4(x10.w, static_cast<int>(w0.w), d1);
                        d1 = rocm_integer_contract::signedDot4(x11.x, static_cast<int>(w1.x), d1);
                        d1 = rocm_integer_contract::signedDot4(x11.y, static_cast<int>(w1.y), d1);
                        d1 = rocm_integer_contract::signedDot4(x11.z, static_cast<int>(w1.z), d1);
                        d1 = rocm_integer_contract::signedDot4(x11.w, static_cast<int>(w1.w), d1);
                        a1 = device_fp32_contract::add(a1, device_native_quantised_contract::singleScaleBlock(d1, wsf, rm[64 + bk].x));
                    }
                };
                uint4 w0a{}, w0b{}, w1a{}, w1b{}, w2a{}, w2b{};
                std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                ld(b_base + 0, w0a, w0b, s0);
                ld(b_base + 1, w1a, w1b, s1);
                ld(b_base + 2, w2a, w2b, s2);
                cs(b_base + 0, w0a, w0b, s0);
                ld(b_base + 3, w0a, w0b, s0);
                cs(b_base + 1, w1a, w1b, s1);
                cs(b_base + 2, w2a, w2b, s2);
                cs(b_base + 3, w0a, w0b, s0);
                float *dst = lds_fold + r0 * 128 + (is_up ? 64 : 0) + p_lane * 4 + c_local;
                dst[0] = a0;
                if (1 < rc)
                    dst[128] = a1;
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < live * 4)
        {
            const int lr = tid >> 2;
            const int cl = tid & 3;
            const float *gp = lds_fold + lr * 128 + cl;
            const float *up_p = lds_fold + lr * 128 + 64 + cl;
            float run_g = 0.0f, run_u = 0.0f;
#pragma unroll
            for (int pi = 0; pi < 16; pi += 4)
            {
                float g0 = gp[(pi + 0) * 4], g1 = gp[(pi + 1) * 4], g2 = gp[(pi + 2) * 4], g3 = gp[(pi + 3) * 4];
                float u0 = up_p[(pi + 0) * 4], u1 = up_p[(pi + 1) * 4], u2 = up_p[(pi + 2) * 4], u3 = up_p[(pi + 3) * 4];
                asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3),
                                  "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
                run_g = rocm_native_quantised_accumulate_rn(run_g, g0);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g1);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g2);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g3);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u0);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u1);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u2);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u3);
            }
            const std::size_t off = static_cast<std::size_t>(lr) * static_cast<std::size_t>(Fs) +
                                    static_cast<std::size_t>(col_base + cl);
            shared_raw_sw[off] = rocm::decode_equivalent::swigluValue(run_g, run_u);
        }
    }
#endif

    template <bool RouterFP16, bool SecondChunk>
    __global__ __launch_bounds__(kThreads1024, 1)
    void mappedVerifierHCFFNCompact8TP4Qwen4Q8Kernel(MappedGroupedVerifierHCFFNArgs inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2048;
        constexpr int R = 256;
        constexpr int E = 256;
        constexpr int kTopK = 8;
        constexpr int kGrid = 56;
        constexpr int Fr = 128;
        constexpr int Fs = 128;
        constexpr int chunk_row = SecondChunk ? 8 : 0;
        constexpr int slot_off = SecondChunk ? (8 * kTopK) : 0;
        constexpr std::size_t kArenaBytes = 61440u;
        __shared__ alignas(64) std::uint8_t lds_raw[kArenaBytes];
        __shared__ std::uint32_t s_dyn_tile;

        const int cap = SecondChunk
            ? __builtin_amdgcn_readfirstlane(inv.row_capacity - 8)
            : __builtin_amdgcn_readfirstlane((inv.row_capacity < 8) ? inv.row_capacity : 8);
        const int live_total = [&]() __attribute__((always_inline)) -> int {
            int v = __builtin_amdgcn_readfirstlane(inv.row_capacity);
            if (inv.live_rows)
                v = __builtin_amdgcn_readfirstlane(*inv.live_rows);
            if (v < 0 || v > inv.row_capacity)
                __builtin_trap();
            if constexpr (!SecondChunk)
                return (v < 8) ? v : 8;
            return v;
        }();
        const int live = SecondChunk
            ? __builtin_amdgcn_readfirstlane((live_total <= 8) ? 0 : ((live_total - 8 < 8) ? (live_total - 8) : 8))
            : live_total;
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int wlane = tid & 63;

        std::size_t hc_tail = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, H, R, hc_tail);
        const HCFFN1024ScratchLayout sc{hc_sc, hc_tail, cap, H, E, kTopK, Fr, Fs};
        unsigned bp = 0u;

        // =====================================================================
        // Phase 0: Empty live batch (`live_total == 0`) or chunk past `live_total`
        // =====================================================================
        if constexpr (!SecondChunk)
        {
            if (__builtin_expect(live == 0, 0))
            {
                const std::size_t rt_total = static_cast<std::size_t>(cap) * static_cast<std::size_t>(kTopK) * 2048u;
                for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                     idx < rt_total;
                     idx += static_cast<std::size_t>(kGrid) * kThreads1024)
                {
                    inv.route_contributions[idx] = 0.0f;
                }
                const std::size_t sh_total = static_cast<std::size_t>(cap) * 2048u;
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
                    gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);
                    if (inv.dispatch_batch_lanes != nullptr &&
                        static_cast<std::uint32_t>(bid) < inv.dispatch_batch_lane_count &&
                        tid == 0)
                    {
                        packDispatchMetadataCompact8Qwen4StageNInline(inv.dispatch_batch_lanes[bid].pack);
                        __threadfence_system();
                        releaseDispatchTimelineCompact8Qwen4Inline(inv.dispatch_batch_lanes[bid].publish);
                    }
                    if (inv.ticket_publish.valid())
                    {
                        mapped_overlay_device::cooperativePublishMappedDispatchTicket(
                            inv.ticket_publish, 0,
                            [&]() { gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true); });
                    }
                }
                return;
            }
        }
        const bool run_body = (!SecondChunk) || (live > 0);
        if constexpr (SecondChunk)
        {
            if (__builtin_expect(!run_body, 0))
            {
                const int tail_rows = cap;
                const std::size_t rt_tail = static_cast<std::size_t>(tail_rows) * static_cast<std::size_t>(kTopK) * 2048u;
                const std::size_t rt_base = static_cast<std::size_t>(slot_off) * 2048u;
                for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                     idx < rt_tail;
                     idx += static_cast<std::size_t>(kGrid) * kThreads1024)
                {
                    inv.route_contributions[rt_base + idx] = 0.0f;
                }
                const std::size_t sh_tail = static_cast<std::size_t>(tail_rows) * 2048u;
                const std::size_t sh_base = static_cast<std::size_t>(chunk_row) * 2048u;
                for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                     idx < sh_tail;
                     idx += static_cast<std::size_t>(kGrid) * kThreads1024)
                {
                    inv.shared_output[sh_base + idx] = 0.0f;
                }
                if (bid == 0 && tid < tail_rows * kTopK)
                {
                    const int sl = slot_off + tid;
                    auto *rt0 = const_cast<DeviceMoELayerRuntimeView *>(fast_cb::uniformPtr(
                        reinterpret_cast<const DeviceMoELayerRuntimeView *>(inv.runtime)));
                    if (rt0->route_expert_ids) rt0->route_expert_ids[sl] = -1;
                    if (rt0->route_weights) rt0->route_weights[sl] = 0.0f;
                    if (rt0->route_participant_ids) rt0->route_participant_ids[sl] = -1;
                    if (static_cast<std::uint32_t>(sl) < rt0->deferred_verifier_route_capacity)
                    {
                        if (rt0->deferred_verifier_route_expert_ids) rt0->deferred_verifier_route_expert_ids[sl] = -1;
                        if (rt0->deferred_verifier_route_participant_ids) rt0->deferred_verifier_route_participant_ids[sl] = -1;
                    }
                    inv.router_indices[sl] = 0.0f;
                    inv.router_weights_output[sl] = 0.0f;
                }
            }
        }
        if (run_body)
        {
        // =====================================================================
        // Phase 1: 1-CTA/branch BranchRMSNorm (`live*4 <= 32 <= 56`) + normQ8/meta
        // =====================================================================
        const int total_branches = live << 2;
        if (bid < total_branches)
        {
            const int row = bid >> 2;
            const int br = bid & 3;
            const int abs_bid = (chunk_row << 2) + bid;
            const int abs_row = chunk_row + row;
            const std::size_t norm_base = static_cast<std::size_t>(bid) * 2048u;
            const std::size_t abs_norm_base = static_cast<std::size_t>(abs_bid) * 2048u;
            const std::size_t abs_row_base = static_cast<std::size_t>(abs_row) * 2048u;
            float *lds_vals = reinterpret_cast<float *>(lds_raw);
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
            float *lds_red = reinterpret_cast<float *>(lds_raw + 8192u);
            float4 p4{}, g4{};
            if (tid < 512)
            {
                const uint4 gu = fast_cb::loadG4<false>(
                    fast_cb::uniformPtr(inv.hc.norm_gain + static_cast<std::size_t>(br) * 2048u) + (tid << 2));
                g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                 __uint_as_float(gu.z), __uint_as_float(gu.w));
                if (inv.hc.has_previous_write)
                {
                    const uint4 rvu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.hc.prev_write_residual + abs_norm_base) + (tid << 2));
                    const uint4 bvu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.hc.prev_write_block + abs_row_base) + (tid << 2));
                    const float gate = qwen4exp::branch_norm_native::residualGate(
                        __uint_as_float(__builtin_amdgcn_readfirstlane(
                            fast_cb::loadG32<false>(inv.hc.prev_write_gates + abs_bid))));
                    p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                    p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                    p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                    p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                    reinterpret_cast<float4 *>(inv.hc.trunk_out + abs_norm_base)[tid] = p4;
                }
                else
                {
                    const uint4 svu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.hc.trunk_out + abs_norm_base) + (tid << 2));
                    p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                     __uint_as_float(svu.z), __uint_as_float(svu.w));
                }
                lds_vals4[tid] = p4;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            float partial = 0.0f;
            if (tid < 256)
            {
                float v0 = lds_vals[tid + 0 * 256], v1 = lds_vals[tid + 1 * 256];
                float v2 = lds_vals[tid + 2 * 256], v3 = lds_vals[tid + 3 * 256];
                float v4 = lds_vals[tid + 4 * 256], v5 = lds_vals[tid + 5 * 256];
                float v6 = lds_vals[tid + 6 * 256], v7 = lds_vals[tid + 7 * 256];
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3),
                                  "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                partial = fmaf(v0, v0, partial); partial = fmaf(v1, v1, partial);
                partial = fmaf(v2, v2, partial); partial = fmaf(v3, v3, partial);
                partial = fmaf(v4, v4, partial); partial = fmaf(v5, v5, partial);
                partial = fmaf(v6, v6, partial); partial = fmaf(v7, v7, partial);
            }
            (void)qwen4exp::branch_norm_native::squareSum<
                qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                partial, lds_red, static_cast<unsigned>(tid), tid < 256);
            if (tid < 512)
            {
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_red[0], 2048, inv.hc.hc_eps);
                float4 n4{
                    qwen4exp::branch_norm_native::normalizedElement(p4.x, inv_rms, g4.x),
                    qwen4exp::branch_norm_native::normalizedElement(p4.y, inv_rms, g4.y),
                    qwen4exp::branch_norm_native::normalizedElement(p4.z, inv_rms, g4.z),
                    qwen4exp::branch_norm_native::normalizedElement(p4.w, inv_rms, g4.w)};
                reinterpret_cast<float4 *>(inv.hc.normalized_out + abs_norm_base)[tid] = n4;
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
        gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, bid < total_branches);

        // =====================================================================
        // Phase 2: 52-CTA 16-lane-per-partition HC_Down (`K=8192, R=256, 16 parts`)
        //          reusing each Q8 weight block across all `live <= 8` rows (0-ULP!)
        //       || 4-CTA Concurrent Q8_0 / FP32 Injection (`bid 52..55`)
        // =====================================================================
        {
            const std::int8_t *norm_q8_g = fast_cb::uniformPtr(sc.hc.normQ8());
            const float2 *norm_meta_g = fast_cb::uniformPtr(sc.hc.normMeta());
            if (bid < 52)
            {
                // 16 parts x 256 cols = 4,096 tasks = 1,024 wave-tasks (4 cols/wave x 16 blocks/part).
                const auto up_d = fast_cb::hoistUniformPlanes(inv.hc.hc_down.quantised, 256u);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(up_d.payload);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(up_d.scales);
                const int c_in_w = wlane >> 4; // 0..3
                const int b_in_p = wlane & 15; // 0..15
                const int w_id = bid * 16 + wave;
                constexpr int kDownWaves = 52 * 16; // 832
#pragma unroll 1
                for (int wt = w_id; wt < 1024; wt += kDownWaves)
                {
                    const int part = wt >> 6;                    // 0..15
                    const int col = ((wt & 63) << 2) | c_in_w;   // 0..255
                    const int blk = (part << 4) | b_in_p;        // 0..255
                    const std::uint32_t lin = static_cast<std::uint32_t>(blk) * 256u + static_cast<std::uint32_t>(col);
                    const uint4 w0 = fast_cb::loadBufNt4(r_wp, lin << 5u);
                    const uint4 w1 = fast_cb::loadBufNt4(r_wp, (lin << 5u) | 16u);
                    const float wsf = __half2float(__ushort_as_half(fast_cb::loadBufSlc16(r_ws, lin << 1u)));
                    const int base_lane = c_in_w << 4;
#pragma unroll 1
                    for (int r = 0; r < live; ++r)
                    {
                        const std::size_t b_off = static_cast<std::size_t>(r) * 256u + static_cast<std::size_t>(blk);
                        const int4 a0 = fast_cb::loadActInt4(norm_q8_g + (b_off << 5u));
                        const int4 a1 = fast_cb::loadActInt4(norm_q8_g + (b_off << 5u) + 16u);
                        const float as = norm_meta_g[b_off].x;
                        int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                        d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                        d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                        d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                        d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                        d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                        d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                        d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                        const float term = device_native_quantised_contract::singleScaleBlock(d, wsf, as);
                        float acc = 0.0f;
#pragma unroll
                        for (int j = 0; j < 16; ++j)
                        {
                            const float tv = __shfl(term, base_lane | j, 64);
                            if (b_in_p == 0)
                                acc = device_fp32_contract::add(acc, tv);
                        }
                        if (b_in_p == 0)
                        {
                            sc.hc.hcDownPartials()[(static_cast<std::size_t>(r) * 16u + static_cast<std::size_t>(part)) * 256u +
                                                   static_cast<std::size_t>(col)] = acc;
                        }
                    }
                }
            }
            else if (inv.hc.injection_out != nullptr && inv.hc.injection.encoding != WeightEncoding::Absent)
            {
                // bid 52..55 -> col = bid - 52 (0..3), all `live <= 8` rows!
                const int col = bid - 52;
                float *lds_inj = reinterpret_cast<float *>(lds_raw); // up to 8 * 256 = 2048 floats = 8 KB
                if (inv.hc.injection.encoding == WeightEncoding::NativeQuantised)
                {
                    if (wave < 8 && wlane < 32)
                    {
                        const int b = (wave << 5) | wlane; // 0..255
                        const auto up_i = fast_cb::hoistUniformPlanes(inv.hc.injection.quantised, 4u);
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * 4u + static_cast<std::uint32_t>(col);
                        const uint4 w0 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u);
                        const uint4 w1 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u + 16u);
                        const float ws = __half2float(__ushort_as_half(
                            fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up_i.scales) + lin)));
#pragma unroll 1
                        for (int r = 0; r < live; ++r)
                        {
                            const std::size_t bo = static_cast<std::size_t>(r) * 256u + static_cast<std::size_t>(b);
                            const int4 a0 = fast_cb::loadActInt4(norm_q8_g + (bo << 5u));
                            const int4 a1 = fast_cb::loadActInt4(norm_q8_g + (bo << 5u) + 16u);
                            const float as = norm_meta_g[bo].x;
                            int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                            d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                            d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                            d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                            d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                            d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                            d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                            d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                            lds_inj[r * 256 + b] = device_native_quantised_contract::singleScaleBlock(d, ws, as);
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (wave < live && wlane < 16)
                    {
                        const float *bp_p = lds_inj + wave * 256 + (wlane << 4);
                        float psum = 0.0f;
#pragma unroll
                        for (int j = 0; j < 16; ++j)
                            psum = device_fp32_contract::add(psum, bp_p[j]);
                        float tot = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; ++pi)
                        {
                            const float pv = __shfl(psum, pi, 64);
                            if (wlane == 0)
                                tot = device_fp32_contract::add(tot, pv);
                        }
                        if (wlane == 0)
                            inv.hc.injection_out[(chunk_row + wave) * 4 + col] = tot;
                    }
                }
                else if (inv.hc.injection.encoding == WeightEncoding::FP32)
                {
                    if (wave < 4)
                    {
                        const int t256 = (wave << 6) | wlane;
                        const float *w_g = fast_cb::uniformPtr(
                            static_cast<const float *>(inv.hc.injection.floating_weights) +
                            static_cast<std::size_t>(col) * 8192u);
                        const auto r_wg = fast_cb::makeSlcBufferRsrc(w_g);
                        const std::uint32_t t_off = static_cast<std::uint32_t>(t256) << 2u;
#pragma unroll 1
                        for (int r = 0; r < live; ++r)
                            lds_inj[r * 256 + t256] = 0.0f;
#pragma unroll 1
                        for (int base = 0; base < 8192; base += 256)
                        {
                            const float wv = __uint_as_float(
                                fast_cb::loadBufNt32(r_wg, t_off, static_cast<std::uint32_t>(base) << 2u));
#pragma unroll 1
                            for (int r = 0; r < live; ++r)
                            {
                                const float xv = __uint_as_float(fast_cb::loadG32<false>(
                                    inv.hc.normalized_out + static_cast<std::size_t>(chunk_row + r) * 8192u + base + t256));
                                lds_inj[r * 256 + t256] += xv * wv;
                            }
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (wave < live)
                    {
                        const float *rp = lds_inj + wave * 256;
                        float v = (rp[wlane] + rp[wlane + 128]) + (rp[wlane + 64] + rp[wlane + 192]);
#pragma unroll
                        for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                        {
                            const float partner = __shfl_down(v, stride, 64);
                            if (static_cast<unsigned>(wlane) < stride)
                                v += partner;
                        }
                        if (wlane == 0)
                            inv.hc.injection_out[(chunk_row + wave) * 4 + col] = v;
                    }
                }
            }
        }
        gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);

        // =====================================================================
        // Phase 3: HC_Down 16-part fold -> TwoTermQ8 -> 64x32-col TwoTermQ8 HC_Up
        //          + ResidualRead -> mixed_out + mixed_q8/meta + mixed_h2
        // =====================================================================
        {
            // Every CTA folds `HC_Down` partials for all `live` rows into LDS TwoTermQ8
            // (`live * 256 <= 2048` elems = `<= 512` B primary + `<= 512` B resid -> ~5 KB LDS total!).
            auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);                // [0..2048)
            auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 2048u);       // [2048..4096)
            float *lds_ps = reinterpret_cast<float *>(lds_raw + 4096u);           // [4096..4352)
            float *lds_rs = reinterpret_cast<float *>(lds_raw + 4352u);           // [4352..4608)
            auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_p);
            auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_r);
            float *lds_logits = reinterpret_cast<float *>(lds_raw + 4608u);       // 8 * 4 * 32 * 4 = 4,096 B

            // `live <= 8` rows x 256 cols <= 2,048 items -> 2 passes of 1,024 threads.
            const int total_r_cols = live * 256;
            for (int rc = tid; rc < total_r_cols; rc += kThreads1024)
            {
                const int r = rc >> 8;
                const int col = rc & 255;
                const float *dp = sc.hc.hcDownPartials() + static_cast<std::size_t>(r) * 16u * 256u + col;
                float raw = 0.0f;
#pragma unroll
                for (int p = 0; p < 16; ++p)
                    raw = device_fp32_contract::add(raw, __uint_as_float(fast_cb::loadG32<false>(dp + p * 256)));
                if (bid == 0 && inv.hc.raw_down_out)
                    inv.hc.raw_down_out[static_cast<std::size_t>(chunk_row) * 256u + rc] = raw;
                const float scaled = raw * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (__builtin_expect(!isfinite(val), 0))
                    __builtin_trap();
                if (bid == 0 && inv.hc.activated_down_out)
                    inv.hc.activated_down_out[static_cast<std::size_t>(chunk_row) * 256u + rc] = val;
                const int sg = rc >> 5;
                const int wl = rc & 31;
                quantizeTwoTermBlock32ToLds(val, lds_p, lds_ps, lds_r, lds_rs, sg, wl);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            // 64 tiles of 32 columns (`H = 2048`) across 56 CTAs (`ht = bid; ht < 64; ht += 56`).
            // Waves 0..3 (`br = wave`, `lane < 32`) compute `HC_Up` across all `live` rows (loading
            // the 8 Q8 weight blocks ONCE!), then waves `0..live-1` (`lane < 32`) compute ResidualRead
            // + `mixed_out` + `mixed_h2` + `quantizeBlock32MoE1024` (exact 32-lane Q8 block!).
            const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.payload));
            const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.scales));
#pragma unroll 1
            for (int ht = bid; ht < 64; ht += kGrid)
            {
                if (wave < 4 && wlane < 32)
                {
                    const int br = wave;
                    const int ch = (ht << 5) | wlane;
                    const std::uint32_t col_u = static_cast<std::uint32_t>(br * 2048 + ch);
                    const std::uint32_t pv0 = col_u << 5u;
                    const std::uint32_t sv0 = col_u << 1u;
                    float *lds_sr = reinterpret_cast<float *>(lds_raw + 8704u); // 8 * 4 * 32 * 4 = 4,096 B
#pragma unroll 1
                    for (int r = 0; r < live; ++r)
                    {
                        lds_logits[(r * 4 + br) * 32 + wlane] = 0.0f;
                        lds_sr[(r * 4 + br) * 32 + wlane] = 0.0f;
                    }
#pragma unroll 1
                    for (int bk = 0; bk < 8; ++bk)
                    {
                        const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                        const uint4 w0 = fast_cb::loadBufNt4(r_wp, pv0, bku * (8192u << 5u));
                        const uint4 w1 = fast_cb::loadBufNt4(r_wp, pv0 | 16u, bku * (8192u << 5u));
                        const float wsf = __half2float(__ushort_as_half(
                            fast_cb::loadBufSlc16(r_ws, sv0, bku * (8192u << 1u))));
#pragma unroll 1
                        for (int r = 0; r < live; ++r)
                        {
                            const int rb = (r << 3) | bk;
                            const int4 p0 = lds_p_i4[rb * 2], p1 = lds_p_i4[rb * 2 + 1];
                            int dp = rocm_integer_contract::signedDot4(p0.x, static_cast<int>(w0.x), 0);
                            dp = rocm_integer_contract::signedDot4(p0.y, static_cast<int>(w0.y), dp);
                            dp = rocm_integer_contract::signedDot4(p0.z, static_cast<int>(w0.z), dp);
                            dp = rocm_integer_contract::signedDot4(p0.w, static_cast<int>(w0.w), dp);
                            dp = rocm_integer_contract::signedDot4(p1.x, static_cast<int>(w1.x), dp);
                            dp = rocm_integer_contract::signedDot4(p1.y, static_cast<int>(w1.y), dp);
                            dp = rocm_integer_contract::signedDot4(p1.z, static_cast<int>(w1.z), dp);
                            dp = rocm_integer_contract::signedDot4(p1.w, static_cast<int>(w1.w), dp);
                            const int4 r0 = lds_r_i4[rb * 2], r1 = lds_r_i4[rb * 2 + 1];
                            int dq = rocm_integer_contract::signedDot4(r0.x, static_cast<int>(w0.x), 0);
                            dq = rocm_integer_contract::signedDot4(r0.y, static_cast<int>(w0.y), dq);
                            dq = rocm_integer_contract::signedDot4(r0.z, static_cast<int>(w0.z), dq);
                            dq = rocm_integer_contract::signedDot4(r0.w, static_cast<int>(w0.w), dq);
                            dq = rocm_integer_contract::signedDot4(r1.x, static_cast<int>(w1.x), dq);
                            dq = rocm_integer_contract::signedDot4(r1.y, static_cast<int>(w1.y), dq);
                            dq = rocm_integer_contract::signedDot4(r1.z, static_cast<int>(w1.z), dq);
                            dq = rocm_integer_contract::signedDot4(r1.w, static_cast<int>(w1.w), dq);
                            const int lidx = (r * 4 + br) * 32 + wlane;
                            lds_logits[lidx] = device_fp32_contract::add(
                                lds_logits[lidx], device_native_quantised_contract::singleScaleBlock(dp, wsf, lds_ps[rb]));
                            lds_sr[lidx] = device_fp32_contract::add(
                                lds_sr[lidx], device_native_quantised_contract::singleScaleBlock(dq, wsf, lds_rs[rb]));
                        }
                    }
#pragma unroll 1
                    for (int r = 0; r < live; ++r)
                    {
                        const int lidx = (r * 4 + br) * 32 + wlane;
                        const float lv = device_fp32_contract::add(lds_logits[lidx], lds_sr[lidx]);
                        lds_logits[lidx] = lv;
                        if (inv.hc.read_logits_out != nullptr)
                            inv.hc.read_logits_out[(static_cast<std::size_t>(chunk_row + r) * 4u + static_cast<std::size_t>(br)) * 2048u + ch] = lv;
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (wave < live && wlane < 32)
                {
                    const int r = wave;
                    const int ch = (ht << 5) | wlane;
                    const float *nr = inv.hc.normalized_out + static_cast<std::size_t>(chunk_row + r) * 8192u + ch;
                    const float n0 = __uint_as_float(fast_cb::loadG32<false>(nr));
                    const float n1 = __uint_as_float(fast_cb::loadG32<false>(nr + 2048));
                    const float n2 = __uint_as_float(fast_cb::loadG32<false>(nr + 4096));
                    const float n3 = __uint_as_float(fast_cb::loadG32<false>(nr + 6144));
                    const float l0 = lds_logits[(r * 4 + 0) * 32 + wlane];
                    const float l1 = lds_logits[(r * 4 + 1) * 32 + wlane];
                    const float l2 = lds_logits[(r * 4 + 2) * 32 + wlane];
                    const float l3 = lds_logits[(r * 4 + 3) * 32 + wlane];
                    float m = 0.0f;
                    m = appendReadBranch0ULP(m, l0, n0);
                    m = appendReadBranch0ULP(m, l1, n1);
                    m = appendReadBranch0ULP(m, l2, n2);
                    m = appendReadBranch0ULP(m, l3, n3);
                    const float mv = m * 0.25f;
                    const std::size_t eoff = static_cast<std::size_t>(r) * 2048u + static_cast<std::size_t>(ch);
                    inv.hc.mixed_out[static_cast<std::size_t>(chunk_row + r) * 2048u + static_cast<std::size_t>(ch)] = mv;
                    if constexpr (RouterFP16)
                        reinterpret_cast<__half *>(sc.hc.mixedHalf2())[eoff] = __float2half_rn(mv);
                    quantizeBlock32MoE1024(mv, sc.hc.mixed_q8, sc.hc.mixed_meta, eoff, static_cast<std::size_t>(r * 64 + ht));
                }
                if (ht + kGrid < 64)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);

        // =====================================================================
        // Phase 4a: Exact 0-ULP K_PART=8 FP16 or 2-Pass FP32 Router (`E=256, H=2048`)
        // =====================================================================
        constexpr std::size_t kPtrPrefetchLdsOff = 61248u; // 3 x uintptr_t = 24 B
        constexpr std::size_t kSavedMaskAllLdsOff = 61312u; // 8 x uint32_t = 32 B
        static_assert(kSavedMaskAllLdsOff + 32u <= kArenaBytes);
        {
            const int e_begin = __builtin_amdgcn_readfirstlane((bid * E) / kGrid);
            const int e_end = __builtin_amdgcn_readfirstlane(((bid + 1) * E) / kGrid);
            const int nl = __builtin_amdgcn_readfirstlane(e_end - e_begin); // 4 or 5
            if (tid == 0)
            {
                if (bid == 0)
                {
                    *sc.phase5TileCounter() = 0u;
                    *sc.phase6TileCounter() = 0u;
                }
                auto *ptr_lds = reinterpret_cast<std::uintptr_t *>(lds_raw + kPtrPrefetchLdsOff);
                auto *rt0 = const_cast<DeviceMoELayerRuntimeView *>(fast_cb::uniformPtr(
                    reinterpret_cast<const DeviceMoELayerRuntimeView *>(inv.runtime)));
                const std::uint32_t ebk = router_native::runtime_require_decode_execution_bank(rt0);
                const auto *bk = &router_native::runtime_placement_banks(rt0)[ebk];
                ptr_lds[0] = reinterpret_cast<std::uintptr_t>(rt0);
                ptr_lds[1] = reinterpret_cast<std::uintptr_t>(bk);
                ptr_lds[2] = reinterpret_cast<std::uintptr_t>(bk->local_compute_mask);
            }

            if constexpr (RouterFP16)
            {
                // H=2048 -> 256 uint4s of mixed_h2 per row; 8 rows x 256 uint4s = 32,768 B in LDS!
                const auto *mixed_h2_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixedHalf2()));
                const auto *gate_base = fast_cb::uniformPtr(static_cast<const std::uint32_t *>(inv.router_weights));
                auto *lds_h2 = reinterpret_cast<uint4 *>(lds_raw);               // [0..32768)
                auto *lds_w = reinterpret_cast<uint4 *>(lds_raw + 32768u);       // 5 * 64 * 16 = 5,120 B
                {
                    const int r = __builtin_amdgcn_readfirstlane(wave >> 1);
                    const int h = __builtin_amdgcn_readfirstlane(wave & 1);
                    if (r < live)
                    {
                        const uint4 *mr = mixed_h2_u4 + static_cast<std::size_t>(r) * 256u;
                        const int k0 = h * 128 + wlane;
                        const int k1 = h * 128 + 64 + wlane;
                        lds_h2[k0 * 8 + ((r ^ k0) & 7)] = fast_cb::loadG4<false>(mr + k0);
                        lds_h2[k1 * 8 + ((r ^ k1) & 7)] = fast_cb::loadG4<false>(mr + k1);
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (wave < nl)
                {
                    const int p_loc = wlane >> 3; // 0..7
                    const int r_loc = wlane & 7;  // 0..7
                    const int r_safe = (r_loc < live) ? r_loc : 0;
                    uint4 *my_w = lds_w + wave * 64;
                    const int k_base = p_loc << 5; // 32 uint4s/part = 4 chunks of 8
                    const int w_swz = (p_loc << 3) | (r_loc ^ p_loc);
                    const auto r_wbuf = fast_cb::makeSlcBufferRsrc(
                        gate_base + static_cast<std::size_t>(e_begin + wave) * 1024u);
                    const std::uint32_t wb = static_cast<std::uint32_t>(k_base + r_loc) * 16u;
                    uint4 w0 = fast_cb::loadBufSlc4(r_wbuf, wb + 0u);
                    uint4 w1 = fast_cb::loadBufSlc4(r_wbuf, wb + 128u);
                    float acc = 0.0f;
#pragma unroll 1
                    for (int c = 0; c < 4; ++c)
                    {
                        if (c == 0) { my_w[w_swz] = w0; w0 = fast_cb::loadBufSlc4(r_wbuf, wb + 256u); }
                        else if (c == 1) { my_w[w_swz] = w1; w1 = fast_cb::loadBufSlc4(r_wbuf, wb + 384u); }
                        else if (c == 2) { my_w[w_swz] = w0; }
                        else { my_w[w_swz] = w1; }
                        __builtin_amdgcn_wave_barrier();
                        const int j0 = c << 3;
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
                        sc.routerLogits()[static_cast<std::size_t>(r_loc) * 256u +
                                          static_cast<std::size_t>(e_begin + wave)] = tot;
                    }
                }
            }
            else
            {
                // Exact 0-ULP K_PART=8 FP32 Router in 2 x 32 KB bank-free LDS strips (32 float4s/part/strip).
                const auto *mixed_f4 =
                    reinterpret_cast<const float4 *>(fast_cb::uniformPtr(inv.hc.mixed_out)) +
                    static_cast<std::size_t>(chunk_row) * 512u;
                const auto *gate_f4 = reinterpret_cast<const float4 *>(fast_cb::uniformPtr(inv.router_weights));
                auto *lds_x4 = reinterpret_cast<float4 *>(lds_raw);              // 8 * 256 * 16 = 32,768 B
                auto *lds_w4 = reinterpret_cast<float4 *>(lds_raw + 32768u);     // 5 * 64 * 16 = 5,120 B
                float acc = 0.0f;
                const int p_loc = wlane >> 3;
                const int r_loc = wlane & 7;
                const int r_safe = (r_loc < live) ? r_loc : 0;
                const auto r_wbuf = (wave < nl)
                    ? fast_cb::makeSlcBufferRsrc(gate_f4 + static_cast<std::size_t>(e_begin + wave) * 512u)
                    : fast_cb::makeSlcBufferRsrc(gate_f4);
                const int w_swz = (p_loc << 3) | (r_loc ^ p_loc);
#pragma unroll 1
                for (int strip = 0; strip < 2; ++strip)
                {
                    if (strip > 0)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int r = __builtin_amdgcn_readfirstlane(wave >> 1);
                    const int h = __builtin_amdgcn_readfirstlane(wave & 1);
                    if (r < live)
                    {
                        const float4 *mr = mixed_f4 + static_cast<std::size_t>(r) * 512u;
                        for (int s = 0; s < 2; ++s)
                        {
                            const int idx = h * 128 + s * 64 + wlane; // 0..255
                            const int pi = idx >> 5;                  // 0..7
                            const int j = idx & 31;                   // 0..31
                            const int gk = (pi << 6) | (strip << 5) | j;
                            lds_x4[idx * 8 + ((r ^ idx) & 7)] = mr[gk];
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (wave < nl)
                    {
                        float4 *my_w = lds_w4 + wave * 64;
                        const int gk_base = (p_loc << 6) | (strip << 5);
                        const std::uint32_t wb = static_cast<std::uint32_t>(gk_base + r_loc) * 16u;
#pragma unroll
                        for (int c = 0; c < 4; ++c)
                        {
                            const uint4 wu = fast_cb::loadBufSlc4(r_wbuf, wb + static_cast<std::uint32_t>(c) * 128u);
                            my_w[w_swz] = make_float4(__uint_as_float(wu.x), __uint_as_float(wu.y),
                                                      __uint_as_float(wu.z), __uint_as_float(wu.w));
                            __builtin_amdgcn_wave_barrier();
                            const int j0 = c << 3;
#pragma unroll
                            for (int k = 0; k < 8; ++k)
                            {
                                const int idx = (p_loc << 5) | (j0 + k);
                                const float4 ww = my_w[(p_loc << 3) | (k ^ p_loc)];
                                const float4 xv = lds_x4[idx * 8 + ((r_safe ^ idx) & 7)];
                                acc = fmaf(xv.x, ww.x, acc);
                                acc = fmaf(xv.y, ww.y, acc);
                                acc = fmaf(xv.z, ww.z, acc);
                                acc = fmaf(xv.w, ww.w, acc);
                            }
                        }
                    }
                }
                if (wave < nl)
                {
                    float tot = acc;
#pragma unroll
                    for (int p = 1; p < 8; ++p)
                        tot = __fadd_rn(tot, __shfl(acc, (p << 3) | r_loc, 64));
                    if (p_loc == 0 && r_loc < live)
                    {
                        sc.routerLogits()[static_cast<std::size_t>(r_loc) * 256u +
                                          static_cast<std::size_t>(e_begin + wave)] = tot;
                    }
                }
            }
        }
        gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);

        // =====================================================================
        // Phase 4bc: 8-CTA 1-Wave Exact 256-Expert Top-8 (`bid 48..48+live-1`)
        //            + Runtime Route Publication + LDS mixed_q8/meta staging
        //         || 32-CTA `Fs=128` L1D `Q8_0` SharedGU (`bid 0..31`)
        // =====================================================================
        constexpr std::size_t kMixedQ8Bytes = 16384u; // 8 * 2048 B
        constexpr std::size_t kMixedMetaBytes = 4096u; // 8 * 64 * 8 B
        constexpr std::size_t kFoldOff = 20480u;      // [20480..53248) 32,768 B
        constexpr std::size_t kActDirOff = 53248u;    // [53248..56320) 3,072 B
        static_assert(kFoldOff + 32768u <= kActDirOff && kActDirOff + 3072u <= kPtrPrefetchLdsOff);

        auto *p5_mixed_q8 = reinterpret_cast<std::int8_t *>(lds_raw);
        auto *p5_mixed_meta = reinterpret_cast<float2 *>(lds_raw + kMixedQ8Bytes);
        float *p5_fold = reinterpret_cast<float *>(lds_raw + kFoldOff);

        const auto *ptr_lds_p4 = reinterpret_cast<const std::uintptr_t *>(lds_raw + kPtrPrefetchLdsOff);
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
            const int q8_u4_cnt = live * 128;   // <= 1024! Fits in 1 pass of 1024 threads!
            const int meta_u4_cnt = live * 32;  // <= 256!
            uint4 st_q0{}, st_m0{};
            if (tid < q8_u4_cnt)
                st_q0 = fast_cb::loadG4<false>(src_q8_u4 + tid);
            if (tid < meta_u4_cnt)
                st_m0 = fast_cb::loadG4<false>(src_meta_u4 + tid);
            if (tid < q8_u4_cnt)
                reinterpret_cast<uint4 *>(p5_mixed_q8)[tid] = st_q0;
            if (tid < meta_u4_cnt)
                reinterpret_cast<uint4 *>(p5_mixed_meta)[tid] = st_m0;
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
            if (wave == 0)
            {
                selectExact256Wave1PerRowQwen4(
                    sc.routerLogits() + static_cast<std::size_t>(my_row) * 256u,
                    my_row, inv.normalize_router_weights,
                    local_mask_ptr,
                    inv.router_indices + slot_off, inv.router_weights_output + slot_off,
                    sc.slotExpertId(), sc.slotWeight(), sc.slotIsLocal(),
                    reinterpret_cast<int *>(p5_fold),
                    p5_fold + 16);
                if (wlane < kTopK)
                {
                    const int slot = my_row * kTopK + wlane;
                    const int rt_slot = slot_off + slot;
                    const int my_eid = sc.slotExpertId()[slot];
                    const float my_wt = sc.slotWeight()[slot];
                    const bool local_compute = (sc.slotIsLocal()[slot] != 0u);
                    const int slot_participant = local_compute ? participant_id : -1;
                    if (rt->route_expert_ids) rt->route_expert_ids[rt_slot] = local_compute ? my_eid : -1;
                    if (rt->route_weights) rt->route_weights[rt_slot] = local_compute ? my_wt : 0.0f;
                    if (rt->route_participant_ids) rt->route_participant_ids[rt_slot] = slot_participant;
                    if constexpr (!SecondChunk)
                    {
                        if (cap == 1 && my_row == 0)
                        {
                            rt->topk_expert_ids[slot] = local_compute ? my_eid : -1;
                            rt->topk_weights[slot] = local_compute ? my_wt : 0.0f;
                        }
                    }
                    if (static_cast<std::uint32_t>(rt_slot) < rt->deferred_verifier_route_capacity)
                    {
                        if (rt->deferred_verifier_route_expert_ids) rt->deferred_verifier_route_expert_ids[rt_slot] = my_eid;
                        if (rt->deferred_verifier_route_participant_ids) rt->deferred_verifier_route_participant_ids[rt_slot] = slot_participant;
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
                const int t768 = tid - 256;
                const int q8_u4_cnt = live * 128;
                const int meta_u4_cnt = live * 32;
                const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_q8));
                const auto *src_meta_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_meta));
                if (t768 < q8_u4_cnt)
                    reinterpret_cast<uint4 *>(p5_mixed_q8)[t768] = fast_cb::loadG4<false>(src_q8_u4 + t768);
                if (t768 + 768 < q8_u4_cnt)
                    reinterpret_cast<uint4 *>(p5_mixed_q8)[t768 + 768] = fast_cb::loadG4<false>(src_q8_u4 + t768 + 768);
                if (t768 < meta_u4_cnt)
                    reinterpret_cast<uint4 *>(p5_mixed_meta)[t768] = fast_cb::loadG4<false>(src_meta_u4 + t768);
            }
        }
        else if (bid < 32)
        {
            stageMixedToLds();
            p4bc_wrote = true;
            fusedSharedGateUp4ColQ8Qwen4(
                inv.shared_gate, inv.shared_up,
                bid << 2, Fs, live, p5_mixed_q8, p5_mixed_meta,
                p5_fold, shared_sw_tmp);
        }
        else
        {
            stageMixedToLds();
            if (bid == 32 && tid < (cap - live) * kTopK)
            {
                p4bc_wrote = true;
                const int sl = live * kTopK + tid;
                const int rt_sl = slot_off + sl;
                if (rt->route_expert_ids) rt->route_expert_ids[rt_sl] = -1;
                if (rt->route_weights) rt->route_weights[rt_sl] = 0.0f;
                if (rt->route_participant_ids) rt->route_participant_ids[rt_sl] = -1;
                if (static_cast<std::uint32_t>(rt_sl) < rt->deferred_verifier_route_capacity)
                {
                    if (rt->deferred_verifier_route_expert_ids) rt->deferred_verifier_route_expert_ids[rt_sl] = -1;
                    if (rt->deferred_verifier_route_participant_ids) rt->deferred_verifier_route_participant_ids[rt_sl] = -1;
                }
                inv.router_indices[rt_sl] = 0.0f;
                inv.router_weights_output[rt_sl] = 0.0f;
            }
        }
        gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, p4bc_wrote);

        // =====================================================================
        // Phase 4d-0: Zero-grid-barrier single-CTA overlapped CPU ticket (`bid 55`)
        //             + remote dispatch_batch (`bid 54`) publication (`H=2048` ExactQ8!)
        // =====================================================================
        if constexpr (!SecondChunk)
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
                struct alignas(64) Bid54Compact8Qwen4Scratch
                {
                    MoEOverlayActivationDeviceEpochGrant grant;
                    MoEOverlayActivationPayloadDescriptor desc;
                    DeviceMoEOverlayEpochTicket ticket;
                    std::uint64_t sel_bank_epoch;
                    std::int32_t active_rows;
                    std::uint32_t lane_flags;
                    std::uint32_t bidx;
                    std::uint32_t compact_rows;
                    std::uint32_t compact_entries;
                    std::uint32_t bad_flag;
                    std::uint32_t sh_row_mask;
                    std::uint32_t copy_row_mask;
                    std::int32_t sh_tgt[16];
                    std::int32_t sh_coh[16];
                    std::uint8_t sh_joint[16];
                    std::int32_t s_eid[64];
                    float s_wt[64];
                    std::uint8_t s_keep[64];
                    std::int32_t compact_row_ids[8];
                    std::int32_t compact_entry_offsets[9];
                    std::int32_t compact_eid[64];
                    float compact_wt[64];
                    std::int32_t compact_orig[64];
                    std::int32_t compact_slot[64];
                };
                static_assert(kFoldOff + sizeof(Bid54Compact8Qwen4Scratch) <= kActDirOff);
                auto &b54 = *reinterpret_cast<Bid54Compact8Qwen4Scratch *>(lds_raw + kFoldOff);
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

                    if (static_cast<std::uint32_t>(tid) < kGrantU4)
                    {
                        reinterpret_cast<uint4 *>(&b54.grant)[tid] =
                            reinterpret_cast<const uint4 *>(grant_ptr)[tid];
                    }
                    else if (static_cast<std::uint32_t>(tid) == kGrantU4)
                        b54.ticket.epoch = pack.placement.ticket->epoch;
                    else if (static_cast<std::uint32_t>(tid) == kGrantU4 + 1u)
                        b54.ticket.selector = pack.placement.ticket->selector;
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
                            (ch.return_role != static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary))
                                ? std::uint8_t{1}
                                : std::uint8_t{0};
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    const std::uint32_t pbank = static_cast<std::uint32_t>(b54.ticket.selector & 1u);
                    const auto &sel_bank =
                        pack.placement.banks[pbank < kDeviceMoEOverlayEpochBankCount ? pbank : 0u];
                    const std::int32_t active_rows = b54.active_rows;
                    const int slot_cap = (active_rows > 0 && active_rows <= 8) ? (active_rows * kTopK) : 0;

                    if (tid == 128)
                    {
                        b54.sel_bank_epoch =
                            (sel_bank.valid() && sel_bank.epoch)
                                ? static_cast<std::uint64_t>(*sel_bank.epoch)
                                : 0u;
                    }
                    else if (tid < slot_cap && tid < 64)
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
                                resolved = -1;
                            else
                                ok_r = pack.joint_route_target.resolve(eid, raw_part, &resolved);
                            if (preload_shared &&
                                !(target.isCohort() && moeOverlayJointRouteWeightIsZero(route_weight)))
                            {
                                for (std::uint32_t m = 0u; m < sh_n; ++m)
                                {
                                    if ((target.isWhole() && raw_part == b54.sh_tgt[m]) ||
                                        (b54.sh_joint[m] != 0u && raw_part == b54.sh_coh[m]))
                                    {
                                        atomicOr(&b54.sh_row_mask, 1u << static_cast<unsigned>(tid >> 3));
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
                            failLds(MoEOverlayActivationStatusCode::InvalidControl);
                        else if (__builtin_expect(!order_ok, 0))
                            failLds(MoEOverlayActivationStatusCode::OutOfOrder);
                        else if (__builtin_expect(active_rows < 0 || active_rows > pack.physical_rows || b54.bad_flag != 0u, 0))
                            failLds(MoEOverlayActivationStatusCode::PayloadMismatch);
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
                                const int base_sl = row << 3;
#pragma unroll 1
                                for (int r = 0; r < kTopK; ++r)
                                {
                                    const int sl = base_sl + r;
                                    if (b54.s_keep[sl] == 0u)
                                        continue;
                                    if (c_ent >= pack.packet.entry_capacity || c_ent >= 64u)
                                    {
                                        payload_ok = false;
                                        break;
                                    }
                                    b54.compact_eid[c_ent] = b54.s_eid[sl];
                                    b54.compact_wt[c_ent] = b54.s_wt[sl];
                                    b54.compact_orig[c_ent] = sl;
                                    b54.compact_slot[c_ent] = static_cast<std::int32_t>(
                                        (c_rows << 3u) + (c_ent - row_start));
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
                                failLds(MoEOverlayActivationStatusCode::PayloadMismatch);
                            else if (__builtin_expect(timeline == 0u, 0))
                                failLds(MoEOverlayActivationStatusCode::StaleGeneration);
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
                                    copy_mask = (c_rows > 0u) ? ((1u << c_rows) - 1u) : 0u;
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
                                                copy_mask |= (1u << static_cast<unsigned>(r));
                                        }
                                    }
                                    const std::uint32_t n_sh_rows = static_cast<std::uint32_t>(__popc(copy_mask));
                                    if (n_sh_rows > 0u)
                                    {
                                        const std::uint64_t row_bytes = use_q8
                                            ? static_cast<std::uint64_t>(2048u + 64u * sizeof(float))
                                            : static_cast<std::uint64_t>(2048u * sizeof(float));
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
                            for (std::uint32_t ci = 0u; ci < n_copy; ++ci)
                            {
                                std::uint32_t rem = copy_mask;
                                for (std::uint32_t skip = 0u; skip < ci; ++skip) rem &= (rem - 1u);
                                const std::uint32_t dst_r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                                const std::uint32_t src_r = is_compact
                                    ? static_cast<std::uint32_t>(b54.compact_row_ids[dst_r])
                                    : dst_r;
                                auto *__restrict__ dst_bytes = reinterpret_cast<std::uint8_t *>(
                                    pack.packet.hidden_rows_fp32 + static_cast<std::size_t>(dst_r) * 2048u);
                                if (tid < 128)
                                {
                                    reinterpret_cast<uint4 *>(dst_bytes)[tid] =
                                        reinterpret_cast<const uint4 *>(p5_mixed_q8 + static_cast<std::size_t>(src_r) * 2048u)[tid];
                                }
                                else if (tid >= 192 && tid < 256)
                                {
                                    const int s = tid - 192;
                                    reinterpret_cast<float *>(dst_bytes + 2048u)[s] =
                                        p5_mixed_meta[static_cast<std::size_t>(src_r) * 64u + s].x;
                                }
                            }
                        }
                        else
                        {
                            const std::uint32_t total_v = n_copy * 512u;
                            for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < total_v; idx += kThreads1024)
                            {
                                const std::uint32_t ci = idx >> 9u;
                                const std::uint32_t vec = idx & 511u;
                                std::uint32_t rem = copy_mask;
                                for (std::uint32_t skip = 0u; skip < ci; ++skip) rem &= (rem - 1u);
                                const std::uint32_t dst_r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                                const std::uint32_t src_r = is_compact
                                    ? static_cast<std::uint32_t>(b54.compact_row_ids[dst_r])
                                    : dst_r;
                                const auto *__restrict__ s4 = reinterpret_cast<const float4 *>(
                                    pack.hidden_rows_fp32 + static_cast<std::size_t>(src_r) * 2048u);
                                auto *__restrict__ d4 = reinterpret_cast<float4 *>(
                                    pack.packet.hidden_rows_fp32 + static_cast<std::size_t>(dst_r) * 2048u);
                                d4[vec] = s4[vec];
                            }
                        }
                    }
                }
                if (any_copied || tid < 256)
                    __threadfence_system();
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (static_cast<std::uint32_t>(tid) < inv.dispatch_batch_lane_count)
                    releaseDispatchTimelineCompact8Qwen4Inline(inv.dispatch_batch_lanes[tid].publish);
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
                    (targs.d_model == 2048) &&
                    (clamped_rows >= 1) &&
                    ((reinterpret_cast<std::uintptr_t>(targs.hidden_rows_dst) & 15u) == 0u);
                auto *s_ext_mask = reinterpret_cast<std::uint32_t *>(lds_raw + kFoldOff);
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
                        atomicOr(s_ext_mask, 1u << static_cast<unsigned>(tid >> 3));
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const std::uint32_t ext_mask = *s_ext_mask;
                if (ext_mask != 0u)
                {
                    const std::uint32_t n_ext = static_cast<std::uint32_t>(__popc(ext_mask));
                    if (use_exact_q8)
                    {
                        const std::uint32_t total_q8_u4 = n_ext * 128u;
                        const std::uint32_t total_sc = n_ext * 64u;
                        for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < total_q8_u4; idx += kThreads1024)
                        {
                            const std::uint32_t ci = idx >> 7u;
                            const std::uint32_t v = idx & 127u;
                            std::uint32_t rem = ext_mask;
                            for (std::uint32_t skip = 0u; skip < ci; ++skip) rem &= (rem - 1u);
                            const std::uint32_t r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                            auto *__restrict__ dst_q8 = reinterpret_cast<uint4 *>(
                                reinterpret_cast<std::uint8_t *>(
                                    targs.hidden_rows_dst + static_cast<std::size_t>(r) * 2048u));
                            const auto *__restrict__ src_q8 = reinterpret_cast<const uint4 *>(
                                p5_mixed_q8 + static_cast<std::size_t>(r) * 2048u);
                            dst_q8[v] = src_q8[v];
                        }
                        if (static_cast<std::uint32_t>(tid) < total_sc)
                        {
                            const std::uint32_t ci = static_cast<std::uint32_t>(tid) >> 6u;
                            const std::uint32_t s = static_cast<std::uint32_t>(tid) & 63u;
                            std::uint32_t rem = ext_mask;
                            for (std::uint32_t skip = 0u; skip < ci; ++skip) rem &= (rem - 1u);
                            const std::uint32_t r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                            auto *__restrict__ dst_sc = reinterpret_cast<float *>(
                                reinterpret_cast<std::uint8_t *>(
                                    targs.hidden_rows_dst + static_cast<std::size_t>(r) * 2048u) + 2048u);
                            dst_sc[s] = p5_mixed_meta[static_cast<std::size_t>(r) * 64u + s].x;
                        }
                    }
                    else
                    {
                        const std::uint32_t total_v = n_ext * 512u;
                        for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < total_v; idx += kThreads1024)
                        {
                            const std::uint32_t ci = idx >> 9u;
                            const std::uint32_t v = idx & 511u;
                            std::uint32_t rem = ext_mask;
                            for (std::uint32_t skip = 0u; skip < ci; ++skip) rem &= (rem - 1u);
                            const std::uint32_t r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                            const auto *__restrict__ s4 = reinterpret_cast<const float4 *>(
                                targs.hidden_rows_src + static_cast<std::size_t>(r) * 2048u);
                            auto *__restrict__ d4 = reinterpret_cast<float4 *>(
                                targs.hidden_rows_dst + static_cast<std::size_t>(r) * 2048u);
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
        // Phase 4d-1: Shared SwiGLU -> Q8 (`bid == 0`, <= 32 blocks)
        //          + 3-Bucket LPT LDS ActiveDir (`E = 256` = 8 mask words, `<= 64` slots)
        // =====================================================================
        auto *lds_act_eid = reinterpret_cast<std::int32_t *>(lds_raw + kActDirOff);         // 64 * 4 = 256 B
        auto *lds_act_cnt = reinterpret_cast<std::int32_t *>(lds_raw + kActDirOff + 256u);  // 64 * 4 = 256 B
        auto *lds_act_slots = reinterpret_cast<std::int16_t *>(lds_raw + kActDirOff + 512u);// 64 * 8 * 2 = 1024 B
        int n_active = 0;
        {
            struct alignas(64) Qwen4DirScratch
            {
                std::uint32_t cnt32[256];
                std::uint32_t mask_all[8];
                std::uint32_t mask[8];
                std::uint32_t mask_heavy[8];
                std::uint32_t mask4[8];
                std::uint32_t off4[8];
                std::uint32_t off23[8];
                std::uint32_t off1[8];
                std::int32_t slot_eid[64];
                std::uint8_t slot_loc[64];
                int n_active;
            };
            auto &dir0 = *reinterpret_cast<Qwen4DirScratch *>(lds_raw + kFoldOff);
            auto *lds_saved_mask_all = reinterpret_cast<std::uint32_t *>(lds_raw + kSavedMaskAllLdsOff);
            const int total_slots = live * kTopK;
            if (tid < E)
                dir0.cnt32[tid] = 0u;
            if (tid < 8)
            {
                dir0.mask_all[tid] = 0u;
                dir0.mask[tid] = 0u;
                dir0.mask_heavy[tid] = 0u;
                dir0.mask4[tid] = 0u;
            }
            int s_eid = 0;
            std::uint8_t s_loc = 0u;
            if (tid < total_slots)
            {
                s_eid = sc.slotExpertId()[tid];
                s_loc = sc.slotIsLocal()[tid];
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
                    const int r = tid >> 3;
                    const std::uint32_t prev_rm = atomicOr(&dir0.cnt32[s_eid], 1u << r);
                    const int prev_c = __popc(prev_rm);
                    if (prev_c == 0)
                        atomicOr(&dir0.mask[s_eid >> 5], bit);
                    else if (prev_c == 1)
                        atomicOr(&dir0.mask_heavy[s_eid >> 5], bit);
                    else if (prev_c == 3)
                        atomicOr(&dir0.mask4[s_eid >> 5], bit);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < 8)
            {
                lds_saved_mask_all[tid] = dir0.mask_all[tid];
                const std::uint32_t m4 = dir0.mask4[tid];
                const std::uint32_t m23 = dir0.mask_heavy[tid] & ~m4;
                const std::uint32_t m1 = dir0.mask[tid] & ~dir0.mask_heavy[tid];
                const std::uint32_t c4 = __popc(m4), c23 = __popc(m23), c1 = __popc(m1);
                std::uint32_t inc4 = c4, inc23 = c23, inc1 = c1;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1)
                {
                    const std::uint32_t u4 = __shfl_up(inc4, d, 8);
                    const std::uint32_t u23 = __shfl_up(inc23, d, 8);
                    const std::uint32_t u1 = __shfl_up(inc1, d, 8);
                    if (tid >= d) { inc4 += u4; inc23 += u23; inc1 += u1; }
                }
                const std::uint32_t n4 = __shfl(inc4, 7, 8);
                const std::uint32_t n23 = __shfl(inc23, 7, 8);
                dir0.off4[tid] = inc4 - c4;
                dir0.off23[tid] = n4 + (inc23 - c23);
                dir0.off1[tid] = n4 + n23 + (inc1 - c1);
                if (tid == 7)
                    dir0.n_active = static_cast<int>(n4 + n23 + inc1);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            n_active = __builtin_amdgcn_readfirstlane(dir0.n_active);
            if (tid < E)
            {
                const std::uint32_t rm = dir0.cnt32[tid];
                if (rm != 0u)
                {
                    const int w_idx = tid >> 5;
                    const std::uint32_t m4 = dir0.mask4[w_idx];
                    const std::uint32_t m23 = dir0.mask_heavy[w_idx] & ~m4;
                    const std::uint32_t m1 = dir0.mask[w_idx] & ~dir0.mask_heavy[w_idx];
                    const int bit = tid & 31;
                    const std::uint32_t below_mask = (1u << bit) - 1u;
                    const int b = ((m4 >> bit) & 1u)
                        ? (static_cast<int>(dir0.off4[w_idx]) + __popc(m4 & below_mask))
                        : (((m23 >> bit) & 1u)
                            ? (static_cast<int>(dir0.off23[w_idx]) + __popc(m23 & below_mask))
                            : (static_cast<int>(dir0.off1[w_idx]) + __popc(m1 & below_mask)));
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
                    const std::uint32_t m4 = dir0.mask4[w_idx];
                    const std::uint32_t m23 = dir0.mask_heavy[w_idx] & ~m4;
                    const int b = ((m4 >> bit) & 1u)
                        ? (static_cast<int>(dir0.off4[w_idx]) + __popc(m4 & below_mask))
                        : (((m23 >> bit) & 1u)
                            ? (static_cast<int>(dir0.off23[w_idx]) + __popc(m23 & below_mask))
                            : (static_cast<int>(dir0.off1[w_idx]) + __popc(dir0.mask[w_idx] & ~dir0.mask_heavy[w_idx] & below_mask)));
                    const int r = sl >> 3;
                    const int pos = __popc(dir0.cnt32[eid] & ((1u << r) - 1u));
                    lds_act_slots[b * 8 + pos] = static_cast<std::int16_t>(sl);
                }
            }
            // Shared SwiGLU -> Q8 (`Fs=128 -> 4 blocks/row <= 32 blocks`, ALL fit in 1 CTA `bid == 0`!)
            if (bid == 0)
            {
                const int blk = tid >> 5;
                if (blk < live * 4)
                {
                    const int l32 = tid & 31;
                    const std::size_t eoff = static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(l32);
                    const float sv = __uint_as_float(fast_cb::loadG32<false>(shared_sw_tmp + eoff));
                    quantizeBlock32MoE1024(sv, shared_q8, shared_meta, eoff, static_cast<std::size_t>(blk));
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // Validate intermediate shard row selection on CTA 55 waves 0..3 (`E = 256`).
        if (bid == kGrid - 1 && wave < 4 && inv.intermediate_shard_runtime)
        {
            const auto *lds_saved_mask_all = reinterpret_cast<const std::uint32_t *>(lds_raw + kSavedMaskAllLdsOff);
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
        // Phase 5: 1024-Thread (`32 cols x 16 parts x 2 mats`) 1-Barrier/Tile
        //          `Q8_0` Routed Gate+Up+SwiGLU+Q8 (`Fr=128`, 4 tiles/expert,
        //          4 weight blocks/part reused across all `count <= 8` rows!)
        // =====================================================================
        {
            constexpr int fr_blocks = Fr >> 5; // 4
            const int routed_tiles = n_active * fr_blocks;
            std::int8_t *routed_q8 = sc.routedQ8();
            float2 *routed_meta = sc.routedMeta();
            std::uint32_t *p5_ctr = sc.phase5TileCounter();
            const int init_routed = (routed_tiles < kGrid) ? routed_tiles : kGrid;
            int rt_tile = (bid < init_routed) ? bid : -1;
            const auto *q8_i4 = reinterpret_cast<const int4 *>(p5_mixed_q8);
            const bool is_up = (tid >= 512);
            const int t512 = tid & 511;
            const int p_lane = t512 >> 5; // 0..15
            const int c_loc = t512 & 31;  // 0..31
            const int b_base = p_lane << 2;
#pragma unroll 1
            while (rt_tile >= 0)
            {
                const int u = rt_tile >> 2;
                const int blk = rt_tile & 3;
                const int col_base = blk << 5;
                const int col = col_base + c_loc;
                const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_eid[u]));
                const int count = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_cnt[u]));
                const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                const auto up = fast_cb::hoistUniformPlanes(is_up ? ed.up : ed.gate, static_cast<std::uint32_t>(Fr));
                const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                // Accumulate directly in `p5_fold`: [r][is_up][p_lane][c_loc] (0 stack arrays!).
                const int fold_off0 = ((is_up ? 1 : 0) * 16 + p_lane) * 32 + c_loc;
#pragma unroll 1
                for (int r = 0; r < count; ++r)
                    p5_fold[r * 1024 + fold_off0] = 0.0f;
                auto runBlk = [&](int bk) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                    const uint4 w0 = fast_cb::loadBufL1D4(r_wp, lin << 5u);
                    const uint4 w1 = fast_cb::loadBufL1D4(r_wp, (lin << 5u) | 16u);
                    const std::uint32_t sw = fast_cb::loadBufL1D32(r_ws, (lin & ~1u) << 1u);
                    const std::uint16_t sv = (lin & 1u)
                        ? static_cast<std::uint16_t>(sw >> 16u)
                        : static_cast<std::uint16_t>(sw & 0xFFFFu);
                    const float wsf = __half2float(__ushort_as_half(sv));
#pragma unroll 1
                    for (int r = 0; r < count; ++r)
                    {
                        const int sr = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_slots[u * 8 + r]) >> 3);
                        const int4 x0 = q8_i4[sr * 128 + bk * 2];
                        const int4 x1 = q8_i4[sr * 128 + bk * 2 + 1];
                        int d = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0.x), 0);
                        d = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0.y), d);
                        d = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0.z), d);
                        d = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0.w), d);
                        d = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1.x), d);
                        d = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1.y), d);
                        d = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1.z), d);
                        d = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1.w), d);
                        const int fidx = r * 1024 + fold_off0;
                        p5_fold[fidx] = device_fp32_contract::add(
                            p5_fold[fidx], device_native_quantised_contract::singleScaleBlock(d, wsf, p5_mixed_meta[sr * 64 + bk].x));
                    }
                };
                runBlk(b_base + 0);
                runBlk(b_base + 1);
                runBlk(b_base + 2);
                runBlk(b_base + 3);
                if (routed_tiles > init_routed && tid == 0)
                    s_dyn_tile = atomicAdd(p5_ctr, 1u);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < count * 32)
                {
                    const int r = tid >> 5;
                    const int cl = tid & 31;
                    const float *gp = p5_fold + (r * 2 + 0) * 512 + cl;
                    const float *up_p = p5_fold + (r * 2 + 1) * 512 + cl;
                    float rg = 0.0f, ru = 0.0f;
#pragma unroll
                    for (int pi = 0; pi < 16; ++pi)
                    {
                        rg = rocm_native_quantised_accumulate_rn(rg, gp[pi * 32]);
                        ru = rocm_native_quantised_accumulate_rn(ru, up_p[pi * 32]);
                    }
                    const float sw = rocm::decode_equivalent::swigluValue(rg, ru);
                    const int sl = static_cast<int>(lds_act_slots[u * 8 + r]);
                    const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) + col_base + cl;
                    const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) + blk;
                    quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                }
                if (routed_tiles <= init_routed)
                {
                    rt_tile = -1;
                }
                else
                {
                    const int nxt = __builtin_amdgcn_readfirstlane(static_cast<int>(s_dyn_tile));
                    rt_tile = (init_routed + nxt < routed_tiles) ? (init_routed + nxt) : -1;
                    if (rt_tile >= 0)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }
        gridBarrier1024<true, true>(sc.hc.bar, kGrid, bp, true);

        // =====================================================================
        // Phase 6: 32-Wave/Expert (`64 cols/wave`) `Q8_0` SharedDown & RoutedDown
        //          (`K = Fr = Fs = 128 = 4 Q8 blocks`, 1 weight load reused across
        //          all `count <= 8` rows!) + Remote/Inactive Slot Zeroing
        // =====================================================================
        {
            const float *slot_wt = fast_cb::uniformPtr(sc.slotWeight());
            const std::int8_t *routed_q8 = fast_cb::uniformPtr(sc.routedQ8());
            const float2 *routed_meta = fast_cb::uniformPtr(sc.routedMeta());
            const bool unweighted = inv.route_partials_unweighted;

            constexpr int kHTiles = 32; // H = 2048 -> 32 x 64-col waves
            constexpr int kTotalWaves = kGrid * 16; // 896
            const int sh_dn_tiles = kHTiles;
            const int routed_tiles = n_active * kHTiles;
            const int total_p6_tiles = sh_dn_tiles + routed_tiles;
            const int wave_gid = (wave >> 2) * (kGrid * 4) + bid * 4 + (wave & 3);
            std::uint32_t *p6_ctr = sc.phase6TileCounter();
            auto claimP6 = [&]() __attribute__((always_inline)) -> int {
                unsigned claimed = 0u;
                if (wlane == 0)
                    claimed = atomicAdd(p6_ctr, 1u);
                return kTotalWaves + __builtin_amdgcn_readfirstlane(static_cast<int>(claimed));
            };

            // Per-wave LDS accumulator (`16 waves * 8 rows * 64 lanes * 4 B = 32,768 B` in lds_raw[0..32768), 0B stack!).
            float *wave_acc = reinterpret_cast<float *>(lds_raw) + static_cast<std::size_t>(wave) * 512u;
            auto runDown4Blk = [&](const DeviceNativeQuantisedMatrixDesc &desc,
                                   int col,
                                   int count,
                                   int u_or_neg1,
                                   const std::int8_t *x_q8,
                                   const float2 *x_meta) __attribute__((always_inline)) {
                const auto up = fast_cb::hoistUniformPlanes(desc, 2048u);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                const auto *x_i4 = reinterpret_cast<const int4 *>(x_q8);
#pragma unroll 1
                for (int r = 0; r < count; ++r)
                    wave_acc[r * 64 + wlane] = 0.0f;
#pragma unroll
                for (int bk = 0; bk < 4; ++bk)
                {
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 2048u + static_cast<std::uint32_t>(col);
                    const uint4 w0 = fast_cb::loadBufNt4(r_wp, lin << 5u);
                    const uint4 w1 = fast_cb::loadBufNt4(r_wp, (lin << 5u) | 16u);
                    const float wsf = __half2float(__ushort_as_half(fast_cb::loadBufSlc16(r_ws, lin << 1u)));
#pragma unroll 1
                    for (int r = 0; r < count; ++r)
                    {
                        const int sr = (u_or_neg1 < 0)
                            ? r
                            : __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_slots[u_or_neg1 * 8 + r]));
                        const int4 a0 = x_i4[sr * 8 + bk * 2];
                        const int4 a1 = x_i4[sr * 8 + bk * 2 + 1];
                        int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                        d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                        d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                        d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                        d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                        d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                        d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                        d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                        const int aidx = r * 64 + wlane;
                        wave_acc[aidx] = device_fp32_contract::add(
                            wave_acc[aidx],
                            device_native_quantised_contract::singleScaleBlock(d, wsf, x_meta[sr * 4 + bk].x));
                    }
                }
            };

            int g_tile = wave_gid;
            if (g_tile < sh_dn_tiles)
            {
                const int col = g_tile * 64 + wlane;
                runDown4Blk(inv.shared_down, col, live, -1, shared_q8, shared_meta);
#pragma unroll 1
                for (int r = 0; r < live; ++r)
                    inv.shared_output[static_cast<std::size_t>(chunk_row + r) * 2048u + col] = wave_acc[r * 64 + wlane];
                for (int r = live; r < cap; ++r)
                    inv.shared_output[static_cast<std::size_t>(chunk_row + r) * 2048u + col] = 0.0f;
                g_tile = (total_p6_tiles > kTotalWaves) ? claimP6() : total_p6_tiles;
            }
#pragma unroll 1
            while (g_tile < total_p6_tiles)
            {
                const int rt_tile = g_tile - sh_dn_tiles;
                const int u = rt_tile >> 5;
                const int ht = rt_tile & 31;
                const int col = ht * 64 + wlane;
                const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_eid[u]));
                const int count = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_cnt[u]));
                const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                runDown4Blk(ed.down, col, count, u, routed_q8, routed_meta);
#pragma unroll 1
                for (int r = 0; r < count; ++r)
                {
                    const int sl = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_slots[u * 8 + r]));
                    const float raw = wave_acc[r * 64 + wlane];
                    const float out_v = unweighted
                        ? raw
                        : rocm_native_quantised_weight_route_rn(slot_wt[sl], raw);
                    inv.route_contributions[static_cast<std::size_t>(slot_off + sl) * 2048u + col] = out_v;
                }
                g_tile = (total_p6_tiles > kTotalWaves) ? claimP6() : total_p6_tiles;
            }

            // Zero remote slots (`sl < live*8 && !slotIsLocal`) and inactive slots (`sl >= live*8`).
            const int total_cap_slots = cap * kTopK;
            const int live_slots = live * kTopK;
            const std::uint8_t *slot_loc = fast_cb::uniformPtr(sc.slotIsLocal());
            const int total_zero_tiles = total_cap_slots * kHTiles;
            for (int zt = wave_gid; zt < total_zero_tiles; zt += kTotalWaves)
            {
                const int sl = zt >> 5;
                const bool is_local =
                    (sl < live_slots) && (__builtin_amdgcn_readfirstlane(slot_loc[sl]) != 0u);
                if (!is_local)
                {
                    const int ht = zt & 31;
                    const int col = ht * 64 + wlane;
                    inv.route_contributions[static_cast<std::size_t>(slot_off + sl) * 2048u + col] = 0.0f;
                }
            }
        }
        } // end run_body
        if constexpr (SecondChunk)
        {
            if (inv.ticket_publish.valid() ||
                (inv.dispatch_batch_lanes != nullptr && inv.dispatch_batch_lane_count > 0u))
            {
                gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true);
                runChunk2DispatchBatchInline(inv, bid, tid);
                if (inv.ticket_publish.valid())
                {
                    mapped_overlay_device::cooperativePublishMappedDispatchTicket(
                        inv.ticket_publish, readLiveRows(inv.live_rows, inv.row_capacity),
                        [&]() { gridBarrier1024<false, true>(sc.hc.bar, kGrid, bp, true); });
                }
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }
} // namespace

    const void *fastMappedGroupedVerifierHCFFNCompact8TP4Qwen4Q8Function(bool router_fp16) noexcept
    {
        return router_fp16
                   ? reinterpret_cast<const void *>(&mappedVerifierHCFFNCompact8TP4Qwen4Q8Kernel<true, false>)
                   : reinterpret_cast<const void *>(&mappedVerifierHCFFNCompact8TP4Qwen4Q8Kernel<false, false>);
    }

    const void *fastMappedGroupedVerifierHCFFNCompact8TP4Qwen4Q8Chunk2Function(bool router_fp16) noexcept
    {
        return router_fp16
                   ? reinterpret_cast<const void *>(&mappedVerifierHCFFNCompact8TP4Qwen4Q8Kernel<true, true>)
                   : reinterpret_cast<const void *>(&mappedVerifierHCFFNCompact8TP4Qwen4Q8Kernel<false, true>);
    }

} // namespace llaminar2::rocm
