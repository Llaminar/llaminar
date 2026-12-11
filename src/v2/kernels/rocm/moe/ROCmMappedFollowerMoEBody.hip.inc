/**
 * @file ROCmMappedFollowerMoEBody.hip.inc
 * @brief Single-kernel 128-thread (up to 6 CTAs/CU = 324 CTAs = 12 waves/CU on gfx906)
 *        resident ROCm mapped-overlay follower megakernel body for M=1 decode.
 *
 * Included by ROCmMappedFollowerMoEShard0.hip and ROCmMappedFollowerMoEShard1.hip
 * (and protocol helpers shared with ROCmMappedFollowerMoEGroupedBody.hip.inc).
 *
 * Architectural highlights:
 *   - Compact static templated LDS (~6 KB for Q4/Q5/Q8/IQ1_S -> 6 CTAs/CU = 324 CTAs,
 *     down from 44.8 KB / 54 CTAs), slashing empty-layer and low-expert latency.
 *   - Phase 0 overlaps Wave 0 metadata burst + validation + bank acquisition with
 *     Wave 1 coalesced float4 PCIe hidden read -> L2 SoA Q8 quantization.
 *   - Phase 1 uses 100% coalesced 16-col x 4-K-quarter Gate+Up (40 claims/expert:
 *     all 54 CUs saturated at le>=2, 40 CUs even at le=1), LDS-resident hidden Q8,
 *     hoisted SuperblockCoded(0x80), GFX9 aux=2 SLC 2-in-flight streaming, LDS IQ/Q6_K
 *     LUTs, and exact ordered_k_partitions=16 0-ULP branchless SwiGLU.
 *   - Phase 2 uses 100% coalesced 32-col x 4-subwarp Down (80 claims/expert: all 54 CUs
 *     saturated even at le=1), per-CTA cached expert-only SwiGLU->Q8 quantization,
 *     2-in-flight SLC hoisted-superblock streaming, exact 0-ULP RN fold, and 128B
 *     coalesced float4 nontemporal PCIe stores.
 */
#pragma once

#include "ROCmMappedFollowerMoE.h"
#include "kernels/rocm/gemm/ROCmFastFullNativeHCFFNBody.hip.inc"
#include "kernels/common/MoEOverlayActivationPacketDevice.inl"
#include "ROCmMappedFollowerMoEPrefillFast.hip.inc"

namespace llaminar2::rocm::mapped_follower_moe
{
    using namespace llaminar2::rocm::fast_full_hc_ffn;
    using namespace llaminar2::rocm::mapped_follower_moe_prefill;

    template <std::uint8_t CB>
    inline constexpr bool kM1FastCB =
        (CB == 0u || CB == 4u || CB == 5u || CB == 6u || CB == 7u || CB == 8u || CB == 9u ||
         CB == 11u || CB == 12u || CB == 13u || CB == 14u || CB == 15u || CB == 16u ||
         CB == 19u || CB == 24u || CB == 25u || CB == 26u);

    inline constexpr unsigned kM1CachedHBlocks = 96u; // 3,840 B -> 100% LDS-resident for H <= 3072
    inline constexpr unsigned kM1CachedFBlocks = 64u; // 2,560 B -> 100% LDS-resident for F <= 2048

    /** @brief Compact static LDS header held by each CTA during M=1 follower execution. */
    struct MappedFollowerStaticLds
    {
        MappedFollowerScratchHeader header;
    };
    static_assert(sizeof(MappedFollowerStaticLds) <= 512u);

    /** @brief Saturating 64-bit atomic add matching DeviceMoEOverlayServiceTelemetryDevice.inl. */
    __device__ __forceinline__ bool followerSaturatingAtomicAdd(
        std::uint64_t *destination,
        std::uint64_t increment) noexcept
    {
        auto *const address = reinterpret_cast<unsigned long long *>(destination);
        unsigned long long observed = *address;
        while (true)
        {
            constexpr unsigned long long maximum = ~0ull;
            const bool overflow = increment > maximum - observed;
            const unsigned long long desired = overflow ? maximum : observed + increment;
            const unsigned long long prior = atomicCAS(address, observed, desired);
            if (prior == observed)
                return !overflow;
            observed = prior;
        }
    }

    /** @brief Phase-local kernarg field loader for arg 0 (MappedFollowerMoEArgs). */
#define LLAMINAR_FOLLOWER_FIELD(Field) \
    phaseKernargField<MappedFollowerMoEArgs, decltype(MappedFollowerMoEArgs::Field), \
        offsetof(MappedFollowerMoEArgs, Field)>()

    /** @brief Convert HIP wall_clock64() delta ticks to nanoseconds via 1-insn Q32 mulhi (zero __udivdi3). */
    __device__ __forceinline__ std::uint64_t followerTicksToNs(
        std::uint64_t ticks,
        std::uint64_t ns_per_tick_q32) noexcept
    {
        if (ns_per_tick_q32 == 0u)
            return 0u;
        const std::uint64_t hi = __umul64hi(ticks, ns_per_tick_q32);
        const std::uint64_t lo = ticks * ns_per_tick_q32;
        return ((hi << 32) | (lo >> 32)) + ((lo & 0xFFFFFFFFull) != 0ull ? 1ull : 0ull);
    }

    /** @brief Lightweight granted-epoch failure publisher avoiding 192B identity snapshot. */
    __device__ __forceinline__ void followerPublishFailureGranted(
        MoEOverlayActivationEpochControl *control,
        MoEOverlayActivationDeviceEpochGrant *grant,
        MoEOverlayActivationOperation operation,
        MoEOverlayActivationStatusCode code,
        std::uint32_t stage_ordinal,
        std::int32_t model_layer_index,
        std::uint64_t observed_timeline,
        std::uint32_t failure_diagnostic = 0u,
        std::uint32_t failure_auxiliary = 0u) noexcept
    {
        if (grant && grant->state == moe_activation_packet_device::raw(MoEOverlayActivationEndpointState::Aborted))
            return;
        if (grant)
        {
            grant->state = moe_activation_packet_device::raw(MoEOverlayActivationEndpointState::Aborted);
            grant->code = moe_activation_packet_device::raw(code);
        }
        auto *status = &control->follower_status;
        status->digest = MoEOverlayActivationDigest{
            .low = moe_activation_packet_device::loadPeerPublished(&control->identity.digest.low),
            .high = moe_activation_packet_device::loadPeerPublished(&control->identity.digest.high),
        };
        status->generation = moe_activation_packet_device::loadPeerPublished(&control->identity.epoch_generation);
        status->observed_timeline = observed_timeline;
        status->operation = moe_activation_packet_device::raw(operation);
        status->code = moe_activation_packet_device::raw(code);
        status->last_model_layer = model_layer_index;
        status->failure_diagnostic = failure_diagnostic;
        status->failure_auxiliary = failure_auxiliary;
        status->last_consumed_stage = grant ? grant->last_consumed_stage : -1;
        status->last_published_stage = grant ? grant->last_published_stage : -1;
        status->published_payload_bytes = grant ? grant->published_payload_bytes : 0u;
        status->published_shared_hidden_bytes = grant ? grant->published_shared_hidden_bytes : 0u;
        status->published_live_rows = grant ? grant->published_live_rows : 0u;
        status->published_live_entries = grant ? grant->published_live_entries : 0u;
        status->published_stage_count = grant ? grant->published_stage_count : 0u;
        __threadfence_system();
        status->state = moe_activation_packet_device::raw(MoEOverlayActivationEndpointState::Aborted);
    }

    /** @brief Validate local active grant state (already admitted by Stage 0 grant kernel). */
    __device__ __forceinline__ bool followerGrantActive(
        const MoEOverlayActivationEpochControl *control,
        const MoEOverlayActivationDeviceEpochGrant *grant,
        std::uint32_t stage_ordinal,
        std::int32_t physical_rows) noexcept
    {
        return control && grant && physical_rows > 0 &&
               grant->digest.valid() && grant->generation != 0u &&
               grant->placement_epoch != 0u &&
               grant->stage_count > stage_ordinal &&
               grant->physical_rows == physical_rows &&
               grant->endpoint == moe_activation_packet_device::raw(MoEOverlayActivationEndpoint::Follower) &&
               grant->graph_role != MoEOverlayInferenceGraphRole::None &&
               grant->state == moe_activation_packet_device::raw(MoEOverlayActivationEndpointState::Active) &&
               grant->code == moe_activation_packet_device::raw(MoEOverlayActivationStatusCode::Success);
    }

    /** @brief Transient Phase-0 LDS staging for single-row PCIe metadata burst. */
    struct alignas(16) Phase0BurstLds
    {
        static constexpr unsigned kDescWords =
            sizeof(MoEOverlayActivationPayloadDescriptor) / sizeof(std::uint64_t);
        static_assert(kDescWords <= 12u);
        std::uint64_t desc_words[kDescWords];
        std::uint64_t dispatch_timeline;
        std::int32_t row_id0;
        std::int32_t entry_offsets[2];
        std::int32_t expert_ids[16];
        float route_weights[16];
        std::int32_t original_slots[16];
        std::int32_t compact_slots[16];
    };
    static_assert(sizeof(Phase0BurstLds) <= 512u);

    /** @brief Protocol-exact single-row dispatch validation consuming the parallel LDS PCIe burst. */
    __device__ __forceinline__ void followerValidateDispatchFromBurst(
        const MoEOverlayActivationDispatchConsumeLaunch &launch,
        const Phase0BurstLds *burst) noexcept
    {
        *launch.active_row_count_device = 0;
        auto *control = const_cast<MoEOverlayActivationEpochControl *>(launch.control);
        constexpr auto endpoint = MoEOverlayActivationEndpoint::Follower;
        constexpr auto operation = MoEOverlayActivationOperation::ConsumeDispatch;
        if (!followerGrantActive(control, launch.grant, launch.stage_ordinal, launch.physical_rows))
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::InvalidControl,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return;
        }
        const std::int32_t expected_previous =
            launch.stage_ordinal == 0u ? -1 : static_cast<std::int32_t>(launch.stage_ordinal - 1u);
        if (launch.grant->last_consumed_stage != expected_previous)
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::OutOfOrder,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return;
        }
        const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
            moeOverlayActivationBufferVisit(launch.stage_ordinal));
        const std::uint32_t bank = moeOverlayActivationBufferIndex(launch.stage_ordinal);
        std::uint64_t dispatch_timeline = burst->dispatch_timeline;
        if (dispatch_timeline < timeline)
        {
            dispatch_timeline =
                moe_activation_packet_device::acquireGrantedDispatchPublication(control, bank, timeline);
        }
        if (dispatch_timeline == kMoEOverlayActivationAbortTimeline)
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::PeerAborted,
                launch.stage_ordinal, launch.model_layer_index, dispatch_timeline);
            return;
        }
        std::uint64_t desc_tmp[Phase0BurstLds::kDescWords];
#pragma unroll
        for (unsigned w = 0u; w < Phase0BurstLds::kDescWords; ++w)
            desc_tmp[w] = burst->desc_words[w];
        MoEOverlayActivationPayloadDescriptor descriptor{};
        __builtin_memcpy(&descriptor, desc_tmp, sizeof(descriptor));

        bool valid = dispatch_timeline == timeline &&
                     moe_activation_packet_device::validDescriptor(
                         descriptor, *launch.grant, launch.stage_ordinal, launch.model_layer_index, timeline) &&
                     descriptor.live_rows <= static_cast<std::uint64_t>(launch.physical_rows) &&
                     descriptor.live_rows <= launch.packet.row_capacity &&
                     descriptor.live_rows <= 1u &&
                     descriptor.live_entries <= launch.packet.entry_capacity &&
                     descriptor.live_entries <= 16u &&
                     descriptor.live_entries <= descriptor.live_rows * static_cast<std::uint64_t>(launch.packet.top_k) &&
                     descriptor.payload_bytes == moeOverlayDispatchPayloadBytes(
                         descriptor.live_rows, descriptor.live_entries,
                         static_cast<std::uint32_t>(launch.packet.d_model));
        std::int32_t prior_offset = 0;
        if (valid && burst->entry_offsets[0] != 0)
            valid = false;
        if (valid && descriptor.live_rows == 1u)
        {
            const std::int32_t row_id = burst->row_id0;
            const std::int32_t begin = burst->entry_offsets[0];
            const std::int32_t end = burst->entry_offsets[1];
            if (row_id < 0 || row_id >= launch.physical_rows ||
                begin != 0 || end <= 0 || end > launch.packet.top_k ||
                end > static_cast<std::int32_t>(descriptor.live_entries))
            {
                valid = false;
            }
            else
            {
                std::int32_t prior_original_slot = row_id * launch.packet.top_k - 1;
                for (std::int32_t entry = 0; entry < end; ++entry)
                {
                    const std::int32_t original_slot = burst->original_slots[entry];
                    const std::int32_t compact_slot = burst->compact_slots[entry];
                    const std::int32_t original_row = original_slot >= 0 ? original_slot / launch.packet.top_k : -1;
                    const std::int32_t original_route = original_slot >= 0 ? original_slot % launch.packet.top_k : -1;
                    if (burst->expert_ids[entry] < 0 ||
                        !isfinite(burst->route_weights[entry]) ||
                        original_row != row_id || original_route < 0 || original_route >= launch.packet.top_k ||
                        original_slot <= prior_original_slot || compact_slot != entry)
                    {
                        valid = false;
                        break;
                    }
                    prior_original_slot = original_slot;
                }
                prior_offset = end;
            }
        }
        if (valid && prior_offset != static_cast<std::int32_t>(descriptor.live_entries))
            valid = false;
        if (!valid)
        {
            std::uint32_t diag = 0u;
            if (dispatch_timeline != timeline) diag |= (1u << 0);
            if (!moe_activation_packet_device::sameDigest(descriptor.digest, launch.grant->digest)) diag |= (1u << 1);
            if (descriptor.timeline != timeline) diag |= (1u << 2);
            if (descriptor.placement_epoch != launch.grant->placement_epoch) diag |= (1u << 3);
            if (descriptor.stage_ordinal != launch.stage_ordinal) diag |= (1u << 4);
            if (descriptor.model_layer_index != launch.model_layer_index) diag |= (1u << 5);
            if (descriptor.live_rows > 1u || descriptor.live_entries > 16u) diag |= (1u << 6);
            if (descriptor.payload_bytes != moeOverlayDispatchPayloadBytes(
                    descriptor.live_rows, descriptor.live_entries,
                    static_cast<std::uint32_t>(launch.packet.d_model))) diag |= (1u << 7);
            if (burst->entry_offsets[0] != 0) diag |= (1u << 8);
            if (prior_offset != static_cast<std::int32_t>(descriptor.live_entries)) diag |= (1u << 9);
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::PayloadMismatch,
                launch.stage_ordinal, launch.model_layer_index, dispatch_timeline,
                diag, static_cast<std::uint32_t>(descriptor.timeline));
            return;
        }
        *launch.active_row_count_device = static_cast<std::int32_t>(descriptor.live_rows);
        launch.grant->live_rows = static_cast<std::uint32_t>(descriptor.live_rows);
        launch.grant->live_entries = static_cast<std::uint32_t>(descriptor.live_entries);
        launch.grant->single_row_id = descriptor.live_rows == 1u ? burst->row_id0 : -1;
        if (descriptor.live_rows == 1u && descriptor.live_entries > 0u)
        {
            moe_activation_packet_device::publishSuccess(
                control, launch.grant, endpoint, operation, launch.stage_ordinal, launch.model_layer_index,
                timeline, /*consumed=*/true, /*published=*/false);
        }
        else
        {
            launch.grant->last_consumed_stage = static_cast<std::int32_t>(launch.stage_ordinal);
        }
    }

    /** @brief Protocol-exact return metadata pack using the already-acquired follower grant. */
    __device__ __forceinline__ void followerPackReturnMetadataGranted(
        const MoEOverlayActivationReturnPackLaunch &launch) noexcept
    {
        auto *control = launch.control;
        constexpr auto endpoint = MoEOverlayActivationEndpoint::Follower;
        constexpr auto operation = MoEOverlayActivationOperation::PublishReturn;
        if (!followerGrantActive(control, launch.grant, launch.stage_ordinal, launch.physical_rows))
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::InvalidControl,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return;
        }
        const std::int32_t expected_previous =
            launch.stage_ordinal == 0u ? -1 : static_cast<std::int32_t>(launch.stage_ordinal - 1u);
        if (launch.grant->last_consumed_stage != static_cast<std::int32_t>(launch.stage_ordinal) ||
            launch.grant->last_published_stage != expected_previous)
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::OutOfOrder,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return;
        }
        const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
            moeOverlayActivationBufferVisit(launch.stage_ordinal));
        const std::uint32_t bank = moeOverlayActivationBufferIndex(launch.stage_ordinal);
        if (timeline == 0u ||
            launch.grant->live_entries > launch.returned.route_slot_capacity ||
            launch.grant->live_entries > launch.grant->live_rows * static_cast<std::uint64_t>(launch.dispatch.top_k))
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::PayloadMismatch,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return;
        }
        const MoEOverlayActivationPayloadDescriptor descriptor{
            .digest = launch.grant->digest,
            .timeline = timeline,
            .placement_epoch = launch.grant->placement_epoch,
            .live_rows = launch.grant->live_rows,
            .live_entries = launch.grant->live_entries,
            .payload_bytes = moeOverlayReturnPayloadBytes(
                launch.grant->live_entries, static_cast<std::uint32_t>(launch.returned.d_model)),
            .stage_ordinal = launch.stage_ordinal,
            .model_layer_index = launch.model_layer_index,
        };
        control->buffers[bank].return_descriptor = descriptor;
        moe_activation_packet_device::publishSuccess(
            control, launch.grant, endpoint, operation, launch.stage_ordinal, launch.model_layer_index,
            timeline, /*consumed=*/true, /*published=*/true,
            descriptor.payload_bytes, descriptor.live_rows, descriptor.live_entries);
    }

    /** @brief Acquire validated complete-expert execution bank and update follower histograms. */
    __device__ __forceinline__ void followerAcquireBankAndFilterRoutes(
        MappedFollowerScratchHeader *hdr,
        DeviceMoELayerRuntimeView *runtime,
        unsigned expected_experts,
        bool observe_histogram)
    {
        if (__builtin_expect(!runtime, 0))
            __builtin_trap();
        const auto *rt = asGlobal(runtime);
        const std::uint32_t active_bank = rt->active_bank;
        const std::uint32_t active_epoch = rt->active_epoch;
        const std::uint32_t rt_experts = rt->expert_count;
        const std::uint32_t llep_transient = rt->current_batch_llep_transient_bank_active;
        const auto *ticket = rt->overlay_epoch_ticket;
        const auto *overlay_banks = rt->overlay_placement_banks;
        auto *hist_banks = rt->runtime_histogram_banks;
        const std::uint32_t *hist_active = rt->runtime_histogram_active_bank;

        if (__builtin_expect(active_epoch == 0u || rt_experts != expected_experts || llep_transient != 0u, 0))
            __builtin_trap();

        std::uint32_t bank_idx = active_bank;
        const DeviceMoEPlacementBankView *banks_ptr = overlay_banks ? overlay_banks : runtime->banks;
        std::uint64_t expected_bank_epoch = 0u;
        if (ticket)
        {
            const auto *gt = asGlobal(ticket);
            const std::uint64_t t_epoch = gt->epoch;
            const std::uint64_t t_selector = gt->selector;
            const std::uint32_t t_bank = static_cast<std::uint32_t>(t_selector & 1u);
            const std::uint64_t t_gen = t_selector >> 1u;
            if (__builtin_expect(t_epoch == 0u || t_gen == 0u || t_bank > 1u || !banks_ptr, 0))
                __builtin_trap();
            bank_idx = t_bank;
            expected_bank_epoch = t_epoch;
        }
        else if (__builtin_expect(bank_idx > 1u || !banks_ptr, 0))
        {
            __builtin_trap();
        }

        const auto *bank_g = asGlobal(banks_ptr + bank_idx);
        const std::uint32_t bank_epoch = bank_g->epoch;
        const std::uint32_t bank_experts = bank_g->expert_count;
        if (__builtin_expect(
                bank_experts != expected_experts ||
                    (expected_bank_epoch != 0u && std::uint64_t(bank_epoch) != expected_bank_epoch),
                0))
        {
            __builtin_trap();
        }

        std::uint64_t *h_sel = runtime->decode_histogram;
        std::uint64_t *h_loc = runtime->decode_local_histogram;
        if (hist_banks || hist_active)
        {
            if (__builtin_expect(!hist_banks || !hist_active, 0))
                __builtin_trap();
            const std::uint32_t state = *asGlobal(hist_active);
            if (__builtin_expect(!llaminar2::moe_runtime_abi::validHistogramWriterState(state), 0))
                __builtin_trap();
            if ((state & llaminar2::moe_runtime_abi::kHistogramWriterQuarantineBit) != 0u)
            {
                h_sel = nullptr;
                h_loc = nullptr;
            }
            else
            {
                auto &writer = asGlobal(hist_banks)[state & llaminar2::moe_runtime_abi::kHistogramWriterBankMask];
                h_sel = writer.selected[0];
                h_loc = writer.local[0];
            }
        }

        const auto *experts_table = bank_g->experts;
        const auto *local_mask = bank_g->local_compute_mask;
        hdr->experts_table = experts_table;
        hdr->local_compute_mask = local_mask;
        hdr->expert_count = bank_experts;

        const unsigned le = hdr->live_entries;
        std::uint32_t local_live = 0u;
#pragma unroll 1
        for (unsigned i = 0u; i < le; ++i)
        {
            const int eid = hdr->experts[i];
            const bool is_local = (eid >= 0 && static_cast<unsigned>(eid) < bank_experts &&
                                   globalWeight<std::uint8_t>(local_mask + eid) != 0u);
            if (is_local)
            {
                ++local_live;
                if (observe_histogram)
                {
                    if (h_sel)
                        __hip_atomic_fetch_add(
                            asGlobal(reinterpret_cast<unsigned long long *>(h_sel + eid)),
                            1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (h_loc)
                        __hip_atomic_fetch_add(
                            asGlobal(reinterpret_cast<unsigned long long *>(h_loc + eid)),
                            1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            else
            {
                hdr->experts[i] = -1;
            }
        }
        hdr->local_live_count = local_live;
    }

    /** @brief Extract `(gate_cb, down_cb, allow_expanded)` from physical execution masks. */
    inline bool decodeFollowerKey(
        std::uint32_t gate_mask,
        std::uint32_t down_mask,
        std::uint8_t &gate_cb,
        std::uint8_t &down_cb,
        bool &allow_expanded) noexcept
    {
        bool g_exp = false, d_exp = false;
        if (!extractSingleCodebookMask(gate_mask, gate_cb, g_exp) ||
            !extractSingleCodebookMask(down_mask, down_cb, d_exp))
            return false;
        allow_expanded = g_exp || d_exp;
        return true;
    }

    // =========================================================================
    // Tight per-codebook static LDS for M=1 (128 thr -> 4..6 CTAs/CU!)
    // =========================================================================
    template <std::uint8_t GateCB, std::uint8_t UpCB>
    struct M1GuLutStorage { std::uint32_t dummy[1]; };
    template <> struct M1GuLutStorage<8u, 8u>   { alignas(16) std::uint32_t iq3[256]; };
    template <> struct M1GuLutStorage<12u, 12u> { alignas(16) std::uint32_t iq3[256]; };
    template <> struct M1GuLutStorage<11u, 11u> { alignas(16) std::uint32_t iq3[512]; };
    template <> struct M1GuLutStorage<15u, 15u> { alignas(16) uint2 iq2[256]; };
    template <> struct M1GuLutStorage<14u, 14u> { alignas(16) uint2 iq2[512]; };
    template <> struct M1GuLutStorage<13u, 13u> { alignas(16) uint2 iq2[1024]; };
    template <> struct M1GuLutStorage<13u, 15u>
    {
        alignas(16) uint2 iq2[1024];
        alignas(16) uint2 up_iq2xxs[256];
    };

    template <std::uint8_t DownCB>
    struct M1DnLutStorage { std::uint32_t dummy[1]; };
    template <> struct M1DnLutStorage<8u>  { alignas(16) std::uint32_t iq3[256]; };
    template <> struct M1DnLutStorage<12u> { alignas(16) std::uint32_t iq3[256]; };
    template <> struct M1DnLutStorage<11u> { alignas(16) std::uint32_t iq3[512]; };
    template <> struct M1DnLutStorage<15u> { alignas(16) uint2 iq2[256]; };
    template <> struct M1DnLutStorage<14u> { alignas(16) uint2 iq2[512]; };
    template <> struct M1DnLutStorage<13u> { alignas(16) uint2 iq2[1024]; };

    /** @brief Return whether `(GateCB, DownCB, UpCB)` uses the 512-thread `32c x 8q` + `128c x 4q` M=1 path. */
    constexpr bool kM1UseWideBlock512(
        std::uint8_t gate_cb, std::uint8_t down_cb, std::uint8_t up_cb) noexcept
    {
        auto is_low_vgpr = [](std::uint8_t cb) noexcept {
            return cb == 0u || cb == 4u || cb == 5u || cb == 6u || cb == 7u ||
                   cb == 13u || cb == 14u || cb == 15u || cb == 16u || cb == 19u ||
                   cb == 25u || cb == 26u;
        };
        return (gate_cb == up_cb) && is_low_vgpr(gate_cb) && is_low_vgpr(down_cb);
    }

    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB>
    inline constexpr unsigned kM1BlockThreads =
        kM1UseWideBlock512(GateCB, DownCB, UpCB) ? 512u : 256u;

    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB>
    struct alignas(64) M1SharedLds
    {
        static constexpr unsigned kBlockThreads = kM1BlockThreads<GateCB, DownCB, UpCB>;
        static constexpr unsigned kSubwarps = kBlockThreads >> 5u;
        static constexpr unsigned kDnTileCols = (kBlockThreads == 512u) ? 128u : 64u;
        MappedFollowerScratchHeader header; // 256 B
        union alignas(16)
        {
            Phase0BurstLds burst;                  // 512 B
            alignas(16) float fbuf[kSubwarps][32]; // 1,024 B (256t) or 2,048 B (512t)
            struct
            {
                alignas(16) int4 h_q8[kM1CachedHBlocks][2]; // 3,072 B (H <= 3072 100% LDS-resident!)
                alignas(16) float2 h_meta[kM1CachedHBlocks]; // 768 B (scale, sum_f32)
                alignas(16) float part[2][16][32];           // 4,096 B (Gate & Up exact 16-part x 32-col fold)
                M1GuLutStorage<GateCB, UpCB> lut;
            } p1;
            struct
            {
                alignas(16) int4 f_q8[kM1CachedFBlocks][2]; // 2,048 B (F <= 2048 100% LDS-resident!)
                alignas(16) float2 f_meta[kM1CachedFBlocks]; // 512 B (scale, sum_f32)
                alignas(16) float part[16][kDnTileCols];     // 4,096 B (64c) or 8,192 B (128c)
                M1DnLutStorage<DownCB> lut;
            } p2;
            struct
            {
                alignas(16) FastQ8Block48 slow_q8[kM1CachedHBlocks]; // 4,608 B
                union alignas(16)
                {
                    alignas(16) float gu[2][16][32]; // 4,096 B (32-col Gate/Up)
                    alignas(16) float dn[16][64];    // 4,096 B (64-col Down)
                } part;
            } slow;
        } u;
    };

    // =========================================================================
    // M=1 exact 0-ULP subwarp Q8 quantize, branchless SwiGLU, and single-row dot
    // =========================================================================
    template <int Offset>
    __device__ __forceinline__ float m1XorF32(float v) noexcept { return __shfl_xor(v, Offset, 32); }

    template <int Offset>
    __device__ __forceinline__ std::int32_t m1XorI32(std::int32_t v) noexcept { return __shfl_xor(v, Offset, 32); }

    __device__ __forceinline__ void m1Quantize32ToSoA(
        float val,
        unsigned l32,
        std::int8_t *__restrict__ dst_q8,
        float *__restrict__ dst_sc,
        std::int32_t *__restrict__ dst_sm) noexcept
    {
        float amax = device_q8_activation_contract::maximumAbsoluteValue(val, 0.0f);
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<16>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<8>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<4>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<2>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<1>(amax));
        const float sc = device_q8_activation_contract::scale(amax);
        const float inv_s = device_fp32_contract::reciprocalPositive(sc);
        const std::int32_t q = device_q8_activation_contract::quantizePreparedInverse(val, inv_s);
        std::int32_t s = q;
        s += m1XorI32<16>(s); s += m1XorI32<8>(s); s += m1XorI32<4>(s);
        s += m1XorI32<2>(s);  s += m1XorI32<1>(s);
        const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
        const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
        const std::uint32_t b1 = static_cast<std::uint32_t>(m1XorI32<1>(qi));
        const std::uint32_t b2 = static_cast<std::uint32_t>(m1XorI32<2>(qi));
        const std::uint32_t b3 = static_cast<std::uint32_t>(m1XorI32<3>(qi));
        if ((l32 & 3u) == 0u)
        {
            *reinterpret_cast<std::uint32_t *>(dst_q8 + l32) =
                b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (l32 == 0u)
        {
            *dst_sc = sc;
            *dst_sm = s;
        }
    }

    __device__ __forceinline__ void m1Quantize32ToLds(
        float val,
        unsigned l32,
        int4 *dst_q8_pair,
        float2 *dst_meta) noexcept
    {
        float amax = device_q8_activation_contract::maximumAbsoluteValue(val, 0.0f);
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<16>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<8>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<4>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<2>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<1>(amax));
        const float sc = device_q8_activation_contract::scale(amax);
        const float inv_s = device_fp32_contract::reciprocalPositive(sc);
        const std::int32_t q = device_q8_activation_contract::quantizePreparedInverse(val, inv_s);
        std::int32_t s = q;
        s += m1XorI32<16>(s); s += m1XorI32<8>(s); s += m1XorI32<4>(s);
        s += m1XorI32<2>(s);  s += m1XorI32<1>(s);
        const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
        const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
        const std::uint32_t b1 = static_cast<std::uint32_t>(m1XorI32<1>(qi));
        const std::uint32_t b2 = static_cast<std::uint32_t>(m1XorI32<2>(qi));
        const std::uint32_t b3 = static_cast<std::uint32_t>(m1XorI32<3>(qi));
        if ((l32 & 3u) == 0u)
        {
            reinterpret_cast<std::uint32_t *>(dst_q8_pair)[l32 >> 2u] =
                b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (l32 == 0u)
            *dst_meta = make_float2(sc, static_cast<float>(s));
    }

    __device__ __forceinline__ float m1BranchlessSwiGLU(float g, float u) noexcept
    {
        const float x = -fabsf(g);
        const float xc = fmaxf(x, -87.0f);
        const float scaled = device_fp32_contract::multiply(xc, 0x1.715476p+0f);
        const int exponent = static_cast<int>(device_fp32_contract::add(scaled, scaled >= 0.0f ? 0.5f : -0.5f));
        const float exp_f = static_cast<float>(exponent);
        float rem = device_fp32_contract::fusedMultiplyAdd(-exp_f, 0x1.62e400p-1f, xc);
        rem = device_fp32_contract::fusedMultiplyAdd(-exp_f, 0x1.7f7d1cp-20f, rem);
        float poly = 0x1.a01a02p-16f;
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 0x1.a01a02p-13f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 0x1.6c16c2p-10f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 0x1.111112p-7f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 0x1.555556p-5f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 0x1.555556p-3f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 0x1.000000p-1f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 1.0f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 1.0f);
        const std::uint32_t exp_bits = static_cast<std::uint32_t>(exponent + 127) << 23u;
        float e = device_fp32_contract::multiply(poly, device_fp32_contract::floatFromBits(exp_bits));
        e = (x <= -87.0f) ? 0.0f : ((x >= 0.0f) ? 1.0f : e);
        e = (x != x) ? x : e;
        const float inv_d = device_fp32_contract::reciprocalOneToTwo(device_fp32_contract::add(1.0f, e));
        const float sigmoid = (g >= 0.0f) ? inv_d : device_fp32_contract::multiply(e, inv_d);
        return device_fp32_contract::multiply(device_fp32_contract::multiply(g, sigmoid), u);
    }

    template <int CB>
    __device__ __forceinline__ float m1DotBlockExact(
        const int4 &a0,
        const int4 &a1,
        const float2 &meta,
        const std::int32_t w[8],
        float wf_sc,
        float wf_mn) noexcept
    {
        if constexpr (kFastIsDualSym<CB>)
        {
            std::int32_t d = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
            d = rocm_integer_contract::signedDot4(a0.y, w[1], d);
            d = rocm_integer_contract::signedDot4(a0.z, w[2], d);
            d = rocm_integer_contract::signedDot4(a0.w, w[3], d);
            std::int32_t h = rocm_integer_contract::signedDot4(a1.x, w[4], 0);
            h = rocm_integer_contract::signedDot4(a1.y, w[5], h);
            h = rocm_integer_contract::signedDot4(a1.z, w[6], h);
            h = rocm_integer_contract::signedDot4(a1.w, w[7], h);
            const float p0 = device_fp32_contract::multiply(wf_sc, static_cast<float>(d));
            const float p1 = device_fp32_contract::multiply(wf_mn, static_cast<float>(h));
            return device_fp32_contract::multiply(meta.x, device_fp32_contract::add(p0, p1));
        }
        else if constexpr (kFastIsAsym<CB>)
        {
            std::int32_t d = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
            d = rocm_integer_contract::signedDot4(a0.y, w[1], d);
            d = rocm_integer_contract::signedDot4(a0.z, w[2], d);
            d = rocm_integer_contract::signedDot4(a0.w, w[3], d);
            d = rocm_integer_contract::signedDot4(a1.x, w[4], d);
            d = rocm_integer_contract::signedDot4(a1.y, w[5], d);
            d = rocm_integer_contract::signedDot4(a1.z, w[6], d);
            d = rocm_integer_contract::signedDot4(a1.w, w[7], d);
            const float c0 = device_fp32_contract::multiply(
                device_fp32_contract::multiply(meta.x, wf_sc), static_cast<float>(d));
            const float c1 = device_fp32_contract::multiply(
                device_fp32_contract::multiply(meta.x, wf_mn), meta.y);
            return device_fp32_contract::add(c0, c1);
        }
        else
        {
            std::int32_t d = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
            d = rocm_integer_contract::signedDot4(a0.y, w[1], d);
            d = rocm_integer_contract::signedDot4(a0.z, w[2], d);
            d = rocm_integer_contract::signedDot4(a0.w, w[3], d);
            d = rocm_integer_contract::signedDot4(a1.x, w[4], d);
            d = rocm_integer_contract::signedDot4(a1.y, w[5], d);
            d = rocm_integer_contract::signedDot4(a1.z, w[6], d);
            d = rocm_integer_contract::signedDot4(a1.w, w[7], d);
            return device_fp32_contract::multiply(
                device_fp32_contract::multiply(meta.x, wf_sc), static_cast<float>(d));
        }
    }

    /** @brief Stream K-partitions `[p_beg, p_end)` for 1 column (`M=1`) with 2-in-flight SLC + hoisted superblock. */
    template <int CB, int LayMode, unsigned MaxCachedBlocks, unsigned ColStride>
    __device__ __forceinline__ void m1StreamPartitionsFast(
        const uint8_t *wp,
        const uint16_t *ws,
        const uint16_t *wm,
        std::uint8_t w_lay,
        std::uint32_t ucol,
        std::uint32_t uN,
        unsigned p_beg,
        unsigned p_end,
        unsigned bpp,
        unsigned bpr,
        const int4 (*lds_q8)[2],
        const float2 *lds_meta,
        const std::int8_t *glb_q8,
        const float *glb_sc,
        const std::int32_t *glb_sm,
        const float *glb_fp32,
        const std::uint32_t *iq3_lds,
        const std::uint64_t *iq2_glb,
        const uint2 *iq2_lds,
        float (*part_out)[ColStride],
        unsigned col_in_tile) noexcept
    {
        if (p_beg >= p_end) return;
        const unsigned b_start = p_beg * bpp;
        const unsigned b_end = min(bpr, p_end * bpp);
        if (b_start >= b_end) return;

        constexpr bool CodedZeroPhase = (LayMode == 1);
        constexpr bool kFixedFlat = (LayMode == 0);
        const std::uint8_t eff_lay = CodedZeroPhase ? static_cast<std::uint8_t>(0x80u)
                                   : (kFixedFlat ? static_cast<std::uint8_t>(0u) : w_lay);
        constexpr bool kUseIq3 = (CB == 11 || CB == 12 || CB == 8);
        constexpr bool kUseIq2 = (CB == 13 || CB == 14 || CB == 15);
#if defined(__GFX9__)
        constexpr bool kUseSlc = true;
#else
        constexpr bool kUseSlc = false;
#endif

        std::uint32_t lin = b_start * uN + ucol;
        FastWeightBlock<CB> wcur{};
        fetchFastWeightBlockPtrsU32<CB, true, false, true, kUseSlc>(wp, ws, wm, eff_lay, lin, b_start, uN, wcur);

        std::uint32_t cached_sb = 0xFFFFFFFFu;
        float pre_d = 0.0f, pre_dmin = 0.0f;
        unsigned cur_p = p_beg;
        unsigned next_p_end = min(b_end, (cur_p + 1u) * bpp);
        float pacc = 0.0f;

        #pragma unroll 1
        for (unsigned b = b_start; b < b_end; ++b)
        {
            if constexpr (CodedZeroPhase)
            {
                const std::uint32_t sb = b >> 3u;
                if (sb != cached_sb)
                {
                    const std::uint32_t sb_word = loadFastSuperblockWord<CB, true>(wm, sb * uN + ucol);
                    pre_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word & 0xFFFFu)));
                    if constexpr (kFastSBHasDmin<CB>)
                        pre_dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word >> 16u)));
                    cached_sb = sb;
                }
            }
            std::int32_t w[8];
            float wf_sc = 0.0f, wf_mn = 0.0f;
            unpackFastWeightBlock<CB, false, CodedZeroPhase, kUseIq3, (!CodedZeroPhase), kUseIq2, CodedZeroPhase>(
                wcur, w, wf_sc, wf_mn, wm, eff_lay, lin, b, uN,
                CodedZeroPhase, 0u, iq3_lds, iq2_glb, iq2_lds, pre_d, pre_dmin);

            // Issue next K-block prefetch BEFORE dot4!
            if (b + 1u < b_end)
            {
                lin += uN;
                fetchFastWeightBlockPtrsU32<CB, true, false, true, kUseSlc>(
                    wp, ws, wm, eff_lay, lin, b + 1u, uN, wcur);
            }

            int4 a0{}, a1{};
            float2 meta{};
            if (__builtin_expect(b < MaxCachedBlocks, 1))
            {
                a0 = lds_q8[b][0];
                a1 = lds_q8[b][1];
                meta = lds_meta[b];
            }
            else
            {
                const uint4 u0 = loadSAddrU4(glb_q8, b * 32u);
                const uint4 u1 = loadSAddrU4(glb_q8, b * 32u + 16u);
                a0 = make_int4(u0.x, u0.y, u0.z, u0.w);
                a1 = make_int4(u1.x, u1.y, u1.z, u1.w);
                meta = make_float2(glb_sc[b], static_cast<float>(glb_sm[b]));
            }
            (void)glb_fp32;
            const float contrib = m1DotBlockExact<CB>(a0, a1, meta, w, wf_sc, wf_mn);
            pacc = device_fp32_contract::add(pacc, contrib);

            if (__builtin_expect(b + 1u == next_p_end, 0))
            {
                part_out[cur_p][col_in_tile] = device_fp32_contract::multiply(pacc, 1.0f);
                pacc = 0.0f;
                ++cur_p;
                next_p_end = min(b_end, (cur_p + 1u) * bpp);
            }
        }
    }

    // =========================================================================
    // M=1 Single-Kernel V3.5 Resident Follower Megakernel (512t / 256t, 0-ULP)
    //   - Phase 0a (Block 0): Acquire + metadata burst + validate + bank
    //   - Phase 0b (5/10 CTAs): 1-burst coalesced PCIe hidden -> L2 SoA Q8
    //   - Phase 1 (All CTAs): 32-col x (8q on 512t / 4q on 256t) Gate+Up -> direct SoA Q8
    //   - Phase 2 (All CTAs): (128-col on 512t / 64-col on 256t) x 4q Down (ZERO quantize!)
    //   - Phase 3 (Block 0): Return descriptor + system release + telemetry
    // =========================================================================
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB = GateCB>
#if defined(__GFX9__)
    __global__ __launch_bounds__(
        (kM1UseWideBlock512(GateCB, DownCB, UpCB) ? 512 : 256),
        (kM1UseWideBlock512(GateCB, DownCB, UpCB) ||
         !kM1FastCB<GateCB> || !kM1FastCB<DownCB> || !kM1FastCB<UpCB>)
            ? 1
            : ((GateCB == 13u || DownCB == 13u || UpCB == 13u || GateCB != UpCB) ? 2 : 3))
#else
    __global__ __launch_bounds__(
        (kM1UseWideBlock512(GateCB, DownCB, UpCB) ? 512 : 256),
        (kM1UseWideBlock512(GateCB, DownCB, UpCB) ||
         !kM1FastCB<GateCB> || !kM1FastCB<DownCB> || !kM1FastCB<UpCB>) ? 1 : 2)
#endif
    void fastMappedFollowerMoEKernel(
        MappedFollowerMoEArgs args,
        NativeEmbeddingIQTables iq_tables)
    {
        constexpr unsigned kBlockThreads = kM1BlockThreads<GateCB, DownCB, UpCB>;
        constexpr unsigned kSubwarps = kBlockThreads >> 5u;
        constexpr unsigned kDnTileCols = (kBlockThreads == 512u) ? 128u : 64u;
        __shared__ M1SharedLds<GateCB, DownCB, UpCB> smem;

        {
            FastWeightedGridBarrier entry_grid{LLAMINAR_FOLLOWER_FIELD(barrier_state)};
            entry_grid.validateEntry();
        }

        const unsigned H = static_cast<unsigned>(LLAMINAR_FOLLOWER_FIELD(hidden_columns));
        const unsigned F = static_cast<unsigned>(LLAMINAR_FOLLOWER_FIELD(routed_columns));
        const unsigned top_k = static_cast<unsigned>(LLAMINAR_FOLLOWER_FIELD(top_k));
        const unsigned h_blocks = H >> 5u;
        const unsigned f_blocks = F >> 5u;

        auto *hq8_base = reinterpret_cast<std::uint8_t *>(LLAMINAR_FOLLOWER_FIELD(scratch_hidden_q8));
        auto *hq8 = reinterpret_cast<std::int8_t *>(hq8_base);
        auto *hsc = reinterpret_cast<float *>(hq8_base + H);
        auto *hsm = reinterpret_cast<std::int32_t *>(hq8_base + H + h_blocks * sizeof(float));

        // Direct SoA Q8 layout inside scratch_gate_partials (top_k * F * 4 B >> top_k * F * 1.25 B).
        auto *ab = reinterpret_cast<std::uint8_t *>(LLAMINAR_FOLLOWER_FIELD(scratch_gate_partials));
        const std::size_t a_code_bytes = static_cast<std::size_t>(top_k) * F;
        const std::size_t a_sc_bytes = static_cast<std::size_t>(top_k) * f_blocks * sizeof(float);
        auto *aq8 = reinterpret_cast<std::int8_t *>(ab);
        auto *asc = reinterpret_cast<float *>(ab + a_code_bytes);
        auto *asm_ = reinterpret_cast<std::int32_t *>(ab + a_code_bytes + a_sc_bytes);

        // =====================================================================
        // Phase 0a (Block 0): Acquire + Metadata Burst + Validate + Bank Filter
        // =====================================================================
        if (blockIdx.x == 0u)
        {
            const unsigned tid = threadIdx.x;
            const unsigned sub = tid >> 5u;
            const unsigned l32 = tid & 31u;
            auto *burst = &smem.u.burst;

            if (tid == 0u)
            {
                std::uint64_t observed = 0u;
                while (true)
                {
                    observed = __hip_atomic_load(
                        args.dispatch_launch.acquire.signal,
                        __ATOMIC_RELAXED,
                        __HIP_MEMORY_SCOPE_SYSTEM);
                    if (observed >= args.dispatch_launch.acquire.value)
                        break;
                    __builtin_amdgcn_s_sleep(1u);
                }
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
                burst->dispatch_timeline = observed;
            }
            __syncthreads();

            const auto &pkt = args.dispatch_launch.packet.packet;
            if (sub == 0u)
            {
                if (l32 < Phase0BurstLds::kDescWords)
                {
                    const std::uint32_t bank = moeOverlayActivationBufferIndex(args.dispatch_launch.packet.stage_ordinal);
                    const auto *desc_words = reinterpret_cast<const std::uint64_t *>(
                        &args.dispatch_launch.packet.control->buffers[bank].dispatch_descriptor);
                    burst->desc_words[l32] = moe_activation_packet_device::loadPeerPublished(desc_words + l32);
                }
                else if (l32 >= 16u && l32 < 18u)
                {
                    burst->entry_offsets[l32 - 16u] = moe_activation_packet_device::loadPeerPublished(pkt.entry_offsets + (l32 - 16u));
                }
            }
            __syncthreads();

            constexpr unsigned kLiveRowsWord =
                offsetof(MoEOverlayActivationPayloadDescriptor, live_rows) / sizeof(std::uint64_t);
            constexpr unsigned kLiveEntriesWord =
                offsetof(MoEOverlayActivationPayloadDescriptor, live_entries) / sizeof(std::uint64_t);
            const std::uint64_t peek_live_rows = burst->desc_words[kLiveRowsWord];
            const std::uint64_t peek_live_entries = burst->desc_words[kLiveEntriesWord];

            if (peek_live_rows == 0u)
            {
                if (tid == 0u)
                {
                    followerValidateDispatchFromBurst(args.dispatch_launch.packet, burst);
                    followerPackReturnMetadataGranted(args.return_launch.packet);
                    __threadfence_system();
                    moe_activation_packet_device::storeSystemRelaxed64(args.return_launch.publication);
                    auto *sample = LLAMINAR_FOLLOWER_FIELD(service_telemetry_sample);
                    if (sample && sample->magic != kDeviceMoEOverlayServiceTelemetryMagic)
                    {
                        sample->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                        sample->version = kDeviceMoEOverlayServiceTelemetryVersion;
                    }
                    smem.header.live_entries = 0u;
                    asGlobal(LLAMINAR_FOLLOWER_FIELD(scratch_header))->live_entries = 0u;
                }
            }
            else if (sub == 0u)
            {
                const unsigned entry_cap = min(16u, static_cast<unsigned>(pkt.entry_capacity));
                const unsigned live_cap = min(entry_cap, static_cast<unsigned>(peek_live_entries));
                if (l32 == 0u)
                    burst->row_id0 = moe_activation_packet_device::loadPeerPublished(pkt.row_ids);
                if (l32 < live_cap)
                {
                    burst->expert_ids[l32] = moe_activation_packet_device::loadPeerPublished(pkt.expert_ids + l32);
                    burst->original_slots[l32] = moe_activation_packet_device::loadPeerPublished(pkt.original_route_slots + l32);
                }
                else if (l32 >= 16u && (l32 - 16u) < live_cap)
                {
                    const unsigned idx = l32 - 16u;
                    burst->route_weights[idx] = moe_activation_packet_device::loadPeerPublished(pkt.route_weights + idx);
                    burst->compact_slots[idx] = moe_activation_packet_device::loadPeerPublished(pkt.compact_route_slots + idx);
                }
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#endif
                if (l32 == 0u)
                {
                    followerValidateDispatchFromBurst(args.dispatch_launch.packet, burst);
                    const auto *grant = args.dispatch_launch.packet.grant;
                    const bool valid_active =
                        grant->state == static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active) &&
                        grant->code == static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success) &&
                        grant->live_rows == 1u &&
                        grant->live_entries > 0u;
                    if (!valid_active)
                    {
                        followerPackReturnMetadataGranted(args.return_launch.packet);
                        __threadfence_system();
                        moe_activation_packet_device::storeSystemRelaxed64(args.return_launch.publication);
                        auto *sample = LLAMINAR_FOLLOWER_FIELD(service_telemetry_sample);
                        if (sample && sample->magic != kDeviceMoEOverlayServiceTelemetryMagic)
                        {
                            sample->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                            sample->version = kDeviceMoEOverlayServiceTelemetryVersion;
                        }
                        smem.header.live_entries = 0u;
                        asGlobal(LLAMINAR_FOLLOWER_FIELD(scratch_header))->live_entries = 0u;
                    }
                    else
                    {
                        auto *sample = LLAMINAR_FOLLOWER_FIELD(service_telemetry_sample);
                        if (sample)
                        {
                            sample->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                            sample->version = kDeviceMoEOverlayServiceTelemetryVersion;
                            sample->begin_tick = static_cast<std::uint64_t>(wall_clock64());
                            sample->armed = 1u;
                        }
                        const unsigned le = static_cast<unsigned>(grant->live_entries);
                        smem.header.live_entries = le;
                        #pragma unroll 1
                        for (unsigned e = 0u; e < le; ++e)
                        {
                            smem.header.experts[e] = burst->expert_ids[e];
                            smem.header.weights[e] = burst->route_weights[e];
                            smem.header.original_slots[e] = burst->original_slots[e];
                        }
                        followerAcquireBankAndFilterRoutes(
                            &smem.header,
                            reinterpret_cast<DeviceMoELayerRuntimeView *>(LLAMINAR_FOLLOWER_FIELD(runtime)),
                            static_cast<unsigned>(LLAMINAR_FOLLOWER_FIELD(experts)),
                            LLAMINAR_FOLLOWER_FIELD(observe_histogram) != 0u);
                    }
                }
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                constexpr unsigned hdr_int4s = sizeof(MappedFollowerScratchHeader) >> 4u;
                if (l32 < hdr_int4s)
                {
                    auto *dst_hdr = reinterpret_cast<GlobalPtr<RawInt4>>(asGlobal(LLAMINAR_FOLLOWER_FIELD(scratch_header)));
                    const auto *src_hdr = reinterpret_cast<const RawInt4 *>(&smem.header);
                    dst_hdr[l32] = src_hdr[l32];
                }
            }
            __syncthreads();
        }

        // Barrier 0: Block 0 published header (or empty return!).
        FastWeightedGridBarrier{LLAMINAR_FOLLOWER_FIELD(barrier_state)}.sync<0>();

        const unsigned live_entries = __builtin_amdgcn_readfirstlane(
            globalWeight<std::uint32_t>(&LLAMINAR_FOLLOWER_FIELD(scratch_header)->live_entries));
        if (live_entries == 0u)
            return;

        // =====================================================================
        // Phase 0b: Multi-CTA 1-Burst Coalesced PCIe Hidden -> L2 SoA Q8 + Header Pull
        // =====================================================================
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned sub = tid >> 5u;
            const unsigned l32 = tid & 31u;

            if (bid != 0u)
            {
                constexpr unsigned hdr_int4s = sizeof(MappedFollowerScratchHeader) >> 4u;
                if (tid < hdr_int4s)
                {
                    const auto *src_hdr = reinterpret_cast<const RawInt4 *>(LLAMINAR_FOLLOWER_FIELD(scratch_header));
                    reinterpret_cast<RawInt4 *>(&smem.header)[tid] = src_hdr[tid];
                }
            }

            const unsigned ctas_needed = (h_blocks + kSubwarps - 1u) / kSubwarps;
            const float *src_hidden = args.dispatch_launch.packet.packet.hidden_rows_fp32;
            const bool f4_ok = ((reinterpret_cast<std::uintptr_t>(src_hidden) & 15u) == 0u) && ((H & 3u) == 0u);
            for (unsigned cb = bid; cb < ctas_needed; cb += gdim)
            {
                const unsigned b0 = cb * kSubwarps;
                const unsigned nb = min(kSubwarps, h_blocks - b0);
                if (f4_ok)
                {
                    const auto *s4 = reinterpret_cast<const float4 *>(src_hidden);
                    auto *l4 = reinterpret_cast<float4 *>(smem.u.fbuf[0]);
                    if (tid < nb * 8u)
                        l4[tid] = moe_activation_packet_device::loadPeerPublishedFloat4(s4 + b0 * 8u + tid);
                    __syncthreads();
                    if (sub < nb)
                        m1Quantize32ToSoA(smem.u.fbuf[sub][l32], l32, hq8 + (b0 + sub) * 32u, hsc + (b0 + sub), hsm + (b0 + sub));
                    if (cb + gdim < ctas_needed)
                        __syncthreads();
                }
                else if (sub < nb)
                {
                    const unsigned gb = b0 + sub;
                    m1Quantize32ToSoA(
                        moe_activation_packet_device::loadPeerPublished(src_hidden + gb * 32u + l32),
                        l32, hq8 + gb * 32u, hsc + gb, hsm + gb);
                }
            }
            if (bid != 0u)
                __syncthreads();
        }

        // Barrier 1: All hidden SoA Q8 visible in L2.
        FastWeightedGridBarrier{LLAMINAR_FOLLOWER_FIELD(barrier_state)}.sync<1>();

        // =====================================================================
        // Phase 1 (All CTAs): 32-col x (8q / 4q) Gate+Up+SwiGLU -> Direct SoA Q8!
        // =====================================================================
        {
            const int tid = freshTid();
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned tiles_f32 = (F + 31u) >> 5u;
            const unsigned total_claims = live_entries * tiles_f32;
            const DeviceMoEExpertDescriptorView *experts_table = readfirstlanePtr(smem.header.experts_table);
            const unsigned expert_count = __builtin_amdgcn_readfirstlane(smem.header.expert_count);

            if constexpr (kM1FastCB<GateCB> && kM1FastCB<UpCB>)
            {
                const unsigned cached_hb = min(h_blocks, kM1CachedHBlocks);
                if (static_cast<unsigned>(tid) < cached_hb)
                {
                    const uint4 u0 = loadSAddrU4(hq8, static_cast<unsigned>(tid) * 32u);
                    const uint4 u1 = loadSAddrU4(hq8, static_cast<unsigned>(tid) * 32u + 16u);
                    smem.u.p1.h_q8[tid][0] = make_int4(u0.x, u0.y, u0.z, u0.w);
                    smem.u.p1.h_q8[tid][1] = make_int4(u1.x, u1.y, u1.z, u1.w);
                    smem.u.p1.h_meta[tid] = make_float2(hsc[tid], static_cast<float>(hsm[tid]));
                }

                constexpr bool kGateIq2Lds = (GateCB == 13u || GateCB == 14u || GateCB == 15u);
                constexpr bool kGateIq3OrQ6Lds = (GateCB == 11u || GateCB == 12u || GateCB == 8u);
                constexpr bool kUpIq2xxsLds = (GateCB != UpCB && UpCB == 15u);
                if constexpr (GateCB == 13u)
                {
                    const auto *src = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2s));
                    for (unsigned i = static_cast<unsigned>(tid); i < 1024u; i += kBlockThreads)
                        smem.u.p1.lut.iq2[i] = src[i];
                }
                else if constexpr (GateCB == 14u)
                {
                    const auto *src = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xs));
                    for (unsigned i = static_cast<unsigned>(tid); i < 512u; i += kBlockThreads)
                        smem.u.p1.lut.iq2[i] = src[i];
                }
                else if constexpr (GateCB == 15u)
                {
                    const auto *src = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xxs));
                    if (static_cast<unsigned>(tid) < 256u)
                        smem.u.p1.lut.iq2[tid] = src[tid];
                }
                else if constexpr (GateCB == 12u)
                {
                    const auto *src = readfirstlanePtr(iq_tables.iq3xxs);
                    if (static_cast<unsigned>(tid) < 256u)
                        smem.u.p1.lut.iq3[tid] = src[tid];
                }
                else if constexpr (GateCB == 11u)
                {
                    const auto *src = readfirstlanePtr(iq_tables.iq3s);
                    for (unsigned i = static_cast<unsigned>(tid); i < 512u; i += kBlockThreads)
                        smem.u.p1.lut.iq3[i] = src[i];
                }
                else if constexpr (GateCB == 8u)
                {
                    if (static_cast<unsigned>(tid) < 256u)
                    {
                        const std::uint32_t gt = static_cast<std::uint32_t>(tid);
                        const std::uint32_t b0 = ((gt & 0x03u) << 4u) - 0x20u;
                        const std::uint32_t b1 = ((gt & 0x0Cu) << 2u) - 0x20u;
                        const std::uint32_t b2 = ((gt & 0x30u)      ) - 0x20u;
                        const std::uint32_t b3 = ((gt & 0xC0u) >> 2u) - 0x20u;
                        smem.u.p1.lut.iq3[gt] =
                            (b0 & 0xFFu) | ((b1 & 0xFFu) << 8u) | ((b2 & 0xFFu) << 16u) | ((b3 & 0xFFu) << 24u);
                    }
                }
                if constexpr (kUpIq2xxsLds)
                {
                    const auto *src = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xxs));
                    if (static_cast<unsigned>(tid) < 256u)
                        smem.u.p1.lut.up_iq2xxs[tid] = src[tid];
                }
                __syncthreads();

                const std::uint32_t *gate_iq3_lds = nullptr;
                const uint2 *gate_iq2_lds = nullptr;
                if constexpr (kGateIq3OrQ6Lds) gate_iq3_lds = smem.u.p1.lut.iq3;
                if constexpr (kGateIq2Lds)     gate_iq2_lds = smem.u.p1.lut.iq2;
                const std::uint64_t *gate_iq2_glb =
                    (GateCB == 16u) ? readfirstlanePtr(iq_tables.iq1s)
                    : (GateCB == 13u) ? readfirstlanePtr(iq_tables.iq2s)
                    : (GateCB == 14u) ? readfirstlanePtr(iq_tables.iq2xs)
                    : (GateCB == 15u) ? readfirstlanePtr(iq_tables.iq2xxs)
                    : nullptr;

                constexpr unsigned kSplits = (kBlockThreads == 512u) ? 8u : 4u;
                constexpr unsigned kSplitShift = (kBlockThreads == 512u) ? 3u : 2u;
                const unsigned is_up = static_cast<unsigned>(tid) >> ((kBlockThreads == 512u) ? 8u : 7u);
                const unsigned q = (static_cast<unsigned>(tid) >> 5u) & (kSplits - 1u);
                const unsigned col32 = static_cast<unsigned>(tid & 31);
                const unsigned k_parts = min(h_blocks, static_cast<unsigned>(MoEProjectionNumericalContract::ordered_k_partitions));
                const unsigned bpp = k_parts > 0u ? ((h_blocks + k_parts - 1u) / k_parts) : 1u;
                const unsigned active_parts = (bpp > 0u) ? min(k_parts, (h_blocks + bpp - 1u) / bpp) : 0u;
                const unsigned p_beg = (q * active_parts) >> kSplitShift;
                const unsigned p_end = ((q + 1u) * active_parts) >> kSplitShift;

                #pragma unroll 1
                for (unsigned wi = bid; wi < total_claims; wi += gdim)
                {
                    const unsigned k = (tiles_f32 == 20u && wi < 16384u) ? ((wi * 3277u) >> 16u) : (wi / tiles_f32);
                    const unsigned tile32 = wi - k * tiles_f32;
                    const int expert = smem.header.experts[k];
                    const unsigned col = tile32 * 32u + col32;
                    const bool col_ok = (col < F);
                    if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                    {
                        if (tid < 32 && col_ok)
                        {
                            const std::size_t blk = static_cast<std::size_t>(k) * f_blocks + tile32;
                            m1Quantize32ToSoA(0.0f, col32, aq8 + std::size_t(k) * F + tile32 * 32u, asc + blk, asm_ + blk);
                        }
                        continue;
                    }

                    const DeviceNativeQuantisedMatrixDesc wdesc =
                        (is_up == 0u) ? experts_table[expert].gate : experts_table[expert].up;
                    const uint8_t *wp = readfirstlanePtr(wdesc.payload);
                    const uint16_t *ws = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.scales));
                    const uint16_t *wm = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.mins));
                    const std::uint8_t w_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(wdesc.metadata_layout));

                    if (col_ok)
                    {
                        auto dispatchRole = [&]<int CB>(
                            const std::uint32_t *iq3_l, const std::uint64_t *iq2_g, const uint2 *iq2_l) __attribute__((always_inline)) {
                            if constexpr (kFastIsSBCodedCapable<CB>)
                            {
                                if (__builtin_expect(w_lay == 0x80u, 1))
                                    m1StreamPartitionsFast<CB, 1, kM1CachedHBlocks, 32u>(
                                        wp, ws, wm, w_lay, col, F, p_beg, p_end, bpp, h_blocks,
                                        smem.u.p1.h_q8, smem.u.p1.h_meta, hq8, hsc, hsm, nullptr,
                                        iq3_l, iq2_g, iq2_l, smem.u.p1.part[is_up], col32);
                                else if constexpr (CB == 5 || CB == 7)
                                {
                                    if (__builtin_expect(w_lay == 0u, 1))
                                        m1StreamPartitionsFast<CB, 0, kM1CachedHBlocks, 32u>(
                                            wp, ws, wm, w_lay, col, F, p_beg, p_end, bpp, h_blocks,
                                            smem.u.p1.h_q8, smem.u.p1.h_meta, hq8, hsc, hsm, nullptr,
                                            iq3_l, iq2_g, iq2_l, smem.u.p1.part[is_up], col32);
                                    else
                                        m1StreamPartitionsFast<CB, 2, kM1CachedHBlocks, 32u>(
                                            wp, ws, wm, w_lay, col, F, p_beg, p_end, bpp, h_blocks,
                                            smem.u.p1.h_q8, smem.u.p1.h_meta, hq8, hsc, hsm, nullptr,
                                            iq3_l, iq2_g, iq2_l, smem.u.p1.part[is_up], col32);
                                }
                                else
                                    m1StreamPartitionsFast<CB, 2, kM1CachedHBlocks, 32u>(
                                        wp, ws, wm, w_lay, col, F, p_beg, p_end, bpp, h_blocks,
                                        smem.u.p1.h_q8, smem.u.p1.h_meta, hq8, hsc, hsm, nullptr,
                                        iq3_l, iq2_g, iq2_l, smem.u.p1.part[is_up], col32);
                            }
                            else
                            {
                                m1StreamPartitionsFast<CB, 0, kM1CachedHBlocks, 32u>(
                                    wp, ws, wm, w_lay, col, F, p_beg, p_end, bpp, h_blocks,
                                    smem.u.p1.h_q8, smem.u.p1.h_meta, hq8, hsc, hsm, nullptr,
                                    iq3_l, iq2_g, iq2_l, smem.u.p1.part[is_up], col32);
                            }
                        };
                        if constexpr (GateCB == UpCB)
                        {
                            dispatchRole.template operator()<GateCB>(gate_iq3_lds, gate_iq2_glb, gate_iq2_lds);
                        }
                        else if (is_up == 0u)
                        {
                            dispatchRole.template operator()<GateCB>(gate_iq3_lds, gate_iq2_glb, gate_iq2_lds);
                        }
                        else
                        {
                            const uint2 *up_iq2_lds = nullptr;
                            if constexpr (kUpIq2xxsLds) up_iq2_lds = smem.u.p1.lut.up_iq2xxs;
                            const std::uint64_t *up_iq2_glb =
                                (UpCB == 15u) ? readfirstlanePtr(iq_tables.iq2xxs)
                                : (UpCB == 13u) ? readfirstlanePtr(iq_tables.iq2s)
                                : (UpCB == 14u) ? readfirstlanePtr(iq_tables.iq2xs)
                                : (UpCB == 16u) ? readfirstlanePtr(iq_tables.iq1s)
                                : nullptr;
                            dispatchRole.template operator()<UpCB>(nullptr, up_iq2_glb, up_iq2_lds);
                        }
                    }
                    __syncthreads();

                    if (tid < 32 && col_ok)
                    {
                        float gv = 0.0f, uv = 0.0f;
                        #pragma unroll 1
                        for (unsigned p = 0u; p < active_parts; ++p)
                        {
                            const float gp = smem.u.p1.part[0][p][col32];
                            const float up = smem.u.p1.part[1][p][col32];
                            gv = (k_parts == 1u) ? gp : device_fp32_contract::add(gv, gp);
                            uv = (k_parts == 1u) ? up : device_fp32_contract::add(uv, up);
                        }
                        if (k_parts > 1u && active_parts < k_parts)
                        {
                            gv = device_fp32_contract::add(gv, 0.0f);
                            uv = device_fp32_contract::add(uv, 0.0f);
                        }
                        const float sw = m1BranchlessSwiGLU(gv, uv);
                        const std::size_t blk = static_cast<std::size_t>(k) * f_blocks + tile32;
                        m1Quantize32ToSoA(sw, col32, aq8 + std::size_t(k) * F + tile32 * 32u, asc + blk, asm_ + blk);
                    }
                    if (wi + gdim < total_claims)
                        __syncthreads();
                }
            }
            else
            {
                // Slow / Compat all-19-codebook path (Q2_K(10), IQ1_M(17), Compat(255), 256t -> 32c x 4q -> direct SoA Q8!)
                rocm_q8_residual::NativeDecoder decoder(iq_tables);
                const unsigned cached_hb = min(h_blocks, kM1CachedHBlocks);
                if (static_cast<unsigned>(tid) < cached_hb)
                {
                    const uint4 u0 = loadSAddrU4(hq8, static_cast<unsigned>(tid) * 32u);
                    const uint4 u1 = loadSAddrU4(hq8, static_cast<unsigned>(tid) * 32u + 16u);
                    auto *dst4 = reinterpret_cast<uint4 *>(smem.u.slow.slow_q8[tid].codes);
                    dst4[0] = u0; dst4[1] = u1;
                    smem.u.slow.slow_q8[tid].scale = hsc[tid];
                    smem.u.slow.slow_q8[tid].sum = hsm[tid];
                }
                __syncthreads();

                const unsigned is_up = static_cast<unsigned>(tid >> 7);
                const unsigned q = static_cast<unsigned>((tid >> 5) & 3);
                const unsigned col32 = static_cast<unsigned>(tid & 31);
                const unsigned k_parts = min(h_blocks, static_cast<unsigned>(MoEProjectionNumericalContract::ordered_k_partitions));
                const unsigned bpp = k_parts > 0u ? ((h_blocks + k_parts - 1u) / k_parts) : 1u;
                const unsigned active_parts = (bpp > 0u) ? min(k_parts, (h_blocks + bpp - 1u) / bpp) : 0u;
                const unsigned p_beg = (q * active_parts) >> 2u;
                const unsigned p_end = ((q + 1u) * active_parts) >> 2u;

                #pragma unroll 1
                for (unsigned wi = bid; wi < total_claims; wi += gdim)
                {
                    const unsigned k = wi / tiles_f32;
                    const unsigned tile32 = wi - k * tiles_f32;
                    const int expert = smem.header.experts[k];
                    const unsigned col = tile32 * 32u + col32;
                    const bool col_ok = (col < F);
                    if (expert < 0 || static_cast<unsigned>(expert) >= expert_count)
                    {
                        if (tid < 32 && col_ok)
                        {
                            const std::size_t blk = static_cast<std::size_t>(k) * f_blocks + tile32;
                            m1Quantize32ToSoA(0.0f, col32, aq8 + std::size_t(k) * F + tile32 * 32u, asc + blk, asm_ + blk);
                        }
                        continue;
                    }
                    const DeviceNativeQuantisedMatrixDesc wdesc =
                        (is_up == 0u) ? experts_table[expert].gate : experts_table[expert].up;
                    if (col_ok)
                    {
                        const auto *pay = wdesc.payload;
                        const auto *sc = static_cast<const std::uint16_t *>(wdesc.scales);
                        const auto *mn = static_cast<const std::uint16_t *>(wdesc.mins);
                        const auto *em = static_cast<const std::uint32_t *>(wdesc.emins);
                        const std::uint8_t lay = wdesc.metadata_layout;
                        for (unsigned p = p_beg; p < p_end; ++p)
                        {
                            const unsigned b0 = p * bpp;
                            const unsigned b1 = min(h_blocks, b0 + bpp);
                            float pacc = 0.0f;
                            for (unsigned b = b0; b < b1; ++b)
                            {
                                if (__builtin_expect(b >= kM1CachedHBlocks, 0))
                                    __builtin_trap();
                                LdsPtr<const FastQ8Block48> qptr = asLds<const FastQ8Block48>(&smem.u.slow.slow_q8[b]);
                                float c = 0.0f;
                                if constexpr (GateCB == kFastDynamicCodebook || UpCB == kFastDynamicCodebook)
                                    c = fastStreamBlockContributionIdxDynamic(wdesc.codebook_id, decoder, pay, sc, mn, em, lay, b, col, F, qptr);
                                else if (is_up == 0u)
                                    c = fastStreamBlockContributionIdx<GateCB>(decoder, pay, sc, mn, em, lay, b, col, F, qptr);
                                else
                                    c = fastStreamBlockContributionIdx<UpCB>(decoder, pay, sc, mn, em, lay, b, col, F, qptr);
                                pacc = rocm_native_quantised_accumulate_rn(pacc, c);
                            }
                            smem.u.slow.part.gu[is_up][p][col32] = device_fp32_contract::multiply(pacc, 1.0f);
                        }
                    }
                    __syncthreads();
                    if (tid < 32 && col_ok)
                    {
                        float gv = 0.0f, uv = 0.0f;
                        for (unsigned p = 0u; p < active_parts; ++p)
                        {
                            gv = (k_parts == 1u) ? smem.u.slow.part.gu[0][p][col32] : device_fp32_contract::add(gv, smem.u.slow.part.gu[0][p][col32]);
                            uv = (k_parts == 1u) ? smem.u.slow.part.gu[1][p][col32] : device_fp32_contract::add(uv, smem.u.slow.part.gu[1][p][col32]);
                        }
                        if (k_parts > 1u && active_parts < k_parts)
                        {
                            gv = device_fp32_contract::add(gv, 0.0f);
                            uv = device_fp32_contract::add(uv, 0.0f);
                        }
                        const float sw = m1BranchlessSwiGLU(gv, uv);
                        const std::size_t blk = static_cast<std::size_t>(k) * f_blocks + tile32;
                        m1Quantize32ToSoA(sw, col32, aq8 + std::size_t(k) * F + tile32 * 32u, asc + blk, asm_ + blk);
                    }
                    if (wi + gdim < total_claims)
                        __syncthreads();
                }
            }
        }

        // Barrier 2: All live_entries SoA SwiGLU activations visible in L2.
        FastWeightedGridBarrier{LLAMINAR_FOLLOWER_FIELD(barrier_state)}.sync<2>();

        // =====================================================================
        // Phase 2 (All CTAs): (128-col on 512t / 64-col on 256t) x 4q Down (ZERO quantize!)
        // =====================================================================
        {
            const int tid = freshTid();
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned q = (kBlockThreads == 512u)
                ? (static_cast<unsigned>(tid >> 7) & 3u)
                : static_cast<unsigned>(tid >> 6);
            const unsigned col_in = static_cast<unsigned>(tid) & (kDnTileCols - 1u);
            const unsigned sub32 = col_in >> 5u;
            const unsigned l32 = col_in & 31u;
            const unsigned tiles_h = (H + kDnTileCols - 1u) / kDnTileCols;
            const unsigned total_claims = live_entries * tiles_h;
            const DeviceMoEExpertDescriptorView *experts_table = readfirstlanePtr(smem.header.experts_table);
            const unsigned expert_count = __builtin_amdgcn_readfirstlane(smem.header.expert_count);
            float *mapped_out = args.return_launch.packet.returned.canonical_route_contributions_fp32;
            const unsigned slot_cap = static_cast<unsigned>(args.return_launch.packet.returned.route_slot_capacity);
            const bool mapped_aligned = ((reinterpret_cast<std::uintptr_t>(mapped_out) & 15u) == 0u) && ((H & 3u) == 0u);
            const unsigned k_parts = min(f_blocks, static_cast<unsigned>(MoEProjectionNumericalContract::ordered_k_partitions));
            const unsigned bpp = k_parts > 0u ? ((f_blocks + k_parts - 1u) / k_parts) : 1u;
            const unsigned active_parts = (bpp > 0u) ? min(k_parts, (f_blocks + bpp - 1u) / bpp) : 0u;
            const unsigned p_beg = (q * active_parts) >> 2u;
            const unsigned p_end = ((q + 1u) * active_parts) >> 2u;

            if constexpr (kM1FastCB<DownCB>)
            {
                constexpr bool kDnIq2Lds = (DownCB == 13u || DownCB == 14u || DownCB == 15u);
                constexpr bool kDnIq3OrQ6Lds = (DownCB == 11u || DownCB == 12u || DownCB == 8u);
                if constexpr (DownCB == 13u)
                {
                    const auto *src = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2s));
                    for (unsigned i = static_cast<unsigned>(tid); i < 1024u; i += kBlockThreads)
                        smem.u.p2.lut.iq2[i] = src[i];
                }
                else if constexpr (DownCB == 14u)
                {
                    const auto *src = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xs));
                    for (unsigned i = static_cast<unsigned>(tid); i < 512u; i += kBlockThreads)
                        smem.u.p2.lut.iq2[i] = src[i];
                }
                else if constexpr (DownCB == 15u)
                {
                    const auto *src = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xxs));
                    if (static_cast<unsigned>(tid) < 256u)
                        smem.u.p2.lut.iq2[tid] = src[tid];
                }
                else if constexpr (DownCB == 12u)
                {
                    const auto *src = readfirstlanePtr(iq_tables.iq3xxs);
                    if (static_cast<unsigned>(tid) < 256u)
                        smem.u.p2.lut.iq3[tid] = src[tid];
                }
                else if constexpr (DownCB == 11u)
                {
                    const auto *src = readfirstlanePtr(iq_tables.iq3s);
                    for (unsigned i = static_cast<unsigned>(tid); i < 512u; i += kBlockThreads)
                        smem.u.p2.lut.iq3[i] = src[i];
                }
                else if constexpr (DownCB == 8u)
                {
                    if (static_cast<unsigned>(tid) < 256u)
                    {
                        const std::uint32_t gt = static_cast<std::uint32_t>(tid);
                        const std::uint32_t b0 = ((gt & 0x03u) << 4u) - 0x20u;
                        const std::uint32_t b1 = ((gt & 0x0Cu) << 2u) - 0x20u;
                        const std::uint32_t b2 = ((gt & 0x30u)      ) - 0x20u;
                        const std::uint32_t b3 = ((gt & 0xC0u) >> 2u) - 0x20u;
                        smem.u.p2.lut.iq3[gt] =
                            (b0 & 0xFFu) | ((b1 & 0xFFu) << 8u) | ((b2 & 0xFFu) << 16u) | ((b3 & 0xFFu) << 24u);
                    }
                }
                if constexpr (kDnIq2Lds || kDnIq3OrQ6Lds)
                    __syncthreads();

                const std::uint32_t *dn_iq3_lds = nullptr;
                const uint2 *dn_iq2_lds = nullptr;
                if constexpr (kDnIq3OrQ6Lds) dn_iq3_lds = smem.u.p2.lut.iq3;
                if constexpr (kDnIq2Lds)     dn_iq2_lds = smem.u.p2.lut.iq2;
                const std::uint64_t *dn_iq2_glb =
                    (DownCB == 16u) ? readfirstlanePtr(iq_tables.iq1s)
                    : (DownCB == 13u) ? readfirstlanePtr(iq_tables.iq2s)
                    : (DownCB == 14u) ? readfirstlanePtr(iq_tables.iq2xs)
                    : (DownCB == 15u) ? readfirstlanePtr(iq_tables.iq2xxs)
                    : nullptr;

                int cached_k = -1;
                #pragma unroll 1
                for (unsigned wi = bid; wi < total_claims; wi += gdim)
                {
                    const unsigned k = (tiles_h == 20u && wi < 16384u) ? ((wi * 3277u) >> 16u)
                                     : (tiles_h == 40u && wi < 4096u)  ? ((wi * 1639u) >> 16u)
                                     : (wi / tiles_h);
                    const unsigned first_c = (wi - k * tiles_h) * kDnTileCols;
                    const unsigned col = first_c + col_in;
                    const bool col_ok = (col < H);
                    const int orig_slot = smem.header.original_slots[k];
                    if (orig_slot < 0 || static_cast<unsigned>(orig_slot) >= slot_cap)
                        continue;

                    const int expert = smem.header.experts[k];
                    const bool valid_exp = (expert >= 0 && static_cast<unsigned>(expert) < expert_count);
                    if (valid_exp && static_cast<int>(k) != cached_k)
                    {
                        const unsigned q_blks = min(f_blocks, kM1CachedFBlocks);
                        if (static_cast<unsigned>(tid) < q_blks)
                        {
                            const std::size_t blk = static_cast<std::size_t>(k) * f_blocks + static_cast<unsigned>(tid);
                            const uint4 u0 = loadSAddrU4(aq8, static_cast<std::uint32_t>(blk * 32u));
                            const uint4 u1 = loadSAddrU4(aq8, static_cast<std::uint32_t>(blk * 32u + 16u));
                            smem.u.p2.f_q8[tid][0] = make_int4(u0.x, u0.y, u0.z, u0.w);
                            smem.u.p2.f_q8[tid][1] = make_int4(u1.x, u1.y, u1.z, u1.w);
                            smem.u.p2.f_meta[tid] = make_float2(asc[blk], static_cast<float>(asm_[blk]));
                        }
                        __syncthreads();
                        cached_k = static_cast<int>(k);
                    }

                    if (valid_exp && col_ok)
                    {
                        const DeviceNativeQuantisedMatrixDesc wdesc = experts_table[expert].down;
                        const uint8_t *wp = readfirstlanePtr(wdesc.payload);
                        const uint16_t *ws = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.scales));
                        const uint16_t *wm = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.mins));
                        const std::uint8_t w_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(wdesc.metadata_layout));
                        const std::int8_t *aq8_k = aq8 + std::size_t(k) * F;
                        const float *asc_k = asc + std::size_t(k) * f_blocks;
                        const std::int32_t *asm_k = asm_ + std::size_t(k) * f_blocks;
                        if constexpr (kFastIsSBCodedCapable<DownCB>)
                        {
                            if (__builtin_expect(w_lay == 0x80u, 1))
                                m1StreamPartitionsFast<DownCB, 1, kM1CachedFBlocks, kDnTileCols>(
                                    wp, ws, wm, w_lay, col, H, p_beg, p_end, bpp, f_blocks,
                                    smem.u.p2.f_q8, smem.u.p2.f_meta, aq8_k, asc_k, asm_k, nullptr,
                                    dn_iq3_lds, dn_iq2_glb, dn_iq2_lds, smem.u.p2.part, col_in);
                            else if constexpr (DownCB == 5 || DownCB == 7)
                            {
                                if (__builtin_expect(w_lay == 0u, 1))
                                    m1StreamPartitionsFast<DownCB, 0, kM1CachedFBlocks, kDnTileCols>(
                                        wp, ws, wm, w_lay, col, H, p_beg, p_end, bpp, f_blocks,
                                        smem.u.p2.f_q8, smem.u.p2.f_meta, aq8_k, asc_k, asm_k, nullptr,
                                        dn_iq3_lds, dn_iq2_glb, dn_iq2_lds, smem.u.p2.part, col_in);
                                else
                                    m1StreamPartitionsFast<DownCB, 2, kM1CachedFBlocks, kDnTileCols>(
                                        wp, ws, wm, w_lay, col, H, p_beg, p_end, bpp, f_blocks,
                                        smem.u.p2.f_q8, smem.u.p2.f_meta, aq8_k, asc_k, asm_k, nullptr,
                                        dn_iq3_lds, dn_iq2_glb, dn_iq2_lds, smem.u.p2.part, col_in);
                            }
                            else
                                m1StreamPartitionsFast<DownCB, 2, kM1CachedFBlocks, kDnTileCols>(
                                    wp, ws, wm, w_lay, col, H, p_beg, p_end, bpp, f_blocks,
                                    smem.u.p2.f_q8, smem.u.p2.f_meta, aq8_k, asc_k, asm_k, nullptr,
                                    dn_iq3_lds, dn_iq2_glb, dn_iq2_lds, smem.u.p2.part, col_in);
                        }
                        else
                        {
                            m1StreamPartitionsFast<DownCB, 0, kM1CachedFBlocks, kDnTileCols>(
                                wp, ws, wm, w_lay, col, H, p_beg, p_end, bpp, f_blocks,
                                smem.u.p2.f_q8, smem.u.p2.f_meta, aq8_k, asc_k, asm_k, nullptr,
                                dn_iq3_lds, dn_iq2_glb, dn_iq2_lds, smem.u.p2.part, col_in);
                        }
                    }
                    __syncthreads();

                    if (q == 0u)
                    {
                        float out_val = 0.0f;
                        if (valid_exp && col_ok)
                        {
                            float raw = 0.0f;
                            #pragma unroll 1
                            for (unsigned p = 0u; p < active_parts; ++p)
                            {
                                const float pv = smem.u.p2.part[p][col_in];
                                raw = (k_parts == 1u) ? pv : device_fp32_contract::add(raw, pv);
                            }
                            if (k_parts > 1u && active_parts < k_parts)
                                raw = device_fp32_contract::add(raw, 0.0f);
                            out_val = rocm_native_quantised_weight_route_rn(smem.header.weights[k], raw);
                        }
                        const unsigned first_sub = first_c + sub32 * 32u;
                        if (mapped_aligned && first_sub + 32u <= H)
                        {
                            smem.u.p2.part[0][col_in] = out_val;
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                            if (l32 < 8u)
                            {
                                const auto *src4 = reinterpret_cast<const RawInt4 *>(smem.u.p2.part[0] + sub32 * 32u);
                                auto *dst4 = reinterpret_cast<RawInt4 *>(
                                    mapped_out + std::size_t(orig_slot) * H + first_sub);
                                __builtin_nontemporal_store(src4[l32], dst4 + l32);
                            }
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                        }
                        else if (col_ok)
                        {
                            __builtin_nontemporal_store(out_val, mapped_out + std::size_t(orig_slot) * H + col);
                        }
                    }
                    if (wi + gdim < total_claims)
                        __syncthreads();
                }
            }
            else
            {
                // Slow / Compat Down path (Q2_K(10), IQ1_M(17), Compat(255), 256t -> 64c x 4q, ZERO quantize!)
                rocm_q8_residual::NativeDecoder decoder(iq_tables);
                int cached_k = -1;
                #pragma unroll 1
                for (unsigned wi = bid; wi < total_claims; wi += gdim)
                {
                    const unsigned k = wi / tiles_h;
                    const unsigned first_c = (wi - k * tiles_h) * kDnTileCols;
                    const unsigned col = first_c + col_in;
                    const bool col_ok = (col < H);
                    const int orig_slot = smem.header.original_slots[k];
                    if (orig_slot < 0 || static_cast<unsigned>(orig_slot) >= slot_cap) continue;
                    const int expert = smem.header.experts[k];
                    const bool valid_exp = (expert >= 0 && static_cast<unsigned>(expert) < expert_count);
                    if (valid_exp && static_cast<int>(k) != cached_k)
                    {
                        const unsigned q_blks = min(f_blocks, kM1CachedHBlocks);
                        if (static_cast<unsigned>(tid) < q_blks)
                        {
                            const std::size_t blk = static_cast<std::size_t>(k) * f_blocks + static_cast<unsigned>(tid);
                            const uint4 u0 = loadSAddrU4(aq8, static_cast<std::uint32_t>(blk * 32u));
                            const uint4 u1 = loadSAddrU4(aq8, static_cast<std::uint32_t>(blk * 32u + 16u));
                            auto *dst4 = reinterpret_cast<uint4 *>(smem.u.slow.slow_q8[tid].codes);
                            dst4[0] = u0; dst4[1] = u1;
                            smem.u.slow.slow_q8[tid].scale = asc[blk];
                            smem.u.slow.slow_q8[tid].sum = asm_[blk];
                        }
                        __syncthreads();
                        cached_k = static_cast<int>(k);
                    }
                    if (valid_exp && col_ok)
                    {
                        const DeviceNativeQuantisedMatrixDesc wdesc = experts_table[expert].down;
                        const auto *pay = wdesc.payload;
                        const auto *sc = static_cast<const std::uint16_t *>(wdesc.scales);
                        const auto *mn = static_cast<const std::uint16_t *>(wdesc.mins);
                        const auto *em = static_cast<const std::uint32_t *>(wdesc.emins);
                        const std::uint8_t lay = wdesc.metadata_layout;
                        for (unsigned p = p_beg; p < p_end; ++p)
                        {
                            const unsigned b0 = p * bpp;
                            const unsigned b1 = min(f_blocks, b0 + bpp);
                            float pacc = 0.0f;
                            for (unsigned b = b0; b < b1; ++b)
                            {
                                if (__builtin_expect(b >= kM1CachedHBlocks, 0))
                                    __builtin_trap();
                                auto qptr = asLds<const FastQ8Block48>(&smem.u.slow.slow_q8[b]);
                                float c = 0.0f;
                                if constexpr (DownCB == kFastDynamicCodebook)
                                    c = fastStreamBlockContributionIdxDynamic(wdesc.codebook_id, decoder, pay, sc, mn, em, lay, b, col, H, qptr);
                                else
                                    c = fastStreamBlockContributionIdx<DownCB>(decoder, pay, sc, mn, em, lay, b, col, H, qptr);
                                pacc = rocm_native_quantised_accumulate_rn(pacc, c);
                            }
                            smem.u.slow.part.dn[p][col_in] = device_fp32_contract::multiply(pacc, 1.0f);
                        }
                    }
                    __syncthreads();
                    if (q == 0u)
                    {
                        float out_val = 0.0f;
                        if (valid_exp && col_ok)
                        {
                            float raw = 0.0f;
                            for (unsigned p = 0u; p < active_parts; ++p)
                                raw = (k_parts == 1u) ? smem.u.slow.part.dn[p][col_in] : device_fp32_contract::add(raw, smem.u.slow.part.dn[p][col_in]);
                            if (k_parts > 1u && active_parts < k_parts)
                                raw = device_fp32_contract::add(raw, 0.0f);
                            out_val = rocm_native_quantised_weight_route_rn(smem.header.weights[k], raw);
                        }
                        const unsigned first_sub = first_c + sub32 * 32u;
                        if (mapped_aligned && first_sub + 32u <= H)
                        {
                            smem.u.slow.part.dn[0][col_in] = out_val;
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                            if (l32 < 8u)
                            {
                                const auto *src4 = reinterpret_cast<const RawInt4 *>(smem.u.slow.part.dn[0] + sub32 * 32u);
                                auto *dst4 = reinterpret_cast<RawInt4 *>(mapped_out + std::size_t(orig_slot) * H + first_sub);
                                __builtin_nontemporal_store(src4[l32], dst4 + l32);
                            }
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                        }
                        else if (col_ok)
                        {
                            __builtin_nontemporal_store(out_val, mapped_out + std::size_t(orig_slot) * H + col);
                        }
                    }
                    if (wi + gdim < total_claims)
                        __syncthreads();
                }
            }
        }

        // Barrier 3: Drain all nontemporal PCIe Down stores before system release fence.
        FastWeightedGridBarrier{LLAMINAR_FOLLOWER_FIELD(barrier_state)}.sync<3>();

        // =====================================================================
        // Phase 3 (Block 0, Thread 0): Release Return Packet + Record Telemetry
        // =====================================================================
        if (blockIdx.x == 0u && threadIdx.x == 0u)
        {
            followerPackReturnMetadataGranted(args.return_launch.packet);
            __threadfence_system();
            moe_activation_packet_device::storeSystemRelaxed64(args.return_launch.publication);

            auto *layer_tel = LLAMINAR_FOLLOWER_FIELD(service_telemetry_layer);
            auto *sample = LLAMINAR_FOLLOWER_FIELD(service_telemetry_sample);
            if (layer_tel && sample &&
                sample->magic == kDeviceMoEOverlayServiceTelemetryMagic &&
                sample->version == kDeviceMoEOverlayServiceTelemetryVersion &&
                sample->armed == 1u)
            {
                sample->armed = 0u;
                std::uint32_t phase = 0u;
                const auto *role_ptr = LLAMINAR_FOLLOWER_FIELD(service_graph_role);
                if (role_ptr)
                {
                    const std::uint32_t hint = static_cast<std::uint32_t>(
                        moeOverlayServicePhaseHintForGraphRole(*role_ptr));
                    if (hint >= 1u && hint <= kDeviceMoEOverlayServicePhaseCount)
                        phase = hint - 1u;
                }
                const std::uint64_t activations = static_cast<std::uint64_t>(smem.header.local_live_count);
                sample->previous_local_activations[phase] += activations;
                const std::uint64_t end_tick = static_cast<std::uint64_t>(wall_clock64());
                const std::uint64_t elapsed_ns = (end_tick > sample->begin_tick)
                    ? followerTicksToNs(end_tick - sample->begin_tick,
                                        LLAMINAR_FOLLOWER_FIELD(wall_clock_ns_per_tick_q32))
                    : 0u;
                if (activations > 0u && elapsed_ns > 0u)
                {
                    auto &cell = layer_tel[phase];
                    const bool d_ok = followerSaturatingAtomicAdd(&cell.total_nanoseconds, elapsed_ns);
                    const bool a_ok = followerSaturatingAtomicAdd(&cell.activation_count, activations);
                    const bool s_ok = followerSaturatingAtomicAdd(&cell.sample_count, 1u);
                    if (!d_ok || !a_ok || !s_ok)
                        atomicExch(&cell.overflowed, 1u);
                }
                else
                {
                    atomicAdd(reinterpret_cast<unsigned long long *>(&layer_tel[phase].dropped_samples), 1ull);
                }
            }
        }
    }

} // namespace llaminar2::rocm::mapped_follower_moe
