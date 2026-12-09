/**
 * @file ROCmMappedFollowerMoEGroupedBody.hip.inc
 * @brief Resident ROCm mapped-overlay follower megakernel body for grouped M=2..16 rows.
 *
 * Included by ROCmMappedFollowerMoEGroupedShard0.hip and ROCmMappedFollowerMoEGroupedShard1.hip.
 * Reuses the exact 0-spill bank-conflict-free AS3 LDS Q8 decoder primitives from
 * ROCmMappedFollowerMoEBody.hip.inc / ROCmFastFullNativeHCFFNBody.hip.inc so every
 * `(row, route)` entry achieves strict 0-ULP bitwise equivalence with M=1 serial execution.
 */
#pragma once

#include "ROCmMappedFollowerMoEGrouped.h"
#include "ROCmMappedFollowerMoEBody.hip.inc"

namespace llaminar2::rocm::mapped_follower_moe_grouped
{
    using namespace llaminar2::rocm::fast_full_hc_ffn;
    using namespace llaminar2::rocm::mapped_follower_moe;

    /** @brief Compact static LDS held by each CTA during grouped follower execution. */
    struct alignas(16) MappedFollowerGroupedStaticLds
    {
        std::uint32_t live_rows;
        std::uint32_t live_entries;
        std::uint32_t local_live_count;
        std::uint32_t expert_count;
        std::uint32_t use_prefill_wire;
        std::uint32_t pad0;
        const native_runtime_abi::DeviceMoEExpertDescriptorView *experts_table;
        const std::uint8_t *local_compute_mask;
        std::int32_t batch_experts[16];
        float batch_weights[16];
        std::int32_t batch_slots[16];
    };
    static_assert(sizeof(MappedFollowerGroupedStaticLds) <= 512u);

    /** @brief Transient Phase-0 LDS staging for multi-row PCIe descriptor + row/entry burst. */
    struct alignas(16) GroupedPhase0BurstLds
    {
        static constexpr unsigned kDescWords = Phase0BurstLds::kDescWords;
        std::uint64_t desc_words[kDescWords];
        std::uint64_t dispatch_timeline;
        std::int32_t row_ids[kMaxMappedFollowerGroupedRows];
        std::int32_t entry_offsets[kMaxMappedFollowerGroupedRows + 1];
        std::int32_t expert_ids[kMaxMappedFollowerGroupedEntries];
        float route_weights[kMaxMappedFollowerGroupedEntries];
        std::int32_t original_slots[kMaxMappedFollowerGroupedEntries];
        std::int32_t compact_slots[kMaxMappedFollowerGroupedEntries];
        moe_activation_packet_device::Q8DispatchWireScratch q8_wire_scratch;
    };

    /** @brief Phase-local kernarg field loader for arg 0 (MappedFollowerMoEGroupedArgs). */
#define LLAMINAR_GFOLLOWER_FIELD(Field) \
    phaseKernargField<MappedFollowerMoEGroupedArgs, decltype(MappedFollowerMoEGroupedArgs::Field), \
        offsetof(MappedFollowerMoEGroupedArgs, Field)>()

    /** @brief Protocol-exact multi-row dispatch validation consuming the parallel LDS PCIe burst. */
    __device__ __forceinline__ void groupedFollowerValidateDispatchFromBurst(
        const MoEOverlayActivationDispatchConsumeLaunch &launch,
        LdsPtr<const GroupedPhase0BurstLds> burst,
        MappedFollowerGroupedHeader *global_hdr) noexcept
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
        std::uint64_t desc_tmp[GroupedPhase0BurstLds::kDescWords];
#pragma unroll
        for (unsigned w = 0u; w < GroupedPhase0BurstLds::kDescWords; ++w)
            desc_tmp[w] = burst->desc_words[w];
        MoEOverlayActivationPayloadDescriptor descriptor{};
        __builtin_memcpy(&descriptor, desc_tmp, sizeof(descriptor));

        bool valid = dispatch_timeline == timeline &&
                     moe_activation_packet_device::validDescriptor(
                         descriptor, *launch.grant, launch.stage_ordinal, launch.model_layer_index, timeline) &&
                     descriptor.live_rows <= static_cast<std::uint64_t>(launch.physical_rows) &&
                     descriptor.live_rows <= launch.packet.row_capacity &&
                     descriptor.live_rows <= static_cast<std::uint64_t>(kMaxMappedFollowerGroupedRows) &&
                     descriptor.live_entries <= launch.packet.entry_capacity &&
                     descriptor.live_entries <= static_cast<std::uint64_t>(kMaxMappedFollowerGroupedEntries) &&
                     descriptor.live_entries <= descriptor.live_rows * static_cast<std::uint64_t>(launch.packet.top_k) &&
                     descriptor.payload_bytes == moeOverlayDispatchPayloadBytes(
                         descriptor.live_rows, descriptor.live_entries,
                         static_cast<std::uint32_t>(launch.packet.d_model));
        std::int32_t prior_row = -1;
        std::int32_t prior_offset = 0;
        if (valid && burst->entry_offsets[0] != 0)
            valid = false;
        if (valid)
        {
            asGlobal(global_hdr)->entry_offsets[0] = 0;
#pragma unroll 1
            for (std::uint64_t row = 0u; row < descriptor.live_rows; ++row)
            {
                const std::int32_t row_id = burst->row_ids[row];
                const std::int32_t begin = burst->entry_offsets[row];
                const std::int32_t end = burst->entry_offsets[row + 1u];
                if (row_id <= prior_row || row_id < 0 || row_id >= launch.physical_rows ||
                    begin != prior_offset || end <= begin || end - begin > launch.packet.top_k ||
                    end > static_cast<std::int32_t>(descriptor.live_entries))
                {
                    valid = false;
                    break;
                }
                asGlobal(global_hdr)->row_ids[row] = row_id;
                asGlobal(global_hdr)->entry_offsets[row + 1u] = end;
                std::int32_t prior_original_slot = row_id * launch.packet.top_k - 1;
#pragma unroll 1
                for (std::int32_t entry = begin; entry < end; ++entry)
                {
                    const std::int32_t original_slot = burst->original_slots[entry];
                    const std::int32_t compact_slot = burst->compact_slots[entry];
                    const std::int32_t expected_compact_slot =
                        static_cast<std::int32_t>(row) * launch.packet.top_k + (entry - begin);
                    const std::int32_t original_row = original_slot >= 0 ? original_slot / launch.packet.top_k : -1;
                    const std::int32_t original_route = original_slot >= 0 ? original_slot % launch.packet.top_k : -1;
                    if (burst->expert_ids[entry] < 0 ||
                        !isfinite(burst->route_weights[entry]) ||
                        original_row != row_id || original_route < 0 || original_route >= launch.packet.top_k ||
                        original_slot <= prior_original_slot || compact_slot != expected_compact_slot)
                    {
                        valid = false;
                        break;
                    }
                    asGlobal(global_hdr)->entry_row[entry] = static_cast<std::int32_t>(row);
                    prior_original_slot = original_slot;
                }
                if (!valid)
                    break;
                prior_row = row_id;
                prior_offset = end;
            }
        }
        if (valid && prior_offset != static_cast<std::int32_t>(descriptor.live_entries))
            valid = false;
        if (!valid)
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::PayloadMismatch,
                launch.stage_ordinal, launch.model_layer_index, dispatch_timeline);
            return;
        }
        *launch.active_row_count_device = static_cast<std::int32_t>(descriptor.live_rows);
        launch.grant->live_rows = static_cast<std::uint32_t>(descriptor.live_rows);
        launch.grant->live_entries = static_cast<std::uint32_t>(descriptor.live_entries);
        launch.grant->single_row_id = descriptor.live_rows == 1u ? burst->row_ids[0] : -1;
        if (descriptor.live_rows > 0u && descriptor.live_entries > 0u)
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

    /** @brief Protocol-exact multi-row return metadata pack supporting both FP32Canonical and FixedPoint32Adaptive16. */
    __device__ __forceinline__ void groupedFollowerPackReturnMetadataGranted(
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
        const bool fixed_point_wire = moe_activation_packet_device::usePrefillFixedPointWire(
            launch.prefill_wire_policy, launch.grant->graph_role);
        const MoEOverlayActivationPayloadDescriptor descriptor{
            .digest = launch.grant->digest,
            .timeline = timeline,
            .placement_epoch = launch.grant->placement_epoch,
            .live_rows = launch.grant->live_rows,
            .live_entries = launch.grant->live_entries,
            .payload_bytes = moeOverlayReturnPayloadBytesWithPolicy(
                launch.grant->live_rows,
                launch.grant->live_entries,
                static_cast<std::uint32_t>(launch.returned.d_model),
                fixed_point_wire),
            .stage_ordinal = launch.stage_ordinal,
            .model_layer_index = launch.model_layer_index,
        };
        control->buffers[bank].return_descriptor = descriptor;
        moe_activation_packet_device::publishSuccess(
            control, launch.grant, endpoint, operation, launch.stage_ordinal, launch.model_layer_index,
            timeline, /*consumed=*/true, /*published=*/true,
            descriptor.payload_bytes, descriptor.live_rows, descriptor.live_entries);
    }

    /** @brief Acquire validated complete-expert execution bank and filter up to 256 grouped entries. */
    __device__ __forceinline__ void groupedFollowerAcquireBankAndFilterRoutes(
        MappedFollowerGroupedHeader *global_hdr,
        DeviceMoELayerRuntimeView *runtime,
        unsigned expected_experts,
        unsigned live_entries,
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
        auto *gh = asGlobal(global_hdr);
        gh->experts_table = experts_table;
        gh->local_compute_mask = local_mask;
        gh->expert_count = bank_experts;

        std::uint32_t local_live = 0u;
#pragma unroll 1
        for (unsigned i = 0u; i < live_entries; ++i)
        {
            const int eid = gh->experts[i];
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
                gh->experts[i] = -1;
            }
        }
        gh->local_live_count = local_live;
    }

    /**
     * @brief One-kernel resident ROCm mapped-overlay follower megakernel for M=2..16 grouped rows.
     *
     * Executes dispatch acquire/validate -> zero-amplification per-row PCIe hidden Q8 ->
     * exact-M1 paired Gate+Up+SwiGLU -> 16-entry tiled exact-M1 Down (direct-to-mapped for
     * FP32Canonical or adaptive fixed-point fold for MainPrefill) -> return metadata &
     * timeline release -> dynamic service telemetry in ONE resident launch.
     */
    template<std::uint8_t GateCB, std::uint8_t DownCB, bool AllowExpanded = false, std::uint8_t UpCB = GateCB>
    __global__ __launch_bounds__(1024, 1) void fastMappedFollowerMoEGroupedKernel(
        MappedFollowerMoEGroupedArgs args,
        unsigned dynamic_bytes,
        NativeEmbeddingIQTables iq_tables)
    {
        __shared__ MappedFollowerGroupedStaticLds scratch;
        extern __shared__ __align__(16) unsigned char dynamic_storage[];

        {
            FastWeightedGridBarrier entry_grid{LLAMINAR_GFOLLOWER_FIELD(barrier_state)};
            entry_grid.validateEntry();
        }

        // =====================================================================
        // Phase 0 (Block 0 only): Acquire + Multi-Row Metadata Burst + Validate + Per-Row Hidden Q8
        // =====================================================================
        if (blockIdx.x == 0u)
        {
            const unsigned tid = threadIdx.x;
            const unsigned wave = waveUniform(tid >> 6);
            const unsigned lane = lane64();
            const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(hidden_columns)));
            const unsigned blocks = H >> 5;
            const unsigned hidden_row_q8_bytes =
                ((blocks * static_cast<unsigned>(sizeof(FastQ8Block48))) + 63u) & ~63u;
            auto q8_lds = asLds<FastQ8Block48>(dynamic_storage);
            auto burst_lds = asLds<GroupedPhase0BurstLds>(dynamic_storage + hidden_row_q8_bytes);

            if (tid == 0u)
            {
                std::uint64_t observed = 0u;
                while (true)
                {
                    observed = __hip_atomic_load(
                        args.dispatch_acquire.signal,
                        __ATOMIC_RELAXED,
                        __HIP_MEMORY_SCOPE_SYSTEM);
                    if (observed >= args.dispatch_acquire.value)
                        break;
                    __builtin_amdgcn_s_sleep(1u);
                }
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
                burst_lds->dispatch_timeline = observed;
            }
            workgroupJoin<WorkgroupJoinMemory::GlobalAndLDS>();

            // Stage 0a: Descriptor + row_ids + entry_offsets (~200 B PCIe burst).
            const auto &pkt = args.dispatch_packet.packet;
            const unsigned phys_rows = waveUniform(
                min(static_cast<unsigned>(kMaxMappedFollowerGroupedRows),
                    static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(physical_rows))));
            const unsigned entry_cap = waveUniform(
                min(static_cast<unsigned>(kMaxMappedFollowerGroupedEntries),
                    static_cast<unsigned>(pkt.entry_capacity)));
            if (wave == 0u)
            {
                if (lane < GroupedPhase0BurstLds::kDescWords)
                {
                    const std::uint32_t bank =
                        waveUniform(moeOverlayActivationBufferIndex(args.dispatch_packet.stage_ordinal));
                    const auto *control = waveUniform(args.dispatch_packet.control);
                    const auto *desc_words =
                        reinterpret_cast<const std::uint64_t *>(&control->buffers[bank].dispatch_descriptor);
                    burst_lds->desc_words[lane] = moe_activation_packet_device::loadPeerPublished(desc_words + lane);
                }
            }
            else if (wave == 1u)
            {
                if (lane <= phys_rows)
                    burst_lds->entry_offsets[lane] = moe_activation_packet_device::loadPeerPublished(pkt.entry_offsets + lane);
            }
            else if (wave == 2u)
            {
                if (lane < phys_rows)
                    burst_lds->row_ids[lane] = moe_activation_packet_device::loadPeerPublished(pkt.row_ids + lane);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            constexpr unsigned kLiveRowsWord =
                offsetof(MoEOverlayActivationPayloadDescriptor, live_rows) / sizeof(std::uint64_t);
            constexpr unsigned kLiveEntriesWord =
                offsetof(MoEOverlayActivationPayloadDescriptor, live_entries) / sizeof(std::uint64_t);
            const std::uint64_t peek_live_rows = burst_lds->desc_words[kLiveRowsWord];
            const std::uint64_t peek_live_entries = burst_lds->desc_words[kLiveEntriesWord];
            const bool has_live = waveUniform(peek_live_rows > 0u && peek_live_entries > 0u);
            if (has_live)
            {
                const unsigned live_cap = waveUniform(min(entry_cap, static_cast<unsigned>(peek_live_entries)));
                // Waves 0..3 fetch all live route metadata (<= 256 entries -> <= 4 iterations/wave).
                if (wave == 0u)
                {
                    for (unsigned idx = lane; idx < live_cap; idx += 64u)
                        burst_lds->expert_ids[idx] = moe_activation_packet_device::loadPeerPublished(pkt.expert_ids + idx);
                }
                else if (wave == 1u)
                {
                    for (unsigned idx = lane; idx < live_cap; idx += 64u)
                        burst_lds->route_weights[idx] = moe_activation_packet_device::loadPeerPublished(pkt.route_weights + idx);
                }
                else if (wave == 2u)
                {
                    for (unsigned idx = lane; idx < live_cap; idx += 64u)
                        burst_lds->original_slots[idx] = moe_activation_packet_device::loadPeerPublished(pkt.original_route_slots + idx);
                }
                else if (wave == 3u)
                {
                    for (unsigned idx = lane; idx < live_cap; idx += 64u)
                        burst_lds->compact_slots[idx] = moe_activation_packet_device::loadPeerPublished(pkt.compact_route_slots + idx);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            if (tid == 0u)
            {
                auto *global_hdr = LLAMINAR_GFOLLOWER_FIELD(scratch_header);
                groupedFollowerValidateDispatchFromBurst(args.dispatch_packet, burst_lds, global_hdr);

                const auto *grant = args.dispatch_packet.grant;
                const bool valid_active =
                    grant->state == static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active) &&
                    grant->code == static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success) &&
                    grant->live_rows > 0u &&
                    grant->live_entries > 0u;

                if (!valid_active)
                {
                    groupedFollowerPackReturnMetadataGranted(args.return_packet);
                    __threadfence_system();
                    moe_activation_packet_device::storeSystemRelaxed64(args.return_publication);
                    auto *sample = LLAMINAR_GFOLLOWER_FIELD(service_telemetry_sample);
                    if (sample && sample->magic != kDeviceMoEOverlayServiceTelemetryMagic)
                    {
                        sample->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                        sample->version = kDeviceMoEOverlayServiceTelemetryVersion;
                    }
                    scratch.live_rows = 0u;
                    scratch.live_entries = 0u;
                    scratch.use_prefill_wire = 0u;
                    asGlobal(global_hdr)->live_rows = 0u;
                    asGlobal(global_hdr)->live_entries = 0u;
                    asGlobal(global_hdr)->use_prefill_wire = 0u;
                }
                else
                {
                    auto *sample = LLAMINAR_GFOLLOWER_FIELD(service_telemetry_sample);
                    if (sample)
                    {
                        sample->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                        sample->version = kDeviceMoEOverlayServiceTelemetryVersion;
                        sample->begin_tick = static_cast<std::uint64_t>(wall_clock64());
                        sample->armed = 1u;
                    }
                    const unsigned lr = static_cast<unsigned>(grant->live_rows);
                    const unsigned le = static_cast<unsigned>(grant->live_entries);
                    const std::uint32_t use_wire = moe_activation_packet_device::usePrefillFixedPointWire(
                        args.dispatch_packet.prefill_wire_policy, grant->graph_role) ? 1u : 0u;
                    auto *gh = asGlobal(global_hdr);
                    gh->live_rows = lr;
                    gh->live_entries = le;
                    gh->use_prefill_wire = use_wire;
#pragma unroll 1
                    for (unsigned e = 0u; e < le; ++e)
                    {
                        gh->experts[e] = burst_lds->expert_ids[e];
                        gh->weights[e] = burst_lds->route_weights[e];
                        gh->original_slots[e] = burst_lds->original_slots[e];
                    }
                    groupedFollowerAcquireBankAndFilterRoutes(
                        global_hdr,
                        reinterpret_cast<DeviceMoELayerRuntimeView *>(LLAMINAR_GFOLLOWER_FIELD(runtime)),
                        static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(experts)),
                        le,
                        LLAMINAR_GFOLLOWER_FIELD(observe_histogram) != 0u);
                    scratch.live_rows = lr;
                    scratch.live_entries = le;
                    scratch.local_live_count = gh->local_live_count;
                    scratch.expert_count = gh->expert_count;
                    scratch.use_prefill_wire = use_wire;
                    scratch.experts_table = gh->experts_table;
                    scratch.local_compute_mask = gh->local_compute_mask;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            // Read & quantize each active hidden row ONCE from PCIe into L2 scratch_hidden_q8[r].
            const unsigned lr = waveUniform(scratch.live_rows);
            const unsigned le = waveUniform(scratch.live_entries);
            const unsigned use_wire = waveUniform(scratch.use_prefill_wire);
            if (lr > 0u && le > 0u)
            {
                const bool shared_rows = waveUniform(
                    args.dispatch_packet.hidden_payload_layout ==
                    MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows);
                const float *pkt_hidden = waveUniform(pkt.hidden_rows_fp32);
                auto *dst_q8_base = reinterpret_cast<unsigned char *>(
                    waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_hidden_q8)));
                const unsigned q8_int4s = (blocks * static_cast<unsigned>(sizeof(FastQ8Block48))) >> 4;
                const unsigned quads = H >> 2;
                float *local_hidden_tmp = waveUniform(args.dispatch_packet.hidden_rows_fp32);

#pragma unroll 1
                for (unsigned r = 0u; r < lr; ++r)
                {
                    const unsigned payload_row = shared_rows
                        ? waveUniform(static_cast<unsigned>(burst_lds->row_ids[r]))
                        : r;
                    const float *src_row = pkt_hidden + std::size_t(payload_row) * H;
                    if (__builtin_expect(use_wire != 0u &&
                            (((reinterpret_cast<std::uintptr_t>(src_row) |
                               reinterpret_cast<std::uintptr_t>(local_hidden_tmp)) & 15u) == 0u), 0))
                    {
                        // Small MainPrefill FixedPoint32Adaptive16 wire: unpack Q8 wire into local FP32 row,
                        // then quantize identically to M=1 FastQ8Block48.
                        auto *wire_scratch = reinterpret_cast<moe_activation_packet_device::Q8DispatchWireScratch *>(
                            dynamic_storage + hidden_row_q8_bytes +
                            offsetof(GroupedPhase0BurstLds, q8_wire_scratch));
                        moe_activation_packet_device::unpackRowExactQ8WireToFP32(
                            src_row, local_hidden_tmp, H, *wire_scratch);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        const auto *tmp4 = reinterpret_cast<const float4 *>(local_hidden_tmp);
                        for (unsigned quad = tid; quad < quads; quad += 1024u)
                            fastQuantizeFourLds(globalWeight<float4>(tmp4 + quad), quad, q8_lds);
                    }
                    else
                    {
                        const auto *src4 = reinterpret_cast<const float4 *>(src_row);
                        for (unsigned quad = tid; quad < quads; quad += 1024u)
                        {
                            const float4 val = moe_activation_packet_device::loadPeerPublishedFloat4(src4 + quad);
                            fastQuantizeFourLds(val, quad, q8_lds);
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    auto *dst_q8 = reinterpret_cast<GlobalPtr<RawInt4>>(
                        asGlobal(dst_q8_base + std::size_t(r) * hidden_row_q8_bytes));
                    auto src_q8 = asLds<const RawInt4>(q8_lds);
                    for (unsigned i = tid; i < q8_int4s; i += 1024u)
                        dst_q8[i] = src_q8[i];
                    if (r + 1u < lr)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }

        // Barrier 0: Block 0 published either live_entries==0 (and return!) or L2 Q8[0..live_rows-1] + header.
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<0>();

        // Pull compact header scalars into per-CTA static LDS.
        {
            const auto *gh = waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
            const unsigned le = waveUniform(globalWeight<std::uint32_t>(&gh->live_entries));
            if (le == 0u)
                return;
            if (blockIdx.x != 0u && threadIdx.x == 0u)
            {
                scratch.live_rows = globalWeight<std::uint32_t>(&gh->live_rows);
                scratch.live_entries = le;
                scratch.local_live_count = globalWeight<std::uint32_t>(&gh->local_live_count);
                scratch.expert_count = globalWeight<std::uint32_t>(&gh->expert_count);
                scratch.use_prefill_wire = globalWeight<std::uint32_t>(&gh->use_prefill_wire);
                scratch.experts_table = globalWeight<const native_runtime_abi::DeviceMoEExpertDescriptorView *>(&gh->experts_table);
                scratch.local_compute_mask = globalWeight<const std::uint8_t *>(&gh->local_compute_mask);
            }
            if (blockIdx.x != 0u)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // =====================================================================
        // Phase 1 (All CTAs): Exact-M1 Paired Gate+Up+SwiGLU across all live_entries
        // =====================================================================
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned wave = waveUniform(tid >> 6);
            const unsigned lane = lane64();
            const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(hidden_columns)));
            const unsigned F = waveUniform(static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(routed_columns)));
            const unsigned live_entries = waveUniform(scratch.live_entries);
            const unsigned blocks = H >> 5;
            const unsigned hidden_q8_bytes = blocks * static_cast<unsigned>(sizeof(FastQ8Block48));
            const unsigned hidden_row_q8_bytes = (hidden_q8_bytes + 63u) & ~63u;
            auto q8_lds = asLds<FastQ8Block48>(dynamic_storage);
            rocm_q8_residual::NativeDecoder decoder(iq_tables);
            float *gate_partials_out = waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_gate_partials));
            const auto *gh = waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
            auto panel_lds = asLds<unsigned char>(dynamic_storage) + hidden_q8_bytes;
            const unsigned avail_after_hidden = (dynamic_bytes > hidden_q8_bytes) ? (dynamic_bytes - hidden_q8_bytes) : 0u;
            const unsigned cohorts = min(live_entries, gdim);
            const unsigned cohort = ((bid + 1u) * cohorts - 1u) / gdim;
            const unsigned begin = (cohort * gdim) / cohorts;
            const unsigned end = ((cohort + 1u) * gdim) / cohorts;
            const unsigned owners = end - begin;
            const unsigned rank = bid - begin;
            const unsigned grain = fastRowGrain(F, owners);
            const unsigned chunks = (F + grain - 1u) / grain;
            const unsigned first = ((rank * chunks) / owners) * grain;
            const unsigned last = min(F, (((rank + 1u) * chunks) / owners) * grain);
            if (first < last)
            {
                const unsigned row_in_wave = lane & 3u;
                const unsigned part = lane >> 2;
                const unsigned slab_blocks = (blocks + 15u) & ~15u;
                const unsigned slab_stride_words = slab_blocks * 64u;
                if (__builtin_expect(avail_after_hidden < 2u * slab_stride_words * sizeof(std::uint32_t), 0))
                    __builtin_trap();
                auto g_panel = asLds<std::uint32_t>(panel_lds);
                auto u_panel = g_panel + slab_stride_words;

                unsigned cached_row = ~0u;
#pragma unroll 1
                for (unsigned k = cohort; k < live_entries; k += cohorts)
                {
                    const int expert = waveUniform(globalWeight<std::int32_t>(&gh->experts[k]));
                    const unsigned expert_count = waveUniform(scratch.expert_count);
                    if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                    {
                        for (unsigned o = first + tid; o < last; o += 1024u)
                            asGlobal(gate_partials_out)[std::size_t(k) * F + o] = 0.0f;
                        continue;
                    }
                    const FastGateUpDescPair pair = followerGateUpDescPair<GateCB, AllowExpanded, UpCB>(
                        waveUniform(scratch.experts_table),
                        waveUniform(scratch.local_compute_mask),
                        static_cast<unsigned>(expert),
                        waveUniform(phaseKernargField<MappedFollowerMoEGroupedArgs, unsigned,
                            offsetof(MappedFollowerMoEGroupedArgs, routed_gate_policy) +
                            offsetof(ResidentMoEPartitionPolicy, maximum)>()),
                        waveUniform(LLAMINAR_GFOLLOWER_FIELD(gate_execution_mask)),
                        H);
                    if (__builtin_expect(!pair.local_native || (!pair.gate.ready && !pair.up.ready), 0))
                    {
                        for (unsigned o = first + tid; o < last; o += 1024u)
                            asGlobal(gate_partials_out)[std::size_t(k) * F + o] = 0.0f;
                        continue;
                    }
                    const unsigned row_idx = waveUniform(
                        static_cast<unsigned>(globalWeight<std::int32_t>(&gh->entry_row[k])));
                    if (row_idx != cached_row)
                    {
                        const auto *src_q8_base = reinterpret_cast<const unsigned char *>(
                            waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_hidden_q8)));
                        const auto *src_q8 = reinterpret_cast<const int4 *>(
                            src_q8_base + std::size_t(row_idx) * hidden_row_q8_bytes);
                        auto dst_q8 = asLds<RawInt4>(q8_lds);
                        const unsigned q8_int4s = hidden_q8_bytes >> 4;
                        for (unsigned i = tid; i < q8_int4s; i += 1024u)
                            ldsStoreInt4(dst_q8, i, globalWeight<int4>(src_q8 + i));
                        cached_row = row_idx;
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }

                    const FastPhaseProjection &g_rec = pair.gate;
                    const FastPhaseProjection &u_rec = pair.up;
                    const bool g_ready = waveUniform(g_rec.ready);
                    const bool u_ready = waveUniform(u_rec.ready);
                    const unsigned g_parts = waveUniform(g_rec.parts);
                    const unsigned u_parts = waveUniform(u_rec.parts);
                    const unsigned g_width = waveUniform(g_rec.partition_blocks);
                    const unsigned u_width = waveUniform(u_rec.partition_blocks);
                    const std::uint8_t g_cb = waveUniform(g_rec.codebook);
                    const std::uint8_t u_cb = waveUniform(u_rec.codebook);
                    constexpr bool kDynamicGate = (GateCB == kFastDynamicCodebook);
                    constexpr bool kSplitGateUp = (UpCB != GateCB);
                    if constexpr (!AllowExpanded && !kDynamicGate)
                    {
                        if (__builtin_expect(!g_ready || !u_ready ||
                                             g_parts != u_parts || g_width != u_width ||
                                             (kSplitGateUp
                                                  ? !((g_cb == GateCB && u_cb == UpCB) || (g_cb == UpCB && u_cb == GateCB))
                                                  : (g_cb != GateCB || u_cb != GateCB)),
                                             0))
                            __builtin_trap();
                    }
                    constexpr bool kAlwaysPairedFast = (!kDynamicGate && !kSplitGateUp && !AllowExpanded);
                    const bool paired_fast = kAlwaysPairedFast || (!kDynamicGate && !kSplitGateUp &&
                        waveUniform(g_ready && u_ready && (g_cb == u_cb) && (g_parts == u_parts) && (g_width == u_width)));

#pragma unroll 1
                    for (unsigned tile = first; tile < last; tile += 64u)
                    {
                        const unsigned count = min(64u, last - tile);
                        if constexpr (!kDynamicGate)
                        {
                            if (paired_fast)
                            {
                                fastPublishMetaPanelPair<GateCB>(
                                    g_rec.scales, g_rec.mins, g_rec.metadata_layout,
                                    u_rec.scales, u_rec.mins, u_rec.metadata_layout,
                                    F, tile, count, tid, blocks, g_panel, u_panel);
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            }
                        }
                        const unsigned wave_row = wave * 4u;
                        if (wave_row < count)
                        {
                            const unsigned local_row = wave_row + row_in_wave;
                            const unsigned n = tile + local_row;
                            float gg = 0.0f, uu = 0.0f;
                            if constexpr (kDynamicGate)
                            {
                                if (local_row < count)
                                {
#pragma unroll 1
                                    for (unsigned role = 0u; role < 2u; ++role)
                                    {
                                        const auto &rec = (role == 0u) ? g_rec : u_rec;
                                        if (rec.ready && part < rec.parts)
                                        {
                                            const unsigned bf = part * rec.partition_blocks;
                                            const unsigned bl = (bf < blocks) ? min(blocks, bf + rec.partition_blocks) : bf;
                                            const float val = fastPartitionDynamic(
                                                waveUniform(rec.codebook), decoder, rec.payload, rec.scales,
                                                rec.mins, rec.emins, rec.metadata_layout, n, F, bf, bl, q8_lds);
                                            if (role == 0u) gg = val; else uu = val;
                                        }
                                    }
                                }
                            }
                            else if constexpr (kAlwaysPairedFast)
                            {
                                if (local_row < count && part < g_parts)
                                {
                                    const unsigned bf = part * g_width;
                                    const unsigned bl = (bf < blocks) ? min(blocks, bf + g_width) : bf;
                                    fastPairedGateUpPanelPartition<GateCB>(
                                        decoder, g_rec.payload, g_rec.scales, g_rec.mins, g_rec.emins, g_rec.metadata_layout,
                                        u_rec.payload, u_rec.scales, u_rec.mins, u_rec.emins, u_rec.metadata_layout,
                                        n, F, local_row, bf, bl, q8_lds, g_panel, u_panel, gg, uu);
                                }
                            }
                            else
                            {
                                if (paired_fast)
                                {
                                    if (local_row < count && part < g_parts)
                                    {
                                        const unsigned bf = part * g_width;
                                        const unsigned bl = (bf < blocks) ? min(blocks, bf + g_width) : bf;
                                        if (__builtin_expect(g_cb == GateCB, 1))
                                            fastPairedGateUpPanelPartition<GateCB>(
                                                decoder, g_rec.payload, g_rec.scales, g_rec.mins, g_rec.emins, g_rec.metadata_layout,
                                                u_rec.payload, u_rec.scales, u_rec.mins, u_rec.emins, u_rec.metadata_layout,
                                                n, F, local_row, bf, bl, q8_lds, g_panel, u_panel, gg, uu);
                                        else
                                            __builtin_trap();
                                    }
                                }
                                else if (local_row < count)
                                {
#pragma unroll 1
                                    for (unsigned role = 0u; role < 2u; ++role)
                                    {
                                        const auto &rec = (role == 0u) ? g_rec : u_rec;
                                        if (rec.ready && part < rec.parts)
                                        {
                                            const unsigned bf = part * rec.partition_blocks;
                                            const unsigned bl = (bf < blocks) ? min(blocks, bf + rec.partition_blocks) : bf;
                                            float val = 0.0f;
                                            if (__builtin_expect(rec.codebook == GateCB, 1))
                                                val = fastPartition<GateCB>(
                                                    decoder, rec.payload, rec.scales, rec.mins, rec.emins, rec.metadata_layout, n, F, bf, bl, q8_lds);
                                            else if constexpr (kSplitGateUp)
                                            {
                                                if (__builtin_expect(rec.codebook == UpCB, 1))
                                                    val = fastPartition<UpCB>(
                                                        decoder, rec.payload, rec.scales, rec.mins, rec.emins, rec.metadata_layout, n, F, bf, bl, q8_lds);
                                                else
                                                    __builtin_trap();
                                            }
                                            else
                                                __builtin_trap();
                                            if (role == 0u) gg = val; else uu = val;
                                        }
                                    }
                                }
                            }
#pragma unroll 1
                            for (unsigned role = 0u; role < 2u; ++role)
                            {
                                const float folded = fastFoldFourColumns(
                                    (role == 0u) ? gg : uu, (role == 0u) ? g_parts : u_parts, lane);
                                if (role == 0u) gg = folded; else uu = folded;
                            }
                            if (lane < 4u && (wave_row + lane) < count)
                            {
                                asGlobal(gate_partials_out)[std::size_t(k) * F + tile + wave_row + lane] =
                                    decode_equivalent::swigluValue(gg, uu);
                            }
                        }
                        if (paired_fast && (tile + 64u < last || k + cohorts < live_entries))
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
            }
        }

        // Barrier 1: All live_entries * F SwiGLU activations visible in L2.
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<1>();

        // =====================================================================
        // Phase 2 (All CTAs): 16-Entry Tiled Activated Q8 + Exact-M1 Preweighted Down
        // =====================================================================
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned wave = waveUniform(tid >> 6);
            const unsigned lane = lane64();
            const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(hidden_columns)));
            const unsigned F = waveUniform(static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(routed_columns)));
            const unsigned total_le = waveUniform(scratch.live_entries);
            const auto *gh = waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
            const auto owned = NativeLayoutDownGeometry::rows(H, bid, gdim);

            if (owned.begin < owned.end)
            {
                rocm_q8_residual::NativeDecoder decoder(iq_tables);
                const unsigned u_blocks = waveUniform(F >> 5);

#pragma unroll 1
                for (unsigned base_k = 0u; base_k < total_le; base_k += 16u)
                {
                    const unsigned le = waveUniform(min(16u, total_le - base_k));
                    if (tid < le)
                    {
                        scratch.batch_experts[tid] = globalWeight<std::int32_t>(&gh->experts[base_k + tid]);
                        scratch.batch_weights[tid] = globalWeight<float>(&gh->weights[base_k + tid]);
                        scratch.batch_slots[tid] = globalWeight<std::int32_t>(&gh->original_slots[base_k + tid]);
                    }
                    const unsigned values = le * F;
                    auto d_q8 = asLds<FastQ8Block48>(dynamic_storage);
                    const auto *gate_partials4 = reinterpret_cast<const float4 *>(
                        waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_gate_partials)) +
                        std::size_t(base_k) * F);
                    for (unsigned quad = tid; quad < (values >> 2); quad += 1024u)
                    {
                        const float4 val = globalWeight<float4>(gate_partials4 + quad);
                        fastQuantizeFourLds(val, quad, d_q8);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    const unsigned down_q8_bytes =
                        (((values >> 5) * static_cast<unsigned>(sizeof(FastQ8Block48))) + 63u) & ~63u;
                    auto down_stage = asLds<float>(dynamic_storage + down_q8_bytes);
                    const unsigned sub_shift = waveUniform((le <= 1u) ? 4u : ((le == 2u) ? 3u : 2u));
                    const unsigned subs = waveUniform(1u << sub_shift);
                    const unsigned groups = waveUniform(16u >> sub_shift);
                    const unsigned group = waveUniform(wave >> sub_shift);
                    const unsigned sub = waveUniform(wave & (subs - 1u));

#pragma unroll 1
                    for (unsigned first = owned.begin; first < owned.end; first += 64u)
                    {
                        const unsigned count = waveUniform(min(64u, owned.end - first));
                        const unsigned n = first + lane;

#pragma unroll 1
                        for (unsigned base_task = 0u; base_task < le; base_task += groups)
                        {
                            const unsigned task = waveUniform(base_task + group);
                            const bool has_task = waveUniform(task < le);
                            FastPhaseProjection rec{};
                            bool valid_ready = false;
                            if (has_task)
                            {
                                const int orig_slot = waveUniform(asLds<const std::int32_t>(scratch.batch_slots)[task]);
                                const unsigned slot_cap = waveUniform(static_cast<unsigned>(
                                    phaseKernargField<MappedFollowerMoEGroupedArgs, std::size_t,
                                        offsetof(MappedFollowerMoEGroupedArgs, return_packet) +
                                        offsetof(MoEOverlayActivationReturnPackLaunch, returned) +
                                        offsetof(MoEOverlayMappedReturnDeviceView, route_slot_capacity)>()));
                                if (waveUniform(orig_slot >= 0 && static_cast<unsigned>(orig_slot) < slot_cap))
                                {
                                    const int expert = waveUniform(asLds<const std::int32_t>(scratch.batch_experts)[task]);
                                    const unsigned expert_count = waveUniform(scratch.expert_count);
                                    if (waveUniform(expert >= 0 && static_cast<unsigned>(expert) < expert_count))
                                    {
                                        const auto *experts_table = waveUniform(scratch.experts_table);
                                        const unsigned down_policy_parts = waveUniform(
                                            phaseKernargField<MappedFollowerMoEGroupedArgs, unsigned,
                                                offsetof(MappedFollowerMoEGroupedArgs, routed_down_policy) +
                                                offsetof(ResidentMoEPartitionPolicy, maximum)>());
                                        const std::uint32_t down_exec_mask =
                                            waveUniform(LLAMINAR_GFOLLOWER_FIELD(down_execution_mask));
                                        rec = makeFastProjectionDesc(
                                            &experts_table[static_cast<unsigned>(expert)].down,
                                            down_policy_parts, down_exec_mask, F);
                                        valid_ready = waveUniform(rec.ready);
                                    }
                                }
                            }

                            const std::uint8_t cb = waveUniform(rec.codebook);
                            const unsigned u_parts = waveUniform(rec.parts);
                            const unsigned u_width = waveUniform(rec.partition_blocks);
                            auto r_q8 = d_q8 + ((std::size_t(task) * F) >> 5);
                            float raw = 0.0f;
                            float part_acc = 0.0f;
                            unsigned in_part = 0u;
                            unsigned done_parts = 0u;

                            const unsigned avail_stage_bytes =
                                (dynamic_bytes > down_q8_bytes) ? (dynamic_bytes - down_q8_bytes) : 0u;
                            bool used_single_barrier = false;
                            if constexpr (DownCB != kFastDynamicCodebook)
                            {
                                const bool single_barrier_stage =
                                    waveUniform((std::size_t(groups) * u_blocks * 64u * sizeof(float)) <= avail_stage_bytes);
                                if (single_barrier_stage)
                                {
                                    used_single_barrier = true;
                                    const unsigned group_base = waveUniform(group * u_blocks * 64u);
                                    if (valid_ready && lane < count)
                                    {
#pragma unroll 1
                                        for (unsigned b = sub; b < u_blocks; b += subs)
                                        {
                                            float contrib = 0.0f;
                                            if (__builtin_expect(cb == DownCB, 1))
                                            {
                                                contrib = fastStreamBlockContributionIdx<DownCB>(
                                                    decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                                    waveUniform(rec.mins), waveUniform(rec.emins),
                                                    waveUniform(rec.metadata_layout), b, n, H, r_q8 + b);
                                            }
                                            else
                                            {
                                                __builtin_trap();
                                            }
                                            down_stage[group_base + b * 64u + lane] = contrib;
                                        }
                                    }
                                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                                    if (sub == 0u && valid_ready && lane < count)
                                    {
                                        auto group_stage = down_stage + group_base + lane;
#pragma unroll 1
                                        for (unsigned b = 0u; b < u_blocks; ++b)
                                        {
                                            const float c = group_stage[b * 64u];
                                            part_acc = rocm_native_quantised_accumulate_rn(part_acc, c);
                                            ++in_part;
                                            if (__builtin_expect(in_part == u_width || (b + 1u) == u_blocks, 0))
                                            {
                                                const float pval = device_fp32_contract::multiply(part_acc, 1.0f);
                                                raw = (u_parts == 1u) ? pval : rocm_native_quantised_accumulate_rn(raw, pval);
                                                part_acc = 0.0f;
                                                in_part = 0u;
                                                ++done_parts;
                                            }
                                        }
                                    }
                                }
                            }
                            if (!used_single_barrier)
                            {
                                const unsigned fallback_stride = subs * 64u;
#pragma unroll 1
                                for (unsigned b0 = 0u; b0 < u_blocks; b0 += subs)
                                {
                                    const unsigned b = waveUniform(b0 + sub);
                                    if (valid_ready && b < u_blocks && lane < count)
                                    {
                                        float contrib = 0.0f;
                                        if constexpr (DownCB == kFastDynamicCodebook)
                                        {
                                            contrib = fastStreamBlockContributionIdxDynamic(
                                                cb, decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                                waveUniform(rec.mins), waveUniform(rec.emins),
                                                waveUniform(rec.metadata_layout), b, n, H, r_q8 + b);
                                        }
                                        else if (__builtin_expect(cb == DownCB, 1))
                                        {
                                            contrib = fastStreamBlockContributionIdx<DownCB>(
                                                decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                                waveUniform(rec.mins), waveUniform(rec.emins),
                                                waveUniform(rec.metadata_layout), b, n, H, r_q8 + b);
                                        }
                                        else
                                        {
                                            __builtin_trap();
                                        }
                                        down_stage[group * fallback_stride + sub * 64u + lane] = contrib;
                                    }
                                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                                    if (sub == 0u && valid_ready && lane < count)
                                    {
                                        const unsigned rem = min(subs, u_blocks - b0);
#pragma unroll 1
                                        for (unsigned s = 0u; s < rem; ++s)
                                        {
                                            const float c = down_stage[group * fallback_stride + s * 64u + lane];
                                            part_acc = rocm_native_quantised_accumulate_rn(part_acc, c);
                                            ++in_part;
                                            if (__builtin_expect(in_part == u_width || (b0 + s + 1u) == u_blocks, 0))
                                            {
                                                const float pval = device_fp32_contract::multiply(part_acc, 1.0f);
                                                raw = (u_parts == 1u) ? pval : rocm_native_quantised_accumulate_rn(raw, pval);
                                                part_acc = 0.0f;
                                                in_part = 0u;
                                                ++done_parts;
                                            }
                                        }
                                    }
                                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                                }
                            }

                            if (sub == 0u && has_task)
                            {
                                const int orig_slot = waveUniform(asLds<const std::int32_t>(scratch.batch_slots)[task]);
                                const unsigned slot_cap = waveUniform(static_cast<unsigned>(
                                    phaseKernargField<MappedFollowerMoEGroupedArgs, std::size_t,
                                        offsetof(MappedFollowerMoEGroupedArgs, return_packet) +
                                        offsetof(MoEOverlayActivationReturnPackLaunch, returned) +
                                        offsetof(MoEOverlayMappedReturnDeviceView, route_slot_capacity)>()));
                                if (waveUniform(orig_slot >= 0 && static_cast<unsigned>(orig_slot) < slot_cap))
                                {
                                    float out_val = 0.0f;
                                    if (valid_ready && lane < count)
                                    {
                                        if (__builtin_expect(done_parts < u_parts, 0))
                                        {
#pragma unroll 1
                                            while (done_parts < u_parts)
                                            {
                                                const float z = device_fp32_contract::multiply(0.0f, 1.0f);
                                                raw = (u_parts == 1u) ? z : rocm_native_quantised_accumulate_rn(raw, z);
                                                ++done_parts;
                                            }
                                        }
                                        const float rw = waveUniform(asLds<const float>(scratch.batch_weights)[task]);
                                        out_val = rocm_native_quantised_weight_route_rn(rw, raw);
                                    }
                                    const unsigned use_wire_now = waveUniform(scratch.use_prefill_wire);
                                    auto *mapped_out = asGlobal(waveUniform(
                                        phaseKernargField<MappedFollowerMoEGroupedArgs, float *,
                                            offsetof(MappedFollowerMoEGroupedArgs, return_packet) +
                                            offsetof(MoEOverlayActivationReturnPackLaunch, returned) +
                                            offsetof(MoEOverlayMappedReturnDeviceView, canonical_route_contributions_fp32)>()));
                                    auto *local_out = asGlobal(const_cast<float *>(waveUniform(
                                        phaseKernargField<MappedFollowerMoEGroupedArgs, const float *,
                                            offsetof(MappedFollowerMoEGroupedArgs, return_packet) +
                                            offsetof(MoEOverlayActivationReturnPackLaunch, local_canonical_route_contributions_fp32)>())));
                                    float *const dst_base = (use_wire_now != 0u) ? local_out : mapped_out;
                                    const bool use_vec4_store = waveUniform(
                                        ((reinterpret_cast<std::uintptr_t>(dst_base) & 15u) == 0u) &&
                                        count == 64u && ((first & 3u) == 0u) && ((H & 3u) == 0u));
                                    const std::size_t dst_slot_idx = (use_wire_now != 0u)
                                        ? static_cast<std::size_t>(base_k + task)
                                        : static_cast<std::size_t>(orig_slot);
                                    if (use_vec4_store)
                                    {
                                        auto wave_stage = down_stage + group * (used_single_barrier ? (u_blocks * 64u) : (subs * 64u));
                                        wave_stage[lane] = out_val;
                                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                                        if (lane < 16u)
                                        {
                                            auto src4 = reinterpret_cast<LdsPtr<const RawInt4>>(wave_stage);
                                            auto *dst4 = reinterpret_cast<RawInt4 *>(
                                                dst_base + dst_slot_idx * H + first);
                                            if (use_wire_now != 0u)
                                                dst4[lane] = src4[lane];
                                            else
                                                __builtin_nontemporal_store(src4[lane], dst4 + lane);
                                        }
                                    }
                                    else if (lane < count)
                                    {
                                        if (use_wire_now != 0u)
                                            dst_base[dst_slot_idx * H + n] = out_val;
                                        else
                                            __builtin_nontemporal_store(out_val, dst_base + dst_slot_idx * H + n);
                                    }
                                }
                            }
                            if (base_task + groups < le || first + 64u < owned.end || base_k + 16u < total_le)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }
                }
            }
        }

        // Barrier 2: Drain all Down stores (direct mapped or local prefill staging).
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<2>();

        // =====================================================================
        // Phase 2b (Optional MainPrefill FixedPoint32Adaptive16 fold, skipped on MTP/FP32!)
        // =====================================================================
        if (__builtin_expect(waveUniform(scratch.use_prefill_wire) != 0u, 0))
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(hidden_columns)));
            const unsigned lr = waveUniform(scratch.live_rows);
            const auto *gh = waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
            const auto *local_in = waveUniform(
                phaseKernargField<MappedFollowerMoEGroupedArgs, const float *,
                    offsetof(MappedFollowerMoEGroupedArgs, return_packet) +
                    offsetof(MoEOverlayActivationReturnPackLaunch, local_canonical_route_contributions_fp32)>());
            auto *mapped_out = asGlobal(waveUniform(
                phaseKernargField<MappedFollowerMoEGroupedArgs, float *,
                    offsetof(MappedFollowerMoEGroupedArgs, return_packet) +
                    offsetof(MoEOverlayActivationReturnPackLaunch, returned) +
                    offsetof(MoEOverlayMappedReturnDeviceView, canonical_route_contributions_fp32)>()));
            auto *wide_flags = asGlobal(waveUniform(
                phaseKernargField<MappedFollowerMoEGroupedArgs, std::int32_t *,
                    offsetof(MappedFollowerMoEGroupedArgs, return_packet) +
                    offsetof(MoEOverlayActivationReturnPackLaunch, returned) +
                    offsetof(MoEOverlayMappedReturnDeviceView, row_wide_flags)>()));
            const unsigned chunks = H >> 3;
            const unsigned f4_stride = H >> 2;
            const auto *src4 = reinterpret_cast<const float4 *>(local_in);
            const bool aligned_vec = ((H & 7u) == 0u) && (chunks <= 1024u) &&
                wide_flags != nullptr &&
                (((reinterpret_cast<std::uintptr_t>(local_in) |
                   reinterpret_cast<std::uintptr_t>(mapped_out)) & 15u) == 0u);

#pragma unroll 1
            for (unsigned row = bid; row < lr; row += gdim)
            {
                const unsigned e_begin = waveUniform(static_cast<unsigned>(globalWeight<std::int32_t>(&gh->entry_offsets[row])));
                const unsigned e_end = waveUniform(static_cast<unsigned>(globalWeight<std::int32_t>(&gh->entry_offsets[row + 1u])));
                if (e_end > e_begin)
                {
                    const unsigned orig0 = waveUniform(static_cast<unsigned>(globalWeight<std::int32_t>(&gh->original_slots[e_begin])));
                    float *dst_slot = mapped_out + std::size_t(orig0) * H;
                    if (aligned_vec)
                    {
                        std::int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
                        int local_wide = 0;
                        if (tid < chunks)
                        {
#pragma unroll 1
                            for (unsigned e = e_begin; e < e_end; ++e)
                            {
                                const std::size_t base4 = std::size_t(e) * f4_stride + std::size_t(tid) * 2u;
                                const float4 v0 = globalWeight<float4>(src4 + base4);
                                const float4 v1 = globalWeight<float4>(src4 + base4 + 1u);
                                a0 += moe_activation_packet_device::quantizePrefillFixed32(v0.x);
                                a1 += moe_activation_packet_device::quantizePrefillFixed32(v0.y);
                                a2 += moe_activation_packet_device::quantizePrefillFixed32(v0.z);
                                a3 += moe_activation_packet_device::quantizePrefillFixed32(v0.w);
                                a4 += moe_activation_packet_device::quantizePrefillFixed32(v1.x);
                                a5 += moe_activation_packet_device::quantizePrefillFixed32(v1.y);
                                a6 += moe_activation_packet_device::quantizePrefillFixed32(v1.z);
                                a7 += moe_activation_packet_device::quantizePrefillFixed32(v1.w);
                            }
                            if (a0 < -32768 || a0 > 32767 || a1 < -32768 || a1 > 32767 ||
                                a2 < -32768 || a2 > 32767 || a3 < -32768 || a3 > 32767 ||
                                a4 < -32768 || a4 > 32767 || a5 < -32768 || a5 > 32767 ||
                                a6 < -32768 || a6 > 32767 || a7 < -32768 || a7 > 32767)
                                local_wide = 1;
                        }
                        const int any_wide = __syncthreads_or(local_wide);
                        if (tid == 0u)
                            wide_flags[row] = any_wide ? 1 : 0;
                        if (tid < chunks)
                        {
                            if (!any_wide)
                            {
                                using ExtUint4 = std::uint32_t __attribute__((ext_vector_type(4)));
                                const std::uint32_t p0 = (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a0))) |
                                                         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a1)) << 16u);
                                const std::uint32_t p1 = (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a2))) |
                                                         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a3)) << 16u);
                                const std::uint32_t p2 = (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a4))) |
                                                         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a5)) << 16u);
                                const std::uint32_t p3 = (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a6))) |
                                                         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a7)) << 16u);
                                auto *dst_u4 = reinterpret_cast<ExtUint4 *>(dst_slot);
                                __builtin_nontemporal_store(ExtUint4{p0, p1, p2, p3}, dst_u4 + tid);
                            }
                            else
                            {
                                using ExtInt4 = std::int32_t __attribute__((ext_vector_type(4)));
                                auto *dst_i4 = reinterpret_cast<ExtInt4 *>(dst_slot);
                                __builtin_nontemporal_store(ExtInt4{a0, a1, a2, a3}, dst_i4 + tid * 2u);
                                __builtin_nontemporal_store(ExtInt4{a4, a5, a6, a7}, dst_i4 + tid * 2u + 1u);
                            }
                        }
                    }
                    else
                    {
                        if (tid == 0u && wide_flags)
                            wide_flags[row] = 1;
                        auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst_slot);
                        for (unsigned col = tid; col < H; col += 1024u)
                        {
                            std::int32_t sum = 0;
                            for (unsigned e = e_begin; e < e_end; ++e)
                                sum += moe_activation_packet_device::quantizePrefillFixed32(
                                    globalWeight<float>(local_in + std::size_t(e) * H + col));
                            __builtin_nontemporal_store(sum, dst_i32 + col);
                        }
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<3>();
        }

        // =====================================================================
        // Phase 3 (Block 0, Thread 0): Release Return Packet + Record Telemetry
        // =====================================================================
        if (blockIdx.x == 0u && threadIdx.x == 0u)
        {
            groupedFollowerPackReturnMetadataGranted(args.return_packet);
            __threadfence_system();
            moe_activation_packet_device::storeSystemRelaxed64(args.return_publication);

            auto *layer_tel = LLAMINAR_GFOLLOWER_FIELD(service_telemetry_layer);
            auto *sample = LLAMINAR_GFOLLOWER_FIELD(service_telemetry_sample);
            if (layer_tel && sample &&
                sample->magic == kDeviceMoEOverlayServiceTelemetryMagic &&
                sample->version == kDeviceMoEOverlayServiceTelemetryVersion &&
                sample->armed == 1u)
            {
                sample->armed = 0u;
                std::uint32_t phase = 0u;
                const auto *role_ptr = LLAMINAR_GFOLLOWER_FIELD(service_graph_role);
                if (role_ptr)
                {
                    const std::uint32_t hint = static_cast<std::uint32_t>(
                        moeOverlayServicePhaseHintForGraphRole(*role_ptr));
                    if (hint >= 1u && hint <= kDeviceMoEOverlayServicePhaseCount)
                        phase = hint - 1u;
                }
                const std::uint64_t activations = static_cast<std::uint64_t>(scratch.local_live_count);
                sample->previous_local_activations[phase] += activations;
                const std::uint64_t end_tick = static_cast<std::uint64_t>(wall_clock64());
                const std::uint64_t elapsed_ns = (end_tick > sample->begin_tick)
                    ? followerTicksToNs(end_tick - sample->begin_tick,
                                        LLAMINAR_GFOLLOWER_FIELD(wall_clock_ns_per_tick_q32))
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

} // namespace llaminar2::rocm::mapped_follower_moe_grouped
