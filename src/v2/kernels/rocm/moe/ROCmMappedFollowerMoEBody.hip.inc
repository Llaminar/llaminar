/**
 * @file ROCmMappedFollowerMoEBody.hip.inc
 * @brief Single-kernel V4.6 resident ROCm mapped-overlay follower megakernel body for M=1 decode.
 *
 * Included by ROCmMappedFollowerMoEShard0.hip and ROCmMappedFollowerMoEShard1.hip
 * (and protocol/quantization helpers shared with ROCmMappedFollowerMoEGroupedBody.hip.inc).
 *
 * Architectural highlights (V4.6, strictly 0-ULP across all 19 codebooks & gfx906/gfx1100):
 *   - Phase 0 overlaps Wave 0 dispatch acquire with Wave 3 HBM2 grant (128B) + runtime bank
 *     resolution, then fires a true 3-wave parallel 1-RTT PCIe metadata burst (Wave 0 desc/offsets/
 *     row_id, Wave 1 experts/slots, Wave 2 weights/compact), waking CTAs 1..p0b_ctas the instant
 *     `live_rows` arrives so PCIe hidden->SoA Q8 overlaps 100% with bitwise `&` validation,
 *     parallel `l32 < le` route validation + `local_compute_mask` filtering, and grant update.
 *   - 1-full-barrier + producer-only protocol inside existing 64B `barrier_state[0..15]`
 *     (words[0] = Sync 0 shared cleanly with Grouped; words[6..9] = M=1-dedicated Sync 1,
 *     Sync 2, layer_gen, p0b_go_gen — never aliased by Grouped's words[0,2,4,10,12]).
 *     Idle CTAs exit immediately after Sync 0; non-zero P2 CTAs exit fire-and-forget at Sync 2.
 *   - Deferred PCIe `return_descriptor` (80B) write issued by Block 0 at P2 start so Sync 0
 *     never stalls on a PCIe write ACK and P3 is stripped to `__threadfence_system()` +
 *     `storeSystemRelaxed64` (followed by telemetry after CUDA unblocks).
 *   - Zero-LUT Q6_K (`fastDecodeQ6Word`) moves Q6_K/Q8_0 onto 512t (2 CTAs/CU, V<=64).
 *   - Runtime-adaptive 1-wave-round compute:
 *       * P1: 16c x 16q (5 K-blks/thr) at low `le` (1 CTA/CU) -> 32c x 8q direct DPP SoA Q8
 *             at `le >= 2` (eliminating P2 quantization completely), coalesced `hq8` load,
 *             and reordered 2-in-flight SLC weight prefetch (`wm` L2-cached).
 *       * P2: 32c x 16q (2 K-blks/thr) at `le = 1`, 64c x 8q / 128c x 4q at `le >= 2`
 *             with GFX9 DPP+1-bpermute quantization (14->2 `ds_bpermute`s) and coalesced 128B
 *             nontemporal PCIe stores.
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

    /** @brief Phase-local kernarg loader for nested return-view fields (prevents cross-phase s_load_dwordx4 live ranges). */
#define LLAMINAR_FOLLOWER_RET_VIEW_FIELD(SubField) \
    phaseKernargField<MappedFollowerMoEArgs, decltype(MoEOverlayMappedReturnDeviceView::SubField), \
        offsetof(MappedFollowerMoEArgs, return_launch) + \
        offsetof(MoEOverlayActivationSingleRowReturnPackLaunch, packet) + \
        offsetof(MoEOverlayActivationReturnPackLaunch, returned) + \
        offsetof(MoEOverlayMappedReturnDeviceView, SubField)>()

#define LLAMINAR_FOLLOWER_RET_PKT_FIELD(SubField) \
    phaseKernargField<MappedFollowerMoEArgs, decltype(MoEOverlayActivationReturnPackLaunch::SubField), \
        offsetof(MappedFollowerMoEArgs, return_launch) + \
        offsetof(MoEOverlayActivationSingleRowReturnPackLaunch, packet) + \
        offsetof(MoEOverlayActivationReturnPackLaunch, SubField)>()

#define LLAMINAR_FOLLOWER_DISP_VIEW_FIELD(SubField) \
    phaseKernargField<MappedFollowerMoEArgs, decltype(MoEOverlayMappedDispatchDeviceView::SubField), \
        offsetof(MappedFollowerMoEArgs, dispatch_launch) + \
        offsetof(MoEOverlayActivationSingleRowDispatchConsumeLaunch, packet) + \
        offsetof(MoEOverlayActivationDispatchConsumeLaunch, packet) + \
        offsetof(MoEOverlayMappedDispatchDeviceView, SubField)>()

    __device__ __forceinline__ MoEOverlayActivationTimelinePublishDeviceBinding
    followerLoadReturnPublication() noexcept
    {
        MoEOverlayActivationTimelinePublishDeviceBinding b{};
        b.signal = phaseKernargField<MappedFollowerMoEArgs, std::uint64_t *,
            offsetof(MappedFollowerMoEArgs, return_launch) +
            offsetof(MoEOverlayActivationSingleRowReturnPackLaunch, publication) +
            offsetof(MoEOverlayActivationTimelinePublishDeviceBinding, signal)>();
        b.value = phaseKernargField<MappedFollowerMoEArgs, std::uint64_t,
            offsetof(MappedFollowerMoEArgs, return_launch) +
            offsetof(MoEOverlayActivationSingleRowReturnPackLaunch, publication) +
            offsetof(MoEOverlayActivationTimelinePublishDeviceBinding, value)>();
        return b;
    }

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

    /** @brief Branchless bitwise validation of an already-loaded grant snapshot (zero serialized loads). */
    __device__ __forceinline__ bool m1GrantActiveSnap(
        const MoEOverlayActivationEpochControl *control,
        const MoEOverlayActivationDeviceEpochGrant *grant_ptr,
        const MoEOverlayActivationDeviceEpochGrant &g,
        std::uint32_t stage_ordinal,
        std::int32_t physical_rows) noexcept
    {
        return (control != nullptr) &
               (grant_ptr != nullptr) &
               (physical_rows > 0) &
               ((g.digest.low != 0u) | (g.digest.high != 0u)) &
               (g.generation != 0u) &
               (g.placement_epoch != 0u) &
               (g.stage_count > stage_ordinal) &
               (g.physical_rows == physical_rows) &
               (g.endpoint == moe_activation_packet_device::raw(MoEOverlayActivationEndpoint::Follower)) &
               (g.graph_role != MoEOverlayInferenceGraphRole::None) &
               (g.state == moe_activation_packet_device::raw(MoEOverlayActivationEndpointState::Active)) &
               (g.code == moe_activation_packet_device::raw(MoEOverlayActivationStatusCode::Success));
    }

    /** @brief Validate local active grant state in one burst (shared by M=1 and Grouped). */
    __device__ __forceinline__ bool followerGrantActive(
        const MoEOverlayActivationEpochControl *control,
        const MoEOverlayActivationDeviceEpochGrant *grant,
        std::uint32_t stage_ordinal,
        std::int32_t physical_rows) noexcept
    {
        if (!control || !grant || physical_rows <= 0)
            return false;
        const MoEOverlayActivationDeviceEpochGrant g = *grant;
        return m1GrantActiveSnap(control, grant, g, stage_ordinal, physical_rows);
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

    /** @brief Extended Phase-0 LDS holding burst + preloaded 128B grant + resolved runtime bank. */
    struct alignas(16) Phase0V4Lds
    {
        Phase0BurstLds burst;                                                                    // 512 B
        alignas(16) uint4 grant_raw[sizeof(MoEOverlayActivationDeviceEpochGrant) / sizeof(uint4)]; // 128 B
        const DeviceMoEExpertDescriptorView *experts_table;
        const std::uint8_t *local_compute_mask;
        std::uint64_t *h_sel;
        std::uint64_t *h_loc;
        std::uint32_t bank_experts;
        std::uint32_t rt_experts;
        std::uint32_t rt_ok;
        std::uint32_t hdr_valid; // 0 = OK, non-zero = raw MoEOverlayActivationStatusCode
        std::uint32_t le;
        std::int32_t row_id0;
        std::uint32_t ret_write_ready;
        alignas(16) uint4 q8_tmp[256]; // 4,096 B: 1-RTT Block-0 ExactQ8 hidden staging (H <= 4096, 0 extra LDS!)
    };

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
            .payload_bytes = moeOverlayReturnPayloadBytesWithPolicy(
                launch.grant->live_rows,
                launch.grant->live_entries,
                static_cast<std::uint32_t>(launch.returned.d_model),
                moeOverlayUsesFixedPointReturnWire(
                    launch.prefill_wire_policy, launch.grant->graph_role, launch.physical_rows)),
            .stage_ordinal = launch.stage_ordinal,
            .model_layer_index = launch.model_layer_index,
        };
        control->buffers[bank].return_descriptor = descriptor;
        moe_activation_packet_device::publishSuccess(
            control, launch.grant, endpoint, operation, launch.stage_ordinal, launch.model_layer_index,
            timeline, /*consumed=*/true, /*published=*/true,
            descriptor.payload_bytes, descriptor.live_rows, descriptor.live_entries);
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
    // M=1-dedicated producer-only barrier & generation helpers (barrier_state[6..9])
    //   Grouped (FastWeightedGridBarrier) ONLY touches words[0,2,4,10,12];
    //   M=1 uses words[0] (Sync 0, compatible multiple-of-65536 invariant) and
    //   dedicated words[6]=Sync1, words[7]=Sync2, words[8]=layer_gen, words[9]=p0b_go.
    // =========================================================================
    __device__ __forceinline__ std::uint32_t m1LoadBarrierWord(const std::uint32_t *ptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        std::uint32_t val = 0u;
        const std::uint32_t *p = readfirstlanePtr(ptr);
        asm volatile("s_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                     : "=&s"(val) : "s"(p) : "memory");
        return val;
#else
        return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#endif
    }

    __device__ __forceinline__ void m1LoadBarrierEpochs3(
        const std::uint32_t *bar_words,
        std::uint32_t &w6,
        std::uint32_t &w7,
        std::uint32_t &w8) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const std::uint32_t *p = readfirstlanePtr(bar_words);
        asm volatile(
            "s_load_dword %0, %3, 0x18 glc\n\t"
            "s_load_dword %1, %3, 0x1c glc\n\t"
            "s_load_dword %2, %3, 0x20 glc\n\t"
            "s_waitcnt lgkmcnt(0)"
            : "=&s"(w6), "=&s"(w7), "=&s"(w8) : "s"(p) : "memory");
#else
        w6 = __hip_atomic_load(bar_words + 6u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        w7 = __hip_atomic_load(bar_words + 7u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        w8 = __hip_atomic_load(bar_words + 8u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#endif
    }

    __device__ __forceinline__ void m1StoreBarrierWord(std::uint32_t *ptr, std::uint32_t val) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        __hip_atomic_store(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
        __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#endif
    }

    __device__ __forceinline__ void m1BarrierArriveWeighted(
        std::uint32_t *counter,
        unsigned bid,
        unsigned members,
        bool drain_vm) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if (drain_vm) asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        else          asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (__builtin_amdgcn_readfirstlane(threadIdx.x) < 64u)
        {
            const unsigned m = __builtin_amdgcn_readfirstlane(members);
            const unsigned b0 = __builtin_amdgcn_readfirstlane(bid);
            unsigned old = __builtin_amdgcn_readfirstlane(
                (b0 == 0u) ? (FastWeightedGridBarrier::kStride - m + 1u) : 1u);
            auto *c = const_cast<std::uint32_t *>(readfirstlanePtr(counter));
            asm volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                         : "+&s"(old) : "s"(c) : "memory");
        }
#else
        (void)drain_vm;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (threadIdx.x == 0u)
        {
            const unsigned inc = (bid == 0u) ? (FastWeightedGridBarrier::kStride - members + 1u) : 1u;
            __hip_atomic_fetch_add(counter, inc, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
#endif
    }

    __device__ __forceinline__ void m1BarrierWaitEpoch(
        const std::uint32_t *counter,
        std::uint32_t before_epoch,
        bool invalidate_l1,
        bool join_workgroup) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if (__builtin_amdgcn_readfirstlane(threadIdx.x) < 64u)
        {
            const std::uint32_t *c = readfirstlanePtr(counter);
            const std::uint32_t be = __builtin_amdgcn_readfirstlane(before_epoch);
            while (true)
            {
                unsigned cur = 0u;
                asm volatile("s_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                             : "=&s"(cur) : "s"(c) : "memory");
                if ((cur & ~FastWeightedGridBarrier::kMask) != be) break;
                __builtin_amdgcn_s_sleep(1);
            }
            if (invalidate_l1)
                asm volatile("buffer_wbinvl1_vol" ::: "memory");
        }
        if (join_workgroup)
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#else
        if (threadIdx.x == 0u)
        {
            while ((__hip_atomic_load(counter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) &
                    ~FastWeightedGridBarrier::kMask) == before_epoch)
                __builtin_amdgcn_s_sleep(1);
            if (!join_workgroup)
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        }
        if (join_workgroup)
        {
            __syncthreads();
            if (invalidate_l1)
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        }
#endif
    }

    // =========================================================================
    // Tight per-codebook static LDS for M=1 (Q6_K uses zero-LUT fastDecodeQ6Word!)
    // =========================================================================
    template <std::uint8_t GateCB, std::uint8_t UpCB>
    struct M1GuLutStorage { std::uint32_t dummy[1]; };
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
    template <> struct M1DnLutStorage<12u> { alignas(16) std::uint32_t iq3[256]; };
    template <> struct M1DnLutStorage<11u> { alignas(16) std::uint32_t iq3[512]; };
    template <> struct M1DnLutStorage<15u> { alignas(16) uint2 iq2[256]; };
    template <> struct M1DnLutStorage<14u> { alignas(16) uint2 iq2[512]; };
    template <> struct M1DnLutStorage<13u> { alignas(16) uint2 iq2[1024]; };

    /** @brief Return whether `(GateCB, DownCB, UpCB)` uses the 512-thread adaptive M=1 path.
     *
     * Strictly admits pairs whose compiled gfx906 VGPR count is <= 64 so every 512-thread
     * specialization maintains 2 resident CTAs/CU (grid=108 on MI50). Higher-VGPR down
     * codebooks (e.g. Q6_K/Q5_0/IQ2_XS/MXFP4) stay on 256t where 3 CTAs/CU (grid=162,
     * 12 waves/CU) outperforms 512t at 1 CTA/CU (8 waves/CU).
     */
    constexpr bool kM1UseWideBlock512(
        std::uint8_t gate_cb, std::uint8_t down_cb, std::uint8_t up_cb) noexcept
    {
        auto is_low_vgpr_gate = [](std::uint8_t cb) noexcept {
            return cb == 0u || cb == 4u || cb == 5u || cb == 7u ||
                   cb == 8u || cb == 13u || cb == 14u || cb == 15u ||
                   cb == 16u || cb == 19u || cb == 26u;
        };
        auto is_low_vgpr_down = [](std::uint8_t cb) noexcept {
            return cb == 0u || cb == 4u || cb == 5u || cb == 7u ||
                   cb == 13u || cb == 15u || cb == 16u || cb == 19u ||
                   cb == 26u;
        };
        return (gate_cb == up_cb) && is_low_vgpr_gate(gate_cb) && is_low_vgpr_down(down_cb);
    }

    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB>
    inline constexpr unsigned kM1BlockThreads =
        kM1UseWideBlock512(GateCB, DownCB, UpCB) ? 512u : 256u;

    inline constexpr unsigned kM1KernargArgsBytes = sizeof(MappedFollowerMoEArgs);
    inline constexpr unsigned kM1KernargIqOffset =
        (kM1KernargArgsBytes + alignof(NativeEmbeddingIQTables) - 1u) &
        ~(alignof(NativeEmbeddingIQTables) - 1u);
    inline constexpr unsigned kM1KernargTotalBytes =
        kM1KernargIqOffset + sizeof(NativeEmbeddingIQTables);
    static_assert((kM1KernargArgsBytes & 15u) == 0u &&
                  (kM1KernargIqOffset & 15u) == 0u &&
                  (kM1KernargTotalBytes & 15u) == 0u,
                  "MappedFollowerMoEArgs + NativeEmbeddingIQTables must stay 16B aligned for 1-RTT LDS staging");
    inline constexpr unsigned kM1KernargVec4s = kM1KernargTotalBytes >> 4u;

    /**
     * @brief Stage immutable `(args, iq_tables)` kernarg bytes into CTA LDS in ONE parallel 1-RTT burst.
     *
     * Eliminates serialized cold host-RAM PCIe `s_load` / `global_load glc` round-trips (~2.3 us each)
     * across Phase 0, Phase 1, Phase 2, and Phase 3 on gfx906 while also prefetching the cacheline
     * holding `hidden_block_count_x` (`gridDim.x`) into L2 in the same burst.
     */
    __device__ __forceinline__ void m1StageKernargsToLds(
        RawInt4 *kargs_raw, unsigned lane, unsigned stride) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        using ConstU64 = std::uint64_t __attribute__((opencl_constant));
        const auto *src64 = (const ConstU64 *)__builtin_amdgcn_kernarg_segment_ptr();
        auto *dst4 = asLds<RawInt4>(kargs_raw);
        #pragma unroll
        for (unsigned i = lane; i < kM1KernargVec4s; i += stride)
        {
            const std::uint64_t w0 = src64[i * 2u];
            const std::uint64_t w1 = src64[i * 2u + 1u];
            dst4[i] = RawInt4{
                static_cast<std::int32_t>(w0),
                static_cast<std::int32_t>(w0 >> 32u),
                static_cast<std::int32_t>(w1),
                static_cast<std::int32_t>(w1 >> 32u),
            };
        }
#else
        (void)kargs_raw;
        (void)lane;
        (void)stride;
#endif
    }

    /** @brief Phase-local 4-cycle LDS kernarg scalar read promoted to SGPRs (0 PCIe RTT, 0 extra VGPRs). */
    template <class Value, std::size_t Offset>
    __device__ __forceinline__ Value m1LdsKernargField(const RawInt4 *kargs_raw) noexcept
    {
        static_assert(std::is_standard_layout_v<MappedFollowerMoEArgs> &&
                      std::is_trivially_copyable_v<MappedFollowerMoEArgs>);
        static_assert(std::is_scalar_v<Value> && std::is_trivially_copyable_v<Value>);
        static_assert(Offset <= sizeof(MappedFollowerMoEArgs) &&
                      sizeof(Value) <= sizeof(MappedFollowerMoEArgs) - Offset);
        static_assert(Offset % alignof(Value) == 0u);
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *bytes = reinterpret_cast<LdsPtr<const std::uint8_t>>(
            asLds<const RawInt4>(kargs_raw));
        const Value v = *reinterpret_cast<LdsPtr<const volatile Value>>(bytes + Offset);
        if constexpr (sizeof(Value) == 8u)
        {
            std::uint64_t bits = 0u;
            __builtin_memcpy(&bits, &v, 8u);
            const std::uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(bits));
            const std::uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(bits >> 32u));
            bits = static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32u);
            Value out{};
            __builtin_memcpy(&out, &bits, 8u);
            return out;
        }
        else if constexpr (sizeof(Value) == 4u)
        {
            std::uint32_t bits = 0u;
            __builtin_memcpy(&bits, &v, 4u);
            bits = __builtin_amdgcn_readfirstlane(bits);
            Value out{};
            __builtin_memcpy(&out, &bits, 4u);
            return out;
        }
        else if constexpr (sizeof(Value) == 1u)
        {
            std::uint8_t b = 0u;
            __builtin_memcpy(&b, &v, 1u);
            const std::uint32_t bits = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(b));
            b = static_cast<std::uint8_t>(bits);
            Value out{};
            __builtin_memcpy(&out, &b, 1u);
            return out;
        }
        else
        {
            return v;
        }
#else
        (void)kargs_raw;
        return Value{};
#endif
    }

    /** @brief Phase-local 4-cycle LDS IQ table pointer read promoted to SGPRs. */
    template <class Value, std::size_t SubOffset>
    __device__ __forceinline__ Value m1LdsIqField(const RawInt4 *kargs_raw) noexcept
    {
        static_assert(std::is_standard_layout_v<NativeEmbeddingIQTables> &&
                      std::is_trivially_copyable_v<NativeEmbeddingIQTables>);
        static_assert(std::is_scalar_v<Value> && sizeof(Value) == 8u);
        static_assert(SubOffset + sizeof(Value) <= sizeof(NativeEmbeddingIQTables));
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *bytes = reinterpret_cast<LdsPtr<const std::uint8_t>>(
            asLds<const RawInt4>(kargs_raw));
        const Value v = *reinterpret_cast<LdsPtr<const volatile Value>>(
            bytes + kM1KernargIqOffset + SubOffset);
        std::uint64_t bits = 0u;
        __builtin_memcpy(&bits, &v, 8u);
        const std::uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(bits));
        const std::uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(bits >> 32u));
        bits = static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32u);
        Value out{};
        __builtin_memcpy(&out, &bits, 8u);
        return out;
#else
        (void)kargs_raw;
        return Value{};
#endif
    }

    __device__ __forceinline__ MoEOverlayActivationTimelinePublishDeviceBinding
    m1LdsReturnPublication(const RawInt4 *kargs_raw) noexcept
    {
        MoEOverlayActivationTimelinePublishDeviceBinding b{};
        b.signal = m1LdsKernargField<std::uint64_t *,
            offsetof(MappedFollowerMoEArgs, return_launch) +
            offsetof(MoEOverlayActivationSingleRowReturnPackLaunch, publication) +
            offsetof(MoEOverlayActivationTimelinePublishDeviceBinding, signal)>(kargs_raw);
        b.value = m1LdsKernargField<std::uint64_t,
            offsetof(MappedFollowerMoEArgs, return_launch) +
            offsetof(MoEOverlayActivationSingleRowReturnPackLaunch, publication) +
            offsetof(MoEOverlayActivationTimelinePublishDeviceBinding, value)>(kargs_raw);
        return b;
    }

    __device__ __forceinline__ NativeEmbeddingIQTables
    m1LdsIqTables(const RawInt4 *kargs_raw) noexcept
    {
        NativeEmbeddingIQTables t{};
        t.iq3s = m1LdsIqField<const std::uint32_t *, offsetof(NativeEmbeddingIQTables, iq3s)>(kargs_raw);
        t.iq3xxs = m1LdsIqField<const std::uint32_t *, offsetof(NativeEmbeddingIQTables, iq3xxs)>(kargs_raw);
        t.iq2s = m1LdsIqField<const std::uint64_t *, offsetof(NativeEmbeddingIQTables, iq2s)>(kargs_raw);
        t.iq2xs = m1LdsIqField<const std::uint64_t *, offsetof(NativeEmbeddingIQTables, iq2xs)>(kargs_raw);
        t.iq2xxs = m1LdsIqField<const std::uint64_t *, offsetof(NativeEmbeddingIQTables, iq2xxs)>(kargs_raw);
        t.iq1s = m1LdsIqField<const std::uint64_t *, offsetof(NativeEmbeddingIQTables, iq1s)>(kargs_raw);
        return t;
    }

    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB>
    struct alignas(64) M1SharedLds
    {
        static constexpr unsigned kBlockThreads = kM1BlockThreads<GateCB, DownCB, UpCB>;
        static constexpr unsigned kSubwarps = kBlockThreads >> 5u;
        static constexpr unsigned kMaxDnCols = (kBlockThreads == 512u) ? 128u : 64u;
        MappedFollowerScratchHeader header;                                   // 256 B
        std::uint32_t sync_epochs[4];                                         // [0]=next_gen, [1]=s1, [2]=s2, [3]=p0b
        alignas(16) std::uint64_t ret_desc_words[Phase0BurstLds::kDescWords]; // 80 B (Block 0 P2 hoisted PCIe write)
        alignas(16) RawInt4 kargs_raw[kM1KernargVec4s];                       // 688 B (1-RTT staged args + iq_tables)
        union alignas(16)
        {
            Phase0V4Lds p0;                        // ~704 B
            alignas(16) float fbuf[kSubwarps][32]; // 1,024 B (256t) or 2,048 B (512t)
            struct
            {
                alignas(16) int4 h_q8[kM1CachedHBlocks][2]; // 3,072 B (H <= 3072 100% LDS-resident)
                alignas(16) float2 h_meta[kM1CachedHBlocks]; // 768 B (scale, sum_f32)
                alignas(16) float part[2][16][32];           // 4,096 B (supports BOTH 16c & 32c adaptive P1)
                M1GuLutStorage<GateCB, UpCB> lut;
            } p1;
            struct
            {
                alignas(16) int4 f_q8[kM1CachedFBlocks][2]; // 2,048 B (F <= 2048 100% LDS-resident)
                alignas(16) float2 f_meta[kM1CachedFBlocks]; // 512 B (scale, sum_f32)
                alignas(16) float part[16][kMaxDnCols];      // 4,096 B (256t) or 8,192 B (512t)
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
    // M=1 exact 0-ULP subwarp Q8 quantize (GFX9 DPP+1-bpermute: 14->2 bpermutes),
    // branchless SwiGLU, and single-row dot
    // =========================================================================
    template <int Offset>
    __device__ __forceinline__ float m1XorF32(float v) noexcept { return __shfl_xor(v, Offset, 32); }

    template <int Offset>
    __device__ __forceinline__ std::int32_t m1XorI32(std::int32_t v) noexcept { return __shfl_xor(v, Offset, 32); }

    template <int Ctrl>
    __device__ __forceinline__ float m1DppF32(float v) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), Ctrl, 0xF, 0xF, true));
#else
        return v;
#endif
    }

    template <int Ctrl>
    __device__ __forceinline__ std::int32_t m1DppI32(std::int32_t v) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        return static_cast<std::int32_t>(
            __builtin_amdgcn_mov_dpp(static_cast<std::uint32_t>(v), Ctrl, 0xF, 0xF, true));
#else
        return v;
#endif
    }

    __device__ __forceinline__ void m1Quantize32ToSoA(
        float val,
        unsigned l32,
        std::int8_t *__restrict__ dst_q8,
        float *__restrict__ dst_sc,
        std::int32_t *__restrict__ dst_sm) noexcept
    {
        float amax = device_q8_activation_contract::maximumAbsoluteValue(val, 0.0f);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        // GFX9 DPP: quad_perm[1,0,3,2](0xB1), [2,3,0,1](0x4E), row_half_mirror(0x141), row_mirror(0x140).
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1DppF32<0xB1>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1DppF32<0x4E>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1DppF32<0x141>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1DppF32<0x140>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<16>(amax));
#else
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<16>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<8>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<4>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<2>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<1>(amax));
#endif
        const float sc = device_q8_activation_contract::scale(amax);
        const float inv_s = device_fp32_contract::reciprocalPositive(sc);
        const std::int32_t q = device_q8_activation_contract::quantizePreparedInverse(val, inv_s);
        std::int32_t s = q;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        s += m1DppI32<0xB1>(s);
        s += m1DppI32<0x4E>(s);
        s += m1DppI32<0x141>(s);
        s += m1DppI32<0x140>(s);
        s += m1XorI32<16>(s);
        const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
        const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
        const std::uint32_t b1 = static_cast<std::uint32_t>(m1DppI32<0xB1>(qi));
        const std::uint32_t b2 = static_cast<std::uint32_t>(m1DppI32<0x4E>(qi));
        const std::uint32_t b3 = static_cast<std::uint32_t>(m1DppI32<0x1B>(qi));
#else
        s += m1XorI32<16>(s); s += m1XorI32<8>(s); s += m1XorI32<4>(s);
        s += m1XorI32<2>(s);  s += m1XorI32<1>(s);
        const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
        const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
        const std::uint32_t b1 = static_cast<std::uint32_t>(m1XorI32<1>(qi));
        const std::uint32_t b2 = static_cast<std::uint32_t>(m1XorI32<2>(qi));
        const std::uint32_t b3 = static_cast<std::uint32_t>(m1XorI32<3>(qi));
#endif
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1DppF32<0xB1>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1DppF32<0x4E>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1DppF32<0x141>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1DppF32<0x140>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<16>(amax));
#else
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<16>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<8>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<4>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<2>(amax));
        amax = device_q8_activation_contract::maximumAbsoluteValue(amax, m1XorF32<1>(amax));
#endif
        const float sc = device_q8_activation_contract::scale(amax);
        const float inv_s = device_fp32_contract::reciprocalPositive(sc);
        const std::int32_t q = device_q8_activation_contract::quantizePreparedInverse(val, inv_s);
        std::int32_t s = q;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        s += m1DppI32<0xB1>(s);
        s += m1DppI32<0x4E>(s);
        s += m1DppI32<0x141>(s);
        s += m1DppI32<0x140>(s);
        s += m1XorI32<16>(s);
        const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
        const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
        const std::uint32_t b1 = static_cast<std::uint32_t>(m1DppI32<0xB1>(qi));
        const std::uint32_t b2 = static_cast<std::uint32_t>(m1DppI32<0x4E>(qi));
        const std::uint32_t b3 = static_cast<std::uint32_t>(m1DppI32<0x1B>(qi));
#else
        s += m1XorI32<16>(s); s += m1XorI32<8>(s); s += m1XorI32<4>(s);
        s += m1XorI32<2>(s);  s += m1XorI32<1>(s);
        const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
        const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
        const std::uint32_t b1 = static_cast<std::uint32_t>(m1XorI32<1>(qi));
        const std::uint32_t b2 = static_cast<std::uint32_t>(m1XorI32<2>(qi));
        const std::uint32_t b3 = static_cast<std::uint32_t>(m1XorI32<3>(qi));
#endif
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

    /** @brief Stream K-partitions `[p_beg, p_end)` for 1 column (`M=1`) with true 2-in-flight SLC + L2-cached SB. */
    template <int CB, int LayMode, unsigned MaxCachedBlocks, unsigned ColStride, bool AllowDoubleBuf = true>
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
        constexpr bool kUseIq3 = (CB == 11 || CB == 12); // Q6_K(8) uses zero-LUT fastDecodeQ6Word!
        constexpr bool kUseIq2 = (CB == 13 || CB == 14 || CB == 15);
#if defined(__GFX9__)
        constexpr bool kUseSlc = true;
#else
        constexpr bool kUseSlc = false;
#endif

        constexpr bool kDoubleBuf = AllowDoubleBuf && (CB != 19 && CB != 8);
        std::uint32_t lin = b_start * uN + ucol;
        FastWeightBlock<CB> wcur{};
        fetchFastWeightBlockPtrsU32<CB, true, false, true, kUseSlc>(wp, ws, wm, eff_lay, lin, b_start, uN, wcur);

        std::uint32_t cached_sb = 0xFFFFFFFFu;
        float pre_d = 0.0f, pre_dmin = 0.0f;
        if constexpr (CodedZeroPhase)
        {
            const std::uint32_t sb0 = b_start >> 3u;
            const std::uint32_t sb_word = loadFastSuperblockWord<CB, false>(wm, sb0 * uN + ucol);
            pre_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word & 0xFFFFu)));
            if constexpr (kFastSBHasDmin<CB>)
                pre_dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word >> 16u)));
            cached_sb = sb0;
        }
        unsigned cur_p = p_beg;
        unsigned next_p_end = min(b_end, (cur_p + 1u) * bpp);
        float pacc = 0.0f;

        #pragma unroll 1
        for (unsigned b = b_start; b < b_end; ++b)
        {
            FastWeightBlock<CB> wnxt{};
            const bool has_nxt = (b + 1u < b_end);
            if constexpr (kDoubleBuf)
            {
                if (has_nxt)
                {
                    fetchFastWeightBlockPtrsU32<CB, true, false, true, kUseSlc>(
                        wp, ws, wm, eff_lay, lin + uN, b + 1u, uN, wnxt);
                }
            }
            if constexpr (CodedZeroPhase)
            {
                const std::uint32_t sb = b >> 3u;
                if (sb != cached_sb)
                {
                    const std::uint32_t sb_word = loadFastSuperblockWord<CB, false>(wm, sb * uN + ucol);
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

            if constexpr (kDoubleBuf)
            {
                if (has_nxt)
                {
                    lin += uN;
                    wcur = wnxt;
                }
            }

            // Load activation via explicit address_space(3)/address_space(1) AFTER unpack so a0/a1/meta
            // (10 VGPRs) don't overlap with unpack temps or next-block wcur!
            int4 a0{}, a1{};
            float2 meta{};
            if (__builtin_expect(b < MaxCachedBlocks, 1))
            {
                using ExtF2 = float __attribute__((ext_vector_type(2)));
                const RawInt4 q0 = asLds<const RawInt4>(&lds_q8[b][0])[0];
                const RawInt4 q1 = asLds<const RawInt4>(&lds_q8[b][1])[0];
                const ExtF2 mf = *asLds<const ExtF2>(&lds_meta[b]);
                a0 = make_int4(q0[0], q0[1], q0[2], q0[3]);
                a1 = make_int4(q1[0], q1[1], q1[2], q1[3]);
                meta = make_float2(mf[0], mf[1]);
            }
            else
            {
                const uint4 u0 = loadSAddrU4(glb_q8, b * 32u);
                const uint4 u1 = loadSAddrU4(glb_q8, b * 32u + 16u);
                a0 = make_int4(u0.x, u0.y, u0.z, u0.w);
                a1 = make_int4(u1.x, u1.y, u1.z, u1.w);
                meta = make_float2(asGlobal(glb_sc)[b], static_cast<float>(asGlobal(glb_sm)[b]));
            }

            const float contrib = m1DotBlockExact<CB>(a0, a1, meta, w, wf_sc, wf_mn);
            if constexpr (!kDoubleBuf)
            {
                if (has_nxt)
                {
                    lin += uN;
                    fetchFastWeightBlockPtrsU32<CB, true, false, true, kUseSlc>(
                        wp, ws, wm, eff_lay, lin, b + 1u, uN, wcur);
                }
            }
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

    /** @brief Unified P1 adaptive tile-width selector (`0` = 8c FP32 on 256t, `1` = 16c FP32, `2` = 32c direct SoA Q8). */
    template <bool FastPath, unsigned BlockThreads>
    __device__ __forceinline__ unsigned m1SelectP1Mode(
        unsigned live_entries, unsigned F, unsigned gdim) noexcept
    {
        if constexpr (!FastPath)
            return 2u;
        if ((F >> 5u) > kM1CachedFBlocks)
            return 2u;
        if constexpr (BlockThreads == 256u)
        {
            if (live_entries * ((F + 7u) >> 3u) <= gdim)
                return 0u;
            if (live_entries * ((F + 15u) >> 4u) <= gdim)
                return 1u;
            return 2u;
        }
        else
        {
            const unsigned p1_cap = max(1u, gdim >> 1u);
            return (live_entries * ((F + 15u) >> 4u) <= p1_cap) ? 1u : 2u;
        }
    }

    /** @brief Unified P2 adaptive tile-width selector (`0` = 32c, `1` = 64c, `2` = 128c on 512t). */
    template <bool FastPath, unsigned BlockThreads>
    __device__ __forceinline__ unsigned m1SelectP2Mode(
        unsigned live_entries, unsigned H, unsigned gdim) noexcept
    {
        if constexpr (!FastPath)
            return 1u;
        const unsigned t_h32 = (H + 31u) >> 5u;
        const unsigned t_h64 = (H + 63u) >> 6u;
        if (live_entries * t_h32 <= gdim)
            return 0u;
        if constexpr (BlockThreads == 256u)
            return 1u;
        return (live_entries * t_h64 <= gdim) ? 1u : 2u;
    }

    // Local 4-cycle LDS kernarg accessors for fastMappedFollowerMoEKernel (zero PCIe s_load after entry).
#define M1_KARG(Field) \
    m1LdsKernargField<decltype(MappedFollowerMoEArgs::Field), \
        offsetof(MappedFollowerMoEArgs, Field)>(smem.kargs_raw)
#define M1_KARG_RET_VIEW(SubField) \
    m1LdsKernargField<decltype(MoEOverlayMappedReturnDeviceView::SubField), \
        offsetof(MappedFollowerMoEArgs, return_launch) + \
        offsetof(MoEOverlayActivationSingleRowReturnPackLaunch, packet) + \
        offsetof(MoEOverlayActivationReturnPackLaunch, returned) + \
        offsetof(MoEOverlayMappedReturnDeviceView, SubField)>(smem.kargs_raw)
#define M1_KARG_RET_PKT(SubField) \
    m1LdsKernargField<decltype(MoEOverlayActivationReturnPackLaunch::SubField), \
        offsetof(MappedFollowerMoEArgs, return_launch) + \
        offsetof(MoEOverlayActivationSingleRowReturnPackLaunch, packet) + \
        offsetof(MoEOverlayActivationReturnPackLaunch, SubField)>(smem.kargs_raw)
#define M1_KARG_DISP_PKT(SubField) \
    m1LdsKernargField<decltype(MoEOverlayActivationDispatchConsumeLaunch::SubField), \
        offsetof(MappedFollowerMoEArgs, dispatch_launch) + \
        offsetof(MoEOverlayActivationSingleRowDispatchConsumeLaunch, packet) + \
        offsetof(MoEOverlayActivationDispatchConsumeLaunch, SubField)>(smem.kargs_raw)
#define M1_KARG_DISP_VIEW(SubField) \
    m1LdsKernargField<decltype(MoEOverlayMappedDispatchDeviceView::SubField), \
        offsetof(MappedFollowerMoEArgs, dispatch_launch) + \
        offsetof(MoEOverlayActivationSingleRowDispatchConsumeLaunch, packet) + \
        offsetof(MoEOverlayActivationDispatchConsumeLaunch, packet) + \
        offsetof(MoEOverlayMappedDispatchDeviceView, SubField)>(smem.kargs_raw)
#define M1_KARG_IQ(SubField) \
    m1LdsIqField<decltype(NativeEmbeddingIQTables::SubField), \
        offsetof(NativeEmbeddingIQTables, SubField)>(smem.kargs_raw)

    // =========================================================================
    // M=1 Single-Kernel V5.1 Resident Follower Megakernel (512t / 256t, 0-ULP)
    // =========================================================================
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB = GateCB>
#if defined(__GFX9__)
    __global__ __launch_bounds__(
        (kM1UseWideBlock512(GateCB, DownCB, UpCB) ? 512 : 256),
        (!kM1FastCB<GateCB> || !kM1FastCB<DownCB> || !kM1FastCB<UpCB>)
            ? 1
            : (kM1UseWideBlock512(GateCB, DownCB, UpCB)
                ? ((GateCB == 9u || DownCB == 9u || UpCB == 9u || GateCB == 7u || UpCB == 7u) ? 2 : 4)
                : ((GateCB == 13u || DownCB == 13u || UpCB == 13u || GateCB != UpCB) ? 2 : 3)))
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
        (void)args;
        (void)iq_tables;
        constexpr unsigned kBlockThreads = kM1BlockThreads<GateCB, DownCB, UpCB>;
        static_assert(kBlockThreads >= 256u);
        constexpr unsigned kSubwarps = kBlockThreads >> 5u;
        constexpr unsigned kMaxDnCols = (kBlockThreads == 512u) ? 128u : 64u;
        constexpr bool kFastPath = kM1FastCB<GateCB> && kM1FastCB<UpCB> && kM1FastCB<DownCB>;
        __shared__ M1SharedLds<GateCB, DownCB, UpCB> smem;

        // =====================================================================
        // Phase 0: Cycle-0 Zero-Prologue Parallel Entry + 1-RTT LDS Kernarg Stage
        //   Block 0 fires Waves 0 (disp_sig poll), 1 (688B kernarg->LDS 1-RTT),
        //   2 (barrier validate + epoch snapshot), and 3 (128B grant + runtime
        //   bank) simultaneously BEFORE 1 __syncthreads(), eliminating every
        //   serialized cold PCIe s_load across Phases 0/1/2/3!
        // =====================================================================
        {
            const unsigned bid = blockIdx.x;
            const unsigned tid = threadIdx.x;
            const unsigned sub = tid >> 5u;
            const unsigned l32 = tid & 31u;

            if (bid == 0u)
            {
#if defined(__GFX9__)
                constexpr unsigned kWaveSize = 64u;
                const unsigned wave = tid >> 6u;
                const unsigned wlane = tid & 63u;
#else
                constexpr unsigned kWaveSize = 32u;
                const unsigned wave = tid >> 5u;
                const unsigned wlane = tid & 31u;
#endif
                auto *p0 = &smem.u.p0;
                auto *burst = &p0->burst;

                // Cycle 0: Waves 0, 1, 2, 3 execute 100% in parallel before 1 __syncthreads()!
                if (wave == 0u)
                {
                    if (wlane == 0u)
                    {
                        const auto *acq_sig = phaseKernargField<
                            MappedFollowerMoEArgs, const std::uint64_t *,
                            offsetof(MappedFollowerMoEArgs, dispatch_launch) +
                            offsetof(MoEOverlayActivationSingleRowDispatchConsumeLaunch, acquire) +
                            offsetof(MoEOverlayActivationTimelineWaitDeviceBinding, signal)>();
                        const auto acq_val = phaseKernargField<
                            MappedFollowerMoEArgs, std::uint64_t,
                            offsetof(MappedFollowerMoEArgs, dispatch_launch) +
                            offsetof(MoEOverlayActivationSingleRowDispatchConsumeLaunch, acquire) +
                            offsetof(MoEOverlayActivationTimelineWaitDeviceBinding, value)>();
                        std::uint64_t observed = 0u;
                        while (true)
                        {
                            observed = __hip_atomic_load(
                                acq_sig,
                                __ATOMIC_RELAXED,
                                __HIP_MEMORY_SCOPE_SYSTEM);
                            if (observed >= acq_val)
                                break;
                            __builtin_amdgcn_s_sleep(1u);
                        }
                        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
                        burst->dispatch_timeline = observed;
                        p0->ret_write_ready = 0u;
                        p0->hdr_valid = 0u;
                        p0->le = 0u;
                    }
                }
                else if (wave == 1u)
                {
                    m1StageKernargsToLds(smem.kargs_raw, wlane, kWaveSize);
                }
                else if (wave == 2u)
                {
                    std::uint32_t *const bar_words = LLAMINAR_FOLLOWER_FIELD(barrier_state);
                    FastWeightedGridBarrier{bar_words}.validateEntry();
                    std::uint32_t w6 = 0u, w7 = 0u, w8 = 0u;
                    m1LoadBarrierEpochs3(bar_words, w6, w7, w8);
                    if (wlane == 0u)
                    {
                        smem.sync_epochs[0] = (w8 == 0x3FFFFFFFu) ? 1u : (w8 + 1u);
                        smem.sync_epochs[1] = w6 & ~FastWeightedGridBarrier::kMask;
                        smem.sync_epochs[2] = w7 & ~FastWeightedGridBarrier::kMask;
                        smem.sync_epochs[3] = 0u;
                    }
                }
                else if (wave == 3u)
                {
                    constexpr unsigned kGrantU4s = sizeof(MoEOverlayActivationDeviceEpochGrant) / sizeof(uint4);
                    const auto *grant_ptr = phaseKernargField<
                        MappedFollowerMoEArgs, MoEOverlayActivationDeviceEpochGrant *,
                        offsetof(MappedFollowerMoEArgs, dispatch_launch) +
                        offsetof(MoEOverlayActivationSingleRowDispatchConsumeLaunch, packet) +
                        offsetof(MoEOverlayActivationDispatchConsumeLaunch, grant)>();
                    auto *runtime = reinterpret_cast<DeviceMoELayerRuntimeView *>(LLAMINAR_FOLLOWER_FIELD(runtime));
                    if (wlane < kGrantU4s && grant_ptr)
                    {
                        const auto *src_g = asGlobal(reinterpret_cast<const RawInt4 *>(grant_ptr));
                        asLds<RawInt4>(p0->grant_raw)[wlane] = src_g[wlane];
                    }
                    else if (wlane == 16u)
                    {
                        bool ok = (runtime != nullptr);
                        const DeviceMoEExpertDescriptorView *exp_tbl = nullptr;
                        const std::uint8_t *loc_mask = nullptr;
                        std::uint64_t *h_sel = nullptr;
                        std::uint64_t *h_loc = nullptr;
                        std::uint32_t bank_experts = 0u;
                        std::uint32_t rt_experts = 0u;
                        if (ok)
                        {
                            const auto *rt = asGlobal(runtime);
                            const std::uint32_t active_bank = rt->active_bank;
                            const std::uint32_t active_epoch = rt->active_epoch;
                            rt_experts = rt->expert_count;
                            const std::uint32_t llep_transient = rt->current_batch_llep_transient_bank_active;
                            const auto *ticket = rt->overlay_epoch_ticket;
                            const auto *overlay_banks = rt->overlay_placement_banks;
                            auto *hist_banks = rt->runtime_histogram_banks;
                            const std::uint32_t *hist_active = rt->runtime_histogram_active_bank;
                            h_sel = runtime->decode_histogram;
                            h_loc = runtime->decode_local_histogram;
                            ok = (active_epoch != 0u) & (llep_transient == 0u);

                            // Overlap ticket + hist_active HBM2 loads in 1 RTT!
                            std::uint64_t t_epoch = 0u, t_selector = 0u;
                            if (ticket)
                            {
                                const auto *gt = asGlobal(ticket);
                                t_epoch = gt->epoch;
                                t_selector = gt->selector;
                            }
                            std::uint32_t hist_state = 0u;
                            const bool has_hist_pair = (hist_banks != nullptr) && (hist_active != nullptr);
                            if (has_hist_pair)
                                hist_state = *asGlobal(hist_active);

                            std::uint32_t bank_idx = active_bank;
                            const DeviceMoEPlacementBankView *banks_ptr = overlay_banks ? overlay_banks : runtime->banks;
                            std::uint64_t expected_bank_epoch = 0u;
                            if (ticket)
                            {
                                const std::uint32_t t_bank = static_cast<std::uint32_t>(t_selector & 1u);
                                const std::uint64_t t_gen = t_selector >> 1u;
                                ok = ok & (t_epoch != 0u) & (t_gen != 0u) & (t_bank <= 1u) & (banks_ptr != nullptr);
                                bank_idx = t_bank;
                                expected_bank_epoch = t_epoch;
                            }
                            else
                            {
                                ok = ok & (bank_idx <= 1u) & (banks_ptr != nullptr);
                            }
                            if (ok)
                            {
                                const auto *bank_g = asGlobal(banks_ptr + bank_idx);
                                const std::uint32_t bank_epoch = bank_g->epoch;
                                bank_experts = bank_g->expert_count;
                                exp_tbl = bank_g->experts;
                                loc_mask = bank_g->local_compute_mask;
                                ok = (expected_bank_epoch == 0u) | (std::uint64_t(bank_epoch) == expected_bank_epoch);
                            }
                            if (hist_banks || hist_active)
                            {
                                if (!has_hist_pair || !llaminar2::moe_runtime_abi::validHistogramWriterState(hist_state))
                                {
                                    ok = false;
                                }
                                else if ((hist_state & llaminar2::moe_runtime_abi::kHistogramWriterQuarantineBit) != 0u)
                                {
                                    h_sel = nullptr;
                                    h_loc = nullptr;
                                }
                                else
                                {
                                    auto &writer = asGlobal(hist_banks)[hist_state & llaminar2::moe_runtime_abi::kHistogramWriterBankMask];
                                    h_sel = writer.selected[0];
                                    h_loc = writer.local[0];
                                }
                            }
                        }
                        p0->experts_table = exp_tbl;
                        p0->local_compute_mask = loc_mask;
                        p0->h_sel = h_sel;
                        p0->h_loc = h_loc;
                        p0->bank_experts = bank_experts;
                        p0->rt_experts = rt_experts;
                        p0->rt_ok = ok ? 1u : 0u;
                    }
                }
                __syncthreads();

                // All kernargs + iq_tables + grant_raw are now in 4-cycle LDS (0 PCIe s_loads!).
                const unsigned gdim = gridDim.x;
                const unsigned H = static_cast<unsigned>(M1_KARG(hidden_columns));
                const unsigned h_blocks = H >> 5u;
                const unsigned ctas_needed_p0b = (h_blocks + kSubwarps - 1u) / kSubwarps;
                const unsigned p0b_ctas = (gdim > 1u) ? min(gdim - 1u, ctas_needed_p0b) : 0u;
                auto *const disp_grant = M1_KARG_DISP_PKT(grant);
                const float *const disp_hidden = M1_KARG_DISP_VIEW(hidden_rows_fp32);
                const auto disp_wire_policy = M1_KARG_DISP_PKT(prefill_wire_policy);
                const std::int32_t disp_phys_rows = M1_KARG_DISP_PKT(physical_rows);
                constexpr unsigned kGraphRoleWord =
                    offsetof(MoEOverlayActivationDeviceEpochGrant, graph_role) / sizeof(std::uint32_t);
                const auto g_role_lds = disp_grant
                    ? static_cast<MoEOverlayInferenceGraphRole>(
                          reinterpret_cast<const std::uint32_t *>(p0->grant_raw)[kGraphRoleWord])
                    : MoEOverlayInferenceGraphRole::OrdinaryForwardOnly;
                const bool block0_q8_1rtt =
                    (disp_grant != nullptr) &&
                    (disp_hidden != nullptr) &&
                    ((H & 31u) == 0u) && (h_blocks <= 128u) &&
                    ((reinterpret_cast<std::uintptr_t>(disp_hidden) & 15u) == 0u) &&
                    moeOverlayUsesExactQ8DispatchWire(disp_wire_policy, g_role_lds, disp_phys_rows);

                // True 1-RTT PCIe burst:
                //   When block0_q8_1rtt: metadata (tid < 128) AND ExactQ8 hidden (tid >= 128) fire together in ONE RTT!
                //   When !block0_q8_1rtt (FP32 wire): 3-wave metadata burst wakes P0b CTAs the instant live_rows lands.
                const std::uint32_t stage_ord = M1_KARG_DISP_PKT(stage_ordinal);
                const std::uint32_t bank = moeOverlayActivationBufferIndex(stage_ord);
                const unsigned entry_cap = min(16u, static_cast<unsigned>(M1_KARG_DISP_VIEW(entry_capacity)));
                constexpr unsigned kLiveRowsWord =
                    offsetof(MoEOverlayActivationPayloadDescriptor, live_rows) / sizeof(std::uint64_t);
                if (block0_q8_1rtt)
                {
                    if (tid < 128u)
                    {
                        const auto *k_lds = reinterpret_cast<LdsPtr<const MappedFollowerMoEArgs>>(
                            asLds<const RawInt4>(smem.kargs_raw));
                        if (wave == 0u)
                        {
                            // True 1-RTT single-instruction Wave-0 burst:
                            //   lanes 0..kDescU32s-1 = dispatch_descriptor, +0..+1 = entry_offsets, +2 = row_id0
                            constexpr unsigned kDescU32s =
                                sizeof(MoEOverlayActivationPayloadDescriptor) / sizeof(std::uint32_t);
                            static_assert((sizeof(MoEOverlayActivationPayloadDescriptor) & 3u) == 0u &&
                                          kDescU32s + 3u <= 32u);
                            const auto *desc_u32 = reinterpret_cast<const std::uint32_t *>(
                                &k_lds->dispatch_launch.packet.control->buffers[bank].dispatch_descriptor);
                            const auto *eoff_u32 = reinterpret_cast<const std::uint32_t *>(
                                k_lds->dispatch_launch.packet.packet.entry_offsets);
                            const auto *rids_u32 = reinterpret_cast<const std::uint32_t *>(
                                k_lds->dispatch_launch.packet.packet.row_ids);
                            const bool has_rid = (rids_u32 != nullptr) &&
                                                 (k_lds->dispatch_launch.packet.packet.row_capacity >= 1u);
                            const std::uint32_t *src = nullptr;
                            if (wlane < kDescU32s)
                                src = desc_u32 + wlane;
                            else if (wlane < kDescU32s + 2u)
                                src = eoff_u32 + (wlane - kDescU32s);
                            else if (wlane == kDescU32s + 2u && has_rid)
                                src = rids_u32;
                            if (src != nullptr)
                            {
                                const std::uint32_t v = moe_activation_packet_device::loadPeerPublished(src);
                                if (wlane < kDescU32s)
                                    reinterpret_cast<std::uint32_t *>(burst->desc_words)[wlane] = v;
                                else if (wlane < kDescU32s + 2u)
                                    burst->entry_offsets[wlane - kDescU32s] = static_cast<std::int32_t>(v);
                                else
                                    burst->row_id0 = static_cast<std::int32_t>(v);
                            }
                        }
#if defined(__GFX9__)
                        else // wave == 1u: ALL 4 arrays in ONE single 64-lane PCIe RTT!
                        {
                            const unsigned grp = wlane >> 4u;
                            const unsigned idx = wlane & 15u;
                            if (idx < entry_cap)
                            {
                                const auto *eids_p = reinterpret_cast<const std::uint32_t *>(
                                    k_lds->dispatch_launch.packet.packet.expert_ids);
                                const auto *os_p = reinterpret_cast<const std::uint32_t *>(
                                    k_lds->dispatch_launch.packet.packet.original_route_slots);
                                const auto *rw_p = reinterpret_cast<const std::uint32_t *>(
                                    k_lds->dispatch_launch.packet.packet.route_weights);
                                const auto *cs_p = reinterpret_cast<const std::uint32_t *>(
                                    k_lds->dispatch_launch.packet.packet.compact_route_slots);
                                const std::uint32_t *src =
                                    (grp == 0u) ? (eids_p + idx)
                                    : (grp == 1u) ? (os_p + idx)
                                    : (grp == 2u) ? (rw_p + idx)
                                                  : (cs_p + idx);
                                const std::uint32_t v = moe_activation_packet_device::loadPeerPublished(src);
                                if (grp == 0u)
                                    burst->expert_ids[idx] = static_cast<std::int32_t>(v);
                                else if (grp == 1u)
                                    burst->original_slots[idx] = static_cast<std::int32_t>(v);
                                else if (grp == 2u)
                                    burst->route_weights[idx] = __uint_as_float(v);
                                else
                                    burst->compact_slots[idx] = static_cast<std::int32_t>(v);
                            }
                        }
#else
                        else if (wave == 1u)
                        {
                            const unsigned grp = wlane >> 4u;
                            const unsigned idx = wlane & 15u;
                            if (idx < entry_cap)
                            {
                                const auto *eids_p = reinterpret_cast<const std::uint32_t *>(
                                    k_lds->dispatch_launch.packet.packet.expert_ids);
                                const auto *os_p = reinterpret_cast<const std::uint32_t *>(
                                    k_lds->dispatch_launch.packet.packet.original_route_slots);
                                const std::uint32_t v = moe_activation_packet_device::loadPeerPublished(
                                    (grp == 0u) ? (eids_p + idx) : (os_p + idx));
                                if (grp == 0u) burst->expert_ids[idx] = static_cast<std::int32_t>(v);
                                else           burst->original_slots[idx] = static_cast<std::int32_t>(v);
                            }
                        }
                        else if (wave == 2u)
                        {
                            const unsigned grp = wlane >> 4u;
                            const unsigned idx = wlane & 15u;
                            if (idx < entry_cap)
                            {
                                const auto *rw_p = reinterpret_cast<const std::uint32_t *>(
                                    k_lds->dispatch_launch.packet.packet.route_weights);
                                const auto *cs_p = reinterpret_cast<const std::uint32_t *>(
                                    k_lds->dispatch_launch.packet.packet.compact_route_slots);
                                const std::uint32_t v = moe_activation_packet_device::loadPeerPublished(
                                    (grp == 0u) ? (rw_p + idx) : (cs_p + idx));
                                if (grp == 0u) burst->route_weights[idx] = __uint_as_float(v);
                                else           burst->compact_slots[idx] = static_cast<std::int32_t>(v);
                            }
                        }
#endif
                    }
                    else
                    {
                        auto *hq8_base = reinterpret_cast<std::uint8_t *>(M1_KARG(scratch_hidden_q8));
                        auto *out_q8_u4 = asGlobal(reinterpret_cast<uint4 *>(hq8_base));
                        auto *hsc = asGlobal(reinterpret_cast<float *>(hq8_base + H));
                        const auto *src_qs_u4 = reinterpret_cast<const uint4 *>(disp_hidden);
                        const auto *src_scales = reinterpret_cast<const float *>(
                            reinterpret_cast<const std::uint8_t *>(disp_hidden) + H);
                        const unsigned htid = tid - 128u;
                        constexpr unsigned kHidThreads = kBlockThreads - 128u;
                        const unsigned q_u4s = h_blocks * 2u;
                        if constexpr (kHidThreads >= 384u)
                        {
                            if (htid < q_u4s)
                            {
                                const uint4 qv = moe_activation_packet_device::loadPeerPublishedUint4(src_qs_u4 + htid);
                                out_q8_u4[htid] = qv;
                                p0->q8_tmp[htid] = qv;
                            }
                            else if (htid >= 256u && (htid - 256u) < h_blocks)
                            {
                                const unsigned sb = htid - 256u;
                                hsc[sb] = moe_activation_packet_device::loadPeerPublished(src_scales + sb);
                            }
                        }
                        else
                        {
                            // Unrolled 1-RTT burst for 256t (kHidThreads == 128, q_u4s <= 256):
                            // fire both uint4 halves AND scales simultaneously in ONE PCIe RTT!
                            uint4 qv0{}, qv1{};
                            float scv = 0.0f;
                            const bool has0 = (htid < q_u4s);
                            const bool has1 = (htid + kHidThreads < q_u4s);
                            const bool has_sc = (htid < h_blocks);
                            if (has0) qv0 = moe_activation_packet_device::loadPeerPublishedUint4(src_qs_u4 + htid);
                            if (has1) qv1 = moe_activation_packet_device::loadPeerPublishedUint4(src_qs_u4 + htid + kHidThreads);
                            if (has_sc) scv = moe_activation_packet_device::loadPeerPublished(src_scales + htid);
                            if (has0) { out_q8_u4[htid] = qv0; p0->q8_tmp[htid] = qv0; }
                            if (has1) { out_q8_u4[htid + kHidThreads] = qv1; p0->q8_tmp[htid + kHidThreads] = qv1; }
                            if (has_sc) { hsc[htid] = scv; }
                        }
                    }
                }
                else
                {
                    const auto *k_lds = reinterpret_cast<LdsPtr<const MappedFollowerMoEArgs>>(
                        asLds<const RawInt4>(smem.kargs_raw));
                    if (wave == 0u)
                    {
                        if (wlane < Phase0BurstLds::kDescWords)
                        {
                            const auto *desc_words = reinterpret_cast<const std::uint64_t *>(
                                &k_lds->dispatch_launch.packet.control->buffers[bank].dispatch_descriptor);
                            const std::uint64_t dw = moe_activation_packet_device::loadPeerPublished(desc_words + wlane);
                            burst->desc_words[wlane] = dw;
                            if (wlane == kLiveRowsWord && p0b_ctas > 0u)
                            {
                                const bool use_q8 = moeOverlayUsesExactQ8DispatchWire(
                                    disp_wire_policy, g_role_lds, disp_phys_rows);
                                const bool wake_now = (dw > 0u) && (disp_hidden != nullptr);
                                m1StoreBarrierWord(
                                    k_lds->barrier_state + 9u,
                                    (smem.sync_epochs[0] << 2u) | (use_q8 ? 2u : 0u) | (wake_now ? 1u : 0u));
                            }
                        }
                        else if (wlane >= 16u && wlane < 18u)
                        {
                            burst->entry_offsets[wlane - 16u] =
                                moe_activation_packet_device::loadPeerPublished(
                                    k_lds->dispatch_launch.packet.packet.entry_offsets + (wlane - 16u));
                        }
                        else if (wlane == 18u)
                        {
                            const auto *rids = k_lds->dispatch_launch.packet.packet.row_ids;
                            if (rids && k_lds->dispatch_launch.packet.packet.row_capacity >= 1u)
                                burst->row_id0 = moe_activation_packet_device::loadPeerPublished(rids);
                        }
                    }
                    else if (wave == 1u)
                    {
                        const auto *eids_p = k_lds->dispatch_launch.packet.packet.expert_ids;
                        const auto *os_p = k_lds->dispatch_launch.packet.packet.original_route_slots;
                        if (wlane < entry_cap)
                        {
                            const std::int32_t ev = moe_activation_packet_device::loadPeerPublished(eids_p + wlane);
                            const std::int32_t ov = moe_activation_packet_device::loadPeerPublished(os_p + wlane);
                            burst->expert_ids[wlane] = ev;
                            burst->original_slots[wlane] = ov;
                        }
                    }
                    else if (wave == 2u)
                    {
                        const auto *rw_p = k_lds->dispatch_launch.packet.packet.route_weights;
                        const auto *cs_p = k_lds->dispatch_launch.packet.packet.compact_route_slots;
                        if (wlane < entry_cap)
                        {
                            const float wv = moe_activation_packet_device::loadPeerPublished(rw_p + wlane);
                            const std::int32_t cv = moe_activation_packet_device::loadPeerPublished(cs_p + wlane);
                            burst->route_weights[wlane] = wv;
                            burst->compact_slots[wlane] = cv;
                        }
                    }
                }
                __syncthreads();

                const bool wake_p0b = (!block0_q8_1rtt) && (burst->desc_words[kLiveRowsWord] > 0u) && (disp_hidden != nullptr);

                if (sub == 0u)
                {
                    // Non-volatile Phase-0 LDS struct reads: coalesced ds_read_b128/ds_read2_b64
                    // (eliminates 28 serialized s_waitcnt lgkmcnt(0) stalls & shrinks Phase-0 I-cache!).
                    const auto *k_lds = reinterpret_cast<LdsPtr<const MappedFollowerMoEArgs>>(
                        asLds<const RawInt4>(smem.kargs_raw));
                    auto *control = const_cast<MoEOverlayActivationEpochControl *>(k_lds->dispatch_launch.packet.control);
                    auto *grant = disp_grant;
                    const std::int32_t pkt_top_k = k_lds->dispatch_launch.packet.packet.top_k;
                    const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
                        moeOverlayActivationBufferVisit(stage_ord));
                    const std::int32_t expected_prev =
                        (stage_ord == 0u) ? -1 : static_cast<std::int32_t>(stage_ord - 1u);

                    if (l32 == 0u)
                    {
                        *asGlobal(k_lds->dispatch_launch.packet.active_row_count_device) = 0;
                        MoEOverlayActivationDeviceEpochGrant g{};
                        __builtin_memcpy(&g, p0->grant_raw, sizeof(g));
                        const bool g_active = m1GrantActiveSnap(control, grant, g, stage_ord, disp_phys_rows);
                        std::uint32_t fail_code = 0u;
                        std::uint64_t fail_tl = 0u;
                        if (__builtin_expect(!g_active, 0))
                        {
                            fail_code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::InvalidControl);
                        }
                        else if (__builtin_expect(g.last_consumed_stage != expected_prev || g.last_published_stage != expected_prev, 0))
                        {
                            fail_code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::OutOfOrder);
                        }
                        else
                        {
                            std::uint64_t dt = burst->dispatch_timeline;
                            if (__builtin_expect(dt < timeline, 0))
                                dt = moe_activation_packet_device::acquireGrantedDispatchPublication(control, bank, timeline);
                            if (__builtin_expect(dt == kMoEOverlayActivationAbortTimeline, 0))
                            {
                                fail_code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::PeerAborted);
                                fail_tl = dt;
                            }
                            else
                            {
                                MoEOverlayActivationPayloadDescriptor desc{};
                                __builtin_memcpy(&desc, burst->desc_words, sizeof(desc));
                                const std::uint64_t exp_pay_bytes = moeOverlayDispatchPayloadBytes(
                                    desc.live_rows, desc.live_entries,
                                    static_cast<std::uint32_t>(k_lds->dispatch_launch.packet.packet.d_model));
                                bool ok =
                                    (dt == timeline) &
                                    (desc.digest.low == g.digest.low) &
                                    (desc.digest.high == g.digest.high) &
                                    (desc.timeline == timeline) &
                                    (desc.placement_epoch == g.placement_epoch) &
                                    (desc.stage_ordinal == stage_ord) &
                                    (desc.model_layer_index == k_lds->dispatch_launch.packet.model_layer_index) &
                                    (desc.live_rows <= static_cast<std::uint64_t>(disp_phys_rows)) &
                                    (desc.live_rows <= k_lds->dispatch_launch.packet.packet.row_capacity) &
                                    (desc.live_rows <= 1u) &
                                    (desc.live_entries <= k_lds->dispatch_launch.packet.packet.entry_capacity) &
                                    (desc.live_entries <= 16u) &
                                    (desc.live_entries <= desc.live_rows * static_cast<std::uint64_t>(pkt_top_k)) &
                                    (desc.live_entries <= k_lds->return_launch.packet.returned.route_slot_capacity) &
                                    (desc.payload_bytes == exp_pay_bytes) &
                                    (timeline != 0u) &
                                    (burst->entry_offsets[0] == 0);
                                if (desc.live_rows == 1u)
                                {
                                    const std::int32_t rid = burst->row_id0;
                                    const std::int32_t end = burst->entry_offsets[1];
                                    ok = ok & (rid >= 0) & (rid < disp_phys_rows) &
                                         (end > 0) & (end <= pkt_top_k) &
                                         (end == static_cast<std::int32_t>(desc.live_entries));
                                    p0->row_id0 = rid;
                                }
                                else
                                {
                                    ok = ok & (desc.live_entries == 0u);
                                    p0->row_id0 = -1;
                                }
                                if (__builtin_expect(ok, 1))
                                {
                                    p0->hdr_valid = 0u;
                                    p0->le = static_cast<std::uint32_t>(desc.live_entries);
                                }
                                else
                                {
                                    fail_code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::PayloadMismatch);
                                    fail_tl = dt;
                                }
                            }
                        }
                        if (__builtin_expect(fail_code != 0u, 0))
                        {
                            p0->hdr_valid = fail_code;
                            burst->dispatch_timeline = fail_tl;
                        }
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                    const unsigned fail_hdr = p0->hdr_valid;
                    const bool hdr_ok = (fail_hdr == 0u);
                    const unsigned le = p0->le;
                    bool entries_ok = hdr_ok;
                    unsigned local_live = 0u;
                    if (hdr_ok && le > 0u)
                    {
                        const int row_base = p0->row_id0 * pkt_top_k;
                        bool lane_bad = false;
                        int eid = -1;
                        float wt = 0.0f;
                        int os = -1;
                        if (l32 < le)
                        {
                            eid = burst->expert_ids[l32];
                            wt = burst->route_weights[l32];
                            os = burst->original_slots[l32];
                            const int cs = burst->compact_slots[l32];
                            const int prev_os = (l32 == 0u) ? (row_base - 1) : burst->original_slots[l32 - 1u];
                            lane_bad = !((eid >= 0) & isfinite(wt) & (os >= row_base) &
                                         (os < row_base + pkt_top_k) & (os > prev_os) &
                                         (cs == static_cast<int>(l32)));
                        }
                        entries_ok = (__ballot(lane_bad) == 0ULL);

                        if (__builtin_expect(entries_ok, 1))
                        {
                            const unsigned expected_experts = static_cast<unsigned>(k_lds->experts);
                            const unsigned bank_experts = p0->bank_experts;
                            if (__builtin_expect(
                                    p0->rt_ok == 0u ||
                                    p0->rt_experts != expected_experts ||
                                    bank_experts != expected_experts, 0))
                                __builtin_trap();
                            const auto *loc_mask = p0->local_compute_mask;
                            const bool obs_hist = (k_lds->observe_histogram != 0u);
                            bool is_local = false;
                            if (l32 < le)
                            {
                                is_local = (eid >= 0 && static_cast<unsigned>(eid) < bank_experts &&
                                            globalWeight<std::uint8_t>(loc_mask + eid) != 0u);
                                smem.header.experts[l32] = is_local ? eid : -1;
                                smem.header.weights[l32] = wt;
                                smem.header.original_slots[l32] = os;
                                if (is_local && obs_hist)
                                {
                                    if (p0->h_sel)
                                        __hip_atomic_fetch_add(
                                            asGlobal(reinterpret_cast<unsigned long long *>(p0->h_sel + eid)),
                                            1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                                    if (p0->h_loc)
                                        __hip_atomic_fetch_add(
                                            asGlobal(reinterpret_cast<unsigned long long *>(p0->h_loc + eid)),
                                            1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                                }
                            }
                            local_live = static_cast<unsigned>(__popcll(__ballot(is_local)));
                        }
                    }

                    if (l32 == 0u)
                    {
                        if (__builtin_expect(!entries_ok, 0))
                        {
                            const auto code = (fail_hdr != 0u)
                                ? static_cast<MoEOverlayActivationStatusCode>(fail_hdr)
                                : MoEOverlayActivationStatusCode::PayloadMismatch;
                            followerPublishFailureGranted(
                                control, grant, MoEOverlayActivationOperation::ConsumeDispatch,
                                code, stage_ord, k_lds->dispatch_launch.packet.model_layer_index, burst->dispatch_timeline);
                            auto *sample = k_lds->service_telemetry_sample;
                            if (sample && sample->magic != kDeviceMoEOverlayServiceTelemetryMagic)
                            {
                                sample->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                                sample->version = kDeviceMoEOverlayServiceTelemetryVersion;
                            }
                            smem.header.live_entries = 0u;
                            smem.header.pad0 = (wake_p0b && p0b_ctas > 0u) ? 2u : 0u;
                            asGlobal(k_lds->scratch_header)->live_entries = 0u;
                            if (!(wake_p0b && p0b_ctas > 0u))
                            {
                                __threadfence_system();
                                moe_activation_packet_device::storeSystemRelaxed64(m1LdsReturnPublication(smem.kargs_raw));
                            }
                        }
                        else
                        {
                            MoEOverlayActivationDeviceEpochGrant g{};
                            __builtin_memcpy(&g, p0->grant_raw, sizeof(g));
                            const bool use_fixed_ret =
                                moeOverlayUsesFixedPointReturnWire(
                                    k_lds->return_launch.packet.prefill_wire_policy,
                                    g.graph_role,
                                    k_lds->return_launch.packet.physical_rows) &&
                                (k_lds->scratch_row_fixed32 != nullptr);
                            const bool use_q8_hdr = moeOverlayUsesExactQ8DispatchWire(
                                disp_wire_policy, g.graph_role, disp_phys_rows);
                            const std::uint64_t live_rows = (le > 0u) ? 1u : 0u;
                            const std::uint64_t ret_pay_bytes = moeOverlayReturnPayloadBytesWithPolicy(
                                live_rows, le,
                                static_cast<std::uint32_t>(k_lds->return_launch.packet.returned.d_model),
                                use_fixed_ret);
                            const bool is_terminal = (stage_ord + 1u == g.stage_count);

                            *asGlobal(k_lds->dispatch_launch.packet.active_row_count_device) = static_cast<std::int32_t>(live_rows);
                            auto *grant_g = asGlobal(grant);
                            grant_g->live_rows = static_cast<std::uint32_t>(live_rows);
                            grant_g->live_entries = le;
                            grant_g->single_row_id = p0->row_id0;
                            grant_g->code = moe_activation_packet_device::raw(MoEOverlayActivationStatusCode::Success);
                            grant_g->last_consumed_stage = static_cast<std::int32_t>(stage_ord);
                            grant_g->last_published_stage = static_cast<std::int32_t>(stage_ord);
                            grant_g->published_payload_bytes = g.published_payload_bytes + ret_pay_bytes;
                            grant_g->published_live_rows = g.published_live_rows + live_rows;
                            grant_g->published_live_entries = g.published_live_entries + le;
                            grant_g->published_stage_count = g.published_stage_count + 1u;

                            const MoEOverlayActivationPayloadDescriptor ret_desc{
                                .digest = g.digest,
                                .timeline = timeline,
                                .placement_epoch = g.placement_epoch,
                                .live_rows = live_rows,
                                .live_entries = le,
                                .payload_bytes = ret_pay_bytes,
                                .stage_ordinal = stage_ord,
                                .model_layer_index = k_lds->return_launch.packet.model_layer_index,
                            };
                            __builtin_memcpy(smem.ret_desc_words, &ret_desc, sizeof(ret_desc));
                            p0->ret_write_ready = 1u;

                            auto *sample = k_lds->service_telemetry_sample;
                            if (__builtin_expect(le == 0u, 0))
                            {
                                if (sample && asGlobal(sample)->magic != kDeviceMoEOverlayServiceTelemetryMagic)
                                {
                                    asGlobal(sample)->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                                    asGlobal(sample)->version = kDeviceMoEOverlayServiceTelemetryVersion;
                                }
                                smem.header.live_entries = 0u;
                                smem.header.pad0 = is_terminal ? 1u : 0u;
                            }
                            else
                            {
                                if (sample)
                                {
                                    auto *sg = asGlobal(sample);
                                    sg->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                                    sg->version = kDeviceMoEOverlayServiceTelemetryVersion;
                                    sg->begin_tick = static_cast<std::uint64_t>(wall_clock64());
                                    sg->armed = 1u;
                                }
                                smem.header.live_entries = le;
                                smem.header.local_live_count = local_live;
                                smem.header.expert_count = p0->bank_experts;
                                smem.header.pad0 =
                                    (is_terminal ? 1u : 0u) |
                                    (use_fixed_ret ? 4u : 0u) |
                                    (use_q8_hdr ? 8u : 0u);
                                smem.header.experts_table = p0->experts_table;
                                smem.header.local_compute_mask = p0->local_compute_mask;
                            }
                        }
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                    constexpr unsigned hdr_int4s = sizeof(MappedFollowerScratchHeader) >> 4u;
                    if (l32 < hdr_int4s)
                    {
                        auto *dst_hdr = reinterpret_cast<GlobalPtr<RawInt4>>(
                            asGlobal(k_lds->scratch_header));
                        const auto *src_hdr = asLds<const RawInt4>(reinterpret_cast<const RawInt4 *>(&smem.header));
                        dst_hdr[l32] = src_hdr[l32];
                    }
                    // Empty layer: immediately publish return_descriptor + terminal status + return_signal.
                    // Active layer: defer 80B PCIe return_descriptor store to P2 start so Sync 0 never stalls.
                    if (__builtin_expect(p0->ret_write_ready != 0u && smem.header.live_entries == 0u, 0))
                    {
                        if (l32 < Phase0BurstLds::kDescWords)
                        {
                            auto *dst_ret = reinterpret_cast<std::uint64_t *>(
                                &k_lds->return_launch.packet.control->buffers[bank].return_descriptor);
                            __builtin_nontemporal_store(smem.ret_desc_words[l32], dst_ret + l32);
                        }
                        if (l32 == 0u)
                        {
                            if (__builtin_expect((smem.header.pad0 & 1u) != 0u, 0))
                            {
                                MoEOverlayActivationDeviceEpochGrant g{};
                                __builtin_memcpy(&g, p0->grant_raw, sizeof(g));
                                auto *grant_w = asGlobal(k_lds->return_launch.packet.grant);
                                grant_w->state = moe_activation_packet_device::raw(MoEOverlayActivationEndpointState::Complete);
                                auto *status = &k_lds->return_launch.packet.control->follower_status;
                                status->digest = g.digest;
                                status->generation = g.generation;
                                status->observed_timeline = timeline;
                                status->operation = moe_activation_packet_device::raw(MoEOverlayActivationOperation::PublishReturn);
                                status->code = moe_activation_packet_device::raw(MoEOverlayActivationStatusCode::Success);
                                status->last_model_layer = k_lds->return_launch.packet.model_layer_index;
                                status->last_consumed_stage = static_cast<std::int32_t>(stage_ord);
                                status->last_published_stage = static_cast<std::int32_t>(stage_ord);
                                status->published_payload_bytes = grant_w->published_payload_bytes;
                                status->published_shared_hidden_bytes = g.published_shared_hidden_bytes;
                                status->published_live_rows = grant_w->published_live_rows;
                                status->published_live_entries = grant_w->published_live_entries;
                                status->published_stage_count = grant_w->published_stage_count;
                                __threadfence_system();
                                status->state = moe_activation_packet_device::raw(MoEOverlayActivationEndpointState::Complete);
                            }
                            __threadfence_system();
                            moe_activation_packet_device::storeSystemRelaxed64(m1LdsReturnPublication(smem.kargs_raw));
                        }
                    }
                }
                else if (block0_q8_1rtt && tid >= 128u && (tid - 128u) < h_blocks)
                {
                    // Overlap ExactQ8 block-sum computation 100% with sub==0 validation (zero L2 reload!).
                    const unsigned gb = tid - 128u;
                    auto *hq8_base = reinterpret_cast<std::uint8_t *>(M1_KARG(scratch_hidden_q8));
                    auto *hsm = asGlobal(reinterpret_cast<std::int32_t *>(hq8_base + H + h_blocks * sizeof(float)));
                    const uint4 q0 = p0->q8_tmp[gb * 2u];
                    const uint4 q1 = p0->q8_tmp[gb * 2u + 1u];
                    std::int32_t sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.x), 0x01010101, 0);
                    sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.y), 0x01010101, sm);
                    sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.z), 0x01010101, sm);
                    sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.w), 0x01010101, sm);
                    sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.x), 0x01010101, sm);
                    sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.y), 0x01010101, sm);
                    sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.z), 0x01010101, sm);
                    sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.w), 0x01010101, sm);
                    hsm[gb] = sm;
                }

                // Cooperatively zero L2-resident row_fixed32 before Sync 0 ONLY when
                // FixedPoint32Adaptive16 has > 1 local experts (live_entries == 1 overwrites directly!).
                __syncthreads();
                if (smem.header.live_entries > 1u && (smem.header.pad0 & 4u) != 0u)
                {
                    std::int32_t *const rf = M1_KARG(scratch_row_fixed32);
                    if (rf != nullptr)
                    {
                        #pragma unroll 1
                        for (unsigned c = tid; c < H; c += kBlockThreads)
                            asGlobal(rf)[c] = 0;
                    }
                }

                // Single-CTA grid edge case (gdim == 1): Block 0 performs P0b itself before Sync 0.
                if (__builtin_expect(gdim == 1u && !block0_q8_1rtt, 0))
                {
                    if (smem.header.live_entries > 0u)
                    {
                        auto *hq8_base = reinterpret_cast<std::uint8_t *>(M1_KARG(scratch_hidden_q8));
                        auto *hq8 = reinterpret_cast<std::int8_t *>(hq8_base);
                        auto *hsc = reinterpret_cast<float *>(hq8_base + H);
                        auto *hsm = reinterpret_cast<std::int32_t *>(hq8_base + H + h_blocks * sizeof(float));
                        const float *src_hidden = disp_hidden;
                        const bool exact_q8_ok = ((smem.header.pad0 & 8u) != 0u) && ((H & 31u) == 0u) &&
                                                 ((reinterpret_cast<std::uintptr_t>(src_hidden) & 15u) == 0u);
                        if (exact_q8_ok)
                        {
                            const auto *src_qs_u4 = reinterpret_cast<const uint4 *>(src_hidden);
                            const auto *src_scales = reinterpret_cast<const float *>(
                                reinterpret_cast<const std::uint8_t *>(src_hidden) + H);
                            auto *out_q8_u4 = reinterpret_cast<uint4 *>(hq8);
                            #pragma unroll 1
                            for (unsigned gb = tid; gb < h_blocks; gb += kBlockThreads)
                            {
                                const uint4 q0 = moe_activation_packet_device::loadPeerPublishedUint4(src_qs_u4 + gb * 2u);
                                out_q8_u4[gb * 2u] = q0;
                                std::int32_t sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.x), 0x01010101, 0);
                                sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.y), 0x01010101, sm);
                                sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.z), 0x01010101, sm);
                                sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.w), 0x01010101, sm);
                                const uint4 q1 = moe_activation_packet_device::loadPeerPublishedUint4(src_qs_u4 + gb * 2u + 1u);
                                out_q8_u4[gb * 2u + 1u] = q1;
                                sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.x), 0x01010101, sm);
                                sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.y), 0x01010101, sm);
                                sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.z), 0x01010101, sm);
                                sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.w), 0x01010101, sm);
                                hsc[gb] = moe_activation_packet_device::loadPeerPublished(src_scales + gb);
                                hsm[gb] = sm;
                            }
                        }
                        else
                        {
                            const bool f4_ok = ((reinterpret_cast<std::uintptr_t>(src_hidden) & 15u) == 0u) && ((H & 3u) == 0u);
                            for (unsigned cb = 0u; cb < ctas_needed_p0b; ++cb)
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
                                    if (cb + 1u < ctas_needed_p0b)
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
                        }
                    }
                }
            }
            else
            {
                // Non-zero CTAs stage all 688B kernargs in ONE parallel burst while Block 0 runs Phase 0!
                m1StageKernargsToLds(smem.kargs_raw, tid, kBlockThreads);
                __syncthreads();

                std::uint32_t *const bar_words = M1_KARG(barrier_state);
                FastWeightedGridBarrier{bar_words}.validateEntry();
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if (__builtin_amdgcn_readfirstlane(tid) < 64u)
#else
                if (tid == 0u)
#endif
                {
                    std::uint32_t w6 = 0u, w7 = 0u, w8 = 0u;
                    m1LoadBarrierEpochs3(bar_words, w6, w7, w8);
                    if (tid == 0u)
                    {
                        smem.sync_epochs[0] = (w8 == 0x3FFFFFFFu) ? 1u : (w8 + 1u);
                        smem.sync_epochs[1] = w6 & ~FastWeightedGridBarrier::kMask;
                        smem.sync_epochs[2] = w7 & ~FastWeightedGridBarrier::kMask;
                        smem.sync_epochs[3] = 0u;
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                }

                const unsigned gdim = gridDim.x;
                const unsigned H = static_cast<unsigned>(M1_KARG(hidden_columns));
                const unsigned h_blocks = H >> 5u;
                const unsigned ctas_needed_p0b = (h_blocks + kSubwarps - 1u) / kSubwarps;
                const unsigned p0b_ctas = (gdim > 1u) ? min(gdim - 1u, ctas_needed_p0b) : 0u;
                if (bid <= p0b_ctas)
                {
                    const auto *disp_grant = M1_KARG_DISP_PKT(grant);
                    const float *src_hidden = M1_KARG_DISP_VIEW(hidden_rows_fp32);
                    const bool block0_q8_1rtt =
                        (disp_grant != nullptr) &&
                        (src_hidden != nullptr) &&
                        ((H & 31u) == 0u) && (h_blocks <= 128u) &&
                        ((reinterpret_cast<std::uintptr_t>(src_hidden) & 15u) == 0u) &&
                        moeOverlayUsesExactQ8DispatchWire(
                            M1_KARG_DISP_PKT(prefill_wire_policy),
                            asGlobal(disp_grant)->graph_role,
                            M1_KARG_DISP_PKT(physical_rows));
                    if (!block0_q8_1rtt)
                    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        if (__builtin_amdgcn_readfirstlane(tid) < 64u)
#else
                        if (tid == 0u)
#endif
                        {
                            const std::uint32_t *w9 = bar_words + 9u;
                            const std::uint32_t want_gen = smem.sync_epochs[0];
                            std::uint32_t go_word = 0u;
                            while (true)
                            {
                                go_word = m1LoadBarrierWord(w9);
                                if ((go_word >> 2u) == want_gen)
                                    break;
                                __builtin_amdgcn_s_sleep(1u);
                            }
                            if (tid == 0u)
                                smem.sync_epochs[3] = go_word & 3u;
                        }
                        __syncthreads();
                        if ((smem.sync_epochs[3] & 1u) != 0u)
                        {
                            auto *hq8_base = reinterpret_cast<std::uint8_t *>(M1_KARG(scratch_hidden_q8));
                            auto *hq8 = reinterpret_cast<std::int8_t *>(hq8_base);
                            auto *hsc = reinterpret_cast<float *>(hq8_base + H);
                            auto *hsm = reinterpret_cast<std::int32_t *>(hq8_base + H + h_blocks * sizeof(float));
                            const bool exact_q8_ok = ((smem.sync_epochs[3] & 2u) != 0u) && ((H & 31u) == 0u) &&
                                                     ((reinterpret_cast<std::uintptr_t>(src_hidden) & 15u) == 0u);
                            if (exact_q8_ok)
                            {
                                const auto *src_qs_u4 = reinterpret_cast<const uint4 *>(src_hidden);
                                const auto *src_scales = reinterpret_cast<const float *>(
                                    reinterpret_cast<const std::uint8_t *>(src_hidden) + H);
                                auto *out_q8_u4 = reinterpret_cast<uint4 *>(hq8);
                                auto *lds_q8_u4 = reinterpret_cast<uint4 *>(smem.u.fbuf[0]);
                                constexpr unsigned kScaleTidBase = kSubwarps * 2u;
                                #pragma unroll 1
                                for (unsigned cb = bid - 1u; cb < ctas_needed_p0b; cb += p0b_ctas)
                                {
                                    const unsigned b0 = cb * kSubwarps;
                                    const unsigned nb = min(kSubwarps, h_blocks - b0);
                                    if (tid < nb * 2u)
                                    {
                                        const uint4 qv = moe_activation_packet_device::loadPeerPublishedUint4(
                                            src_qs_u4 + b0 * 2u + tid);
                                        out_q8_u4[b0 * 2u + tid] = qv;
                                        lds_q8_u4[tid] = qv;
                                    }
                                    else if (tid >= kScaleTidBase && (tid - kScaleTidBase) < nb)
                                    {
                                        const unsigned sb = tid - kScaleTidBase;
                                        hsc[b0 + sb] = moe_activation_packet_device::loadPeerPublished(src_scales + b0 + sb);
                                    }
                                    __syncthreads();
                                    if (tid < nb)
                                    {
                                        const uint4 q0 = lds_q8_u4[tid * 2u];
                                        const uint4 q1 = lds_q8_u4[tid * 2u + 1u];
                                        std::int32_t sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.x), 0x01010101, 0);
                                        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.y), 0x01010101, sm);
                                        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.z), 0x01010101, sm);
                                        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.w), 0x01010101, sm);
                                        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.x), 0x01010101, sm);
                                        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.y), 0x01010101, sm);
                                        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.z), 0x01010101, sm);
                                        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.w), 0x01010101, sm);
                                        hsm[b0 + tid] = sm;
                                    }
                                    if (cb + p0b_ctas < ctas_needed_p0b)
                                        __syncthreads();
                                }
                            }
                            else
                            {
                                const bool f4_ok = ((reinterpret_cast<std::uintptr_t>(src_hidden) & 15u) == 0u) && ((H & 3u) == 0u);
                                for (unsigned cb = bid - 1u; cb < ctas_needed_p0b; cb += p0b_ctas)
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
                                        if (cb + p0b_ctas < ctas_needed_p0b)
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
                            }
                        }
                    }
                }
            }
        }

        // ONLY FULL-GRID BARRIER (Sync 0): scratch_header AND hq8/hsc/hsm are visible in L2!
        FastWeightedGridBarrier{M1_KARG(barrier_state)}.sync<0>();

        // Advance M=1 layer_gen AFTER Sync 0 (all CTAs already read cur_gen before Sync 0).
        if (blockIdx.x == 0u && threadIdx.x == 0u)
        {
            m1StoreBarrierWord(M1_KARG(barrier_state) + 8u, smem.sync_epochs[0]);
            if (__builtin_expect((smem.header.pad0 & 2u) != 0u, 0))
            {
                __threadfence_system();
                moe_activation_packet_device::storeSystemRelaxed64(m1LdsReturnPublication(smem.kargs_raw));
            }
        }

        const unsigned live_entries = __builtin_amdgcn_readfirstlane(
            globalWeight<std::uint32_t>(&M1_KARG(scratch_header)->live_entries));
        if (live_entries == 0u)
            return;

        // Early-exit idle CTAs and pull scratch_header into LDS on active non-zero CTAs.
        {
            const unsigned H = static_cast<unsigned>(M1_KARG(hidden_columns));
            const unsigned F = static_cast<unsigned>(M1_KARG(routed_columns));
            const unsigned gdim = gridDim.x;
            const unsigned p1_mode = m1SelectP1Mode<kFastPath, kBlockThreads>(live_entries, F, gdim);
            const unsigned p1_tiles = (p1_mode == 0u) ? ((F + 7u) >> 3u)
                                    : ((p1_mode == 1u) ? ((F + 15u) >> 4u) : ((F + 31u) >> 5u));
            const unsigned n_p1 = min(gdim, live_entries * p1_tiles);

            const unsigned p2_mode = m1SelectP2Mode<kFastPath, kBlockThreads>(live_entries, H, gdim);
            const unsigned p2_tiles = (p2_mode == 0u) ? ((H + 31u) >> 5u)
                                    : ((p2_mode == 1u) ? ((H + 63u) >> 6u) : ((H + 127u) >> 7u));
            const unsigned n_p2 = min(gdim, live_entries * p2_tiles);
            if (blockIdx.x >= n_p1 && blockIdx.x >= n_p2)
                return;
            if (blockIdx.x != 0u)
            {
                constexpr unsigned hdr_int4s = sizeof(MappedFollowerScratchHeader) >> 4u;
                if (threadIdx.x < hdr_int4s)
                {
                    const auto *src_hdr = asGlobal(reinterpret_cast<const RawInt4 *>(M1_KARG(scratch_header)));
                    asLds<RawInt4>(reinterpret_cast<RawInt4 *>(&smem.header))[threadIdx.x] = src_hdr[threadIdx.x];
                }
                __syncthreads();
            }
        }

        // =====================================================================
        // Phase 1 (bid < n_p1): Runtime-Adaptive Gate+Up+SwiGLU
        //   Fast: 8c×16q (256t low le) / 16c×(16q/8q) FP32 -> 32c×(8q/4q) direct SoA Q8
        //   Slow/Compat: 32c×4q direct SoA Q8 (256t)
        // =====================================================================
        {
            const unsigned H = static_cast<unsigned>(M1_KARG(hidden_columns));
            const unsigned F = static_cast<unsigned>(M1_KARG(routed_columns));
            const unsigned h_blocks = H >> 5u;
            const unsigned gdim = gridDim.x;
            const unsigned p1_mode = m1SelectP1Mode<kFastPath, kBlockThreads>(live_entries, F, gdim);
            const unsigned p1_col_shift = 3u + p1_mode;
            const unsigned p1_cols = 1u << p1_col_shift;
            const unsigned p1_tiles = (p1_mode == 0u) ? ((F + 7u) >> 3u)
                                    : ((p1_mode == 1u) ? ((F + 15u) >> 4u) : ((F + 31u) >> 5u));
            const bool p1_writes_fp32 = (p1_mode < 2u);
            const unsigned total_claims_p1 = live_entries * p1_tiles;
            const unsigned n_p1 = min(gdim, total_claims_p1);

            if (blockIdx.x < n_p1)
            {
                const int tid = freshTid();
                const unsigned bid = blockIdx.x;
                auto *hq8_base = reinterpret_cast<std::uint8_t *>(M1_KARG(scratch_hidden_q8));
                const auto *hq8 = reinterpret_cast<const std::int8_t *>(hq8_base);
                const auto *hsc = reinterpret_cast<const float *>(hq8_base + H);
                const auto *hsm = reinterpret_cast<const std::int32_t *>(hq8_base + H + h_blocks * sizeof(float));
                float *const gate_sw_fp32 = M1_KARG(scratch_gate_partials);
                const DeviceMoEExpertDescriptorView *experts_table = readfirstlanePtr(smem.header.experts_table);
                const unsigned expert_count = __builtin_amdgcn_readfirstlane(smem.header.expert_count);

                if constexpr (kFastPath)
                {
                    // Coalesced 16B explicit global->LDS load of hq8 + h_meta (zero flat_load!).
                    const unsigned cached_hb = min(h_blocks, kM1CachedHBlocks);
                    const unsigned utid = static_cast<unsigned>(tid);
                    if (utid < (cached_hb << 1u))
                    {
                        const RawInt4 u = asGlobal(reinterpret_cast<const RawInt4 *>(hq8))[utid];
                        asLds<RawInt4>(reinterpret_cast<RawInt4 *>(smem.u.p1.h_q8))[utid] = u;
                    }
                    if (utid < cached_hb)
                    {
                        using ExtF2 = float __attribute__((ext_vector_type(2)));
                        *asLds<ExtF2>(&smem.u.p1.h_meta[utid]) =
                            ExtF2{asGlobal(hsc)[utid], static_cast<float>(asGlobal(hsm)[utid])};
                    }

                    constexpr bool kGateIq2Lds = (GateCB == 13u || GateCB == 14u || GateCB == 15u);
                    constexpr bool kGateIq3Lds = (GateCB == 11u || GateCB == 12u);
                    constexpr bool kUpIq2xxsLds = (GateCB != UpCB && UpCB == 15u);
                    if constexpr (GateCB == 13u)
                    {
                        const auto *src = asGlobal(reinterpret_cast<const RawInt4 *>(M1_KARG_IQ(iq2s)));
                        auto *dst = asLds<RawInt4>(reinterpret_cast<RawInt4 *>(smem.u.p1.lut.iq2));
                        for (unsigned i = utid; i < 512u; i += kBlockThreads)
                            dst[i] = src[i];
                    }
                    else if constexpr (GateCB == 14u)
                    {
                        const auto *src = asGlobal(reinterpret_cast<const RawInt4 *>(M1_KARG_IQ(iq2xs)));
                        auto *dst = asLds<RawInt4>(reinterpret_cast<RawInt4 *>(smem.u.p1.lut.iq2));
                        for (unsigned i = utid; i < 256u; i += kBlockThreads)
                            dst[i] = src[i];
                    }
                    else if constexpr (GateCB == 15u)
                    {
                        const auto *src = asGlobal(reinterpret_cast<const RawInt4 *>(M1_KARG_IQ(iq2xxs)));
                        auto *dst = asLds<RawInt4>(reinterpret_cast<RawInt4 *>(smem.u.p1.lut.iq2));
                        if (utid < 128u)
                            dst[utid] = src[utid];
                    }
                    else if constexpr (GateCB == 12u)
                    {
                        const auto *src = asGlobal(reinterpret_cast<const RawInt4 *>(M1_KARG_IQ(iq3xxs)));
                        auto *dst = asLds<RawInt4>(reinterpret_cast<RawInt4 *>(smem.u.p1.lut.iq3));
                        if (utid < 64u)
                            dst[utid] = src[utid];
                    }
                    else if constexpr (GateCB == 11u)
                    {
                        const auto *src = asGlobal(reinterpret_cast<const RawInt4 *>(M1_KARG_IQ(iq3s)));
                        auto *dst = asLds<RawInt4>(reinterpret_cast<RawInt4 *>(smem.u.p1.lut.iq3));
                        if (utid < 128u)
                            dst[utid] = src[utid];
                    }
                    if constexpr (kUpIq2xxsLds)
                    {
                        const auto *src = asGlobal(reinterpret_cast<const RawInt4 *>(M1_KARG_IQ(iq2xxs)));
                        auto *dst = asLds<RawInt4>(reinterpret_cast<RawInt4 *>(smem.u.p1.lut.up_iq2xxs));
                        if (utid < 128u)
                            dst[utid] = src[utid];
                    }
                    __syncthreads();

                    const std::uint32_t *gate_iq3_lds = nullptr;
                    const uint2 *gate_iq2_lds = nullptr;
                    if constexpr (kGateIq3Lds) gate_iq3_lds = smem.u.p1.lut.iq3;
                    if constexpr (kGateIq2Lds) gate_iq2_lds = smem.u.p1.lut.iq2;
                    const std::uint64_t *gate_iq2_glb = nullptr;
                    if constexpr (GateCB == 16u) gate_iq2_glb = M1_KARG_IQ(iq1s);
                    else if constexpr (GateCB == 13u) gate_iq2_glb = M1_KARG_IQ(iq2s);
                    else if constexpr (GateCB == 14u) gate_iq2_glb = M1_KARG_IQ(iq2xs);
                    else if constexpr (GateCB == 15u) gate_iq2_glb = M1_KARG_IQ(iq2xxs);

                    const unsigned col_shift = p1_col_shift;
                    const unsigned split_shift = ((kBlockThreads == 512u) ? 8u : 7u) - col_shift;
                    const unsigned is_up = utid >> ((kBlockThreads == 512u) ? 8u : 7u);
                    const unsigned q = (utid >> col_shift) & ((1u << split_shift) - 1u);
                    const unsigned col_in = utid & (p1_cols - 1u);
                    const unsigned k_parts = min(h_blocks, static_cast<unsigned>(MoEProjectionNumericalContract::ordered_k_partitions));
                    const unsigned bpp = k_parts > 0u ? ((h_blocks + k_parts - 1u) / k_parts) : 1u;
                    const unsigned active_parts = (bpp > 0u) ? min(k_parts, (h_blocks + bpp - 1u) / bpp) : 0u;
                    const unsigned p_beg = (q * active_parts) >> split_shift;
                    const unsigned p_end = ((q + 1u) * active_parts) >> split_shift;

                    #pragma unroll 1
                    for (unsigned wi = bid; wi < total_claims_p1; wi += gdim)
                    {
                        const unsigned k = (p1_tiles == 80u) ? __umulhi(wi, 53687092u)
                                         : (p1_tiles == 40u) ? __umulhi(wi, 107374183u)
                                         : (p1_tiles == 20u) ? __umulhi(wi, 214748365u)
                                         : (wi / p1_tiles);
                        const unsigned tile = wi - k * p1_tiles;
                        const int expert = smem.header.experts[k];
                        const unsigned col = tile * p1_cols + col_in;
                        const bool col_ok = (col < F);
                        if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                            continue;

                        const auto *exp_g = asGlobal(experts_table + expert);
                        const DeviceNativeQuantisedMatrixDesc wdesc =
                            (is_up == 0u) ? exp_g->gate : exp_g->up;
                        const uint8_t *wp = readfirstlanePtr(wdesc.payload);
                        const uint16_t *ws = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.scales));
                        const uint16_t *wm = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.mins));
                        const std::uint8_t w_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(wdesc.metadata_layout));

                        if (col_ok)
                        {
                            auto dispatchRole = [&]<int CB>(
                                const std::uint32_t *iq3_l, const std::uint64_t *iq2_g, const uint2 *iq2_l) __attribute__((always_inline)) {
                                constexpr bool kDbuf = (kBlockThreads == 256u) ||
                                    (CB == 0 || CB == 4 || CB == 15 || CB == 26);
                                if constexpr (kFastIsSBCodedCapable<CB>)
                                {
                                    if (__builtin_expect(w_lay == 0x80u, 1))
                                        m1StreamPartitionsFast<CB, 1, kM1CachedHBlocks, 32u, kDbuf>(
                                            wp, ws, wm, w_lay, col, F, p_beg, p_end, bpp, h_blocks,
                                            smem.u.p1.h_q8, smem.u.p1.h_meta, hq8, hsc, hsm,
                                            iq3_l, iq2_g, iq2_l, smem.u.p1.part[is_up], col_in);
                                    else
                                        m1StreamPartitionsFast<CB, 2, kM1CachedHBlocks, 32u, kDbuf>(
                                            wp, ws, wm, w_lay, col, F, p_beg, p_end, bpp, h_blocks,
                                            smem.u.p1.h_q8, smem.u.p1.h_meta, hq8, hsc, hsm,
                                            iq3_l, iq2_g, iq2_l, smem.u.p1.part[is_up], col_in);
                                }
                                else
                                {
                                    m1StreamPartitionsFast<CB, 0, kM1CachedHBlocks, 32u, kDbuf>(
                                        wp, ws, wm, w_lay, col, F, p_beg, p_end, bpp, h_blocks,
                                        smem.u.p1.h_q8, smem.u.p1.h_meta, hq8, hsc, hsm,
                                        iq3_l, iq2_g, iq2_l, smem.u.p1.part[is_up], col_in);
                                }
                            };
                            if constexpr (GateCB == UpCB)
                                dispatchRole.template operator()<GateCB>(gate_iq3_lds, gate_iq2_glb, gate_iq2_lds);
                            else if (is_up == 0u)
                                dispatchRole.template operator()<GateCB>(gate_iq3_lds, gate_iq2_glb, gate_iq2_lds);
                            else
                            {
                                const uint2 *up_iq2_lds = nullptr;
                                if constexpr (kUpIq2xxsLds) up_iq2_lds = smem.u.p1.lut.up_iq2xxs;
                                const std::uint64_t *up_iq2_glb = nullptr;
                                if constexpr (UpCB == 15u) up_iq2_glb = M1_KARG_IQ(iq2xxs);
                                else if constexpr (UpCB == 13u) up_iq2_glb = M1_KARG_IQ(iq2s);
                                else if constexpr (UpCB == 14u) up_iq2_glb = M1_KARG_IQ(iq2xs);
                                else if constexpr (UpCB == 16u) up_iq2_glb = M1_KARG_IQ(iq1s);
                                dispatchRole.template operator()<UpCB>(nullptr, up_iq2_glb, up_iq2_lds);
                            }
                        }
                        __syncthreads();

                        if (utid < p1_cols && col_ok)
                        {
                            float gv = 0.0f, uv = 0.0f;
                            #pragma unroll 1
                            for (unsigned p = 0u; p < active_parts; ++p)
                            {
                                const float gp = smem.u.p1.part[0][p][col_in];
                                const float up = smem.u.p1.part[1][p][col_in];
                                gv = (k_parts == 1u) ? gp : device_fp32_contract::add(gv, gp);
                                uv = (k_parts == 1u) ? up : device_fp32_contract::add(uv, up);
                            }
                            if (k_parts > 1u && active_parts < k_parts)
                            {
                                gv = device_fp32_contract::add(gv, 0.0f);
                                uv = device_fp32_contract::add(uv, 0.0f);
                            }
                            const float sw = m1BranchlessSwiGLU(gv, uv);
                            if (p1_writes_fp32)
                            {
                                gate_sw_fp32[std::size_t(k) * F + col] = sw;
                            }
                            else
                            {
                                const unsigned top_k_u = static_cast<unsigned>(M1_KARG(top_k));
                                const unsigned f_blks = F >> 5u;
                                auto *ab = reinterpret_cast<std::uint8_t *>(gate_sw_fp32);
                                const std::size_t a_code_bytes = static_cast<std::size_t>(top_k_u) * F;
                                const std::size_t a_sc_bytes = static_cast<std::size_t>(top_k_u) * f_blks * sizeof(float);
                                auto *aq8 = reinterpret_cast<std::int8_t *>(ab);
                                auto *asc = reinterpret_cast<float *>(ab + a_code_bytes);
                                auto *asm_ = reinterpret_cast<std::int32_t *>(ab + a_code_bytes + a_sc_bytes);
                                const std::size_t blk = static_cast<std::size_t>(k) * f_blks + tile;
                                m1Quantize32ToSoA(sw, col_in, aq8 + std::size_t(k) * F + tile * 32u, asc + blk, asm_ + blk);
                            }
                        }
                        if (wi + gdim < total_claims_p1)
                            __syncthreads();
                    }
                }
                else
                {
                    // Slow / Compat all-19-codebook path (Q2_K(10), IQ1_M(17), Compat(255), 256t -> 32c x 4q -> SoA Q8).
                    rocm_q8_residual::NativeDecoder decoder(m1LdsIqTables(smem.kargs_raw));
                    const unsigned cached_hb = min(h_blocks, kM1CachedHBlocks);
                    if (static_cast<unsigned>(tid) < cached_hb)
                    {
                        const uint4 u0 = loadSAddrU4(hq8, static_cast<unsigned>(tid) * 32u);
                        const uint4 u1 = loadSAddrU4(hq8, static_cast<unsigned>(tid) * 32u + 16u);
                        auto *dst4 = reinterpret_cast<uint4 *>(smem.u.slow.slow_q8[tid].codes);
                        dst4[0] = u0;
                        dst4[1] = u1;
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
                    for (unsigned wi = bid; wi < total_claims_p1; wi += gdim)
                    {
                        const unsigned k = wi / p1_tiles;
                        const unsigned tile32 = wi - k * p1_tiles;
                        const int expert = smem.header.experts[k];
                        const unsigned col = tile32 * 32u + col32;
                        const bool col_ok = (col < F);
                        if (expert < 0 || static_cast<unsigned>(expert) >= expert_count)
                            continue;

                        const auto *exp_g = asGlobal(experts_table + expert);
                        const DeviceNativeQuantisedMatrixDesc wdesc =
                            (is_up == 0u) ? exp_g->gate : exp_g->up;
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
                            const unsigned top_k_u = static_cast<unsigned>(M1_KARG(top_k));
                            const unsigned f_blocks = F >> 5u;
                            auto *ab = reinterpret_cast<std::uint8_t *>(gate_sw_fp32);
                            const std::uint32_t a_code_bytes = top_k_u * F;
                            const std::uint32_t a_sc_bytes = top_k_u * f_blocks * static_cast<std::uint32_t>(sizeof(float));
                            auto *aq8 = reinterpret_cast<std::int8_t *>(ab);
                            auto *asc = reinterpret_cast<float *>(ab + a_code_bytes);
                            auto *asm_ = reinterpret_cast<std::int32_t *>(ab + a_code_bytes + a_sc_bytes);
                            const std::size_t blk = static_cast<std::size_t>(k) * f_blocks + tile32;
                            m1Quantize32ToSoA(sw, col32, aq8 + std::size_t(k) * F + tile32 * 32u, asc + blk, asm_ + blk);
                        }
                        if (wi + gdim < total_claims_p1)
                            __syncthreads();
                    }
                }

                // Producer-only Sync 1 arrival (only n_p1 CTAs arrive!).
                m1BarrierArriveWeighted(M1_KARG(barrier_state) + 6u, bid, n_p1, /*drain_vm=*/true);
            }
        }

        // Producer-only Sync 1 wait (only P2 CTAs wait for n_p1 arrivals; excess P1 CTAs exit now!).
        {
            const unsigned H = static_cast<unsigned>(M1_KARG(hidden_columns));
            const unsigned gdim = gridDim.x;
            const unsigned p2_mode = m1SelectP2Mode<kFastPath, kBlockThreads>(live_entries, H, gdim);
            const unsigned p2_tiles = (p2_mode == 0u) ? ((H + 31u) >> 5u)
                                    : ((p2_mode == 1u) ? ((H + 63u) >> 6u) : ((H + 127u) >> 7u));
            const unsigned n_p2 = min(gdim, live_entries * p2_tiles);
            if (blockIdx.x >= n_p2)
                return;
            m1BarrierWaitEpoch(M1_KARG(barrier_state) + 6u, smem.sync_epochs[1],
                               /*invalidate_l1=*/true, /*join_workgroup=*/true);
        }

        // =====================================================================
        // Phase 2 (bid < n_p2): Runtime-Adaptive Down + Block 0 Hoisted PCIe ReturnDesc
        //   Fast: 32c x 16q (le=1) / 64c x 8q / 128c x 4q (le>=2, ZERO quantize!)
        //   Slow/Compat: 64c x 4q (256t, ZERO quantize!)
        // =====================================================================
        {
            const int tid = freshTid();
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned H = static_cast<unsigned>(M1_KARG(hidden_columns));
            const unsigned F = static_cast<unsigned>(M1_KARG(routed_columns));
            const unsigned f_blocks = F >> 5u;
            const unsigned p2_mode = m1SelectP2Mode<kFastPath, kBlockThreads>(live_entries, H, gdim);
            const unsigned dn_col_shift = 5u + p2_mode;
            const unsigned dn_cols = 1u << dn_col_shift;
            const unsigned dn_split_shift = ((kBlockThreads == 512u) ? 9u : 8u) - dn_col_shift;
            const unsigned tiles_h = (p2_mode == 0u) ? ((H + 31u) >> 5u)
                                   : ((p2_mode == 1u) ? ((H + 63u) >> 6u) : ((H + 127u) >> 7u));
            const unsigned total_claims_p2 = live_entries * tiles_h;
            const unsigned n_p2 = min(gdim, total_claims_p2);
            const float *const gate_sw_fp32 = M1_KARG(scratch_gate_partials);

            // Issue Block 0's 80B PCIe return_descriptor store (and le==1 speculative wide_flags=0) NOW
            // so both overlap 100% with P2 weight streaming and drain for FREE at Sync 2!
            if (bid == 0u && static_cast<unsigned>(tid) < Phase0BurstLds::kDescWords)
            {
                const std::uint32_t bank = moeOverlayActivationBufferIndex(M1_KARG_RET_PKT(stage_ordinal));
                auto *dst_ret = reinterpret_cast<std::uint64_t *>(
                    &M1_KARG_RET_PKT(control)->buffers[bank].return_descriptor);
                __builtin_nontemporal_store(smem.ret_desc_words[tid], dst_ret + tid);
            }
            if constexpr (kFastPath)
            {
                if (bid == 0u && static_cast<unsigned>(tid) == Phase0BurstLds::kDescWords &&
                    live_entries == 1u && ((smem.header.pad0 & 4u) != 0u))
                {
                    const int orig0 = smem.header.original_slots[0];
                    const unsigned slot_cap =
                        static_cast<unsigned>(M1_KARG_RET_VIEW(route_slot_capacity));
                    std::int32_t *wide_flags = M1_KARG_RET_VIEW(row_wide_flags);
                    float *dst_ret_slot =
                        M1_KARG_RET_VIEW(canonical_route_contributions_fp32) +
                        std::size_t(orig0) * H;
                    if (orig0 >= 0 && static_cast<unsigned>(orig0) < slot_cap &&
                        wide_flags != nullptr && ((H & 31u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(dst_ret_slot) & 15u) == 0u))
                    {
                        __builtin_nontemporal_store(0, wide_flags);
                    }
                }
            }

            const unsigned utid = static_cast<unsigned>(tid);
            const unsigned q = utid >> dn_col_shift;
            const unsigned col_in = utid & (dn_cols - 1u);
            const DeviceMoEExpertDescriptorView *experts_table = readfirstlanePtr(smem.header.experts_table);
            const unsigned expert_count = __builtin_amdgcn_readfirstlane(smem.header.expert_count);
            float *mapped_out =
                ((smem.header.pad0 & 4u) != 0u)
                    ? reinterpret_cast<float *>(M1_KARG(scratch_row_fixed32))
                    : M1_KARG_RET_VIEW(canonical_route_contributions_fp32);
            const unsigned k_parts = min(f_blocks, static_cast<unsigned>(MoEProjectionNumericalContract::ordered_k_partitions));
            const unsigned bpp = k_parts > 0u ? ((f_blocks + k_parts - 1u) / k_parts) : 1u;
            const unsigned active_parts = (bpp > 0u) ? min(k_parts, (f_blocks + bpp - 1u) / bpp) : 0u;
            const unsigned p_beg = (q * active_parts) >> dn_split_shift;
            const unsigned p_end = ((q + 1u) * active_parts) >> dn_split_shift;

            if constexpr (kFastPath)
            {
                constexpr bool kDnIq2Lds = (DownCB == 13u || DownCB == 14u || DownCB == 15u);
                constexpr bool kDnIq3Lds = (DownCB == 11u || DownCB == 12u);
                if constexpr (DownCB == 13u)
                {
                    const auto *src = asGlobal(reinterpret_cast<const RawInt4 *>(M1_KARG_IQ(iq2s)));
                    auto *dst = asLds<RawInt4>(reinterpret_cast<RawInt4 *>(smem.u.p2.lut.iq2));
                    for (unsigned i = utid; i < 512u; i += kBlockThreads)
                        dst[i] = src[i];
                }
                else if constexpr (DownCB == 14u)
                {
                    const auto *src = asGlobal(reinterpret_cast<const RawInt4 *>(M1_KARG_IQ(iq2xs)));
                    auto *dst = asLds<RawInt4>(reinterpret_cast<RawInt4 *>(smem.u.p2.lut.iq2));
                    for (unsigned i = utid; i < 256u; i += kBlockThreads)
                        dst[i] = src[i];
                }
                else if constexpr (DownCB == 15u)
                {
                    const auto *src = asGlobal(reinterpret_cast<const RawInt4 *>(M1_KARG_IQ(iq2xxs)));
                    auto *dst = asLds<RawInt4>(reinterpret_cast<RawInt4 *>(smem.u.p2.lut.iq2));
                    if (utid < 128u)
                        dst[utid] = src[utid];
                }
                else if constexpr (DownCB == 12u)
                {
                    const auto *src = asGlobal(reinterpret_cast<const RawInt4 *>(M1_KARG_IQ(iq3xxs)));
                    auto *dst = asLds<RawInt4>(reinterpret_cast<RawInt4 *>(smem.u.p2.lut.iq3));
                    if (utid < 64u)
                        dst[utid] = src[utid];
                }
                else if constexpr (DownCB == 11u)
                {
                    const auto *src = asGlobal(reinterpret_cast<const RawInt4 *>(M1_KARG_IQ(iq3s)));
                    auto *dst = asLds<RawInt4>(reinterpret_cast<RawInt4 *>(smem.u.p2.lut.iq3));
                    if (utid < 128u)
                        dst[utid] = src[utid];
                }
                if constexpr (kDnIq2Lds || kDnIq3Lds)
                    __syncthreads();

                const std::uint32_t *dn_iq3_lds = nullptr;
                const uint2 *dn_iq2_lds = nullptr;
                if constexpr (kDnIq3Lds) dn_iq3_lds = smem.u.p2.lut.iq3;
                if constexpr (kDnIq2Lds) dn_iq2_lds = smem.u.p2.lut.iq2;
                const std::uint64_t *dn_iq2_glb = nullptr;
                if constexpr (DownCB == 16u) dn_iq2_glb = M1_KARG_IQ(iq1s);
                else if constexpr (DownCB == 13u) dn_iq2_glb = M1_KARG_IQ(iq2s);
                else if constexpr (DownCB == 14u) dn_iq2_glb = M1_KARG_IQ(iq2xs);
                else if constexpr (DownCB == 15u) dn_iq2_glb = M1_KARG_IQ(iq2xxs);

                const bool p1_wrote_fp32 = (m1SelectP1Mode<kFastPath, kBlockThreads>(live_entries, F, gdim) < 2u);
                const unsigned top_k_u = static_cast<unsigned>(M1_KARG(top_k));
                const auto *ab = reinterpret_cast<const std::uint8_t *>(gate_sw_fp32);
                const std::uint32_t a_code_bytes = top_k_u * F;
                const std::uint32_t a_sc_bytes = top_k_u * f_blocks * static_cast<std::uint32_t>(sizeof(float));

                int cached_k = -1;
                #pragma unroll 1
                for (unsigned wi = bid; wi < total_claims_p2; wi += gdim)
                {
                    const unsigned k = (tiles_h == 80u) ? __umulhi(wi, 53687092u)
                                     : (tiles_h == 40u) ? __umulhi(wi, 107374183u)
                                     : (tiles_h == 20u) ? __umulhi(wi, 214748365u)
                                     : (wi / tiles_h);
                    const unsigned first_c = (wi - k * tiles_h) * dn_cols;
                    const unsigned col = first_c + col_in;
                    const bool col_ok = (col < H);
                    const int orig_slot = smem.header.original_slots[k];
                    if (orig_slot < 0 ||
                        static_cast<unsigned>(orig_slot) >=
                            static_cast<unsigned>(M1_KARG_RET_VIEW(route_slot_capacity)))
                        continue;

                    const int expert = smem.header.experts[k];
                    const bool valid_exp = (expert >= 0 && static_cast<unsigned>(expert) < expert_count);
                    const auto *aq8_k = reinterpret_cast<const std::int8_t *>(ab) + std::size_t(k) * F;
                    const auto *asc_k = reinterpret_cast<const float *>(ab + a_code_bytes) + std::size_t(k) * f_blocks;
                    const auto *asm_k = reinterpret_cast<const std::int32_t *>(ab + a_code_bytes + a_sc_bytes) + std::size_t(k) * f_blocks;

                    if (valid_exp && static_cast<int>(k) != cached_k)
                    {
                        const unsigned q_blks = min(f_blocks, kM1CachedFBlocks);
                        const unsigned ctid = static_cast<unsigned>(freshTid());
                        if (p1_wrote_fp32)
                        {
                            const unsigned csub = ctid >> 5u;
                            const unsigned cl32 = ctid & 31u;
                            const float *src_sw = gate_sw_fp32 + std::size_t(k) * F;
                            #pragma unroll 1
                            for (unsigned b = csub; b < q_blks; b += kSubwarps)
                                m1Quantize32ToLds(asGlobal(src_sw)[b * 32u + cl32], cl32,
                                                  smem.u.p2.f_q8[b], &smem.u.p2.f_meta[b]);
                        }
                        else
                        {
                            if (ctid < (q_blks << 1u))
                            {
                                const RawInt4 u = asGlobal(reinterpret_cast<const RawInt4 *>(aq8_k))[ctid];
                                asLds<RawInt4>(reinterpret_cast<RawInt4 *>(smem.u.p2.f_q8))[ctid] = u;
                            }
                            else if (ctid >= 128u && (ctid - 128u) < q_blks)
                            {
                                using ExtF2 = float __attribute__((ext_vector_type(2)));
                                const unsigned b = ctid - 128u;
                                *asLds<ExtF2>(&smem.u.p2.f_meta[b]) =
                                    ExtF2{asGlobal(asc_k)[b], static_cast<float>(asGlobal(asm_k)[b])};
                            }
                        }
                        __syncthreads();
                        cached_k = static_cast<int>(k);
                    }

                    if (valid_exp && col_ok)
                    {
                        const DeviceNativeQuantisedMatrixDesc wdesc = asGlobal(experts_table + expert)->down;
                        const uint8_t *wp = readfirstlanePtr(wdesc.payload);
                        const uint16_t *ws = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.scales));
                        const uint16_t *wm = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.mins));
                        const std::uint8_t w_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(wdesc.metadata_layout));
                        constexpr bool kDnDbuf = (kBlockThreads == 256u) ||
                            (DownCB == 0u || DownCB == 4u || DownCB == 15u || DownCB == 26u);
                        if constexpr (kFastIsSBCodedCapable<DownCB>)
                        {
                            if (__builtin_expect(w_lay == 0x80u, 1))
                                m1StreamPartitionsFast<DownCB, 1, kM1CachedFBlocks, kMaxDnCols, kDnDbuf>(
                                    wp, ws, wm, w_lay, col, H, p_beg, p_end, bpp, f_blocks,
                                    smem.u.p2.f_q8, smem.u.p2.f_meta, aq8_k, asc_k, asm_k,
                                    dn_iq3_lds, dn_iq2_glb, dn_iq2_lds, smem.u.p2.part, col_in);
                            else
                                m1StreamPartitionsFast<DownCB, 2, kM1CachedFBlocks, kMaxDnCols, kDnDbuf>(
                                    wp, ws, wm, w_lay, col, H, p_beg, p_end, bpp, f_blocks,
                                    smem.u.p2.f_q8, smem.u.p2.f_meta, aq8_k, asc_k, asm_k,
                                    dn_iq3_lds, dn_iq2_glb, dn_iq2_lds, smem.u.p2.part, col_in);
                        }
                        else
                        {
                            m1StreamPartitionsFast<DownCB, 0, kM1CachedFBlocks, kMaxDnCols, kDnDbuf>(
                                wp, ws, wm, w_lay, col, H, p_beg, p_end, bpp, f_blocks,
                                smem.u.p2.f_q8, smem.u.p2.f_meta, aq8_k, asc_k, asm_k,
                                dn_iq3_lds, dn_iq2_glb, dn_iq2_lds, smem.u.p2.part, col_in);
                        }
                    }
                    __syncthreads();

                    if (q == 0u)
                    {
                        const std::uint32_t pad0_now = __builtin_amdgcn_readfirstlane(
                            *static_cast<const volatile std::uint32_t *>(&smem.header.pad0));
                        const unsigned zv = pad0_now >> 31u;
                        const unsigned kp_q = k_parts + zv;
                        const unsigned ap_q = active_parts + zv;
                        float out_val = 0.0f;
                        if (valid_exp && col_ok)
                        {
                            float raw = 0.0f;
                            #pragma unroll 1
                            for (unsigned p = 0u; p < ap_q; ++p)
                            {
                                const float pv = smem.u.p2.part[p][col_in];
                                raw = (kp_q == 1u) ? pv : device_fp32_contract::add(raw, pv);
                            }
                            if (kp_q > 1u && ap_q < kp_q)
                                raw = device_fp32_contract::add(raw, 0.0f);
                            out_val = rocm_native_quantised_weight_route_rn(smem.header.weights[k], raw);
                        }
                        if ((pad0_now & 4u) != 0u)
                        {
                            const std::uint32_t le_now = __builtin_amdgcn_readfirstlane(
                                *static_cast<const volatile std::uint32_t *>(&smem.header.live_entries));
                            const std::int32_t qval = col_ok
                                ? moe_activation_packet_device::quantizePrefillFixed32(out_val)
                                : 0;
                            if (le_now == 1u)
                            {
                                if (col_ok)
                                    asGlobal(reinterpret_cast<std::int32_t *>(mapped_out))[col] = qval;
                                // Speculative direct-to-PCIe int16 pack (overlaps 100% with P2 HBM2 streaming;
                                // rare >int16 overflow sets pad0 bit 16 for exact Phase-3 int32 rewrite!).
                                float *const dst_slot =
                                    M1_KARG_RET_VIEW(canonical_route_contributions_fp32) +
                                    std::size_t(orig_slot) * H;
                                std::int32_t *const wide_flags = M1_KARG_RET_VIEW(row_wide_flags);
                                const bool le1_spec_ok =
                                    __builtin_amdgcn_readfirstlane(
                                        ((wide_flags != nullptr) && ((H & 31u) == 0u) &&
                                         ((reinterpret_cast<std::uintptr_t>(dst_slot) & 15u) == 0u) &&
                                         (zv == 0u)) ? 1u : 0u) != 0u;
                                if (le1_spec_ok)
                                {
                                    const bool is_w = col_ok && ((static_cast<std::uint32_t>(qval) + 32768u) > 65535u);
                                    if (__builtin_expect(__ballot(is_w) != 0ULL, 0))
                                    {
                                        if ((col_in & 31u) == 0u)
                                        {
                                            __hip_atomic_fetch_or(
                                                asGlobal(&M1_KARG(scratch_header)->pad0),
                                                1u << 16u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                                        }
                                    }
                                    const unsigned col_st = static_cast<unsigned>(freshTid()) & (dn_cols - 1u);
                                    const unsigned sub32 = col_st >> 5u;
                                    const unsigned l32 = col_st & 31u;
                                    const unsigned first_sub = first_c + sub32 * 32u;
                                    if (first_sub + 32u <= H)
                                    {
                                        auto *lds_q = reinterpret_cast<std::int32_t *>(smem.u.p2.part[0]);
                                        lds_q[col_in] = qval;
#if defined(__HIP_DEVICE_COMPILE__)
                                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                                        if (l32 < 4u)
                                        {
                                            using ExtUint4 = std::uint32_t __attribute__((ext_vector_type(4)));
                                            const std::int32_t *qp = lds_q + sub32 * 32u + l32 * 8u;
                                            const std::uint32_t p0 =
                                                static_cast<std::uint32_t>(static_cast<std::uint16_t>(qp[0])) |
                                                (static_cast<std::uint32_t>(static_cast<std::uint16_t>(qp[1])) << 16u);
                                            const std::uint32_t p1 =
                                                static_cast<std::uint32_t>(static_cast<std::uint16_t>(qp[2])) |
                                                (static_cast<std::uint32_t>(static_cast<std::uint16_t>(qp[3])) << 16u);
                                            const std::uint32_t p2 =
                                                static_cast<std::uint32_t>(static_cast<std::uint16_t>(qp[4])) |
                                                (static_cast<std::uint32_t>(static_cast<std::uint16_t>(qp[5])) << 16u);
                                            const std::uint32_t p3 =
                                                static_cast<std::uint32_t>(static_cast<std::uint16_t>(qp[6])) |
                                                (static_cast<std::uint32_t>(static_cast<std::uint16_t>(qp[7])) << 16u);
                                            __builtin_nontemporal_store(
                                                ExtUint4{p0, p1, p2, p3},
                                                reinterpret_cast<ExtUint4 *>(dst_slot) + (first_sub >> 3u) + l32);
                                        }
#if defined(__HIP_DEVICE_COMPILE__)
                                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                                    }
                                }
                            }
                            else if (col_ok && qval != 0)
                            {
                                __hip_atomic_fetch_add(
                                    asGlobal(reinterpret_cast<std::int32_t *>(mapped_out)) + col,
                                    qval,
                                    __ATOMIC_RELAXED,
                                    __HIP_MEMORY_SCOPE_AGENT);
                            }
                        }
                        else
                        {
                            const unsigned col_st = static_cast<unsigned>(freshTid()) & (dn_cols - 1u);
                            const unsigned sub32 = col_st >> 5u;
                            const unsigned l32 = col_st & 31u;
                            const bool mapped_aligned =
                                __builtin_amdgcn_readfirstlane(
                                    (((reinterpret_cast<std::uintptr_t>(mapped_out) & 15u) == 0u) && ((H & 3u) == 0u) && (zv == 0u)) ? 1u : 0u) != 0u;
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
                    }
                    if (wi + gdim < total_claims_p2)
                        __syncthreads();
                }
            }
            else
            {
                // Slow / Compat Down path (Q2_K(10), IQ1_M(17), Compat(255), 256t -> 64c x 4q, ZERO quantize).
                rocm_q8_residual::NativeDecoder decoder(m1LdsIqTables(smem.kargs_raw));
                const unsigned top_k_u = static_cast<unsigned>(M1_KARG(top_k));
                const auto *ab = reinterpret_cast<const std::uint8_t *>(gate_sw_fp32);
                const std::size_t a_code_bytes = static_cast<std::size_t>(top_k_u) * F;
                const std::size_t a_sc_bytes = static_cast<std::size_t>(top_k_u) * f_blocks * sizeof(float);
                const auto *aq8 = reinterpret_cast<const std::int8_t *>(ab);
                const auto *asc = reinterpret_cast<const float *>(ab + a_code_bytes);
                const auto *asm_ = reinterpret_cast<const std::int32_t *>(ab + a_code_bytes + a_sc_bytes);

                int cached_k = -1;
                #pragma unroll 1
                for (unsigned wi = bid; wi < total_claims_p2; wi += gdim)
                {
                    const unsigned k = wi / tiles_h;
                    const unsigned first_c = (wi - k * tiles_h) * dn_cols;
                    const unsigned col = first_c + col_in;
                    const bool col_ok = (col < H);
                    const int orig_slot = smem.header.original_slots[k];
                    if (orig_slot < 0 ||
                        static_cast<unsigned>(orig_slot) >=
                            static_cast<unsigned>(M1_KARG_RET_VIEW(route_slot_capacity)))
                        continue;
                    const int expert = smem.header.experts[k];
                    const bool valid_exp = (expert >= 0 && static_cast<unsigned>(expert) < expert_count);
                    if (valid_exp && static_cast<int>(k) != cached_k)
                    {
                        const unsigned q_blks = min(f_blocks, kM1CachedHBlocks);
                        const unsigned ctid = static_cast<unsigned>(freshTid());
                        if (ctid < q_blks)
                        {
                            const std::size_t blk = static_cast<std::size_t>(k) * f_blocks + ctid;
                            const uint4 u0 = loadSAddrU4(aq8, static_cast<std::uint32_t>(blk * 32u));
                            const uint4 u1 = loadSAddrU4(aq8, static_cast<std::uint32_t>(blk * 32u + 16u));
                            auto *dst4 = reinterpret_cast<uint4 *>(smem.u.slow.slow_q8[ctid].codes);
                            dst4[0] = u0;
                            dst4[1] = u1;
                            smem.u.slow.slow_q8[ctid].scale = asc[blk];
                            smem.u.slow.slow_q8[ctid].sum = asm_[blk];
                        }
                        __syncthreads();
                        cached_k = static_cast<int>(k);
                    }
                    if (valid_exp && col_ok)
                    {
                        const DeviceNativeQuantisedMatrixDesc wdesc = asGlobal(experts_table + expert)->down;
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
                        const std::uint32_t pad0_now = __builtin_amdgcn_readfirstlane(
                            *static_cast<const volatile std::uint32_t *>(&smem.header.pad0));
                        const unsigned zv = pad0_now >> 31u;
                        const unsigned kp_q = k_parts + zv;
                        const unsigned ap_q = active_parts + zv;
                        float out_val = 0.0f;
                        if (valid_exp && col_ok)
                        {
                            float raw = 0.0f;
                            for (unsigned p = 0u; p < ap_q; ++p)
                                raw = (kp_q == 1u) ? smem.u.slow.part.dn[p][col_in] : device_fp32_contract::add(raw, smem.u.slow.part.dn[p][col_in]);
                            if (kp_q > 1u && ap_q < kp_q)
                                raw = device_fp32_contract::add(raw, 0.0f);
                            out_val = rocm_native_quantised_weight_route_rn(smem.header.weights[k], raw);
                        }
                        if ((pad0_now & 4u) != 0u)
                        {
                            if (col_ok)
                            {
                                const std::int32_t qval =
                                    moe_activation_packet_device::quantizePrefillFixed32(out_val);
                                const std::uint32_t le_now = __builtin_amdgcn_readfirstlane(
                                    *static_cast<const volatile std::uint32_t *>(&smem.header.live_entries));
                                if (le_now == 1u)
                                {
                                    asGlobal(reinterpret_cast<std::int32_t *>(mapped_out))[col] = qval;
                                }
                                else if (qval != 0)
                                {
                                    __hip_atomic_fetch_add(
                                        asGlobal(reinterpret_cast<std::int32_t *>(mapped_out)) + col,
                                        qval,
                                        __ATOMIC_RELAXED,
                                        __HIP_MEMORY_SCOPE_AGENT);
                                }
                            }
                        }
                        else
                        {
                            const unsigned col_st = static_cast<unsigned>(freshTid()) & (dn_cols - 1u);
                            const unsigned sub32 = col_st >> 5u;
                            const unsigned l32 = col_st & 31u;
                            const bool mapped_aligned =
                                __builtin_amdgcn_readfirstlane(
                                    (((reinterpret_cast<std::uintptr_t>(mapped_out) & 15u) == 0u) && ((H & 3u) == 0u) && (zv == 0u)) ? 1u : 0u) != 0u;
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
                    }
                    if (wi + gdim < total_claims_p2)
                        __syncthreads();
                }
            }

            // Fire-and-forget producer-only Sync 2 arrival (drains all PCIe Down & ReturnDesc stores!).
            m1BarrierArriveWeighted(M1_KARG(barrier_state) + 7u, bid, n_p2, /*drain_vm=*/true);
        }

        if (blockIdx.x != 0u)
            return;

        const bool use_fixed_ret =
            ((smem.header.pad0 & 4u) != 0u) &&
            (M1_KARG(scratch_row_fixed32) != nullptr);

        // Only Block 0 waits for n_p2 arrivals (no workgroupJoin needed on FP32 path;
        // on FixedPoint32Adaptive16 path all Block 0 threads join to pack 5 KB int16!).
        m1BarrierWaitEpoch(M1_KARG(barrier_state) + 7u, smem.sync_epochs[2],
                           /*invalidate_l1=*/use_fixed_ret, /*join_workgroup=*/use_fixed_ret);

        if (use_fixed_ret)
        {
            const unsigned tid = threadIdx.x;
            const unsigned H = static_cast<unsigned>(M1_KARG(hidden_columns));
            const int orig0 = smem.header.original_slots[0];
            const unsigned slot_cap =
                static_cast<unsigned>(M1_KARG_RET_VIEW(route_slot_capacity));
            float *dst_slot = (orig0 >= 0 && static_cast<unsigned>(orig0) < slot_cap)
                ? (M1_KARG_RET_VIEW(canonical_route_contributions_fp32) + std::size_t(orig0) * H)
                : nullptr;
            std::int32_t *wide_flags = M1_KARG_RET_VIEW(row_wide_flags);
            const std::uint32_t pad0_post = __builtin_amdgcn_readfirstlane(
                globalWeight<std::uint32_t>(&M1_KARG(scratch_header)->pad0));
            const bool le1_spec_done =
                kFastPath && (live_entries == 1u) && (dst_slot != nullptr) &&
                (wide_flags != nullptr) && ((H & 31u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(dst_slot) & 15u) == 0u) &&
                ((pad0_post & (1u << 16u)) == 0u);
            if (!le1_spec_done)
            {
            if (dst_slot != nullptr)
            {
                const auto *rf = M1_KARG(scratch_row_fixed32);
                const bool aligned_vec16 = ((H & 7u) == 0u) && (wide_flags != nullptr) &&
                    (((reinterpret_cast<std::uintptr_t>(rf) |
                       reinterpret_cast<std::uintptr_t>(dst_slot)) & 15u) == 0u);
                const unsigned chunks = H >> 3u;
                if (aligned_vec16 && chunks <= (kBlockThreads * 2u))
                {
                    // Single-pass 16B vectorized L2 load -> register wide check -> 16B NT PCIe burst
                    // (covers up to H <= 4096, including H=2560 chunks=320, without 2-pass scalar L2 reload).
                    using ExtInt4 = std::int32_t __attribute__((ext_vector_type(4)));
                    using ExtUint4 = std::uint32_t __attribute__((ext_vector_type(4)));
                    const auto *rf4 = reinterpret_cast<const ExtInt4 *>(rf);
                    auto is_wide4 = [](const ExtInt4 &v) -> int {
                        return ((static_cast<std::uint32_t>(v[0]) + 32768u) > 65535u ||
                                (static_cast<std::uint32_t>(v[1]) + 32768u) > 65535u ||
                                (static_cast<std::uint32_t>(v[2]) + 32768u) > 65535u ||
                                (static_cast<std::uint32_t>(v[3]) + 32768u) > 65535u) ? 1 : 0;
                    };
                    auto store_chunk = [&](unsigned c, const ExtInt4 &a, const ExtInt4 &b, int wide) {
                        if (!wide)
                        {
                            const std::uint32_t p0 =
                                static_cast<std::uint32_t>(static_cast<std::uint16_t>(a[0])) |
                                (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a[1])) << 16u);
                            const std::uint32_t p1 =
                                static_cast<std::uint32_t>(static_cast<std::uint16_t>(a[2])) |
                                (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a[3])) << 16u);
                            const std::uint32_t p2 =
                                static_cast<std::uint32_t>(static_cast<std::uint16_t>(b[0])) |
                                (static_cast<std::uint32_t>(static_cast<std::uint16_t>(b[1])) << 16u);
                            const std::uint32_t p3 =
                                static_cast<std::uint32_t>(static_cast<std::uint16_t>(b[2])) |
                                (static_cast<std::uint32_t>(static_cast<std::uint16_t>(b[3])) << 16u);
                            __builtin_nontemporal_store(
                                ExtUint4{p0, p1, p2, p3},
                                reinterpret_cast<ExtUint4 *>(dst_slot) + c);
                        }
                        else
                        {
                            auto *dst_i4 = reinterpret_cast<ExtInt4 *>(dst_slot);
                            __builtin_nontemporal_store(a, dst_i4 + c * 2u);
                            __builtin_nontemporal_store(b, dst_i4 + c * 2u + 1u);
                        }
                    };
                    ExtInt4 v0a{0, 0, 0, 0}, v1a{0, 0, 0, 0};
                    ExtInt4 v0b{0, 0, 0, 0}, v1b{0, 0, 0, 0};
                    int local_wide = 0;
                    const unsigned c1 = tid + kBlockThreads;
                    if (tid < chunks)
                    {
                        v0a = globalWeight<ExtInt4>(rf4 + tid * 2u);
                        v1a = globalWeight<ExtInt4>(rf4 + tid * 2u + 1u);
                        local_wide |= is_wide4(v0a) | is_wide4(v1a);
                    }
                    if (c1 < chunks)
                    {
                        v0b = globalWeight<ExtInt4>(rf4 + c1 * 2u);
                        v1b = globalWeight<ExtInt4>(rf4 + c1 * 2u + 1u);
                        local_wide |= is_wide4(v0b) | is_wide4(v1b);
                    }
                    const int any_wide = __syncthreads_or(local_wide);
                    if (tid == 0u)
                        __builtin_nontemporal_store(any_wide ? 1 : 0, wide_flags);
                    if (tid < chunks)
                        store_chunk(tid, v0a, v1a, any_wide);
                    if (c1 < chunks)
                        store_chunk(c1, v0b, v1b, any_wide);
                }
                else if (((H & 1u) == 0u) && (wide_flags != nullptr) &&
                         (((reinterpret_cast<std::uintptr_t>(rf) |
                            reinterpret_cast<std::uintptr_t>(dst_slot)) & 3u) == 0u))
                {
                    int local_wide = 0;
                    #pragma unroll 1
                    for (unsigned col = tid; col < H; col += kBlockThreads)
                    {
                        const std::int32_t v = globalWeight<std::int32_t>(rf + col);
                        if (v < -32768 || v > 32767)
                            local_wide = 1;
                    }
                    const int any_wide = __syncthreads_or(local_wide);
                    if (tid == 0u)
                        __builtin_nontemporal_store(any_wide ? 1 : 0, wide_flags);
                    if (!any_wide)
                    {
                        if (aligned_vec16)
                        {
                            using ExtInt4 = std::int32_t __attribute__((ext_vector_type(4)));
                            using ExtUint4 = std::uint32_t __attribute__((ext_vector_type(4)));
                            const auto *rf4 = reinterpret_cast<const ExtInt4 *>(rf);
                            auto *dst_u4 = reinterpret_cast<ExtUint4 *>(dst_slot);
                            #pragma unroll 1
                            for (unsigned c = tid; c < chunks; c += kBlockThreads)
                            {
                                const ExtInt4 v0 = globalWeight<ExtInt4>(rf4 + c * 2u);
                                const ExtInt4 v1 = globalWeight<ExtInt4>(rf4 + c * 2u + 1u);
                                const std::uint32_t p0 =
                                    static_cast<std::uint32_t>(static_cast<std::uint16_t>(v0[0])) |
                                    (static_cast<std::uint32_t>(static_cast<std::uint16_t>(v0[1])) << 16u);
                                const std::uint32_t p1 =
                                    static_cast<std::uint32_t>(static_cast<std::uint16_t>(v0[2])) |
                                    (static_cast<std::uint32_t>(static_cast<std::uint16_t>(v0[3])) << 16u);
                                const std::uint32_t p2 =
                                    static_cast<std::uint32_t>(static_cast<std::uint16_t>(v1[0])) |
                                    (static_cast<std::uint32_t>(static_cast<std::uint16_t>(v1[1])) << 16u);
                                const std::uint32_t p3 =
                                    static_cast<std::uint32_t>(static_cast<std::uint16_t>(v1[2])) |
                                    (static_cast<std::uint32_t>(static_cast<std::uint16_t>(v1[3])) << 16u);
                                __builtin_nontemporal_store(ExtUint4{p0, p1, p2, p3}, dst_u4 + c);
                            }
                        }
                        else
                        {
                            const unsigned pairs = H >> 1u;
                            auto *dst_u32 = reinterpret_cast<std::uint32_t *>(dst_slot);
                            #pragma unroll 1
                            for (unsigned p = tid; p < pairs; p += kBlockThreads)
                            {
                                const std::int32_t v0 = globalWeight<std::int32_t>(rf + p * 2u);
                                const std::int32_t v1 = globalWeight<std::int32_t>(rf + p * 2u + 1u);
                                const std::uint32_t pk =
                                    static_cast<std::uint32_t>(static_cast<std::uint16_t>(v0)) |
                                    (static_cast<std::uint32_t>(static_cast<std::uint16_t>(v1)) << 16u);
                                __builtin_nontemporal_store(pk, dst_u32 + p);
                            }
                        }
                    }
                    else
                    {
                        auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst_slot);
                        #pragma unroll 1
                        for (unsigned col = tid; col < H; col += kBlockThreads)
                            __builtin_nontemporal_store(globalWeight<std::int32_t>(rf + col), dst_i32 + col);
                    }
                }
                else
                {
                    if (tid == 0u && wide_flags != nullptr)
                        __builtin_nontemporal_store(1, wide_flags);
                    auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst_slot);
                    #pragma unroll 1
                    for (unsigned col = tid; col < H; col += kBlockThreads)
                        __builtin_nontemporal_store(globalWeight<std::int32_t>(rf + col), dst_i32 + col);
                }
            }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#else
            __threadfence_system();
#endif
            __syncthreads();
            } // !le1_spec_done
        }

        // =====================================================================
        // Phase 3 (Block 0, Thread 0): Stripped System Fence + Signal Release + Post-Release Telemetry
        // =====================================================================
        if (threadIdx.x == 0u)
        {
            if (__builtin_expect((smem.header.pad0 & 1u) != 0u, 0))
            {
                auto *grant_w = M1_KARG_RET_PKT(grant);
                const std::uint32_t stage_ord = M1_KARG_RET_PKT(stage_ordinal);
                const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
                    moeOverlayActivationBufferVisit(stage_ord));
                grant_w->state = moe_activation_packet_device::raw(MoEOverlayActivationEndpointState::Complete);
                auto *status = &M1_KARG_RET_PKT(control)->follower_status;
                status->digest = grant_w->digest;
                status->generation = grant_w->generation;
                status->observed_timeline = timeline;
                status->operation = moe_activation_packet_device::raw(MoEOverlayActivationOperation::PublishReturn);
                status->code = moe_activation_packet_device::raw(MoEOverlayActivationStatusCode::Success);
                status->last_model_layer = M1_KARG_RET_PKT(model_layer_index);
                status->last_consumed_stage = grant_w->last_consumed_stage;
                status->last_published_stage = grant_w->last_published_stage;
                status->published_payload_bytes = grant_w->published_payload_bytes;
                status->published_shared_hidden_bytes = grant_w->published_shared_hidden_bytes;
                status->published_live_rows = grant_w->published_live_rows;
                status->published_live_entries = grant_w->published_live_entries;
                status->published_stage_count = grant_w->published_stage_count;
                __threadfence_system();
                status->state = moe_activation_packet_device::raw(MoEOverlayActivationEndpointState::Complete);
            }
            __threadfence_system();
            moe_activation_packet_device::storeSystemRelaxed64(m1LdsReturnPublication(smem.kargs_raw));

            auto *layer_tel = M1_KARG(service_telemetry_layer);
            auto *sample = M1_KARG(service_telemetry_sample);
            if (layer_tel && sample &&
                sample->magic == kDeviceMoEOverlayServiceTelemetryMagic &&
                sample->version == kDeviceMoEOverlayServiceTelemetryVersion &&
                sample->armed == 1u)
            {
                sample->armed = 0u;
                std::uint32_t phase = 0u;
                const auto *role_ptr = M1_KARG(service_graph_role);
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
                                        M1_KARG(wall_clock_ns_per_tick_q32))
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

#undef M1_KARG
#undef M1_KARG_RET_VIEW
#undef M1_KARG_RET_PKT
#undef M1_KARG_DISP_PKT
#undef M1_KARG_DISP_VIEW
#undef M1_KARG_IQ

} // namespace llaminar2::rocm::mapped_follower_moe
