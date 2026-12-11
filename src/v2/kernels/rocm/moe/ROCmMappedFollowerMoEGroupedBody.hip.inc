/**
 * @file ROCmMappedFollowerMoEGroupedBody.hip.inc
 * @brief Resident 128-thread (2 Wave64, up to 6 CTAs/CU = 324 CTAs on gfx906)
 *        V3.5 roofline ROCm mapped-overlay follower megakernel body for M=2..16 rows.
 *
 * Included by ROCmMappedFollowerMoEGroupedShard0.hip and ROCmMappedFollowerMoEGroupedShard1.hip.
 * Strictly 0-ULP bit-identical to serial M=1 across all 19 NativeQuantised codebooks:
 *   - Phase 0a: Parallel 128-thr PCIe metadata burst, parallel division-free protocol validation,
 *     parallel LDS expert histogram (`E <= 512`, with arbitrary-`E` fallback), adaptive balanced
 *     `max_c <= 3` (`live_rows <= 8`) / `max_c <= 4` (`live_rows > 8`) chunking: unsplit experts
 *     stream pure GFX9 `aux=2` SLC (`1.00x` HBM2); hot split experts (`cnt > max_c`) co-schedule
 *     adjacent chunks with `aux=0` L2 caching so active K-tiles share MI50's 4 MiB L2.
 *   - Phase 0b: All-CTA parallel 4-block/CTA (20 CTAs/row) coalesced float4 PCIe hidden -> SoA Q8
 *     (or zero-copy ExactQ8 wire intake when `use_prefill_wire != 0`).
 *   - Phase 1: Zero-atomic-first-claim 32-col x 2-K-half Gate+Up (`20` claims/group, `kGuKB=5`
 *     non-LUT / `4` LUT, static LDS <= 10.6 KB -> full 6 CTAs/CU = 324 CTAs!), PreconvertedSB
 *     superblock hoisting, LDS-cached IQ/Q6_K LUTs, exact `ordered_k_partitions=16` left-to-right
 *     `0-ULP` fold, and 4-subwarp parallel branchless SwiGLU -> SoA Q8 emission.
 *   - Phase 2: Zero-atomic-first-claim 128-col Down (`20` claims/group, Wave0=cols 0..63,
 *     Wave1=cols 64..127, ZERO K-split, ZERO `part_hi`, `kDnKB=20` staging all 20 K-blocks of
 *     F=640 in one shot!), PreconvertedSB hoisting, and 4-subwarp parallel `float4` NT PCIe stores.
 *   - Phase 2b (optional `use_prefill_wire != 0`): Adaptive `FixedPoint32Adaptive16` return fold.
 *   - Phase 3: Return metadata publication, system release fence, and device service telemetry.
 */
#pragma once

#include "ROCmMappedFollowerMoEGrouped.h"
#include "ROCmMappedFollowerMoEBody.hip.inc"
#include "ROCmMappedFollowerMoEPrefillFast.hip.inc"
#include "ROCmMappedFollowerInSwitchP2P.cuh"

namespace llaminar2::rocm::mapped_follower_moe_grouped
{
    using namespace llaminar2::rocm::fast_full_hc_ffn;
    using namespace llaminar2::rocm::mapped_follower_moe;
    using namespace llaminar2::rocm::mapped_follower_moe_prefill;
    using namespace llaminar2::rocm::mapped_follower_p2p;

    inline constexpr int kGroupedMaxC = 4;
    inline constexpr int kGroupedDnKB = 20;
    inline constexpr unsigned kGroupedHistMaxE = 512u;

    template <std::uint8_t CB>
    inline constexpr bool kGroupedFastCB =
        (CB == 0u || CB == 4u || CB == 5u || CB == 6u || CB == 7u || CB == 8u || CB == 9u ||
         CB == 11u || CB == 12u || CB == 13u || CB == 14u || CB == 15u || CB == 16u ||
         CB == 19u || CB == 24u || CB == 25u || CB == 26u);

    template <std::uint8_t GateCB, std::uint8_t UpCB>
    inline constexpr int kGroupedGuKB =
        (GateCB == 11u || GateCB == 12u || GateCB == 13u ||
         GateCB == 14u || GateCB == 15u || UpCB == 15u) ? 4 : 5;

    __device__ __forceinline__ unsigned grpDivModSmallRows(unsigned x, unsigned rows, unsigned &rem) noexcept
    {
        if (rows == 1u) { rem = 0u; return x; }
        if (rows == 2u) { rem = x & 1u; return x >> 1u; }
        if (rows == 4u) { rem = x & 3u; return x >> 2u; }
        // rows == 3, exact for x < 64 (43/128 = 0.3359375, 59*43>>7=19, 60*43>>7=20).
        const unsigned q = (x * 43u) >> 7u;
        rem = x - q * 3u;
        return q;
    }

    __device__ __forceinline__ unsigned grpDivClaims(unsigned claim_id, unsigned cpg) noexcept
    {
        if (__builtin_expect(cpg == 20u && claim_id < 16384u, 1))
            return (claim_id * 3277u) >> 16u;
        if (__builtin_expect(cpg == 40u && claim_id < 4096u, 1))
            return (claim_id * 1639u) >> 16u;
        return claim_id / cpg;
    }

    __device__ __forceinline__ unsigned grpCeilDivSmall(unsigned cnt, unsigned max_c) noexcept
    {
        if (max_c == 4u) return (cnt + 3u) >> 2u;
        if (max_c == 2u) return (cnt + 1u) >> 1u;
        if (max_c == 1u) return cnt;
        return ((cnt + 2u) * 11u) >> 5u; // max_c == 3, exact for cnt <= 16
    }

    __device__ __forceinline__ unsigned grpDivSmall(unsigned cnt, unsigned d) noexcept
    {
        if (d == 1u) return cnt;
        if (d == 2u) return cnt >> 1u;
        if (d == 3u) return (cnt * 11u) >> 5u;
        if (d == 4u) return cnt >> 2u;
        if (d == 5u) return (cnt * 13u) >> 6u;
        return cnt / d;
    }

    /** @brief Compact header fields broadcast to every CTA after Barrier 0. */
    struct alignas(16) MappedFollowerGroupedStaticLds
    {
        std::uint32_t live_rows;
        std::uint32_t live_entries;
        std::uint32_t local_live_count;
        std::uint32_t expert_count;
        std::uint32_t use_prefill_wire;
        std::uint32_t num_groups;
        std::uint32_t work_item;
        std::uint32_t p2p_active_flags;
        std::uint32_t p2p_union_count;
        std::uint32_t pad0;
        const native_runtime_abi::DeviceMoEExpertDescriptorView *experts_table;
        const std::uint8_t *local_compute_mask;
        std::uint64_t *hist_sel;
        std::uint64_t *hist_loc;
    };
    static_assert(sizeof(MappedFollowerGroupedStaticLds) <= 128u);

    /** @brief Transient Phase-0 LDS staging (overlaid raw/hist/fallback union keeps size <= 7,456 B). */
    struct alignas(16) GroupedPhase0BurstLds
    {
        static constexpr unsigned kDescWords =
            sizeof(MoEOverlayActivationPayloadDescriptor) / sizeof(std::uint64_t);
        std::uint64_t desc_words[kDescWords];
        std::uint64_t dispatch_timeline;
        std::int32_t row_ids[kMaxMappedFollowerSmallGroupedRows];
        std::int32_t entry_offsets[kMaxMappedFollowerSmallGroupedRows + 1];
        std::int32_t expert_ids[kMaxMappedFollowerSmallGroupedEntries];
        std::uint8_t is_local_flag[kMaxMappedFollowerSmallGroupedEntries];
        std::uint8_t entry_rank[kMaxMappedFollowerSmallGroupedEntries];
        std::uint32_t val_bad;
        std::uint32_t valid_active_flag;
        std::uint32_t valid_empty_flag;
        union alignas(16)
        {
            struct
            {
                float route_weights[kMaxMappedFollowerSmallGroupedEntries];
                std::int32_t original_slots[kMaxMappedFollowerSmallGroupedEntries];
                std::int32_t compact_slots[kMaxMappedFollowerSmallGroupedEntries];
            } raw;
            struct
            {
                std::uint32_t exp_cnt[kGroupedHistMaxE];
                std::uint16_t exp_out_pos[kGroupedHistMaxE];
                std::uint16_t bkt_eids[5][kMaxMappedFollowerSmallGroupedEntries];
                std::uint32_t bkt_uniq_cnt[5];
            } hist;
            struct
            {
                std::int32_t uniq_eid[kMaxMappedFollowerSmallGroupedEntries];
                std::uint16_t uniq_cnt[kMaxMappedFollowerSmallGroupedEntries];
                std::uint16_t uniq_head[kMaxMappedFollowerSmallGroupedEntries];
                std::uint16_t uniq_tail[kMaxMappedFollowerSmallGroupedEntries];
                std::uint16_t next_in_grp[kMaxMappedFollowerSmallGroupedEntries];
            } fallback;
        } u;
    };

    /** @brief Tight per-codebook LDS LUT storage for Phase 1 Gate/Up. */
    template <std::uint8_t GateCB, std::uint8_t UpCB>
    struct GroupedGuLutStorage
    {
        std::uint32_t dummy[1];
    };
    template <> struct GroupedGuLutStorage<12u, 12u> { alignas(16) std::uint32_t iq3[256]; };
    template <> struct GroupedGuLutStorage<11u, 11u> { alignas(16) std::uint32_t iq3[512]; };
    template <> struct GroupedGuLutStorage<15u, 15u> { alignas(16) uint2 iq2[256]; };
    template <> struct GroupedGuLutStorage<14u, 14u> { alignas(16) uint2 iq2[512]; };
    template <> struct GroupedGuLutStorage<13u, 13u> { alignas(16) uint2 iq2[1024]; };
    template <> struct GroupedGuLutStorage<13u, 15u>
    {
        alignas(16) uint2 iq2[1024];
        alignas(16) uint2 up_iq2xxs[256];
    };

    /** @brief Tight per-codebook LDS LUT storage for Phase 2 Down. */
    template <std::uint8_t DownCB>
    struct GroupedDnLutStorage
    {
        std::uint32_t dummy[1];
    };
    template <> struct GroupedDnLutStorage<8u>  { alignas(16) std::uint32_t iq3[256]; };
    template <> struct GroupedDnLutStorage<12u> { alignas(16) std::uint32_t iq3[256]; };
    template <> struct GroupedDnLutStorage<11u> { alignas(16) std::uint32_t iq3[512]; };
    template <> struct GroupedDnLutStorage<15u> { alignas(16) uint2 iq2[256]; };
    template <> struct GroupedDnLutStorage<14u> { alignas(16) uint2 iq2[512]; };
    template <> struct GroupedDnLutStorage<13u> { alignas(16) uint2 iq2[1024]; };

    /** @brief Tight template-sized static LDS (<= 10.6 KB for Q4/Q5/Q6/Q8/IQ3_XXS/IQ1_S -> 6 CTAs/CU!). */
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB>
    struct alignas(16) GroupedSharedLds
    {
        static constexpr int kGuKB = kGroupedGuKB<GateCB, UpCB>;
        MappedFollowerGroupedStaticLds hdr;
        union alignas(16)
        {
            GroupedPhase0BurstLds p0;
            union alignas(16)
            {
                alignas(16) float fbuf[4][32]; // 512 B (4 subwarps x 32 floats)
                alignas(16) uint4 q8_stage[256]; // 4,096 B (coalesced ExactQ8 host/P2P staging, <= sizeof(p0))
            } p0b;
            struct
            {
                std::int32_t wi;
            } p2b;
            struct
            {
                int sIdx[kGroupedMaxC];
                int sEntryIdx[kGroupedMaxC];
                struct
                {
                    alignas(16) int4 sA[2][kGuKB][kGroupedMaxC][2];
                    alignas(16) float2 sMeta[2][kGuKB][kGroupedMaxC];
                } stg;
                alignas(16) float part_hi[2][kGroupedMaxC][8][32]; // 8,192 B (also stages post-fold Gate/Up at pi=0)
                GroupedGuLutStorage<GateCB, UpCB> lut;
            } gu;
            struct
            {
                int sEntryIdx[kGroupedMaxC];
                int sRow[kGroupedMaxC];
                int sOrigSlot[kGroupedMaxC];
                float sWeight[kGroupedMaxC];
                alignas(16) int4 sA[kGroupedDnKB][kGroupedMaxC][2];   // 2,560 B (all 20 K-blks of F=640!)
                alignas(16) float2 sMeta[kGroupedDnKB][kGroupedMaxC]; // 640 B
                alignas(16) float sub_stage[4][32];                   // 512 B (4 disjoint subwarps -> 0 post-loop sync!)
                GroupedDnLutStorage<DownCB> lut;
            } dn;
            struct
            {
                alignas(16) FastQ8Block48 row_q8[kGroupedMaxC];
                int sIdx[kGroupedMaxC];
                int sEntryIdx[kGroupedMaxC];
                float sWeight[kGroupedMaxC];
                int sOrigSlot[kGroupedMaxC];
                alignas(16) float sub_stage[4][32];
                alignas(16) float sExch[2][kGroupedMaxC][64];
            } slow;
        } u;
    };

    /** @brief Phase-local kernarg field loader for arg 0 (MappedFollowerMoEGroupedArgs). */
#define LLAMINAR_GFOLLOWER_FIELD(Field) \
    phaseKernargField<MappedFollowerMoEGroupedArgs, decltype(MappedFollowerMoEGroupedArgs::Field), \
        offsetof(MappedFollowerMoEGroupedArgs, Field)>()

    // =========================================================================
    // Protocol validation, return pack, and bank acquisition (shared with Prefill)
    // =========================================================================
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
        const bool fixed_point_wire = moeOverlayUsesFixedPointReturnWire(
            launch.prefill_wire_policy, launch.grant->graph_role, launch.physical_rows);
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

    /** @brief Acquire validated complete-expert execution bank and histogram pointers for Block 0. */
    __device__ __forceinline__ void groupedFollowerAcquireBankMetadata(
        MappedFollowerGroupedStaticLds &scratch,
        MappedFollowerGroupedHeader *global_hdr,
        DeviceMoELayerRuntimeView *runtime,
        unsigned expected_experts)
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
        scratch.experts_table = experts_table;
        scratch.local_compute_mask = local_mask;
        scratch.expert_count = bank_experts;
        scratch.hist_sel = h_sel;
        scratch.hist_loc = h_loc;
    }

    // =========================================================================
    // SoA Q8 scratch views + exact 0-ULP 1..4-row accumulators
    // =========================================================================
    struct GroupedSoAViews
    {
        std::int8_t *hq8;
        float *hsc;
        std::int32_t *hsm;
        std::int8_t *aq8;
        float *asc;
        std::int32_t *asm_;
    };

    __device__ __forceinline__ GroupedSoAViews makeGroupedSoAViews(
        void *scratch_hidden_q8,
        float *scratch_gate_partials,
        unsigned phys_rows,
        unsigned top_k,
        unsigned H,
        unsigned F) noexcept
    {
        const unsigned h_blocks = H >> 5u;
        const std::size_t h_code_bytes = static_cast<std::size_t>(phys_rows) * static_cast<std::size_t>(H);
        const std::size_t h_sc_bytes = static_cast<std::size_t>(phys_rows) * static_cast<std::size_t>(h_blocks) * sizeof(float);
        auto *hb = reinterpret_cast<std::uint8_t *>(scratch_hidden_q8);

        const std::size_t max_entries = static_cast<std::size_t>(phys_rows) * static_cast<std::size_t>(top_k);
        const unsigned f_blocks = F >> 5u;
        const std::size_t a_code_bytes = max_entries * static_cast<std::size_t>(F);
        const std::size_t a_sc_bytes = max_entries * static_cast<std::size_t>(f_blocks) * sizeof(float);
        auto *ab = reinterpret_cast<std::uint8_t *>(scratch_gate_partials);

        return GroupedSoAViews{
            .hq8 = reinterpret_cast<std::int8_t *>(hb),
            .hsc = reinterpret_cast<float *>(hb + h_code_bytes),
            .hsm = reinterpret_cast<std::int32_t *>(hb + h_code_bytes + h_sc_bytes),
            .aq8 = reinterpret_cast<std::int8_t *>(ab),
            .asc = reinterpret_cast<float *>(ab + a_code_bytes),
            .asm_ = reinterpret_cast<std::int32_t *>(ab + a_code_bytes + a_sc_bytes),
        };
    }

    template <int CB>
    __device__ __forceinline__ void grpAccumRow(
        const int4 (&a)[2],
        const float2 &meta,
        const std::int32_t (&w)[8],
        float wf_sc,
        float wf_mn,
        float &pacc) noexcept
    {
        if constexpr (kFastIsDualSym<CB>)
        {
            std::int32_t d = rocm_integer_contract::signedDot4(a[0].x, w[0], 0);
            d = rocm_integer_contract::signedDot4(a[0].y, w[1], d);
            d = rocm_integer_contract::signedDot4(a[0].z, w[2], d);
            d = rocm_integer_contract::signedDot4(a[0].w, w[3], d);
            std::int32_t h = rocm_integer_contract::signedDot4(a[1].x, w[4], 0);
            h = rocm_integer_contract::signedDot4(a[1].y, w[5], h);
            h = rocm_integer_contract::signedDot4(a[1].z, w[6], h);
            h = rocm_integer_contract::signedDot4(a[1].w, w[7], h);
            const float p0 = device_fp32_contract::multiply(wf_sc, static_cast<float>(d));
            const float p1 = device_fp32_contract::multiply(wf_mn, static_cast<float>(h));
            pacc = device_fp32_contract::add(pacc, device_fp32_contract::multiply(meta.x, device_fp32_contract::add(p0, p1)));
        }
        else if constexpr (kFastIsAsym<CB>)
        {
            std::int32_t d = rocm_integer_contract::signedDot4(a[0].x, w[0], 0);
            d = rocm_integer_contract::signedDot4(a[0].y, w[1], d);
            d = rocm_integer_contract::signedDot4(a[0].z, w[2], d);
            d = rocm_integer_contract::signedDot4(a[0].w, w[3], d);
            d = rocm_integer_contract::signedDot4(a[1].x, w[4], d);
            d = rocm_integer_contract::signedDot4(a[1].y, w[5], d);
            d = rocm_integer_contract::signedDot4(a[1].z, w[6], d);
            d = rocm_integer_contract::signedDot4(a[1].w, w[7], d);
            const float c0 = device_fp32_contract::multiply(device_fp32_contract::multiply(meta.x, wf_sc), static_cast<float>(d));
            const float c1 = device_fp32_contract::multiply(device_fp32_contract::multiply(meta.x, wf_mn), meta.y);
            pacc = device_fp32_contract::add(pacc, device_fp32_contract::add(c0, c1));
        }
        else
        {
            std::int32_t d = rocm_integer_contract::signedDot4(a[0].x, w[0], 0);
            d = rocm_integer_contract::signedDot4(a[0].y, w[1], d);
            d = rocm_integer_contract::signedDot4(a[0].z, w[2], d);
            d = rocm_integer_contract::signedDot4(a[0].w, w[3], d);
            d = rocm_integer_contract::signedDot4(a[1].x, w[4], d);
            d = rocm_integer_contract::signedDot4(a[1].y, w[5], d);
            d = rocm_integer_contract::signedDot4(a[1].z, w[6], d);
            d = rocm_integer_contract::signedDot4(a[1].w, w[7], d);
            pacc = device_fp32_contract::add(
                pacc,
                device_fp32_contract::multiply(device_fp32_contract::multiply(meta.x, wf_sc), static_cast<float>(d)));
        }
    }

    template <int CB>
    __device__ __forceinline__ void grpAccum4(
        const int4 (&sA)[kGroupedMaxC][2],
        const float2 (&sMeta)[kGroupedMaxC],
        const std::int32_t (&w)[8],
        float wf_sc,
        float wf_mn,
        int rows,
        float &p0, float &p1, float &p2, float &p3) noexcept
    {
        grpAccumRow<CB>(sA[0], sMeta[0], w, wf_sc, wf_mn, p0);
        if (rows == 1) return;
        grpAccumRow<CB>(sA[1], sMeta[1], w, wf_sc, wf_mn, p1);
        if (rows == 2) return;
        grpAccumRow<CB>(sA[2], sMeta[2], w, wf_sc, wf_mn, p2);
        if (rows == 3) return;
        grpAccumRow<CB>(sA[3], sMeta[3], w, wf_sc, wf_mn, p3);
    }

    // =========================================================================
    // Phase 1 Fast: 32-col x 2-K-half Gate+Up (20 claims/group, kGuKB=5/4, 0-ULP!)
    // =========================================================================
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB>
    __device__ __forceinline__ void runGroupedPhase1Fast(
        const MappedFollowerMoEGroupedArgs &args,
        GroupedSharedLds<GateCB, DownCB, UpCB> &smem,
        const GroupedSoAViews &soa,
        const NativeEmbeddingIQTables &iq_tables) noexcept
    {
        (void)args;
        const unsigned num_groups = __builtin_amdgcn_readfirstlane(smem.hdr.num_groups);
        if (num_groups == 0u) return;

        constexpr int kGuKB = kGroupedGuKB<GateCB, UpCB>;
        const int tid = freshTid();
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const int N = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(routed_columns));
        const int K = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(hidden_columns));
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int bpr_n = __builtin_amdgcn_readfirstlane(N >> 5);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6); // 0 = Gate, 1 = Up
        const bool is_up = (wave != 0);
        const unsigned lane = static_cast<unsigned>(tid & 63);
        const unsigned khalf = lane >> 5u;
        const unsigned col32 = lane & 31u;

        const int k_parts = __builtin_amdgcn_readfirstlane(
            min(bpr, MoEProjectionNumericalContract::ordered_k_partitions));
        const int bpp = __builtin_amdgcn_readfirstlane(k_parts > 0 ? ((bpr + k_parts - 1) / k_parts) : 1);
        const int active_parts = __builtin_amdgcn_readfirstlane(bpp > 0 ? min(k_parts, (bpr + bpp - 1) / bpp) : 0);
        const int mid_p = __builtin_amdgcn_readfirstlane((active_parts + 1) >> 1);
        const int mid_b = __builtin_amdgcn_readfirstlane(min(bpr, mid_p * bpp));
        const int max_h = __builtin_amdgcn_readfirstlane(max(mid_b, bpr - mid_b));

        const unsigned claims_per_group = __builtin_amdgcn_readfirstlane(static_cast<unsigned>((N + 31) >> 5));
        const unsigned total_claims = __builtin_amdgcn_readfirstlane(num_groups * claims_per_group);
        auto *gh = readfirstlaneMutPtr(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
        const auto *bank_experts = readfirstlanePtr(smem.hdr.experts_table);

        constexpr bool kGateIq2Lds = (GateCB == 13u || GateCB == 14u || GateCB == 15u);
        constexpr bool kGateIq3OrQ6Lds = (GateCB == 11u || GateCB == 12u);
        constexpr bool kUpIq2xxsLds = (GateCB != UpCB && UpCB == 15u);
        if constexpr (GateCB == 13u)
        {
            const auto *s = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2s));
            #pragma unroll
            for (int i = 0; i < 8; ++i) smem.u.gu.lut.iq2[i * 128 + tid] = s[i * 128 + tid];
        }
        else if constexpr (GateCB == 14u)
        {
            const auto *s = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xs));
            #pragma unroll
            for (int i = 0; i < 4; ++i) smem.u.gu.lut.iq2[i * 128 + tid] = s[i * 128 + tid];
        }
        else if constexpr (GateCB == 15u)
        {
            const auto *s = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xxs));
            smem.u.gu.lut.iq2[tid] = s[tid]; smem.u.gu.lut.iq2[tid + 128] = s[tid + 128];
        }
        else if constexpr (GateCB == 12u)
        {
            const auto *s = readfirstlanePtr(iq_tables.iq3xxs);
            smem.u.gu.lut.iq3[tid] = s[tid]; smem.u.gu.lut.iq3[tid + 128] = s[tid + 128];
        }
        else if constexpr (GateCB == 11u)
        {
            const auto *s = readfirstlanePtr(iq_tables.iq3s);
            #pragma unroll
            for (int i = 0; i < 4; ++i) smem.u.gu.lut.iq3[i * 128 + tid] = s[i * 128 + tid];
        }
        if constexpr (kUpIq2xxsLds)
        {
            const auto *s = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xxs));
            smem.u.gu.lut.up_iq2xxs[tid] = s[tid]; smem.u.gu.lut.up_iq2xxs[tid + 128] = s[tid + 128];
        }
        if constexpr (kGateIq2Lds || kGateIq3OrQ6Lds || kUpIq2xxsLds)
            __syncthreads();

        const std::uint32_t *gate_iq3_lds = nullptr;
        const uint2 *gate_iq2_lds = nullptr;
        if constexpr (kGateIq3OrQ6Lds) gate_iq3_lds = smem.u.gu.lut.iq3;
        if constexpr (kGateIq2Lds)     gate_iq2_lds = smem.u.gu.lut.iq2;
        const std::uint64_t *gate_iq2_glb =
            (GateCB == 16u) ? readfirstlanePtr(iq_tables.iq1s)
            : (GateCB == 13u) ? readfirstlanePtr(iq_tables.iq2s)
            : (GateCB == 14u) ? readfirstlanePtr(iq_tables.iq2xs)
            : (GateCB == 15u) ? readfirstlanePtr(iq_tables.iq2xxs) : nullptr;

        const std::uint32_t uN = static_cast<std::uint32_t>(N);
        unsigned claim_id = bid;
        #pragma unroll 1
        while (claim_id < total_claims)
        {
            const unsigned g = __builtin_amdgcn_readfirstlane(grpDivClaims(claim_id, claims_per_group));
            const unsigned tile32 = __builtin_amdgcn_readfirstlane(claim_id - g * claims_per_group);
            const int eid = __builtin_amdgcn_readfirstlane(gh->group_expert[g]);
            const unsigned g_begin = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(gh->group_begin[g]));
            const std::uint8_t raw_cnt = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gh->group_cnt[g]));
            const int rows = __builtin_amdgcn_readfirstlane(static_cast<int>(raw_cnt & 0x7Fu));
            const bool is_split = ((raw_cnt & 0x80u) != 0u);

            if (tid < rows)
            {
                const int eidx = static_cast<int>(gh->grouped_entry_idx[g_begin + static_cast<unsigned>(tid)]);
                smem.u.gu.sEntryIdx[tid] = eidx;
                smem.u.gu.sIdx[tid] = gh->entry_row[eidx];
            }
            __syncthreads();

            const int col = static_cast<int>(tile32 * 32u + col32);
            const std::uint32_t ucol = static_cast<std::uint32_t>(min(col, N - 1));
            const DeviceNativeQuantisedMatrixDesc wdesc = is_up ? bank_experts[eid].up : bank_experts[eid].gate;
            const uint8_t *wp = readfirstlanePtr(wdesc.payload);
            const uint16_t *ws = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.scales));
            const uint16_t *wm = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.mins));
            const std::uint8_t w_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(wdesc.metadata_layout));

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;

            auto stageBothHalves = [&](int step) __attribute__((always_inline)) {
                const int h = tid >> 6;
                const int l64 = tid & 63;
                const unsigned blk_idx = static_cast<unsigned>(l64 >> 1);
                const int half_i4 = l64 & 1;
                if (blk_idx < static_cast<unsigned>(kGuKB * rows))
                {
                    unsigned r_u = 0u;
                    const unsigned kb_u = grpDivModSmallRows(blk_idx, static_cast<unsigned>(rows), r_u);
                    const int b = (h == 0 ? 0 : mid_b) + step + static_cast<int>(kb_u);
                    const int h_lim = (h == 0) ? mid_b : bpr;
                    if (b < h_lim)
                    {
                        const std::size_t alin =
                            static_cast<std::size_t>(smem.u.gu.sIdx[r_u]) * static_cast<std::size_t>(bpr) +
                            static_cast<std::size_t>(b);
                        const uint4 v = loadSAddrU4(
                            soa.hq8, static_cast<std::uint32_t>(alin * 32u + static_cast<std::size_t>(half_i4) * 16u));
                        smem.u.gu.stg.sA[h][kb_u][r_u][half_i4] = make_int4(v.x, v.y, v.z, v.w);
                        if (half_i4 == 0)
                            smem.u.gu.stg.sMeta[h][kb_u][r_u] = make_float2(soa.hsc[alin], static_cast<float>(soa.hsm[alin]));
                    }
                }
                __syncthreads();
            };

            auto runHalfWave = [&]<int CB, int LayMode, bool UseSlc>(
                const std::uint32_t *iq3_lds, const std::uint64_t *iq2_glb, const uint2 *iq2_lds) __attribute__((always_inline))
            {
                constexpr bool CodedZeroPhase = (LayMode == 1);
                constexpr bool kFixedFlat = (LayMode == 0);
                const std::uint8_t eff_lay = CodedZeroPhase ? static_cast<std::uint8_t>(0x80u)
                                           : (kFixedFlat ? static_cast<std::uint8_t>(0u) : w_lay);
                constexpr bool kUseIq3 = (CB == 11 || CB == 12);
                constexpr bool kUseIq2 = (CB == 13 || CB == 14 || CB == 15);
                constexpr bool kSplitMeta = !CodedZeroPhase;

                const int my_b_beg = (khalf == 0u) ? 0 : mid_b;
                const int my_b_end = (khalf == 0u) ? mid_b : bpr;
                int my_p = (khalf == 0u) ? 0 : mid_p;
                int part_end = min(my_b_end, (my_p + 1) * bpp);

                FastWeightBlock<CB> wcur{};
                std::uint32_t lin = static_cast<std::uint32_t>(my_b_beg) * uN + ucol;
                if (my_b_beg < my_b_end)
                    fetchFastWeightBlockPtrsU32<CB, true, false, true, UseSlc>(
                        wp, ws, wm, eff_lay, lin, static_cast<std::uint32_t>(my_b_beg), uN, wcur);

                std::uint32_t cached_sb = 0xFFFFFFFFu;
                float pre_d = 0.0f, pre_dmin = 0.0f;

                #pragma unroll 1
                for (int step = 0; step < max_h; step += kGuKB)
                {
                    stageBothHalves(step);
                    const int kb_lim = min(kGuKB, my_b_end - (my_b_beg + step));
                    #pragma unroll 1
                    for (int kb = 0; kb < kb_lim; ++kb)
                    {
                        const int b = my_b_beg + step + kb;
                        if constexpr (CodedZeroPhase)
                        {
                            const std::uint32_t sb = static_cast<std::uint32_t>(b) >> 3u;
                            if (sb != cached_sb)
                            {
                                const std::uint32_t sb_word = loadFastSuperblockWord<CB, UseSlc>(wm, sb * uN + ucol);
                                pre_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word & 0xFFFFu)));
                                if constexpr (kFastSBHasDmin<CB>)
                                    pre_dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word >> 16u)));
                                cached_sb = sb;
                            }
                        }
                        std::int32_t w[8];
                        float wf_sc = 0.0f, wf_mn = 0.0f;
                        unpackFastWeightBlock<CB, false, CodedZeroPhase, kUseIq3, kSplitMeta, kUseIq2, CodedZeroPhase>(
                            wcur, w, wf_sc, wf_mn, wm, eff_lay, lin, static_cast<std::uint32_t>(b), uN,
                            CodedZeroPhase, 0u, iq3_lds, iq2_glb, iq2_lds, pre_d, pre_dmin);

                        const bool has_nb = (b + 1 < my_b_end);
                        lin += has_nb ? uN : 0u;
                        if (has_nb)
                            fetchFastWeightBlockPtrsU32<CB, true, false, true, UseSlc>(
                                wp, ws, wm, eff_lay, lin, static_cast<std::uint32_t>(b + 1), uN, wcur);

                        grpAccum4<CB>(
                            smem.u.gu.stg.sA[khalf][kb], smem.u.gu.stg.sMeta[khalf][kb],
                            w, wf_sc, wf_mn, rows, p0, p1, p2, p3);

                        if (__builtin_expect(b + 1 == part_end, 0))
                        {
                            if (khalf == 0u)
                            {
                                a0 = (k_parts == 1) ? p0 : device_fp32_contract::add(a0, p0); p0 = 0.0f;
                                if (rows > 1) { a1 = (k_parts == 1) ? p1 : device_fp32_contract::add(a1, p1); p1 = 0.0f; }
                                if (rows > 2) { a2 = (k_parts == 1) ? p2 : device_fp32_contract::add(a2, p2); p2 = 0.0f; }
                                if (rows > 3) { a3 = (k_parts == 1) ? p3 : device_fp32_contract::add(a3, p3); p3 = 0.0f; }
                            }
                            else
                            {
                                const int pi = my_p - mid_p;
                                smem.u.gu.part_hi[wave][0][pi][col32] = device_fp32_contract::multiply(p0, 1.0f); p0 = 0.0f;
                                if (rows > 1) { smem.u.gu.part_hi[wave][1][pi][col32] = device_fp32_contract::multiply(p1, 1.0f); p1 = 0.0f; }
                                if (rows > 2) { smem.u.gu.part_hi[wave][2][pi][col32] = device_fp32_contract::multiply(p2, 1.0f); p2 = 0.0f; }
                                if (rows > 3) { smem.u.gu.part_hi[wave][3][pi][col32] = device_fp32_contract::multiply(p3, 1.0f); p3 = 0.0f; }
                            }
                            ++my_p;
                            part_end = min(my_b_end, (my_p + 1) * bpp);
                        }
                    }
                    __syncthreads();
                }
            };

            auto dispatchWave = [&]<int CB>(
                const std::uint32_t *iq3_l, const std::uint64_t *iq2_g, const uint2 *iq2_l) __attribute__((always_inline)) {
                if constexpr (kFastIsSBCodedCapable<CB>)
                {
                    if (__builtin_expect(w_lay == 0x80u, 1))
                    {
#if defined(__GFX9__)
                        if (!is_split) runHalfWave.template operator()<CB, 1, true>(iq3_l, iq2_g, iq2_l);
                        else           runHalfWave.template operator()<CB, 1, false>(iq3_l, iq2_g, iq2_l);
#else
                        runHalfWave.template operator()<CB, 1, false>(iq3_l, iq2_g, iq2_l);
#endif
                    }
                    else if constexpr (CB == 5 || CB == 7)
                    {
                        if (__builtin_expect(w_lay == 0u, 1))
                        {
#if defined(__GFX9__)
                            if (!is_split) runHalfWave.template operator()<CB, 0, true>(iq3_l, iq2_g, iq2_l);
                            else           runHalfWave.template operator()<CB, 0, false>(iq3_l, iq2_g, iq2_l);
#else
                            runHalfWave.template operator()<CB, 0, false>(iq3_l, iq2_g, iq2_l);
#endif
                        }
                        else
                        {
                            runHalfWave.template operator()<CB, 2, false>(iq3_l, iq2_g, iq2_l);
                        }
                    }
                    else
                    {
                        runHalfWave.template operator()<CB, 2, false>(iq3_l, iq2_g, iq2_l);
                    }
                }
                else
                {
#if defined(__GFX9__)
                    if (!is_split) runHalfWave.template operator()<CB, 0, true>(iq3_l, iq2_g, iq2_l);
                    else           runHalfWave.template operator()<CB, 0, false>(iq3_l, iq2_g, iq2_l);
#else
                    runHalfWave.template operator()<CB, 0, false>(iq3_l, iq2_g, iq2_l);
#endif
                }
            };
            if constexpr (GateCB == UpCB)
                dispatchWave.template operator()<GateCB>(gate_iq3_lds, gate_iq2_glb, gate_iq2_lds);
            else if (!is_up)
                dispatchWave.template operator()<GateCB>(gate_iq3_lds, gate_iq2_glb, gate_iq2_lds);
            else
            {
                const uint2 *up_iq2_lds = nullptr;
                if constexpr (kUpIq2xxsLds) up_iq2_lds = smem.u.gu.lut.up_iq2xxs;
                const std::uint64_t *up_iq2_glb =
                    (UpCB == 15u) ? readfirstlanePtr(iq_tables.iq2xxs)
                    : (UpCB == 13u) ? readfirstlanePtr(iq_tables.iq2s)
                    : (UpCB == 14u) ? readfirstlanePtr(iq_tables.iq2xs)
                    : (UpCB == 16u) ? readfirstlanePtr(iq_tables.iq1s) : nullptr;
                dispatchWave.template operator()<UpCB>(nullptr, up_iq2_glb, up_iq2_lds);
            }

            const int hi_parts = active_parts - mid_p;
            if (khalf == 0u)
            {
                #pragma unroll 1
                for (int pi = 0; pi < hi_parts; ++pi)
                {
                    a0 = device_fp32_contract::add(a0, smem.u.gu.part_hi[wave][0][pi][col32]);
                    if (rows > 1) a1 = device_fp32_contract::add(a1, smem.u.gu.part_hi[wave][1][pi][col32]);
                    if (rows > 2) a2 = device_fp32_contract::add(a2, smem.u.gu.part_hi[wave][2][pi][col32]);
                    if (rows > 3) a3 = device_fp32_contract::add(a3, smem.u.gu.part_hi[wave][3][pi][col32]);
                }
                if (k_parts > 1 && active_parts < k_parts)
                {
                    a0 = device_fp32_contract::add(a0, 0.0f);
                    if (rows > 1) a1 = device_fp32_contract::add(a1, 0.0f);
                    if (rows > 2) a2 = device_fp32_contract::add(a2, 0.0f);
                    if (rows > 3) a3 = device_fp32_contract::add(a3, 0.0f);
                }
                // Each wave (0=Gate, 1=Up) has already finished reading its own part_hi[wave] half;
                // store the folded value directly at pi=0 inside part_hi[wave] with zero race and zero extra sync.
                smem.u.gu.part_hi[wave][0][0][col32] = a0;
                if (rows > 1) smem.u.gu.part_hi[wave][1][0][col32] = a1;
                if (rows > 2) smem.u.gu.part_hi[wave][2][0][col32] = a2;
                if (rows > 3) smem.u.gu.part_hi[wave][3][0][col32] = a3;
            }
            __syncthreads();

            const unsigned sub = static_cast<unsigned>(tid >> 5);
            const unsigned l32 = static_cast<unsigned>(tid & 31);
            if (static_cast<int>(sub) < rows && static_cast<int>(tile32 * 32u + l32) < N)
            {
                const float sw = m1BranchlessSwiGLU(
                    smem.u.gu.part_hi[0][sub][0][l32], smem.u.gu.part_hi[1][sub][0][l32]);
                const std::size_t slot = static_cast<std::size_t>(smem.u.gu.sEntryIdx[sub]);
                const std::size_t blk = slot * static_cast<std::size_t>(bpr_n) + static_cast<std::size_t>(tile32);
                m1Quantize32ToSoA(
                    sw, l32,
                    soa.aq8 + slot * static_cast<std::size_t>(N) + static_cast<std::size_t>(tile32) * 32u,
                    soa.asc + blk, soa.asm_ + blk);
            }

            if (total_claims <= gdim) break;
            __syncthreads();
            if (tid == 0)
                smem.hdr.work_item = gdim + atomicAdd(&gh->next_gu_tile, 1u);
            __syncthreads();
            claim_id = __builtin_amdgcn_readfirstlane(smem.hdr.work_item);
        }
    }

    // =========================================================================
    // Phase 2 Fast: 128-col Down (20 claims/group, kDnKB=20, ZERO part_hi, 0-ULP!)
    // =========================================================================
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB>
    __device__ __forceinline__ void runGroupedPhase2Fast(
        const MappedFollowerMoEGroupedArgs &args,
        GroupedSharedLds<GateCB, DownCB, UpCB> &smem,
        const GroupedSoAViews &soa,
        const NativeEmbeddingIQTables &iq_tables,
        float *dst_base,
        std::int32_t *row_fixed32,
        unsigned slot_cap,
        unsigned use_wire_now) noexcept
    {
        (void)args;
        const unsigned num_groups = __builtin_amdgcn_readfirstlane(smem.hdr.num_groups);
        if (num_groups == 0u) return;

        const int tid = freshTid();
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const int H = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(hidden_columns));
        const int F = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(routed_columns));
        const int bpr = __builtin_amdgcn_readfirstlane(F >> 5);
        const unsigned sub = static_cast<unsigned>(tid >> 5);
        const unsigned l32 = static_cast<unsigned>(tid & 31);

        const int k_parts = __builtin_amdgcn_readfirstlane(
            min(bpr, MoEProjectionNumericalContract::ordered_k_partitions));
        const int bpp = __builtin_amdgcn_readfirstlane(k_parts > 0 ? ((bpr + k_parts - 1) / k_parts) : 1);
        const int active_parts = __builtin_amdgcn_readfirstlane(bpp > 0 ? min(k_parts, (bpr + bpp - 1) / bpp) : 0);

        const unsigned claims_per_group = __builtin_amdgcn_readfirstlane(static_cast<unsigned>((H + 127) >> 7));
        const unsigned total_claims = __builtin_amdgcn_readfirstlane(num_groups * claims_per_group);
        const bool dst_aligned =
            __builtin_amdgcn_readfirstlane((reinterpret_cast<std::uintptr_t>(dst_base) & 15u) == 0u) && ((H & 3) == 0);
        auto *gh = readfirstlaneMutPtr(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
        const auto *bank_experts = readfirstlanePtr(smem.hdr.experts_table);

        constexpr bool kDnIq2Lds = (DownCB == 13u || DownCB == 14u || DownCB == 15u);
        constexpr bool kDnIq3OrQ6Lds = (DownCB == 11u || DownCB == 12u || DownCB == 8u);
        if constexpr (DownCB == 13u)
        {
            const auto *s = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2s));
            #pragma unroll
            for (int i = 0; i < 8; ++i) smem.u.dn.lut.iq2[i * 128 + tid] = s[i * 128 + tid];
        }
        else if constexpr (DownCB == 14u)
        {
            const auto *s = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xs));
            #pragma unroll
            for (int i = 0; i < 4; ++i) smem.u.dn.lut.iq2[i * 128 + tid] = s[i * 128 + tid];
        }
        else if constexpr (DownCB == 15u)
        {
            const auto *s = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xxs));
            smem.u.dn.lut.iq2[tid] = s[tid]; smem.u.dn.lut.iq2[tid + 128] = s[tid + 128];
        }
        else if constexpr (DownCB == 12u)
        {
            const auto *s = readfirstlanePtr(iq_tables.iq3xxs);
            smem.u.dn.lut.iq3[tid] = s[tid]; smem.u.dn.lut.iq3[tid + 128] = s[tid + 128];
        }
        else if constexpr (DownCB == 11u)
        {
            const auto *s = readfirstlanePtr(iq_tables.iq3s);
            #pragma unroll
            for (int i = 0; i < 4; ++i) smem.u.dn.lut.iq3[i * 128 + tid] = s[i * 128 + tid];
        }
        else if constexpr (DownCB == 8u)
        {
            #pragma unroll
            for (int i = 0; i < 2; ++i)
            {
                const std::uint32_t gt = static_cast<std::uint32_t>(tid + i * 128);
                smem.u.dn.lut.iq3[gt] =
                    ((((gt & 0x03u) << 4u) - 0x20u) & 0xFFu) |
                    (((((gt & 0x0Cu) << 2u) - 0x20u) & 0xFFu) << 8u) |
                    (((((gt & 0x30u)      ) - 0x20u) & 0xFFu) << 16u) |
                    (((((gt & 0xC0u) >> 2u) - 0x20u) & 0xFFu) << 24u);
            }
        }
        if constexpr (kDnIq2Lds || kDnIq3OrQ6Lds)
            __syncthreads();

        const std::uint32_t *dn_iq3_lds = nullptr;
        const uint2 *dn_iq2_lds = nullptr;
        if constexpr (kDnIq3OrQ6Lds) dn_iq3_lds = smem.u.dn.lut.iq3;
        if constexpr (kDnIq2Lds)     dn_iq2_lds = smem.u.dn.lut.iq2;
        const std::uint64_t *dn_iq2_glb =
            (DownCB == 16u) ? readfirstlanePtr(iq_tables.iq1s)
            : (DownCB == 13u) ? readfirstlanePtr(iq_tables.iq2s)
            : (DownCB == 14u) ? readfirstlanePtr(iq_tables.iq2xs)
            : (DownCB == 15u) ? readfirstlanePtr(iq_tables.iq2xxs) : nullptr;

        const std::uint32_t uH = static_cast<std::uint32_t>(H);
        unsigned claim_id = bid;
        #pragma unroll 1
        while (claim_id < total_claims)
        {
            const unsigned g = __builtin_amdgcn_readfirstlane(grpDivClaims(claim_id, claims_per_group));
            const unsigned tile128 = __builtin_amdgcn_readfirstlane(claim_id - g * claims_per_group);
            const int eid = __builtin_amdgcn_readfirstlane(gh->group_expert[g]);
            const unsigned g_begin = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(gh->group_begin[g]));
            const std::uint8_t raw_cnt = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gh->group_cnt[g]));
            const int rows = __builtin_amdgcn_readfirstlane(static_cast<int>(raw_cnt & 0x7Fu));
            const bool is_split = ((raw_cnt & 0x80u) != 0u);

            if (tid < rows)
            {
                const int eidx = static_cast<int>(gh->grouped_entry_idx[g_begin + static_cast<unsigned>(tid)]);
                smem.u.dn.sEntryIdx[tid] = eidx;
                smem.u.dn.sRow[tid] = gh->entry_row[eidx];
                smem.u.dn.sOrigSlot[tid] = gh->original_slots[eidx];
                smem.u.dn.sWeight[tid] = gh->weights[eidx];
            }
            __syncthreads();

            const int first128 = static_cast<int>(tile128 * 128u);
            const int col = first128 + tid;
            const bool col_valid = (col < H);
            const std::uint32_t ucol = static_cast<std::uint32_t>(min(col, H - 1));
            const DeviceNativeQuantisedMatrixDesc wdesc = bank_experts[eid].down;
            const uint8_t *wp = readfirstlanePtr(wdesc.payload);
            const uint16_t *ws = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.scales));
            const uint16_t *wm = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.mins));
            const std::uint8_t w_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(wdesc.metadata_layout));

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;

            auto stageDnTile = [&](int step, int kb_lim) __attribute__((always_inline)) {
                const unsigned n_i4 = static_cast<unsigned>(kb_lim * rows * 2);
                for (unsigned i = static_cast<unsigned>(tid); i < n_i4; i += 128u)
                {
                    const unsigned blk_idx = i >> 1u;
                    const unsigned half_i4 = i & 1u;
                    unsigned r_u = 0u;
                    const unsigned kb_u = grpDivModSmallRows(blk_idx, static_cast<unsigned>(rows), r_u);
                    const std::size_t alin =
                        static_cast<std::size_t>(smem.u.dn.sEntryIdx[r_u]) * static_cast<std::size_t>(bpr) +
                        static_cast<std::size_t>(step + static_cast<int>(kb_u));
                    const uint4 v = loadSAddrU4(
                        soa.aq8, static_cast<std::uint32_t>(alin * 32u + static_cast<std::size_t>(half_i4) * 16u));
                    smem.u.dn.sA[kb_u][r_u][half_i4] = make_int4(v.x, v.y, v.z, v.w);
                    if (half_i4 == 0u)
                        smem.u.dn.sMeta[kb_u][r_u] = make_float2(soa.asc[alin], static_cast<float>(soa.asm_[alin]));
                }
                __syncthreads();
            };

            auto runDn128 = [&]<int LayMode, bool UseSlc>() __attribute__((always_inline)) {
                constexpr bool CodedZeroPhase = (LayMode == 1);
                constexpr bool kFixedFlat = (LayMode == 0);
                const std::uint8_t eff_lay = CodedZeroPhase ? static_cast<std::uint8_t>(0x80u)
                                           : (kFixedFlat ? static_cast<std::uint8_t>(0u) : w_lay);
                constexpr bool kSplitMeta = !CodedZeroPhase;

                int my_p = 0;
                int part_end = min(bpr, bpp);

                FastWeightBlock<DownCB> wcur{};
                std::uint32_t lin = ucol;
                if (bpr > 0)
                    fetchFastWeightBlockPtrsU32<DownCB, true, false, true, UseSlc>(wp, ws, wm, eff_lay, lin, 0u, uH, wcur);

                std::uint32_t cached_sb = 0xFFFFFFFFu;
                float pre_d = 0.0f, pre_dmin = 0.0f;

                #pragma unroll 1
                for (int step = 0; step < bpr; step += kGroupedDnKB)
                {
                    const int kb_lim = min(kGroupedDnKB, bpr - step);
                    stageDnTile(step, kb_lim);
                    #pragma unroll 1
                    for (int kb = 0; kb < kb_lim; ++kb)
                    {
                        const int b = step + kb;
                        if constexpr (CodedZeroPhase)
                        {
                            const std::uint32_t sb = static_cast<std::uint32_t>(b) >> 3u;
                            if (sb != cached_sb)
                            {
                                const std::uint32_t sb_word = loadFastSuperblockWord<DownCB, UseSlc>(wm, sb * uH + ucol);
                                pre_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word & 0xFFFFu)));
                                if constexpr (kFastSBHasDmin<DownCB>)
                                    pre_dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word >> 16u)));
                                cached_sb = sb;
                            }
                        }
                        std::int32_t w[8];
                        float wf_sc = 0.0f, wf_mn = 0.0f;
                        unpackFastWeightBlock<DownCB, false, CodedZeroPhase, kDnIq3OrQ6Lds, kSplitMeta, kDnIq2Lds, CodedZeroPhase>(
                            wcur, w, wf_sc, wf_mn, wm, eff_lay, lin, static_cast<std::uint32_t>(b), uH,
                            CodedZeroPhase, 0u, dn_iq3_lds, dn_iq2_glb, dn_iq2_lds, pre_d, pre_dmin);

                        const bool has_nb = (b + 1 < bpr);
                        lin += has_nb ? uH : 0u;
                        if (has_nb)
                            fetchFastWeightBlockPtrsU32<DownCB, true, false, true, UseSlc>(
                                wp, ws, wm, eff_lay, lin, static_cast<std::uint32_t>(b + 1), uH, wcur);

                        grpAccum4<DownCB>(smem.u.dn.sA[kb], smem.u.dn.sMeta[kb], w, wf_sc, wf_mn, rows, p0, p1, p2, p3);

                        if (__builtin_expect(b + 1 == part_end, 0))
                        {
                            a0 = (k_parts == 1) ? p0 : device_fp32_contract::add(a0, p0); p0 = 0.0f;
                            if (rows > 1) { a1 = (k_parts == 1) ? p1 : device_fp32_contract::add(a1, p1); p1 = 0.0f; }
                            if (rows > 2) { a2 = (k_parts == 1) ? p2 : device_fp32_contract::add(a2, p2); p2 = 0.0f; }
                            if (rows > 3) { a3 = (k_parts == 1) ? p3 : device_fp32_contract::add(a3, p3); p3 = 0.0f; }
                            ++my_p;
                            part_end = min(bpr, (my_p + 1) * bpp);
                        }
                    }
                    if (step + kGroupedDnKB < bpr) __syncthreads();
                }
            };

            if constexpr (kFastIsSBCodedCapable<DownCB>)
            {
                if (__builtin_expect(w_lay == 0x80u, 1))
                {
#if defined(__GFX9__)
                    if (!is_split) runDn128.template operator()<1, true>();
                    else           runDn128.template operator()<1, false>();
#else
                    runDn128.template operator()<1, false>();
#endif
                }
                else if constexpr (DownCB == 5 || DownCB == 7)
                {
                    if (__builtin_expect(w_lay == 0u, 1))
                    {
#if defined(__GFX9__)
                        if (!is_split) runDn128.template operator()<0, true>();
                        else           runDn128.template operator()<0, false>();
#else
                        runDn128.template operator()<0, false>();
#endif
                    }
                    else
                    {
                        runDn128.template operator()<2, false>();
                    }
                }
                else
                {
                    runDn128.template operator()<2, false>();
                }
            }
            else
            {
#if defined(__GFX9__)
                if (!is_split) runDn128.template operator()<0, true>();
                else           runDn128.template operator()<0, false>();
#else
                runDn128.template operator()<0, false>();
#endif
            }

            if (k_parts > 1 && active_parts < k_parts)
            {
                a0 = device_fp32_contract::add(a0, 0.0f);
                if (rows > 1) a1 = device_fp32_contract::add(a1, 0.0f);
                if (rows > 2) a2 = device_fp32_contract::add(a2, 0.0f);
                if (rows > 3) a3 = device_fp32_contract::add(a3, 0.0f);
            }

            const int first_sub = first128 + static_cast<int>(sub * 32u);
            const bool full_sub32 = dst_aligned && (first_sub + 32 <= H);
            float *my_stage = smem.u.dn.sub_stage[sub];

            auto emitRow = [&](int r, float val) __attribute__((always_inline)) {
                if (first_sub >= H) return;
                if (use_wire_now != 0u)
                {
                    if (col_valid)
                    {
                        const float out_v = rocm_native_quantised_weight_route_rn(smem.u.dn.sWeight[r], val);
                        const std::int32_t q = moe_activation_packet_device::quantizePrefillFixed32(out_v);
                        const std::size_t row_idx = static_cast<std::size_t>(smem.u.dn.sRow[r]);
                        atomicAdd(row_fixed32 + row_idx * static_cast<std::size_t>(H) + static_cast<std::size_t>(col), q);
                    }
                    return;
                }
                const int orig_slot = smem.u.dn.sOrigSlot[r];
                if (orig_slot < 0 || static_cast<unsigned>(orig_slot) >= slot_cap)
                    return;
                const std::size_t dst_slot = static_cast<std::size_t>(orig_slot);
                const float out_v = col_valid
                    ? rocm_native_quantised_weight_route_rn(smem.u.dn.sWeight[r], val)
                    : 0.0f;
                if (full_sub32)
                {
                    my_stage[l32] = out_v;
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                    if (l32 < 8u)
                    {
                        const auto *s4 = reinterpret_cast<const RawInt4 *>(my_stage);
                        auto *d4 = reinterpret_cast<RawInt4 *>(
                            dst_base + dst_slot * static_cast<std::size_t>(H) + static_cast<std::size_t>(first_sub));
                        __builtin_nontemporal_store(s4[l32], d4 + l32);
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                }
                else if (col_valid)
                {
                    __builtin_nontemporal_store(
                        out_v, dst_base + dst_slot * static_cast<std::size_t>(H) + static_cast<std::size_t>(col));
                }
            };
            emitRow(0, a0);
            if (rows > 1) emitRow(1, a1);
            if (rows > 2) emitRow(2, a2);
            if (rows > 3) emitRow(3, a3);

            if (total_claims <= gdim) break;
            __syncthreads();
            if (tid == 0)
                smem.hdr.work_item = gdim + atomicAdd(&gh->next_dn_tile, 1u);
            __syncthreads();
            claim_id = __builtin_amdgcn_readfirstlane(smem.hdr.work_item);
        }
    }

    // =========================================================================
    // Slow / Compat all-19-codebook path (Q2_K(10), IQ1_M(17), Compat(255))
    // Strictly scalar 1..4-row accumulators (ZERO private stack / ZERO spills!)
    // =========================================================================
    template <std::uint8_t CB>
    __device__ __forceinline__ void grpSlowStreamBlock4(
        rocm_q8_residual::NativeDecoder &decoder,
        const DeviceNativeQuantisedMatrixDesc &wdesc,
        unsigned blk,
        unsigned col,
        unsigned stride,
        LdsPtr<const FastQ8Block48> row_q8,
        int cnt,
        float &p0, float &p1, float &p2, float &p3) noexcept
    {
        const auto *pay = wdesc.payload;
        const auto *sc = static_cast<const std::uint16_t *>(wdesc.scales);
        const auto *mn = static_cast<const std::uint16_t *>(wdesc.mins);
        const auto *em = static_cast<const std::uint32_t *>(wdesc.emins);
        const std::uint8_t lay = wdesc.metadata_layout;
        auto evalRow = [&](int r, float &pacc) __attribute__((always_inline)) {
            LdsPtr<const FastQ8Block48> qptr = row_q8 + r;
            float c = 0.0f;
            if constexpr (CB == kFastDynamicCodebook)
                c = fastStreamBlockContributionIdxDynamic(wdesc.codebook_id, decoder, pay, sc, mn, em, lay, blk, col, stride, qptr);
            else
                c = fastStreamBlockContributionIdx<CB>(decoder, pay, sc, mn, em, lay, blk, col, stride, qptr);
            pacc = rocm_native_quantised_accumulate_rn(pacc, c);
        };
        evalRow(0, p0);
        if (cnt > 1) evalRow(1, p1);
        if (cnt > 2) evalRow(2, p2);
        if (cnt > 3) evalRow(3, p3);
    }

    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB>
    __device__ __forceinline__ void runGroupedPhase1Slow(
        const MappedFollowerMoEGroupedArgs &args,
        GroupedSharedLds<GateCB, DownCB, UpCB> &smem,
        const GroupedSoAViews &soa,
        const NativeEmbeddingIQTables &iq_tables) noexcept
    {
        (void)args;
        const unsigned num_groups = __builtin_amdgcn_readfirstlane(smem.hdr.num_groups);
        if (num_groups == 0u) return;

        const int tid = freshTid();
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const int N = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(routed_columns));
        const int K = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(hidden_columns));
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int bpr_n = __builtin_amdgcn_readfirstlane(N >> 5);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const bool is_up = (wave != 0);
        const unsigned claims_per_group = __builtin_amdgcn_readfirstlane(static_cast<unsigned>((N + 63) >> 6));
        const unsigned total_claims = __builtin_amdgcn_readfirstlane(num_groups * claims_per_group);
        auto *gh = readfirstlaneMutPtr(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
        const auto *bank_experts = readfirstlanePtr(smem.hdr.experts_table);
        rocm_q8_residual::NativeDecoder decoder(iq_tables);

        unsigned claim_id = bid;
        #pragma unroll 1
        while (claim_id < total_claims)
        {
            const unsigned g = __builtin_amdgcn_readfirstlane(claim_id / claims_per_group);
            const unsigned ch = __builtin_amdgcn_readfirstlane(claim_id - g * claims_per_group);
            const int eid = __builtin_amdgcn_readfirstlane(gh->group_expert[g]);
            const unsigned g_begin = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(gh->group_begin[g]));
            const int rows = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->group_cnt[g] & 0x7Fu));
            if (tid < rows)
            {
                const int eidx = static_cast<int>(gh->grouped_entry_idx[g_begin + static_cast<unsigned>(tid)]);
                smem.u.slow.sEntryIdx[tid] = eidx;
                smem.u.slow.sIdx[tid] = gh->entry_row[eidx];
            }
            __syncthreads();

            const int col = static_cast<int>(ch) * 64 + (tid & 63);
            const bool col_ok = (col < N);
            const DeviceNativeQuantisedMatrixDesc wdesc = is_up ? bank_experts[eid].up : bank_experts[eid].gate;
            const int k_parts = __builtin_amdgcn_readfirstlane(
                min(bpr, MoEProjectionNumericalContract::ordered_k_partitions));
            const int bpp = __builtin_amdgcn_readfirstlane(k_parts > 0 ? ((bpr + k_parts - 1) / k_parts) : 1);

            const int el = tid & 63;
            const int half = el >> 5;
            const unsigned l32 = static_cast<unsigned>(el & 31);
            const int nc = static_cast<int>(ch) * 2 + half;
            const bool ecol_ok = (nc * 32 + static_cast<int>(l32) < N);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            int part_end = min(bpp, bpr);
            int done_parts = 0;

            #pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                if (tid < rows)
                {
                    const std::size_t alin = std::size_t(smem.u.slow.sIdx[tid]) * std::size_t(bpr) + std::size_t(b);
                    const auto *src4 = reinterpret_cast<const int4 *>(soa.hq8 + alin * 32u);
                    auto *dst4 = reinterpret_cast<int4 *>(smem.u.slow.row_q8[tid].codes);
                    dst4[0] = src4[0];
                    dst4[1] = src4[1];
                    smem.u.slow.row_q8[tid].scale = soa.hsc[alin];
                    smem.u.slow.row_q8[tid].sum = soa.hsm[alin];
                }
                __syncthreads();
                if (col_ok)
                {
                    if (!is_up)
                        grpSlowStreamBlock4<GateCB>(decoder, wdesc, static_cast<unsigned>(b), static_cast<unsigned>(col),
                                                    static_cast<unsigned>(N), asLds<const FastQ8Block48>(smem.u.slow.row_q8), rows, p0, p1, p2, p3);
                    else
                        grpSlowStreamBlock4<UpCB>(decoder, wdesc, static_cast<unsigned>(b), static_cast<unsigned>(col),
                                                  static_cast<unsigned>(N), asLds<const FastQ8Block48>(smem.u.slow.row_q8), rows, p0, p1, p2, p3);
                    if (b + 1 == part_end)
                    {
                        a0 = (k_parts == 1) ? p0 : device_fp32_contract::add(a0, p0); p0 = 0.0f;
                        if (rows > 1) { a1 = (k_parts == 1) ? p1 : device_fp32_contract::add(a1, p1); p1 = 0.0f; }
                        if (rows > 2) { a2 = (k_parts == 1) ? p2 : device_fp32_contract::add(a2, p2); p2 = 0.0f; }
                        if (rows > 3) { a3 = (k_parts == 1) ? p3 : device_fp32_contract::add(a3, p3); p3 = 0.0f; }
                        part_end = min(part_end + bpp, bpr);
                        ++done_parts;
                    }
                }
                __syncthreads();
            }
            if (col_ok && k_parts > 1 && done_parts < k_parts)
            {
                a0 = device_fp32_contract::add(a0, 0.0f);
                if (rows > 1) a1 = device_fp32_contract::add(a1, 0.0f);
                if (rows > 2) a2 = device_fp32_contract::add(a2, 0.0f);
                if (rows > 3) a3 = device_fp32_contract::add(a3, 0.0f);
            }

            smem.u.slow.sExch[wave][0][el] = a0;
            if (rows > 1) smem.u.slow.sExch[wave][1][el] = a1;
            if (rows > 2) smem.u.slow.sExch[wave][2][el] = a2;
            if (rows > 3) smem.u.slow.sExch[wave][3][el] = a3;
            __syncthreads();
            if (ecol_ok)
            {
                #pragma unroll 1
                for (int r = wave; r < rows; r += 2)
                {
                    const float sw = m1BranchlessSwiGLU(smem.u.slow.sExch[0][r][el], smem.u.slow.sExch[1][r][el]);
                    const std::size_t slot = static_cast<std::size_t>(smem.u.slow.sEntryIdx[r]);
                    const std::size_t blk = slot * static_cast<std::size_t>(bpr_n) + static_cast<std::size_t>(nc);
                    m1Quantize32ToSoA(
                        sw, l32,
                        soa.aq8 + slot * static_cast<std::size_t>(N) + static_cast<std::size_t>(nc) * 32u,
                        soa.asc + blk, soa.asm_ + blk);
                }
            }

            if (total_claims <= gdim) break;
            __syncthreads();
            if (tid == 0)
                smem.hdr.work_item = gdim + atomicAdd(&gh->next_gu_tile, 1u);
            __syncthreads();
            claim_id = __builtin_amdgcn_readfirstlane(smem.hdr.work_item);
        }
    }

    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB>
    __device__ __forceinline__ void runGroupedPhase2Slow(
        const MappedFollowerMoEGroupedArgs &args,
        GroupedSharedLds<GateCB, DownCB, UpCB> &smem,
        const GroupedSoAViews &soa,
        const NativeEmbeddingIQTables &iq_tables,
        float *dst_base,
        std::int32_t *row_fixed32,
        unsigned slot_cap,
        unsigned use_wire_now) noexcept
    {
        (void)args;
        const unsigned num_groups = __builtin_amdgcn_readfirstlane(smem.hdr.num_groups);
        if (num_groups == 0u) return;

        const int tid = freshTid();
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const int H = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(hidden_columns));
        const int F = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(routed_columns));
        const int bpr = __builtin_amdgcn_readfirstlane(F >> 5);
        const unsigned sub = static_cast<unsigned>(tid >> 5);
        const unsigned l32 = static_cast<unsigned>(tid & 31);
        const unsigned claims_per_group = __builtin_amdgcn_readfirstlane(static_cast<unsigned>((H + 127) >> 7));
        const unsigned total_claims = __builtin_amdgcn_readfirstlane(num_groups * claims_per_group);
        const bool dst_aligned =
            __builtin_amdgcn_readfirstlane((reinterpret_cast<std::uintptr_t>(dst_base) & 15u) == 0u) && ((H & 3) == 0);
        auto *gh = readfirstlaneMutPtr(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
        const auto *bank_experts = readfirstlanePtr(smem.hdr.experts_table);
        rocm_q8_residual::NativeDecoder decoder(iq_tables);

        unsigned claim_id = bid;
        #pragma unroll 1
        while (claim_id < total_claims)
        {
            const unsigned g = __builtin_amdgcn_readfirstlane(claim_id / claims_per_group);
            const unsigned h_pair = __builtin_amdgcn_readfirstlane(claim_id - g * claims_per_group);
            const int eid = __builtin_amdgcn_readfirstlane(gh->group_expert[g]);
            const unsigned g_begin = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(gh->group_begin[g]));
            const int rows = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->group_cnt[g] & 0x7Fu));
            if (tid < rows)
            {
                const int eidx = static_cast<int>(gh->grouped_entry_idx[g_begin + static_cast<unsigned>(tid)]);
                smem.u.slow.sEntryIdx[tid] = eidx;
                smem.u.slow.sIdx[tid] = gh->entry_row[eidx];
                smem.u.slow.sOrigSlot[tid] = gh->original_slots[eidx];
                smem.u.slow.sWeight[tid] = gh->weights[eidx];
            }
            __syncthreads();

            const int first_sub = static_cast<int>(h_pair) * 128 + static_cast<int>(sub) * 32;
            const int col = first_sub + static_cast<int>(l32);
            const bool col_valid = (col < H);
            const DeviceNativeQuantisedMatrixDesc wdesc = bank_experts[eid].down;
            const int k_parts = __builtin_amdgcn_readfirstlane(
                min(bpr, MoEProjectionNumericalContract::ordered_k_partitions));
            const int bpp = __builtin_amdgcn_readfirstlane(k_parts > 0 ? ((bpr + k_parts - 1) / k_parts) : 1);
            const bool full_sub32 = dst_aligned && (first_sub + 32 <= H);
            float *my_stage = smem.u.slow.sub_stage[sub];

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            int part_end = min(bpp, bpr);
            int done_parts = 0;

            #pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                if (tid < rows)
                {
                    const std::size_t alin = std::size_t(smem.u.slow.sEntryIdx[tid]) * std::size_t(bpr) + std::size_t(b);
                    const auto *src4 = reinterpret_cast<const int4 *>(soa.aq8 + alin * 32u);
                    auto *dst4 = reinterpret_cast<int4 *>(smem.u.slow.row_q8[tid].codes);
                    dst4[0] = src4[0];
                    dst4[1] = src4[1];
                    smem.u.slow.row_q8[tid].scale = soa.asc[alin];
                    smem.u.slow.row_q8[tid].sum = soa.asm_[alin];
                }
                __syncthreads();
                if (col_valid)
                {
                    grpSlowStreamBlock4<DownCB>(decoder, wdesc, static_cast<unsigned>(b), static_cast<unsigned>(col),
                                                static_cast<unsigned>(H), asLds<const FastQ8Block48>(smem.u.slow.row_q8), rows, p0, p1, p2, p3);
                    if (b + 1 == part_end)
                    {
                        a0 = (k_parts == 1) ? p0 : device_fp32_contract::add(a0, p0); p0 = 0.0f;
                        if (rows > 1) { a1 = (k_parts == 1) ? p1 : device_fp32_contract::add(a1, p1); p1 = 0.0f; }
                        if (rows > 2) { a2 = (k_parts == 1) ? p2 : device_fp32_contract::add(a2, p2); p2 = 0.0f; }
                        if (rows > 3) { a3 = (k_parts == 1) ? p3 : device_fp32_contract::add(a3, p3); p3 = 0.0f; }
                        part_end = min(part_end + bpp, bpr);
                        ++done_parts;
                    }
                }
                __syncthreads();
            }
            if (col_valid && k_parts > 1 && done_parts < k_parts)
            {
                a0 = device_fp32_contract::add(a0, 0.0f);
                if (rows > 1) a1 = device_fp32_contract::add(a1, 0.0f);
                if (rows > 2) a2 = device_fp32_contract::add(a2, 0.0f);
                if (rows > 3) a3 = device_fp32_contract::add(a3, 0.0f);
            }

            auto emitSlowRow = [&](int r, float val) {
                if (first_sub >= H) return;
                if (use_wire_now != 0u)
                {
                    if (col_valid)
                    {
                        const float out_val = rocm_native_quantised_weight_route_rn(smem.u.slow.sWeight[r], val);
                        const std::int32_t q = moe_activation_packet_device::quantizePrefillFixed32(out_val);
                        const std::size_t row_idx = static_cast<std::size_t>(
                            __builtin_amdgcn_readfirstlane(smem.u.slow.sIdx[r]));
                        atomicAdd(row_fixed32 + row_idx * static_cast<std::size_t>(H) + static_cast<std::size_t>(col), q);
                    }
                    return;
                }
                const int orig_slot = __builtin_amdgcn_readfirstlane(smem.u.slow.sOrigSlot[r]);
                if (orig_slot < 0 || static_cast<unsigned>(orig_slot) >= slot_cap) return;
                const std::size_t dst_slot_idx = static_cast<std::size_t>(orig_slot);
                const float out_val = col_valid
                    ? rocm_native_quantised_weight_route_rn(smem.u.slow.sWeight[r], val)
                    : 0.0f;
                if (full_sub32)
                {
                    my_stage[l32] = out_val;
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                    if (l32 < 8u)
                    {
                        const auto *src4 = reinterpret_cast<const RawInt4 *>(my_stage);
                        auto *dst4 = reinterpret_cast<RawInt4 *>(
                            dst_base + dst_slot_idx * static_cast<std::size_t>(H) + static_cast<std::size_t>(first_sub));
                        __builtin_nontemporal_store(src4[l32], dst4 + l32);
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                }
                else if (col_valid)
                {
                    __builtin_nontemporal_store(
                        out_val, dst_base + dst_slot_idx * static_cast<std::size_t>(H) + static_cast<std::size_t>(col));
                }
            };
            emitSlowRow(0, a0);
            if (rows > 1) emitSlowRow(1, a1);
            if (rows > 2) emitSlowRow(2, a2);
            if (rows > 3) emitSlowRow(3, a3);

            if (total_claims <= gdim) break;
            __syncthreads();
            if (tid == 0)
                smem.hdr.work_item = gdim + atomicAdd(&gh->next_dn_tile, 1u);
            __syncthreads();
            claim_id = __builtin_amdgcn_readfirstlane(smem.hdr.work_item);
        }
    }

    // =========================================================================
    // Main 1-kernel 128-thread resident grouped follower body (M = 2..16)
    // =========================================================================
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB = GateCB>
    __device__ __forceinline__ void fastMappedFollowerMoEGroupedBody(
        MappedFollowerMoEGroupedArgs &args,
        NativeEmbeddingIQTables &iq_tables,
        GroupedSharedLds<GateCB, DownCB, UpCB> &smem)
    {
        {
            FastWeightedGridBarrier entry_grid{LLAMINAR_GFOLLOWER_FIELD(barrier_state)};
            entry_grid.validateEntry();
        }

        // =====================================================================
        // Phase 0a (Block 0, 128 thr): Acquire + Burst + Parallel Validate + Balanced Chunking
        // =====================================================================
        if (blockIdx.x == 0u)
        {
            const unsigned tid = threadIdx.x;
            const unsigned wave = tid >> 6u;
            const unsigned lane = tid & 63u;
            auto *burst = &smem.u.p0;
            auto *gh = asGlobal(LLAMINAR_GFOLLOWER_FIELD(scratch_header));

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
                burst->dispatch_timeline = observed;
                burst->val_bad = 0u;
            }
            __syncthreads();

            const auto &pkt = args.dispatch_packet.packet;
            const unsigned row_cap = min(static_cast<unsigned>(kMaxMappedFollowerSmallGroupedRows),
                                         static_cast<unsigned>(pkt.row_capacity));
            const unsigned entry_cap = min(static_cast<unsigned>(kMaxMappedFollowerSmallGroupedEntries),
                                           static_cast<unsigned>(pkt.entry_capacity));
            if (wave == 0u)
            {
                if (lane < GroupedPhase0BurstLds::kDescWords)
                {
                    const std::uint32_t bank = moeOverlayActivationBufferIndex(args.dispatch_packet.stage_ordinal);
                    const auto *desc_src = reinterpret_cast<const std::uint64_t *>(
                        &args.dispatch_packet.control->buffers[bank].dispatch_descriptor);
                    burst->desc_words[lane] = moe_activation_packet_device::loadPeerPublished(desc_src + lane);
                }
                else if (lane >= 16u && lane < 16u + row_cap)
                {
                    const unsigned r = lane - 16u;
                    burst->row_ids[r] = moe_activation_packet_device::loadPeerPublished(pkt.row_ids + r);
                }
                else if (lane >= 32u && lane < 32u + row_cap + 1u)
                {
                    const unsigned r = lane - 32u;
                    burst->entry_offsets[r] = moe_activation_packet_device::loadPeerPublished(pkt.entry_offsets + r);
                }
            }
            __syncthreads();

            constexpr unsigned kLiveRowsWord =
                offsetof(MoEOverlayActivationPayloadDescriptor, live_rows) / sizeof(std::uint64_t);
            constexpr unsigned kLiveEntriesWord =
                offsetof(MoEOverlayActivationPayloadDescriptor, live_entries) / sizeof(std::uint64_t);
            const std::uint64_t peek_lr64 = burst->desc_words[kLiveRowsWord];
            const std::uint64_t peek_le64 = burst->desc_words[kLiveEntriesWord];
            const unsigned peek_lr = (peek_lr64 <= static_cast<std::uint64_t>(row_cap))
                ? static_cast<unsigned>(peek_lr64) : (row_cap + 1u);
            const unsigned peek_le = (peek_le64 <= static_cast<std::uint64_t>(entry_cap))
                ? static_cast<unsigned>(peek_le64) : (entry_cap + 1u);

            if (peek_lr > 0u && peek_lr <= row_cap && peek_le > 0u && peek_le <= entry_cap)
            {
                const unsigned sub = tid >> 5u;
                const unsigned l32 = tid & 31u;
                if (sub == 0u)
                    for (unsigned idx = l32; idx < peek_le; idx += 32u)
                        burst->expert_ids[idx] = moe_activation_packet_device::loadPeerPublished(pkt.expert_ids + idx);
                else if (sub == 1u)
                    for (unsigned idx = l32; idx < peek_le; idx += 32u)
                        burst->u.raw.route_weights[idx] = moe_activation_packet_device::loadPeerPublished(pkt.route_weights + idx);
                else if (sub == 2u)
                    for (unsigned idx = l32; idx < peek_le; idx += 32u)
                        burst->u.raw.original_slots[idx] = moe_activation_packet_device::loadPeerPublished(pkt.original_route_slots + idx);
                else
                    for (unsigned idx = l32; idx < peek_le; idx += 32u)
                        burst->u.raw.compact_slots[idx] = moe_activation_packet_device::loadPeerPublished(pkt.compact_route_slots + idx);
                __syncthreads();

                // Parallel 128-thread division-free validation + coalesced gh->row_ids/entry_offsets/entry_row/weights/slots write!
                // After this sync, burst->u.raw is dead and can be overlaid by burst->u.hist/fallback!
                const unsigned top_k = static_cast<unsigned>(pkt.top_k);
                const unsigned phys_rows = static_cast<unsigned>(args.dispatch_packet.physical_rows);
                unsigned local_bad = 0u;
                if (tid < peek_lr)
                {
                    const int rid = burst->row_ids[tid];
                    const int beg = burst->entry_offsets[tid];
                    const int end = burst->entry_offsets[tid + 1u];
                    if (rid < 0 || static_cast<unsigned>(rid) >= phys_rows ||
                        (tid > 0u && rid <= burst->row_ids[tid - 1u]) ||
                        (tid == 0u && beg != 0) ||
                        end <= beg || static_cast<unsigned>(end - beg) > top_k ||
                        static_cast<unsigned>(end) > peek_le)
                        local_bad = 1u;
                    if (tid + 1u == peek_lr && static_cast<unsigned>(end) != peek_le)
                        local_bad = 1u;
                    gh->row_ids[tid] = rid;
                    gh->entry_offsets[tid] = beg;
                    if (tid + 1u == peek_lr)
                        gh->entry_offsets[peek_lr] = end;
                }
                for (unsigned idx = tid; idx < peek_le; idx += 128u)
                {
                    unsigned lo = 0u, hi = peek_lr - 1u;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s)
                    {
                        const unsigned mid = (lo + hi) >> 1u;
                        if (static_cast<unsigned>(burst->entry_offsets[mid + 1u]) <= idx) lo = mid + 1u;
                        else hi = mid;
                    }
                    const unsigned r = lo;
                    const int rid = burst->row_ids[r];
                    const int beg = burst->entry_offsets[r];
                    const int os = burst->u.raw.original_slots[idx];
                    const int cs = burst->u.raw.compact_slots[idx];
                    const float rw = burst->u.raw.route_weights[idx];
                    const int row_base = rid * static_cast<int>(top_k);
                    if (burst->expert_ids[idx] < 0 || !isfinite(rw) ||
                        os < row_base || os >= row_base + static_cast<int>(top_k) ||
                        (static_cast<int>(idx) > beg && os <= burst->u.raw.original_slots[idx - 1u]) ||
                        cs != static_cast<int>(r * top_k) + (static_cast<int>(idx) - beg))
                        local_bad = 1u;
                    gh->entry_row[idx] = static_cast<std::int32_t>(r);
                    gh->weights[idx] = rw;
                    gh->original_slots[idx] = os;
                }
                if (local_bad) atomicOr(&burst->val_bad, 1u);
                __syncthreads();
            }

            if (tid == 0u)
            {
                const auto &launch = args.dispatch_packet;
                *launch.active_row_count_device = 0;
                auto *control = const_cast<MoEOverlayActivationEpochControl *>(launch.control);
                constexpr auto endpoint = MoEOverlayActivationEndpoint::Follower;
                constexpr auto operation = MoEOverlayActivationOperation::ConsumeDispatch;

                bool validated_ok = false;
                if (!followerGrantActive(control, launch.grant, launch.stage_ordinal, launch.physical_rows))
                {
                    followerPublishFailureGranted(
                        control, launch.grant, operation, MoEOverlayActivationStatusCode::InvalidControl,
                        launch.stage_ordinal, launch.model_layer_index, 0u);
                }
                else
                {
                    const std::int32_t expected_prev =
                        launch.stage_ordinal == 0u ? -1 : static_cast<std::int32_t>(launch.stage_ordinal - 1u);
                    if (launch.grant->last_consumed_stage != expected_prev)
                    {
                        followerPublishFailureGranted(
                            control, launch.grant, operation, MoEOverlayActivationStatusCode::OutOfOrder,
                            launch.stage_ordinal, launch.model_layer_index, 0u);
                    }
                    else
                    {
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
                        }
                        else
                        {
                            std::uint64_t desc_tmp[GroupedPhase0BurstLds::kDescWords];
                            #pragma unroll
                            for (unsigned w = 0u; w < GroupedPhase0BurstLds::kDescWords; ++w)
                                desc_tmp[w] = burst->desc_words[w];
                            MoEOverlayActivationPayloadDescriptor desc{};
                            __builtin_memcpy(&desc, desc_tmp, sizeof(desc));

                            const bool desc_ok =
                                dispatch_timeline == timeline &&
                                moe_activation_packet_device::validDescriptor(
                                    desc, *launch.grant, launch.stage_ordinal, launch.model_layer_index, timeline) &&
                                desc.live_rows <= static_cast<std::uint64_t>(launch.physical_rows) &&
                                desc.live_rows <= launch.packet.row_capacity &&
                                desc.live_rows <= static_cast<std::uint64_t>(kMaxMappedFollowerSmallGroupedRows) &&
                                desc.live_entries <= launch.packet.entry_capacity &&
                                desc.live_entries <= static_cast<std::uint64_t>(kMaxMappedFollowerSmallGroupedEntries) &&
                                desc.live_entries <= desc.live_rows * static_cast<std::uint64_t>(launch.packet.top_k) &&
                                desc.payload_bytes == moeOverlayDispatchPayloadBytes(
                                    desc.live_rows, desc.live_entries, static_cast<std::uint32_t>(launch.packet.d_model)) &&
                                (desc.live_rows == 0u
                                     ? (desc.live_entries == 0u && burst->entry_offsets[0] == 0)
                                     : (desc.live_entries > 0u && burst->val_bad == 0u));

                            if (!desc_ok)
                            {
                                followerPublishFailureGranted(
                                    control, launch.grant, operation, MoEOverlayActivationStatusCode::PayloadMismatch,
                                    launch.stage_ordinal, launch.model_layer_index, dispatch_timeline);
                            }
                            else
                            {
                                *launch.active_row_count_device = static_cast<std::int32_t>(desc.live_rows);
                                launch.grant->live_rows = static_cast<std::uint32_t>(desc.live_rows);
                                launch.grant->live_entries = static_cast<std::uint32_t>(desc.live_entries);
                                launch.grant->single_row_id = (desc.live_rows == 1u) ? burst->row_ids[0] : -1;
                                if (desc.live_rows > 0u && desc.live_entries > 0u)
                                {
                                    moe_activation_packet_device::publishSuccess(
                                        control, launch.grant, endpoint, operation, launch.stage_ordinal,
                                        launch.model_layer_index, timeline, /*consumed=*/true, /*published=*/false);
                                    validated_ok = true;
                                }
                                else
                                {
                                    gh->entry_offsets[0] = 0;
                                    launch.grant->last_consumed_stage = static_cast<std::int32_t>(launch.stage_ordinal);
                                }
                            }
                        }
                    }
                }

                const auto *grant = launch.grant;
                const bool grant_ok = grant &&
                    grant->state == static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active) &&
                    grant->code == static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
                const bool valid_active = validated_ok && grant_ok &&
                    grant->live_rows > 0u && grant->live_entries > 0u;
                const bool valid_empty = (!valid_active) && grant_ok;
                burst->valid_active_flag = valid_active ? 1u : 0u;
                burst->valid_empty_flag = valid_empty ? 1u : 0u;
                gh->p2p_active_flags = 0u;
                gh->p2p_union_count = 0u;

                if (!valid_active)
                {
                    if (!args.p2p.active())
                    {
                        groupedFollowerPackReturnMetadataGranted(args.return_packet);
                        __threadfence_system();
                        moe_activation_packet_device::storeSystemRelaxed64(args.return_publication);
                    }
                    auto *sample = LLAMINAR_GFOLLOWER_FIELD(service_telemetry_sample);
                    if (sample && sample->magic != kDeviceMoEOverlayServiceTelemetryMagic)
                    {
                        sample->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                        sample->version = kDeviceMoEOverlayServiceTelemetryVersion;
                    }
                    const unsigned use_q8_e = valid_empty && moeOverlayUsesExactQ8DispatchWire(
                        launch.prefill_wire_policy, grant->graph_role, launch.physical_rows) ? 1u : 0u;
                    const unsigned use_fp_e = valid_empty && moeOverlayUsesFixedPointReturnWire(
                        args.return_packet.prefill_wire_policy, grant->graph_role, args.return_packet.physical_rows) ? 2u : 0u;
                    const unsigned use_wire_e = use_q8_e | use_fp_e;
                    smem.hdr.live_rows = 0u;
                    smem.hdr.live_entries = 0u;
                    smem.hdr.local_live_count = 0u;
                    smem.hdr.num_groups = 0u;
                    smem.hdr.use_prefill_wire = use_wire_e;
                    gh->live_rows = 0u;
                    gh->live_entries = 0u;
                    gh->local_live_count = 0u;
                    gh->num_groups = 0u;
                    gh->use_prefill_wire = use_wire_e;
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
                    const unsigned use_q8 = moeOverlayUsesExactQ8DispatchWire(
                        launch.prefill_wire_policy, grant->graph_role, launch.physical_rows) ? 1u : 0u;
                    const unsigned use_fp_ret = moeOverlayUsesFixedPointReturnWire(
                        args.return_packet.prefill_wire_policy, grant->graph_role, args.return_packet.physical_rows) ? 2u : 0u;
                    const unsigned use_wire = use_q8 | use_fp_ret;
                    smem.hdr.live_rows = lr;
                    smem.hdr.live_entries = le;
                    smem.hdr.use_prefill_wire = use_wire;
                    gh->live_rows = lr;
                    gh->live_entries = le;
                    gh->use_prefill_wire = use_wire;
                    groupedFollowerAcquireBankMetadata(
                        smem.hdr,
                        LLAMINAR_GFOLLOWER_FIELD(scratch_header),
                        reinterpret_cast<DeviceMoELayerRuntimeView *>(LLAMINAR_GFOLLOWER_FIELD(runtime)),
                        static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(experts)));
                }
            }
            __syncthreads();

            // In-Switch P2P Phase 0a 64-byte active-row mask & mode exchange (ALL peers participate, even valid-empty!).
            if (args.p2p.active())
            {
                const unsigned H_p0 = static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(hidden_columns));
                const unsigned phys_p0 = static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(physical_rows));
                const bool shared_phys_p0 =
                    (args.dispatch_packet.hidden_payload_layout ==
                     MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows);
                const bool exact_q8_ok_p0 = ((smem.hdr.use_prefill_wire & 1u) != 0u) && ((H_p0 & 31u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(args.dispatch_packet.packet.hidden_rows_fp32) & 15u) == 0u);
                const bool ret_ok_p0 = ((smem.hdr.use_prefill_wire & 2u) != 0u) && ((H_p0 & 7u) == 0u) &&
                    (args.return_packet.returned.row_wide_flags != nullptr) &&
                    ((reinterpret_cast<std::uintptr_t>(args.return_packet.returned.canonical_route_contributions_fp32) & 15u) == 0u);
                const bool p0b_want = ((args.p2p.enable_flags & kMappedFollowerP2PEnableBroadcast) != 0u) &&
                                      shared_phys_p0 && exact_q8_ok_p0;
                const bool p2b_want = ((args.p2p.enable_flags & kMappedFollowerP2PEnableReturnFold) != 0u) &&
                                      shared_phys_p0 && ret_ok_p0;
                const bool valid_active_p0 = (burst->valid_active_flag != 0u);
                const bool valid_empty_p0 = (burst->valid_empty_flag != 0u);
                const bool aborted_p0 = (!valid_active_p0) && (!valid_empty_p0);

                p2pBlock0Phase0aExchange<static_cast<unsigned>(kMaxMappedFollowerSmallGroupedRows), 128u>(
                    args.p2p, args.dispatch_packet.control, gh, phys_p0,
                    valid_active_p0 ? smem.hdr.live_rows : 0u,
                    burst->row_ids, burst->entry_offsets,
                    p0b_want, p2b_want, valid_empty_p0, aborted_p0);

                if (tid == 0u && !valid_active_p0 &&
                    (gh->p2p_active_flags & kP2PActiveParticipating) == 0u)
                {
                    groupedFollowerPackReturnMetadataGranted(args.return_packet);
                    __threadfence_system();
                    moe_activation_packet_device::storeSystemRelaxed64(args.return_publication);
                }
                __syncthreads();
            }

            const unsigned le = smem.hdr.live_entries;
            if (le > 0u)
            {
                const unsigned lr = smem.hdr.live_rows;
                const unsigned bank_experts = smem.hdr.expert_count;
                const std::uint8_t *local_mask = smem.hdr.local_compute_mask;
                const bool obs_hist = (LLAMINAR_GFOLLOWER_FIELD(observe_histogram) != 0u);
                std::uint64_t *h_sel = smem.hdr.hist_sel;
                std::uint64_t *h_loc = smem.hdr.hist_loc;
                const unsigned req_max_c = (args.max_group_c > 0u) ? args.max_group_c : 4u;
                const unsigned auto_max_c = (lr <= 8u) ? 3u : 4u;
                const unsigned max_c = max(1u, min(static_cast<unsigned>(kGroupedMaxC), min(req_max_c, auto_max_c)));

                if (__builtin_expect(bank_experts <= kGroupedHistMaxE, 1))
                {
                    for (unsigned e = tid; e < bank_experts; e += 128u)
                        burst->u.hist.exp_cnt[e] = 0u;
                    if (tid < 5u)
                        burst->u.hist.bkt_uniq_cnt[tid] = 0u;
                    __syncthreads();

                    for (unsigned idx = tid; idx < le; idx += 128u)
                    {
                        const int eid = burst->expert_ids[idx];
                        const bool loc = (eid >= 0 && static_cast<unsigned>(eid) < bank_experts &&
                                          globalWeight<std::uint8_t>(local_mask + eid) != 0u);
                        burst->is_local_flag[idx] = loc ? 1u : 0u;
                        gh->experts[idx] = loc ? eid : -1;
                        if (loc)
                        {
                            burst->entry_rank[idx] = static_cast<std::uint8_t>(atomicAdd(&burst->u.hist.exp_cnt[eid], 1u));
                            if (obs_hist)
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
                    }
                    __syncthreads();

                    for (unsigned e = tid; e < bank_experts; e += 128u)
                    {
                        const unsigned cnt = burst->u.hist.exp_cnt[e];
                        if (cnt == 0u) continue;
                        const unsigned n_chunks = grpCeilDivSmall(cnt, max_c);
                        const unsigned bkt = (n_chunks > 1u) ? 0u : ((cnt == 4u) ? 1u : ((cnt == 3u) ? 2u : ((cnt == 2u) ? 3u : 4u)));
                        const unsigned slot = atomicAdd(&burst->u.hist.bkt_uniq_cnt[bkt], 1u);
                        burst->u.hist.bkt_eids[bkt][slot] = static_cast<std::uint16_t>(e);
                    }
                    __syncthreads();

                    if (tid == 0u)
                    {
                        unsigned num_groups = 0u;
                        unsigned pos = 0u;
                        #pragma unroll
                        for (unsigned bkt = 0u; bkt < 5u; ++bkt)
                        {
                            const unsigned nu = burst->u.hist.bkt_uniq_cnt[bkt];
                            #pragma unroll 1
                            for (unsigned u = 0u; u < nu; ++u)
                            {
                                const unsigned e = burst->u.hist.bkt_eids[bkt][u];
                                const unsigned cnt = burst->u.hist.exp_cnt[e];
                                burst->u.hist.exp_out_pos[e] = static_cast<std::uint16_t>(pos);
                                const unsigned n_chunks = grpCeilDivSmall(cnt, max_c);
                                const unsigned base = grpDivSmall(cnt, n_chunks);
                                const unsigned rem = cnt - base * n_chunks;
                                const std::uint8_t split_flag = (n_chunks > 1u) ? 0x80u : 0x00u;
                                #pragma unroll 1
                                for (unsigned ch = 0u; ch < n_chunks; ++ch)
                                {
                                    const unsigned c_here = base + (ch < rem ? 1u : 0u);
                                    gh->group_expert[num_groups] = static_cast<std::int32_t>(e);
                                    gh->group_begin[num_groups] = static_cast<std::uint16_t>(pos);
                                    gh->group_cnt[num_groups] = static_cast<std::uint8_t>(c_here | split_flag);
                                    pos += c_here;
                                    ++num_groups;
                                }
                            }
                        }
                        gh->local_live_count = pos;
                        gh->num_groups = num_groups;
                        gh->next_gu_tile = 0u;
                        gh->next_dn_tile = 0u;
                    }
                    __syncthreads();

                    for (unsigned idx = tid; idx < le; idx += 128u)
                    {
                        if (burst->is_local_flag[idx] != 0u)
                        {
                            const unsigned e = static_cast<unsigned>(burst->expert_ids[idx]);
                            const unsigned dst_pos = static_cast<unsigned>(burst->u.hist.exp_out_pos[e]) +
                                                     static_cast<unsigned>(burst->entry_rank[idx]);
                            gh->grouped_entry_idx[dst_pos] = static_cast<std::uint16_t>(idx);
                        }
                    }
                    __syncthreads();
                }
                else
                {
                    // Arbitrary expert count (> 512) fallback with identical balanced max_c <= 4 chunking!
                    for (unsigned idx = tid; idx < le; idx += 128u)
                    {
                        const int eid = burst->expert_ids[idx];
                        const bool loc = (eid >= 0 && static_cast<unsigned>(eid) < bank_experts &&
                                          globalWeight<std::uint8_t>(local_mask + eid) != 0u);
                        burst->is_local_flag[idx] = loc ? 1u : 0u;
                        gh->experts[idx] = loc ? eid : -1;
                        if (loc && obs_hist)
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
                    __syncthreads();

                    if (tid == 0u)
                    {
                        unsigned num_uniq = 0u;
                        #pragma unroll 1
                        for (unsigned i = 0u; i < le; ++i)
                        {
                            if (burst->is_local_flag[i] == 0u) continue;
                            const int eid = burst->expert_ids[i];
                            unsigned match = num_uniq;
                            #pragma unroll 1
                            for (unsigned u = 0u; u < num_uniq; ++u)
                            {
                                if (burst->u.fallback.uniq_eid[u] == eid) { match = u; break; }
                            }
                            burst->u.fallback.next_in_grp[i] = 0xFFFFu;
                            if (match < num_uniq)
                            {
                                const unsigned prev_tail = burst->u.fallback.uniq_tail[match];
                                burst->u.fallback.next_in_grp[prev_tail] = static_cast<std::uint16_t>(i);
                                burst->u.fallback.uniq_tail[match] = static_cast<std::uint16_t>(i);
                                burst->u.fallback.uniq_cnt[match] += 1u;
                            }
                            else
                            {
                                burst->u.fallback.uniq_eid[num_uniq] = eid;
                                burst->u.fallback.uniq_cnt[num_uniq] = 1u;
                                burst->u.fallback.uniq_head[num_uniq] = static_cast<std::uint16_t>(i);
                                burst->u.fallback.uniq_tail[num_uniq] = static_cast<std::uint16_t>(i);
                                ++num_uniq;
                            }
                        }

                        unsigned num_groups = 0u;
                        unsigned pos = 0u;
                        #pragma unroll 1
                        for (unsigned bkt = 0u; bkt < 5u; ++bkt)
                        {
                            #pragma unroll 1
                            for (unsigned u = 0u; u < num_uniq; ++u)
                            {
                                const unsigned cnt = burst->u.fallback.uniq_cnt[u];
                                const unsigned n_chunks = grpCeilDivSmall(cnt, max_c);
                                const unsigned ubkt = (n_chunks > 1u) ? 0u : ((cnt == 4u) ? 1u : ((cnt == 3u) ? 2u : ((cnt == 2u) ? 3u : 4u)));
                                if (ubkt != bkt) continue;
                                const int eid = burst->u.fallback.uniq_eid[u];
                                const unsigned base = grpDivSmall(cnt, n_chunks);
                                const unsigned rem = cnt - base * n_chunks;
                                const std::uint8_t split_flag = (n_chunks > 1u) ? 0x80u : 0x00u;
                                unsigned cur = burst->u.fallback.uniq_head[u];
                                #pragma unroll 1
                                for (unsigned ch = 0u; ch < n_chunks; ++ch)
                                {
                                    const unsigned c_here = base + (ch < rem ? 1u : 0u);
                                    gh->group_expert[num_groups] = eid;
                                    gh->group_begin[num_groups] = static_cast<std::uint16_t>(pos);
                                    gh->group_cnt[num_groups] = static_cast<std::uint8_t>(c_here | split_flag);
                                    #pragma unroll 1
                                    for (unsigned k = 0u; k < c_here; ++k)
                                    {
                                        gh->grouped_entry_idx[pos++] = static_cast<std::uint16_t>(cur);
                                        cur = burst->u.fallback.next_in_grp[cur];
                                    }
                                    ++num_groups;
                                }
                            }
                        }
                        gh->local_live_count = pos;
                        gh->num_groups = num_groups;
                        gh->next_gu_tile = 0u;
                        gh->next_dn_tile = 0u;
                    }
                    __syncthreads();
                }
            }
        }

        // Barrier 0: Block 0 published header + balanced expert groups (or empty return!)
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<0>();

        {
            const auto *gh = LLAMINAR_GFOLLOWER_FIELD(scratch_header);
            if (threadIdx.x == 0u)
            {
                smem.hdr.live_rows = globalWeight<std::uint32_t>(&gh->live_rows);
                smem.hdr.live_entries = globalWeight<std::uint32_t>(&gh->live_entries);
                smem.hdr.local_live_count = globalWeight<std::uint32_t>(&gh->local_live_count);
                smem.hdr.expert_count = globalWeight<std::uint32_t>(&gh->expert_count);
                smem.hdr.use_prefill_wire = globalWeight<std::uint32_t>(&gh->use_prefill_wire);
                smem.hdr.num_groups = globalWeight<std::uint32_t>(&gh->num_groups);
                smem.hdr.p2p_active_flags = globalWeight<std::uint32_t>(&gh->p2p_active_flags);
                smem.hdr.p2p_union_count = globalWeight<std::uint32_t>(&gh->p2p_union_count);
                smem.hdr.experts_table = globalWeight<const DeviceMoEExpertDescriptorView *>(&gh->experts_table);
                smem.hdr.local_compute_mask = globalWeight<const std::uint8_t *>(&gh->local_compute_mask);
            }
            __syncthreads();
        }

        if (smem.hdr.live_entries == 0u &&
            (smem.hdr.p2p_active_flags & kP2PActiveParticipating) == 0u)
            return;

        const unsigned H = static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(hidden_columns));
        const unsigned F = static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(routed_columns));
        const unsigned phys_rows = static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(physical_rows));
        const unsigned top_k = static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(top_k));
        const GroupedSoAViews soa = makeGroupedSoAViews(
            LLAMINAR_GFOLLOWER_FIELD(scratch_hidden_q8),
            LLAMINAR_GFOLLOWER_FIELD(scratch_gate_partials),
            phys_rows, top_k, H, F);
        auto *row_fixed32 = LLAMINAR_GFOLLOWER_FIELD(scratch_row_fixed32);

        // =====================================================================
        // Phase 0b (ALL CTAs in parallel): In-Switch P2P Broadcast OR Coalesced ExactQ8 / FP32 -> SoA Q8 + Zero row_fixed32
        // =====================================================================
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned blocks = H >> 5u;
            const unsigned lr = smem.hdr.live_rows;
            const unsigned use_wire = smem.hdr.use_prefill_wire;
            const auto *gh = LLAMINAR_GFOLLOWER_FIELD(scratch_header);
            const bool shared_rows =
                (args.dispatch_packet.hidden_payload_layout ==
                 MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows);
            const float *pkt_hidden = args.dispatch_packet.packet.hidden_rows_fp32;

            // Zero active rows of L2-resident row_fixed32 across ALL CTAs (160 KB @ 324 CTAs -> < 0.3 us!).
            if (((use_wire & 2u) != 0u) && lr > 0u)
            {
                const unsigned total_u4 = (lr * H) >> 2u;
                auto *z4 = reinterpret_cast<uint4 *>(row_fixed32);
                const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                for (unsigned i = bid * 128u + tid; i < total_u4; i += gdim * 128u)
                    z4[i] = zero4;
            }

            if ((smem.hdr.p2p_active_flags & kP2PActiveP0b) != 0u)
            {
                const unsigned K = args.p2p.peer_count;
                const unsigned my_peer = args.p2p.my_peer_id;
                const unsigned union_cnt = smem.hdr.p2p_union_count;
                #pragma unroll 1
                for (unsigned u = my_peer + bid * K; u < union_cnt; u += gdim * K)
                {
                    const unsigned rid = static_cast<unsigned>(gh->p2p_union_rows[u]);
                    const unsigned other_peers =
                        static_cast<unsigned>(gh->p2p_rid_peer_mask[rid]) & ~(1u << my_peer);
                    const int my_local_row = static_cast<int>(gh->p2p_rid_to_local_row[rid]);
                    const float *src_row = pkt_hidden + std::size_t(rid) * H;
                    p2pExactQ8PushRow<128u>(
                        args.p2p, other_peers, my_local_row, rid, src_row,
                        soa.hq8, soa.hsc, soa.hsm, smem.u.p0b.q8_stage, H);
                }

                FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<1>();
                p2pBlock0SyncPeers<0u>(args.p2p, args.dispatch_packet.control);
                FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<0>();

                std::uint8_t *own_slab = args.p2p.peer_slabs[my_peer];
                #pragma unroll 1
                for (unsigned r = bid; r < lr; r += gdim)
                {
                    const unsigned rid = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->row_ids[r]));
                    if (gh->p2p_rid_reader[rid] == static_cast<std::int8_t>(my_peer))
                        continue;
                    p2pExactQ8ConsumeRow<128u>(
                        own_slab, rid,
                        soa.hq8 + std::size_t(r) * H,
                        soa.hsc + std::size_t(r) * blocks,
                        soa.hsm + std::size_t(r) * blocks,
                        smem.u.p0b.q8_stage, H);
                }
            }
            else if (lr > 0u)
            {
                const bool exact_q8_ok = ((use_wire & 1u) != 0u) && ((H & 31u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(pkt_hidden) & 15u) == 0u);

                if (exact_q8_ok)
                {
                    for (unsigned r = bid; r < lr; r += gdim)
                    {
                        const unsigned payload_row = shared_rows
                            ? static_cast<unsigned>(globalWeight<std::int32_t>(&gh->row_ids[r]))
                            : r;
                        const float *src_row = pkt_hidden + std::size_t(payload_row) * H;
                        p2pCoalescedExactQ8DirectRow<128u>(
                            src_row,
                            soa.hq8 + std::size_t(r) * H,
                            soa.hsc + std::size_t(r) * blocks,
                            soa.hsm + std::size_t(r) * blocks,
                            smem.u.p0b.q8_stage, H);
                    }
                }
                else
                {
                    const unsigned sub = tid >> 5u;
                    const unsigned l32 = tid & 31u;
                    const unsigned ctas_per_row = (blocks + 3u) >> 2u;
                    const unsigned total_cb = lr * ctas_per_row;
                    const bool f4_ok = ((reinterpret_cast<std::uintptr_t>(pkt_hidden) & 15u) == 0u) && ((H & 3u) == 0u);
                    for (unsigned cb = bid; cb < total_cb; cb += gdim)
                    {
                        const unsigned r = grpDivClaims(cb, ctas_per_row);
                        const unsigned b0 = (cb - r * ctas_per_row) * 4u;
                        const unsigned nb = min(4u, blocks - b0);
                        const unsigned payload_row = shared_rows
                            ? static_cast<unsigned>(globalWeight<std::int32_t>(&gh->row_ids[r]))
                            : r;
                        const float *src_row = pkt_hidden + std::size_t(payload_row) * H;
                        if (f4_ok)
                        {
                            const auto *s4 = reinterpret_cast<const float4 *>(src_row);
                            auto *l4 = reinterpret_cast<float4 *>(smem.u.p0b.fbuf[0]);
                            if (tid < nb * 8u)
                                l4[tid] = moe_activation_packet_device::loadPeerPublishedFloat4(s4 + b0 * 8u + tid);
                            __syncthreads();
                            if (sub < nb)
                            {
                                const unsigned gb = b0 + sub;
                                const std::size_t alin = std::size_t(r) * blocks + gb;
                                m1Quantize32ToSoA(smem.u.p0b.fbuf[sub][l32], l32, soa.hq8 + alin * 32u, soa.hsc + alin, soa.hsm + alin);
                            }
                            if (cb + gdim < total_cb) __syncthreads();
                        }
                        else if (sub < nb)
                        {
                            const unsigned gb = b0 + sub;
                            const std::size_t alin = std::size_t(r) * blocks + gb;
                            m1Quantize32ToSoA(
                                moe_activation_packet_device::loadPeerPublished(src_row + gb * 32u + l32),
                                l32, soa.hq8 + alin * 32u, soa.hsc + alin, soa.hsm + alin);
                        }
                    }
                }
            }
        }

        // Barrier 1: All live_rows SoA hidden Q8 + zeroed row_fixed32 visible in L2.
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<1>();

        // =====================================================================
        // Phase 1: 32-col x 2-K-half Gate+Up + Branchless SwiGLU -> SoA Q8
        // =====================================================================
        if constexpr (kGroupedFastCB<GateCB> && kGroupedFastCB<UpCB>)
            runGroupedPhase1Fast<GateCB, DownCB, UpCB>(args, smem, soa, iq_tables);
        else
            runGroupedPhase1Slow<GateCB, DownCB, UpCB>(args, smem, soa, iq_tables);

        // Barrier 2: All local_live_count SoA SwiGLU activations visible in L2.
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<2>();

        // =====================================================================
        // Phase 2: 128-col Down -> Direct L2 row_fixed32 (FixedPoint) OR Direct Mapped FP32
        // =====================================================================
        {
            const unsigned use_wire_now = (smem.hdr.use_prefill_wire & 2u) != 0u ? 1u : 0u;
            float *mapped_out = args.return_packet.returned.canonical_route_contributions_fp32;
            const unsigned slot_cap = static_cast<unsigned>(args.return_packet.returned.route_slot_capacity);

            if constexpr (kGroupedFastCB<DownCB>)
                runGroupedPhase2Fast<GateCB, DownCB, UpCB>(args, smem, soa, iq_tables, mapped_out, row_fixed32, slot_cap, use_wire_now);
            else
                runGroupedPhase2Slow<GateCB, DownCB, UpCB>(args, smem, soa, iq_tables, mapped_out, row_fixed32, slot_cap, use_wire_now);

            const unsigned le = smem.hdr.live_entries;
            const unsigned local_cnt = smem.hdr.local_live_count;
            if (use_wire_now == 0u && __builtin_expect(local_cnt < le, 0))
            {
                const auto *gh = LLAMINAR_GFOLLOWER_FIELD(scratch_header);
                for (unsigned e = blockIdx.x; e < le; e += gridDim.x)
                {
                    if (globalWeight<std::int32_t>(&gh->experts[e]) < 0)
                    {
                        const int orig_slot = globalWeight<std::int32_t>(&gh->original_slots[e]);
                        if (orig_slot >= 0 && static_cast<unsigned>(orig_slot) < slot_cap)
                        {
                            float *dst = mapped_out + static_cast<std::size_t>(orig_slot) * H;
                            for (unsigned c = threadIdx.x; c < H; c += 128u)
                                __builtin_nontemporal_store(0.0f, dst + c);
                        }
                    }
                }
            }
        }

        // Barrier 3: Drain all Down accumulations / direct FP32 stores.
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<3>();

        // =====================================================================
        // Phase 2b (FixedPoint32Adaptive16): In-Switch P2P int32 Pre-Fold OR Direct L2 row_fixed32 -> PCIe Pack!
        // =====================================================================
        if ((smem.hdr.p2p_active_flags & kP2PActiveP2b) != 0u)
        {
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned lr = smem.hdr.live_rows;
            const unsigned my_peer = args.p2p.my_peer_id;
            auto *gh = LLAMINAR_GFOLLOWER_FIELD(scratch_header);
            auto *mapped_out = asGlobal(args.return_packet.returned.canonical_route_contributions_fp32);
            auto *wide_flags = asGlobal(args.return_packet.returned.row_wide_flags);

            // Stage 1: Non-owner rows push adaptive int16/int32 to owner(rid) over switch P2P & mark rw = 2!
            #pragma unroll 1
            for (unsigned row = bid; row < lr; row += gdim)
            {
                const unsigned rid = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->row_ids[row]));
                const int owner = static_cast<int>(gh->p2p_rid_owner[rid]);
                if (owner < 0 || static_cast<unsigned>(owner) == my_peer)
                    continue;
                p2pPushNonOwnerReturnRow<128u>(
                    args.p2p, static_cast<unsigned>(owner), rid, row,
                    row_fixed32 + std::size_t(row) * H,
                    gh->p2p_my_pushed_wide_mask, wide_flags,
                    nullptr, smem.u.p2b.wi, H);
            }

            FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<4>();
            p2pBlock0PublishWideMaskAndSync(args.p2p, args.dispatch_packet.control, gh->p2p_my_pushed_wide_mask);
            FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<3>();

            // Stage 2: Owner rows fold own L2 + peer uncached inboxes -> 1 adaptive host write!
            #pragma unroll 1
            for (unsigned row = bid; row < lr; row += gdim)
            {
                const unsigned rid = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->row_ids[row]));
                if (gh->p2p_rid_owner[rid] != static_cast<std::int8_t>(my_peer))
                    continue;
                const unsigned e_begin = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->entry_offsets[row]));
                const unsigned orig0 = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->original_slots[e_begin]));
                const unsigned other_peers =
                    static_cast<unsigned>(gh->p2p_rid_peer_mask[rid]) & ~(1u << my_peer);
                p2pFoldAndWriteOwnerReturnRow<128u>(
                    args.p2p, other_peers, rid, row, orig0,
                    row_fixed32 + std::size_t(row) * H,
                    mapped_out, wide_flags,
                    nullptr, smem.u.p2b.wi, H);
            }
            FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<4>();
        }
        else if (__builtin_expect(((smem.hdr.use_prefill_wire & 2u) != 0u) && smem.hdr.live_entries > 0u, 0))
        {
            const unsigned tid = threadIdx.x;
            const unsigned lr = smem.hdr.live_rows;
            const auto *gh = LLAMINAR_GFOLLOWER_FIELD(scratch_header);
            auto *mapped_out = asGlobal(args.return_packet.returned.canonical_route_contributions_fp32);
            auto *wide_flags = asGlobal(args.return_packet.returned.row_wide_flags);
            const unsigned chunks = H >> 3u;
            const bool aligned_vec = ((H & 7u) == 0u) && wide_flags != nullptr &&
                ((reinterpret_cast<std::uintptr_t>(mapped_out) & 15u) == 0u);

            #pragma unroll 1
            for (unsigned row = blockIdx.x; row < lr; row += gridDim.x)
            {
                const unsigned e_begin = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->entry_offsets[row]));
                const unsigned e_end = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->entry_offsets[row + 1u]));
                if (e_end <= e_begin) continue;
                const unsigned orig0 = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->original_slots[e_begin]));
                float *dst_slot = mapped_out + std::size_t(orig0) * H;
                const auto *src_i4 = reinterpret_cast<const int4 *>(row_fixed32 + std::size_t(row) * H);
                if (aligned_vec)
                {
                    int local_wide = 0;
                    for (unsigned c_idx = tid; c_idx < chunks; c_idx += 128u)
                    {
                        const int4 v0 = src_i4[c_idx * 2u];
                        const int4 v1 = src_i4[c_idx * 2u + 1u];
                        if (p2pPairWide(v0, v1))
                            local_wide = 1;
                    }
                    const int any_wide = __syncthreads_or(local_wide);
                    if (tid == 0u) wide_flags[row] = any_wide ? 1 : 0;
                    for (unsigned c_idx = tid; c_idx < chunks; c_idx += 128u)
                    {
                        const int4 v0 = src_i4[c_idx * 2u];
                        const int4 v1 = src_i4[c_idx * 2u + 1u];
                        if (!any_wide)
                        {
                            __builtin_nontemporal_store(
                                p2pPack8Int16(v0, v1), reinterpret_cast<UInt4Vec *>(dst_slot) + c_idx);
                        }
                        else
                        {
                            auto *dst_i4 = reinterpret_cast<Int4Vec *>(dst_slot);
                            __builtin_nontemporal_store(Int4Vec{v0.x, v0.y, v0.z, v0.w}, dst_i4 + c_idx * 2u);
                            __builtin_nontemporal_store(Int4Vec{v1.x, v1.y, v1.z, v1.w}, dst_i4 + c_idx * 2u + 1u);
                        }
                    }
                }
                else
                {
                    if (tid == 0u && wide_flags) wide_flags[row] = 1;
                    auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst_slot);
                    const auto *src_i32 = row_fixed32 + std::size_t(row) * H;
                    for (unsigned col = tid; col < H; col += 128u)
                        __builtin_nontemporal_store(src_i32[col], dst_i32 + col);
                }
            }
            FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<4>();
        }

        // Next-layer P0a double-buffered handshake strictly orders inbox reuse across stream-ordered launches.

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
                const std::uint64_t activations = static_cast<std::uint64_t>(smem.hdr.local_live_count);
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

    /** @brief Specialized 128-thread (2 Wave64, up to 6 CTAs/CU = 324 CTAs on gfx906) grouped follower megakernel. */
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB = GateCB>
#if defined(__GFX9__)
    __global__ __launch_bounds__(
        128,
        (!kGroupedFastCB<GateCB> || !kGroupedFastCB<DownCB> || !kGroupedFastCB<UpCB>)
            ? 1
            : ((GateCB == 13u || DownCB == 13u || UpCB == 13u ||
                GateCB == 14u || DownCB == 14u || UpCB == 14u ||
                GateCB == 11u || DownCB == 11u || UpCB == 11u ||
                (GateCB == 6u && DownCB == 6u) ||
                GateCB != UpCB) ? 2 : 3))
#else
    __global__ __launch_bounds__(
        128,
        (!kGroupedFastCB<GateCB> || !kGroupedFastCB<DownCB> || !kGroupedFastCB<UpCB>) ? 1 : 2)
#endif
    void fastMappedFollowerMoEGroupedKernel(
        MappedFollowerMoEGroupedArgs args,
        NativeEmbeddingIQTables iq_tables)
    {
        __shared__ GroupedSharedLds<GateCB, DownCB, UpCB> smem;
        fastMappedFollowerMoEGroupedBody<GateCB, DownCB, UpCB>(args, iq_tables, smem);
    }

} // namespace llaminar2::rocm::mapped_follower_moe_grouped
