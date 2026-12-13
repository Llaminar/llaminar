/**
 * @file ROCmMappedFollowerMoEGroupedBody.hip.inc
 * @brief Resident 256-thread (4 Wave64, up to 3 CTAs/CU = 162 CTAs on gfx906)
 *        V6 roofline ROCm mapped-overlay follower megakernel body for M=2..16 rows.
 *
 * Included by ROCmMappedFollowerMoEGroupedShard0.hip and ROCmMappedFollowerMoEGroupedShard1.hip.
 * Strictly 0-ULP bit-identical to serial M=1 across all 19 NativeQuantised codebooks:
 *   - Phase 0a: Overlapped Wave-0 PCIe dispatch acquire + Wave-1 trap-free bank metadata /
 *     local_compute_mask LDS prefetch + Wave-2/3 histogram zero, coalesced 4-wave `uint4` PCIe
 *     metadata burst, 256-thread division-free protocol validation, parallel 64-lane `__shfl_up`
 *     group construction (with `total_u > 64` and `E > 512` fallbacks), and In-Switch P2P exchange.
 *   - Phase 0b: All-CTA parallel In-Switch P2P ExactQ8 broadcast OR coalesced ExactQ8 / FP32
 *     8-subwarp PCIe hidden -> SoA Q8 + L2 `row_fixed32` zeroing.
 *   - Phase 1: Dynamic atomic-claim 64-col x 2-K-half Gate+Up (`Wave0/1 = Gate`, `Wave2/3 = Up`,
 *     100% wave-uniform even when `GateCB != UpCB`), hoisted GFX9 `raw_buffer_load` (`aux=2` SLC
 *     for unsplit experts, `aux=0` L2-shared for split heavy experts), ZERO `sA` LDS (pure GFX9
 *     Scalar-K$ `s_load_dwordx8` + `v_dot4_i32_i8 v,s,v,v` with `s_dcache_inv` after Barrier 1;
 *     cache-coherent `address_space(1)` on GFX11), symmetric `8/8` K-split (`6/10` IQ2_S, `5/11`
 *     split IQ2_S/IQ2_XXS -> <= 20.6 KB LDS = full 3 CTAs/CU across ALL 55 specializations!),
 *     `Pipe=3` on `rows == 1` / `Pipe=2` on `rows == 2..4`, 1 KB LDS LUT for Q6_K, exact arbitrary
 *     `(H, F, bpr, w_lay)` general Scalar-K$ path, and 4-wave parallel branchless SwiGLU -> SoA Q8.
 *   - Phase 2: Dynamic atomic-claim 256-col CTA-shared Scalar-K$ Down (`1` `__syncthreads()`/tile
 *     via double-buffered `work_item`), hoisted `raw_buffer_load`, 1 KB Q6_K LDS LUT, `Pipe=3` on
 *     `rows == 1` / `Pipe=2` on `rows == 2..4`, exact arbitrary `(H, F, bpr, w_lay)` general path,
 *     and direct L2 `row_fixed32` (`FixedPoint`) OR 8-subwarp coalesced `float4` NT PCIe stores
 *     (`FP32Canonical`).
 *   - Phase 2b (optional `use_prefill_wire & 2`): In-Switch P2P associative `int32` pre-fold OR
 *     1-pass register-resident wide-check with 100% contiguous coalesced `int4` NT PCIe stores.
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
    inline constexpr unsigned kGroupedHistMaxE = 512u;

    template <std::uint8_t CB>
    inline constexpr bool kGroupedFastCB =
        (CB == 0u || CB == 4u || CB == 5u || CB == 6u || CB == 7u || CB == 8u || CB == 9u ||
         CB == 11u || CB == 12u || CB == 13u || CB == 14u || CB == 15u || CB == 16u ||
         CB == 19u || CB == 24u || CB == 25u || CB == 26u);

    /** @brief High-half K-partition capacity in LDS for 64-col Gate/Up (`<= 20.6 KB` -> 3 CTAs/CU). */
    template <std::uint8_t GateCB, std::uint8_t UpCB>
    inline constexpr int kGroupedV6HiParts =
        (GateCB == 13u && UpCB == 15u) ? 5
        : (GateCB == 13u || UpCB == 13u) ? 6
        : 8;

    /** @brief Use V9b 32-col x 4-K-quarter dual-base P1 on all homogeneous fast codebooks except 8KB-LUT IQ2_S (13). */
    template <std::uint8_t GateCB, std::uint8_t UpCB>
    inline constexpr bool kGroupedUseV9bP1 = (GateCB == UpCB) && (GateCB != 13u);

    /** @brief Lean codebooks fitting `<= 64` VGPRs & `<= 2 KB` LUT for 4-CTA/CU (`216` CTA) gfx906 occupancy.
     *         Excludes wide-slot Q8_0 (`19u`), which runs faster at 3 CTAs/CU (`162` CTAs) with `Pipe=3` and
     *         `SLC=1` (`-0.188 ms/tx` on `UD-Q6_K_XL f7` without touching `Q4_K+Q5_K` 4-CTA/CU occupancy). */
    template <std::uint8_t CB>
    inline constexpr bool kGroupedOcc4Codebook =
        (CB == 0u || CB == 4u || CB == 5u || CB == 6u || CB == 7u ||
         CB == 12u || CB == 15u || CB == 24u || CB == 25u || CB == 26u);

    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB>
    inline constexpr bool kGroupedOcc4Eligible =
        kGroupedUseV9bP1<GateCB, UpCB> && (GateCB != 7u) && kGroupedOcc4Codebook<GateCB> && kGroupedOcc4Codebook<DownCB>;

    /** @brief Heavy bandwidth-bound codebooks that benefit from L2 sharing (`aux=0`) on split hot experts. */
    template <int CB>
    inline constexpr bool kGroupedSplitL2CB = (CB == 5 || CB == 7 || CB == 8 || CB == 19);

    /** @brief Keep `SLC` (`aux=2`) enabled on unsplit experts (including Q8_0) so streaming weights
     *         do not thrash MI50's 4 MB L2 cache across concurrent waves. */
    template <int CB>
    inline constexpr bool kGroupedAlwaysL2CB = false;

    /** @brief Software pipeline depth for `rows == 1` (`Pipe=3` on Q8_0 fits cleanly at 3 CTAs/CU with 0B spills!). */
    template <int CB>
    inline constexpr int kGroupedR1Pipe =
        (CB == 7 || CB == 11 || CB == 16) ? 2 : 3;

    __device__ __forceinline__ unsigned grpDivModSmallRows(unsigned x, unsigned rows, unsigned &rem) noexcept
    {
        if (rows == 1u) { rem = 0u; return x; }
        if (rows == 2u) { rem = x & 1u; return x >> 1u; }
        if (rows == 4u) { rem = x & 3u; return x >> 2u; }
        const unsigned q = (x * 43u) >> 7u;
        rem = x - q * 3u;
        return q;
    }

    __device__ __forceinline__ unsigned grpDivClaims(unsigned claim_id, unsigned cpg) noexcept
    {
        if (__builtin_expect(cpg == 10u && claim_id < 8192u, 1))
            return (claim_id * 6554u) >> 16u;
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
        std::uint32_t work_item_alt;
        std::uint32_t p2p_active_flags;
        std::uint32_t p2p_union_count;
        const native_runtime_abi::DeviceMoEExpertDescriptorView *experts_table;
        const std::uint8_t *local_compute_mask;
        std::uint64_t *hist_sel;
        std::uint64_t *hist_loc;
    };
    static_assert(sizeof(MappedFollowerGroupedStaticLds) <= 128u);

    /** @brief Non-overlaid Phase-0 LDS (~11.1 KB << 16.5..20.6 KB P1 LDS -> zero occupancy cost!). */
    struct alignas(16) GroupedPhase0BurstLds
    {
        static constexpr unsigned kDescWords =
            sizeof(MoEOverlayActivationPayloadDescriptor) / sizeof(std::uint64_t);
        std::uint64_t desc_words[kDescWords];
        std::uint64_t dispatch_timeline;
        std::int32_t row_ids[kMaxMappedFollowerSmallGroupedRows];
        std::int32_t entry_offsets[kMaxMappedFollowerSmallGroupedRows + 1];
        std::int32_t expert_ids[kMaxMappedFollowerSmallGroupedEntries];
        float route_weights[kMaxMappedFollowerSmallGroupedEntries];
        std::int32_t original_slots[kMaxMappedFollowerSmallGroupedEntries];
        std::int32_t compact_slots[kMaxMappedFollowerSmallGroupedEntries];
        std::uint8_t is_local_flag[kMaxMappedFollowerSmallGroupedEntries];
        std::uint8_t entry_rank[kMaxMappedFollowerSmallGroupedEntries];
        alignas(16) std::uint8_t local_mask[kGroupedHistMaxE];
        std::uint32_t val_bad;
        std::uint32_t valid_active_flag;
        std::uint32_t valid_empty_flag;
        std::uint32_t bank_ok_flag;
        union alignas(16)
        {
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

    /** @brief Tight per-codebook LDS LUT storage for Phase 1 Gate/Up (includes 1 KB Q6_K LUT!). */
    template <std::uint8_t GateCB, std::uint8_t UpCB>
    struct GroupedGuLutStorage
    {
        std::uint32_t dummy[1];
    };
    template <> struct GroupedGuLutStorage<8u, 8u>   { alignas(16) std::uint32_t iq3[256]; };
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

    /** @brief Tight per-codebook LDS LUT storage for Phase 2 Down (includes 1 KB Q6_K LUT!). */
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

    /** @brief Tight per-mode Phase 1 partial storage: 13,056 B for V9b 32c4K (`kGroupedUseV9bP1` -> 4 CTAs/CU!) or V6 64c2K. */
    template <std::uint8_t GateCB, std::uint8_t UpCB, bool UseV9b = kGroupedUseV9bP1<GateCB, UpCB>>
    struct alignas(16) GroupedGuPartStorage
    {
        static constexpr int kHiP = kGroupedV6HiParts<GateCB, UpCB>;
        alignas(16) float part[2 * kGroupedMaxC * kHiP * 64];
    };
    template <std::uint8_t GateCB, std::uint8_t UpCB>
    struct alignas(16) GroupedGuPartStorage<GateCB, UpCB, true>
    {
        alignas(16) float part[kGroupedMaxC * 12 * 64];        // 12,288 B (W1..W3 up to 12 hi parts)
        alignas(16) float w0_acc[(kGroupedMaxC - 1) * 64];     //    768 B (W0 r=1..3 handoff for 4-wave parallel epilogue)
    };

    /** @brief Tight template-sized static LDS (<= 15.2 KB on 4-CTA/CU pairs, <= 21.4 KB on 8 KB IQ2_S LUT -> 3 CTAs/CU!). */
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB>
    struct alignas(16) GroupedSharedLds
    {
        static constexpr int kHiP = kGroupedV6HiParts<GateCB, UpCB>;
        MappedFollowerGroupedStaticLds hdr;
        union alignas(16)
        {
            GroupedPhase0BurstLds p0;
            union alignas(16)
            {
                alignas(16) float fbuf[8][32];   // 1,024 B (8 subwarps x 32 floats)
                alignas(16) uint4 q8_stage[256]; // 4,096 B (coalesced ExactQ8 host/P2P staging)
            } p0b;
            struct
            {
                std::int32_t wi;
            } p2b;
            struct
            {
                GroupedGuPartStorage<GateCB, UpCB> st;
                GroupedGuLutStorage<GateCB, UpCB> lut;
            } gu;
            struct
            {
                GroupedDnLutStorage<DownCB> lut;
            } dn;
            struct
            {
                alignas(16) FastQ8Block48 row_q8[kGroupedMaxC];
                int sIdx[kGroupedMaxC];
                int sEntryIdx[kGroupedMaxC];
                float sWeight[kGroupedMaxC];
                int sOrigSlot[kGroupedMaxC];
                alignas(16) float sub_stage[8][32];
                alignas(16) float sExch[2][kGroupedMaxC][128]; // 4,096 B (128-col Gate/Up exchange)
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

    /** @brief Trap-free bank metadata acquisition returning false on any invalid runtime/bank invariant. */
    __device__ __forceinline__ bool tryGroupedFollowerAcquireBankMetadata(
        MappedFollowerGroupedStaticLds &scratch,
        MappedFollowerGroupedHeader *global_hdr,
        DeviceMoELayerRuntimeView *runtime,
        unsigned expected_experts) noexcept
    {
        if (__builtin_expect(!runtime, 0))
            return false;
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
            return false;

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
                return false;
            bank_idx = t_bank;
            expected_bank_epoch = t_epoch;
        }
        else if (__builtin_expect(bank_idx > 1u || !banks_ptr, 0))
        {
            return false;
        }

        const auto *bank_g = asGlobal(banks_ptr + bank_idx);
        const std::uint32_t bank_epoch = bank_g->epoch;
        const std::uint32_t bank_experts = bank_g->expert_count;
        if (__builtin_expect(
                bank_experts != expected_experts ||
                    (expected_bank_epoch != 0u && std::uint64_t(bank_epoch) != expected_bank_epoch),
                0))
        {
            return false;
        }

        std::uint64_t *h_sel = runtime->decode_histogram;
        std::uint64_t *h_loc = runtime->decode_local_histogram;
        if (hist_banks || hist_active)
        {
            if (__builtin_expect(!hist_banks || !hist_active, 0))
                return false;
            const std::uint32_t state = *asGlobal(hist_active);
            if (__builtin_expect(!llaminar2::moe_runtime_abi::validHistogramWriterState(state), 0))
                return false;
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
        return true;
    }

    /** @brief Acquire validated complete-expert execution bank and histogram pointers for Block 0. */
    __device__ __forceinline__ void groupedFollowerAcquireBankMetadata(
        MappedFollowerGroupedStaticLds &scratch,
        MappedFollowerGroupedHeader *global_hdr,
        DeviceMoELayerRuntimeView *runtime,
        unsigned expected_experts)
    {
        if (__builtin_expect(!tryGroupedFollowerAcquireBankMetadata(scratch, global_hdr, runtime, expected_experts), 0))
            __builtin_trap();
    }

    // =========================================================================
    // SoA Q8 scratch views + GFX9 Scalar-K$ / GFX11 coherent load primitives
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

    using GrpActU8 = std::uint32_t __attribute__((ext_vector_type(8)));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    using GrpActBytePtr = const std::uint8_t __attribute__((address_space(4))) *;
    using GrpActU8Ptr = const GrpActU8 __attribute__((address_space(4))) *;
    using GrpActU1Ptr = const std::uint32_t __attribute__((address_space(4))) *;
#elif defined(__HIP_DEVICE_COMPILE__)
    using GrpActBytePtr = const std::uint8_t __attribute__((address_space(1))) *;
    using GrpActU8Ptr = const GrpActU8 __attribute__((address_space(1))) *;
    using GrpActU1Ptr = const std::uint32_t __attribute__((address_space(1))) *;
#else
    using GrpActBytePtr = const std::uint8_t *;
    using GrpActU8Ptr = const GrpActU8 *;
    using GrpActU1Ptr = const std::uint32_t *;
#endif

    __device__ __forceinline__ GrpActBytePtr toGrpActPtr(const void *p) noexcept
    {
        return reinterpret_cast<GrpActBytePtr>(
            reinterpret_cast<std::uintptr_t>(readfirstlanePtr(reinterpret_cast<const std::uint8_t *>(p))));
    }

    __device__ __forceinline__ void grpInvScalarKCache() noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        __asm__ volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#endif
    }

    __device__ __forceinline__ int grpDot4SV(std::uint32_t s_a, std::uint32_t v_b, int acc) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        int out;
        __asm__("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(out) : "s"(s_a), "v"(v_b), "v"(acc));
        return out;
#else
        return rocm_integer_contract::signedDot4(static_cast<int>(s_a), static_cast<int>(v_b), acc);
#endif
    }

    __device__ __forceinline__ std::uint32_t grpQ5HiMask(std::uint32_t nib) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        std::uint32_t m;
        __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m) : "s"(0x00204081u), "v"(nib));
        return (m & 0x01010101u) << 4u;
#else
        return (nib * 0x02040810u) & 0x10101010u;
#endif
    }

    __device__ __forceinline__ std::uint32_t grpQ50DecodeWord(std::uint32_t lo_nib, std::uint32_t h_nib) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        std::uint32_t m, hi_mask;
        __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m) : "s"(0x00204081u), "v"(h_nib));
        __asm__("v_perm_b32 %0, 0, %1, %2" : "=v"(hi_mask) : "s"(0x000000F0u), "v"(m & 0x01010101u));
        return lo_nib | hi_mask;
#else
        const std::uint32_t u = lo_nib | ((h_nib * 0x02040810u) & 0x10101010u);
        return (u + 0x70707070u) ^ 0x80808080u;
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    template <int Aux>
    __device__ __forceinline__ uint4 grpBufLoadU4(PrefillSlcBufferView v, std::uint32_t voff) noexcept
    {
        const PrefillSlcRawU4 r = __builtin_amdgcn_raw_buffer_load_b128(v.rsrc, static_cast<std::int32_t>(voff), 0, Aux);
        return make_uint4(r[0], r[1], r[2], r[3]);
    }
    template <int Aux>
    __device__ __forceinline__ uint3 grpBufLoadU3(PrefillSlcBufferView v, std::uint32_t voff) noexcept
    {
        const PrefillSlcRawU3 r = __builtin_amdgcn_raw_buffer_load_b96(v.rsrc, static_cast<std::int32_t>(voff), 0, Aux);
        return make_uint3(r[0], r[1], r[2]);
    }
    template <int Aux>
    __device__ __forceinline__ uint2 grpBufLoadU2(PrefillSlcBufferView v, std::uint32_t voff) noexcept
    {
        const PrefillSlcRawU2 r = __builtin_amdgcn_raw_buffer_load_b64(v.rsrc, static_cast<std::int32_t>(voff), 0, Aux);
        return make_uint2(r[0], r[1]);
    }
    template <int Aux>
    __device__ __forceinline__ std::uint32_t grpBufLoadU32(PrefillSlcBufferView v, std::uint32_t voff) noexcept
    {
        return __builtin_amdgcn_raw_buffer_load_b32(v.rsrc, static_cast<std::int32_t>(voff), 0, Aux);
    }
    template <int Aux>
    __device__ __forceinline__ std::uint16_t grpBufLoadU16(PrefillSlcBufferView v, std::uint32_t voff) noexcept
    {
        return __builtin_amdgcn_raw_buffer_load_b16(v.rsrc, static_cast<std::int32_t>(voff), 0, Aux);
    }
    template <int Aux>
    __device__ __forceinline__ std::uint8_t grpBufLoadU8(PrefillSlcBufferView v, std::uint32_t voff) noexcept
    {
        return __builtin_amdgcn_raw_buffer_load_b8(v.rsrc, static_cast<std::int32_t>(voff), 0, Aux);
    }
#endif

    /** @brief Tight per-codebook software-pipeline weight register slot (minimum VGPR footprint!). */
    template <int CB> struct V6WeightSlot { uint4 p0{}; uint4 p1{}; std::uint32_t qh = 0u; std::uint32_t sc = 0u; };
    template <> struct V6WeightSlot<0>  { uint4 p0{}; std::uint16_t sc = 0u; };
    template <> struct V6WeightSlot<4>  { uint4 p0{}; std::uint16_t sc = 0u; };
    template <> struct V6WeightSlot<5>  { uint4 p0{}; std::uint16_t sc = 0u; std::uint16_t mn = 0u; };
    template <> struct V6WeightSlot<6>  { uint4 p0{}; std::uint32_t qh = 0u; std::uint16_t sc = 0u; };
    template <> struct V6WeightSlot<7>  { uint4 p0{}; std::uint32_t qh = 0u; std::uint16_t sc = 0u; std::uint16_t mn = 0u; };
    template <> struct V6WeightSlot<8>  { uint4 p0{}; uint2 qh{}; std::uint16_t sc = 0u; };
    template <> struct V6WeightSlot<9>  { uint2 p01{}; std::uint32_t p2 = 0u; std::uint16_t sc = 0u; };
    template <> struct V6WeightSlot<11> { uint4 p0{}; std::uint16_t sc = 0u; };
    template <> struct V6WeightSlot<12> { uint2 p01{}; std::uint32_t p2 = 0u; };
    template <> struct V6WeightSlot<13> { uint2 p01{}; std::uint32_t p2 = 0u; std::uint32_t sc = 0u; };
    template <> struct V6WeightSlot<14> { uint2 p01{}; std::uint32_t p2 = 0u; };
    template <> struct V6WeightSlot<15> { uint2 p01{}; };
    template <> struct V6WeightSlot<16> { std::uint32_t p0 = 0u; std::uint32_t p2 = 0u; };
    template <> struct V6WeightSlot<19> { uint4 p0{}; uint4 p1{}; std::uint16_t sc = 0u; };
    template <> struct V6WeightSlot<24> { uint4 p0{}; std::uint16_t sc = 0u; };
    template <> struct V6WeightSlot<25> { uint4 p0{}; std::uint8_t sc = 0u; };
    template <> struct V6WeightSlot<26> { uint2 p01{}; std::uint16_t sc = 0u; };

    /** @brief Exact 0-ULP scalar-K$ accumulation helper shared by hot & general cores. */
    template <int CB>
    __device__ __forceinline__ void grpScalarAccumRow(
        GrpActBytePtr s_q8_base,
        GrpActBytePtr s_sc_base,
        GrpActBytePtr s_sm_base,
        std::uint32_t alin,
        const std::uint32_t (&w)[8],
        float wf_sc,
        float wf_mn,
        float &pacc) noexcept
    {
        const GrpActU8 xq = *reinterpret_cast<GrpActU8Ptr>(s_q8_base + alin * 32u);
        const float sc = __uint_as_float(*reinterpret_cast<GrpActU1Ptr>(s_sc_base + alin * 4u));
        if constexpr (kFastIsDualSym<CB>)
        {
            int dlo = grpDot4SV(xq[0], w[0], 0);
            dlo = grpDot4SV(xq[1], w[1], dlo);
            dlo = grpDot4SV(xq[2], w[2], dlo);
            dlo = grpDot4SV(xq[3], w[3], dlo);
            int dhi = grpDot4SV(xq[4], w[4], 0);
            dhi = grpDot4SV(xq[5], w[5], dhi);
            dhi = grpDot4SV(xq[6], w[6], dhi);
            dhi = grpDot4SV(xq[7], w[7], dhi);
            const float p0 = device_fp32_contract::multiply(wf_sc, static_cast<float>(dlo));
            const float p1 = device_fp32_contract::multiply(wf_mn, static_cast<float>(dhi));
            pacc = device_fp32_contract::add(pacc, device_fp32_contract::multiply(sc, device_fp32_contract::add(p0, p1)));
        }
        else if constexpr (kFastIsAsym<CB>)
        {
            const int sm = static_cast<int>(*reinterpret_cast<GrpActU1Ptr>(s_sm_base + alin * 4u));
            int dv = grpDot4SV(xq[0], w[0], 0);
            dv = grpDot4SV(xq[1], w[1], dv);
            dv = grpDot4SV(xq[2], w[2], dv);
            dv = grpDot4SV(xq[3], w[3], dv);
            dv = grpDot4SV(xq[4], w[4], dv);
            dv = grpDot4SV(xq[5], w[5], dv);
            dv = grpDot4SV(xq[6], w[6], dv);
            dv = grpDot4SV(xq[7], w[7], dv);
            const float c0 = device_fp32_contract::multiply(device_fp32_contract::multiply(sc, wf_sc), static_cast<float>(dv));
            const float c1 = device_fp32_contract::multiply(device_fp32_contract::multiply(sc, wf_mn), static_cast<float>(sm));
            pacc = device_fp32_contract::add(pacc, device_fp32_contract::add(c0, c1));
        }
        else
        {
            int dv = grpDot4SV(xq[0], w[0], 0);
            dv = grpDot4SV(xq[1], w[1], dv);
            dv = grpDot4SV(xq[2], w[2], dv);
            dv = grpDot4SV(xq[3], w[3], dv);
            dv = grpDot4SV(xq[4], w[4], dv);
            dv = grpDot4SV(xq[5], w[5], dv);
            dv = grpDot4SV(xq[6], w[6], dv);
            dv = grpDot4SV(xq[7], w[7], dv);
            pacc = device_fp32_contract::add(
                pacc, device_fp32_contract::multiply(device_fp32_contract::multiply(sc, wf_sc), static_cast<float>(dv)));
        }
    }

    // =========================================================================
    // V6 Hot Hoisted-Buffer-SLC Scalar-K$ Core (ALL 17 Fast Codebooks!)
    // Serves P1 (`BppConst == 5`) and P2 (`BppConst == 2`) for `0x80` SB, `0x00` Q4_1/Q5_1, and flat weights.
    // =========================================================================
    template <int CB, int RMax, int Pipe, int BppConst, bool UseQ6Lut, bool UseSlc, bool FlatAsym = false, bool DualBase = false, bool ExactRows = false, typename EmitPartFn>
    __device__ __forceinline__ void v6ScalarKCoreHot(
        const std::uint8_t *p_mat,
        const std::uint8_t *s_mat,
        const std::uint8_t *m_mat,
        std::uint32_t ucol,
        std::uint32_t uN,
        int b_start,
        int n_parts,
        int rows,
        const std::uint32_t (&s_row_base)[RMax],
        GrpActBytePtr s_q8_base,
        GrpActBytePtr s_sc_base,
        GrpActBytePtr s_sm_base,
        const std::uint32_t *iq3_lds,
        const uint2 *iq2_lds,
        const std::uint64_t *iq1_glb,
        EmitPartFn &&emit_part,
        std::uint32_t p_delta = 0u,
        std::uint32_t s_delta = 0u,
        std::uint32_t m_delta = 0u) noexcept
    {
        const int n_blk = n_parts * BppConst;
        if (n_blk <= 0) return;
        const std::uint32_t lin0 = static_cast<std::uint32_t>(b_start) * uN + ucol;

        constexpr bool kHasScales = (CB != 12 && CB != 14 && CB != 15 && CB != 16);
        constexpr bool kHasFlatMin = FlatAsym && (CB == 5 || CB == 7);
        constexpr bool kHasSB = kFastIsSBCodedCapable<CB> && !kHasFlatMin;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int kAux = UseSlc ? 2 : 0;
        const PrefillSlcBufferView r_p = makePrefillSlcView(p_mat);
        PrefillSlcBufferView r_s{}, r_m{};
        if constexpr (kHasScales)          r_s = makePrefillSlcView(s_mat);
        if constexpr (kHasSB || kHasFlatMin) r_m = makePrefillSlcView(m_mat);
#endif
        std::uint32_t p_voff0 = 0u, s_voff0 = 0u, m_voff0 = 0u;
        std::uint32_t p_step = 0u, s_step = 0u, m_step = 0u, sc_shift = 0u;

        if constexpr (CB == 0 || CB == 4)
        {
            p_voff0 = lin0 * 16u; p_step = uN * 16u;
            s_voff0 = lin0 * 2u;  s_step = uN * 2u;
        }
        else if constexpr (CB == 5)
        {
            p_voff0 = lin0 * 16u; p_step = uN * 16u;
            if constexpr (kHasFlatMin)
            {
                s_voff0 = lin0 * 2u; s_step = uN * 2u;
                m_voff0 = lin0 * 2u; m_step = uN * 2u;
            }
            else
            {
                const std::uint32_t s_bit = lin0 * 12u;
                s_voff0 = s_bit >> 3u; sc_shift = s_bit & 7u; s_step = (uN * 12u) >> 3u;
                m_voff0 = ucol * 4u;  m_step = uN * 4u;
            }
        }
        else if constexpr (CB == 6)
        {
            p_voff0 = lin0 * 20u; p_step = uN * 20u;
            s_voff0 = lin0 * 2u;  s_step = uN * 2u;
        }
        else if constexpr (CB == 7)
        {
            p_voff0 = lin0 * 20u; p_step = uN * 20u;
            if constexpr (kHasFlatMin)
            {
                s_voff0 = lin0 * 2u; s_step = uN * 2u;
                m_voff0 = lin0 * 2u; m_step = uN * 2u;
            }
            else
            {
                const std::uint32_t s_bit = lin0 * 12u;
                s_voff0 = s_bit >> 3u; sc_shift = s_bit & 7u; s_step = (uN * 12u) >> 3u;
                m_voff0 = ucol * 4u;  m_step = uN * 4u;
            }
        }
        else if constexpr (CB == 8)
        {
            p_voff0 = lin0 * 24u; p_step = uN * 24u;
            s_voff0 = lin0 * 2u;  s_step = uN * 2u;
            m_voff0 = ucol * 2u;  m_step = uN * 2u;
        }
        else if constexpr (CB == 9)
        {
            p_voff0 = lin0 * 12u; p_step = uN * 12u;
            const std::uint32_t s_bit = lin0 * 12u;
            s_voff0 = s_bit >> 3u; sc_shift = s_bit & 7u; s_step = (uN * 12u) >> 3u;
            m_voff0 = ucol * 2u;  m_step = uN * 2u;
        }
        else if constexpr (CB == 11)
        {
            p_voff0 = lin0 * 13u; p_step = uN * 13u;
            s_voff0 = lin0 >> 1u; sc_shift = (lin0 & 1u) << 2u; s_step = uN >> 1u;
            m_voff0 = ucol * 2u;  m_step = uN * 2u;
        }
        else if constexpr (CB == 12)
        {
            p_voff0 = lin0 * 12u; p_step = uN * 12u;
            m_voff0 = ucol * 2u;  m_step = uN * 2u;
        }
        else if constexpr (CB == 13)
        {
            p_voff0 = lin0 * 9u;  p_step = uN * 9u;
            s_voff0 = lin0;       s_step = uN;
            m_voff0 = ucol * 2u;  m_step = uN * 2u;
        }
        else if constexpr (CB == 14)
        {
            p_voff0 = lin0 * 9u;  p_step = uN * 9u;
            m_voff0 = ucol * 2u;  m_step = uN * 2u;
        }
        else if constexpr (CB == 15)
        {
            p_voff0 = lin0 * 8u;  p_step = uN * 8u;
            m_voff0 = ucol * 2u;  m_step = uN * 2u;
        }
        else if constexpr (CB == 16)
        {
            p_voff0 = lin0 * 6u;  p_step = uN * 6u;
            m_voff0 = ucol * 2u;  m_step = uN * 2u;
        }
        else if constexpr (CB == 19)
        {
            p_voff0 = lin0 * 32u; p_step = uN * 32u;
            s_voff0 = lin0 * 2u;  s_step = uN * 2u;
        }
        else if constexpr (CB == 24)
        {
            p_voff0 = lin0 * 16u; p_step = uN * 16u;
            const std::uint32_t s_bit = lin0 * 6u;
            s_voff0 = s_bit >> 3u; sc_shift = s_bit & 7u; s_step = (uN * 6u) >> 3u;
            m_voff0 = ucol * 2u;  m_step = uN * 2u;
        }
        else if constexpr (CB == 25)
        {
            p_voff0 = lin0 * 16u; p_step = uN * 16u;
            s_voff0 = lin0;       s_step = uN;
        }
        else if constexpr (CB == 26)
        {
            p_voff0 = lin0 * 8u;  p_step = uN * 8u;
            s_voff0 = lin0 * 2u;  s_step = uN * 2u;
        }
        if constexpr (DualBase)
        {
            p_voff0 += p_delta;
            if constexpr (kHasScales)          s_voff0 += s_delta;
            if constexpr (kHasSB || kHasFlatMin) m_voff0 += m_delta;
        }
        else
        {
            (void)p_delta;
            (void)s_delta;
            (void)m_delta;
        }

        auto ldM = [&](int sb) __attribute__((always_inline)) -> std::uint32_t {
            const std::uint32_t mo = m_voff0 + static_cast<std::uint32_t>(sb) * m_step;
            if constexpr (kHasSB && kFastSBHasDmin<CB>)
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                return grpBufLoadU32<0>(r_m, mo);
#else
                return loadSAddrU32(m_mat, mo);
#endif
            }
            else if constexpr (kHasSB)
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                return static_cast<std::uint32_t>(grpBufLoadU16<0>(r_m, mo));
#else
                return static_cast<std::uint32_t>(loadSAddrU16(m_mat, mo));
#endif
            }
            return 0u;
        };

        auto ldB = [&](int bo, V6WeightSlot<CB> &dst) __attribute__((always_inline)) {
            const std::uint32_t uo = static_cast<std::uint32_t>(bo);
            const std::uint32_t po = p_voff0 + uo * p_step;
            const std::uint32_t so = s_voff0 + uo * s_step;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (CB == 0 || CB == 4 || CB == 5 || CB == 24)
            {
                dst.p0 = grpBufLoadU4<kAux>(r_p, po);
                dst.sc = grpBufLoadU16<0>(r_s, so);
                if constexpr (kHasFlatMin) dst.mn = grpBufLoadU16<0>(r_m, m_voff0 + uo * m_step);
            }
            else if constexpr (CB == 6 || CB == 7)
            {
                dst.p0 = grpBufLoadU4<kAux>(r_p, po);
                dst.qh = grpBufLoadU32<kAux>(r_p, po + 16u);
                dst.sc = grpBufLoadU16<0>(r_s, so);
                if constexpr (kHasFlatMin) dst.mn = grpBufLoadU16<0>(r_m, m_voff0 + uo * m_step);
            }
            else if constexpr (CB == 8)
            {
                dst.p0 = grpBufLoadU4<kAux>(r_p, po);
                dst.qh = grpBufLoadU2<kAux>(r_p, po + 16u);
                dst.sc = grpBufLoadU16<0>(r_s, so);
            }
            else if constexpr (CB == 9)
            {
                dst.p01 = grpBufLoadU2<kAux>(r_p, po);
                dst.p2 = grpBufLoadU32<kAux>(r_p, po + 8u);
                dst.sc = grpBufLoadU16<0>(r_s, so);
            }
            else if constexpr (CB == 11)
            {
                dst.p0 = make_uint4(
                    grpBufLoadU32<kAux>(r_p, po),
                    grpBufLoadU32<kAux>(r_p, po + 4u),
                    static_cast<std::uint32_t>(grpBufLoadU8<kAux>(r_p, po + 8u)),
                    grpBufLoadU32<kAux>(r_p, po + 9u));
                dst.sc = static_cast<std::uint16_t>(grpBufLoadU8<0>(r_s, so));
            }
            else if constexpr (CB == 12)
            {
                dst.p01 = grpBufLoadU2<kAux>(r_p, po);
                dst.p2 = grpBufLoadU32<kAux>(r_p, po + 8u);
            }
            else if constexpr (CB == 13)
            {
                dst.p01 = grpBufLoadU2<kAux>(r_p, po);
                dst.p2 = static_cast<std::uint32_t>(grpBufLoadU8<kAux>(r_p, po + 8u));
                dst.sc = static_cast<std::uint32_t>(grpBufLoadU8<0>(r_s, so));
            }
            else if constexpr (CB == 14)
            {
                dst.p01 = grpBufLoadU2<kAux>(r_p, po);
                dst.p2 = static_cast<std::uint32_t>(grpBufLoadU8<kAux>(r_p, po + 8u));
            }
            else if constexpr (CB == 15)
            {
                dst.p01 = grpBufLoadU2<kAux>(r_p, po);
            }
            else if constexpr (CB == 16)
            {
                dst.p0 = grpBufLoadU32<kAux>(r_p, po);
                dst.p2 = static_cast<std::uint32_t>(grpBufLoadU16<kAux>(r_p, po + 4u));
            }
            else if constexpr (CB == 19)
            {
                dst.p0 = grpBufLoadU4<kAux>(r_p, po);
                dst.p1 = grpBufLoadU4<kAux>(r_p, po + 16u);
                dst.sc = grpBufLoadU16<0>(r_s, so);
            }
            else if constexpr (CB == 25)
            {
                dst.p0 = grpBufLoadU4<kAux>(r_p, po);
                dst.sc = grpBufLoadU8<0>(r_s, so);
            }
            else if constexpr (CB == 26)
            {
                dst.p01 = grpBufLoadU2<kAux>(r_p, po);
                dst.sc = grpBufLoadU16<0>(r_s, so);
            }
#else
            if constexpr (CB == 0 || CB == 4)
            {
                dst.p0 = loadSAddrU4(p_mat, po);
                dst.sc = loadSAddrU16(s_mat, so);
            }
            else if constexpr (CB == 5 || CB == 24)
            {
                dst.p0 = loadSAddrU4(p_mat, po);
                if constexpr (kHasFlatMin)
                {
                    dst.sc = loadSAddrU16(s_mat, so);
                    dst.mn = loadSAddrU16(m_mat, m_voff0 + uo * m_step);
                }
                else
                {
                    dst.sc = loadSAddrU16Unaligned(s_mat, so);
                }
            }
            else if constexpr (CB == 6)
            {
                dst.p0 = loadSAddrU4Align4(p_mat, po);
                dst.qh = loadSAddrU32(p_mat, po + 16u);
                dst.sc = loadSAddrU16(s_mat, so);
            }
            else if constexpr (CB == 7)
            {
                dst.p0 = loadSAddrU4Align4(p_mat, po);
                dst.qh = loadSAddrU32(p_mat, po + 16u);
                if constexpr (kHasFlatMin)
                {
                    dst.sc = loadSAddrU16(s_mat, so);
                    dst.mn = loadSAddrU16(m_mat, m_voff0 + uo * m_step);
                }
                else
                {
                    dst.sc = loadSAddrU16Unaligned(s_mat, so);
                }
            }
            else if constexpr (CB == 8)
            {
                dst.p0 = loadSAddrU4Align4(p_mat, po);
                dst.qh = loadSAddrU2Align4(p_mat, po + 16u);
                dst.sc = loadSAddrU16(s_mat, so);
            }
            else if constexpr (CB == 9)
            {
                dst.p01 = loadSAddrU2Align4(p_mat, po);
                dst.p2 = loadSAddrU32(p_mat, po + 8u);
                dst.sc = loadSAddrU16Unaligned(s_mat, so);
            }
            else if constexpr (CB == 11)
            {
                dst.p0 = make_uint4(
                    loadSAddrU32Unaligned(p_mat, po),
                    loadSAddrU32Unaligned(p_mat, po + 4u),
                    static_cast<std::uint32_t>(loadSAddrU8(p_mat, po + 8u)),
                    loadSAddrU32Unaligned(p_mat, po + 9u));
                dst.sc = static_cast<std::uint16_t>(loadSAddrU8(s_mat, so));
            }
            else if constexpr (CB == 12)
            {
                dst.p01 = loadSAddrU2Align4(p_mat, po);
                dst.p2 = loadSAddrU32(p_mat, po + 8u);
            }
            else if constexpr (CB == 13)
            {
                dst.p01 = make_uint2(loadSAddrU32Unaligned(p_mat, po), loadSAddrU32Unaligned(p_mat, po + 4u));
                dst.p2 = static_cast<std::uint32_t>(loadSAddrU8(p_mat, po + 8u));
                dst.sc = static_cast<std::uint32_t>(loadSAddrU8(s_mat, so));
            }
            else if constexpr (CB == 14)
            {
                dst.p01 = make_uint2(loadSAddrU32Unaligned(p_mat, po), loadSAddrU32Unaligned(p_mat, po + 4u));
                dst.p2 = static_cast<std::uint32_t>(loadSAddrU8(p_mat, po + 8u));
            }
            else if constexpr (CB == 15)
            {
                dst.p01 = loadSAddrU2(p_mat, po);
            }
            else if constexpr (CB == 16)
            {
                dst.p0 = loadSAddrU32Unaligned(p_mat, po);
                dst.p2 = static_cast<std::uint32_t>(loadSAddrU16Unaligned(p_mat, po + 4u));
            }
            else if constexpr (CB == 19)
            {
                dst.p0 = loadSAddrU4(p_mat, po);
                dst.p1 = loadSAddrU4(p_mat, po + 16u);
                dst.sc = loadSAddrU16(s_mat, so);
            }
            else if constexpr (CB == 25)
            {
                dst.p0 = loadSAddrU4(p_mat, po);
                dst.sc = loadSAddrU8(s_mat, so);
            }
            else if constexpr (CB == 26)
            {
                dst.p01 = loadSAddrU2(p_mat, po);
                dst.sc = loadSAddrU16(s_mat, so);
            }
#endif
        };

        const int sb_u0 = b_start >> 3;
        const int sb_max = (b_start + n_blk - 1) >> 3;
        int cur_sb = sb_u0;
        std::uint32_t sb_cur = 0u, sb_nxt = 0u;
        float cur_d = 0.0f, cur_neg_dmin = 0.0f;
        if constexpr (kHasSB)
        {
            sb_cur = ldM(sb_u0);
            sb_nxt = (sb_u0 + 1 <= sb_max) ? ldM(sb_u0 + 1) : sb_cur;
        }

        V6WeightSlot<CB> sl0{}, sl1{}, sl2{};
        ldB(0, sl0);
        if constexpr (Pipe == 3)
        {
            if (n_blk > 1) ldB(1, sl1);
            if (n_blk > 2) ldB(2, sl2);
        }

        if constexpr (kHasSB && kFastSBHasDmin<CB>)
        {
            cur_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_cur & 0xFFFFu)));
            cur_neg_dmin = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_cur >> 16u)));
        }
        else if constexpr (kHasSB)
        {
            cur_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_cur & 0xFFFFu)));
        }

        auto doB = [&](int bo, const V6WeightSlot<CB> &sl, float (&pacc)[RMax]) __attribute__((always_inline)) {
            const int b = b_start + bo;
            if constexpr (kHasSB)
            {
                const int sb = b >> 3;
                if (sb != cur_sb)
                {
                    cur_sb = sb;
                    const std::uint32_t w = sb_nxt;
                    sb_nxt = ldM(min(sb + 1, sb_max));
                    cur_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(w & 0xFFFFu)));
                    if constexpr (kFastSBHasDmin<CB>)
                        cur_neg_dmin = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(w >> 16u)));
                }
            }

            std::uint32_t w[8];
            float wf_sc = 0.0f, wf_mn = 0.0f;
            if constexpr (CB == 0)
            {
                wf_sc = __half2float(__ushort_as_half(sl.sc));
                const std::uint32_t r[4] = {sl.p0.x, sl.p0.y, sl.p0.z, sl.p0.w};
                #pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    w[g]     = ((r[g] & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                    w[g + 4] = (((r[g] >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                }
            }
            else if constexpr (CB == 4)
            {
                wf_sc = __half2float(__ushort_as_half(sl.sc));
                fastIQ4NLDecodeWord(sl.p0.x, w[0], w[4]);
                fastIQ4NLDecodeWord(sl.p0.y, w[1], w[5]);
                fastIQ4NLDecodeWord(sl.p0.z, w[2], w[6]);
                fastIQ4NLDecodeWord(sl.p0.w, w[3], w[7]);
            }
            else if constexpr (CB == 5 || CB == 7)
            {
                if constexpr (kHasFlatMin)
                {
                    wf_sc = __half2float(__ushort_as_half(sl.sc));
                    wf_mn = __half2float(__ushort_as_half(sl.mn));
                }
                else
                {
                    const std::uint32_t code = (static_cast<std::uint32_t>(sl.sc) >> sc_shift) & 0xFFFu;
                    wf_sc = __fadd_rn(__half2float(__float2half_rn(cur_d * static_cast<float>(code & 63u))), 0.0f);
                    wf_mn = __fadd_rn(__half2float(__float2half_rn(cur_neg_dmin * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                }
                if constexpr (RMax > 1 && CB == 7)
                {
                    const std::uint32_t qh = sl.qh;
                    w[0] = (sl.p0.x & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 0u) & 0xFu);
                    w[1] = (sl.p0.y & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 4u) & 0xFu);
                    w[2] = (sl.p0.z & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 8u) & 0xFu);
                    w[3] = (sl.p0.w & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 12u) & 0xFu);
                    w[4] = ((sl.p0.x >> 4u) & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 16u) & 0xFu);
                    w[5] = ((sl.p0.y >> 4u) & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 20u) & 0xFu);
                    w[6] = ((sl.p0.z >> 4u) & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 24u) & 0xFu);
                    w[7] = ((sl.p0.w >> 4u) & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 28u) & 0xFu);
                }
                else if constexpr (RMax > 1 && CB == 5)
                {
                    w[0] = sl.p0.x & 0x0F0F0F0Fu;
                    w[1] = sl.p0.y & 0x0F0F0F0Fu;
                    w[2] = sl.p0.z & 0x0F0F0F0Fu;
                    w[3] = sl.p0.w & 0x0F0F0F0Fu;
                    w[4] = (sl.p0.x >> 4u) & 0x0F0F0F0Fu;
                    w[5] = (sl.p0.y >> 4u) & 0x0F0F0F0Fu;
                    w[6] = (sl.p0.z >> 4u) & 0x0F0F0F0Fu;
                    w[7] = (sl.p0.w >> 4u) & 0x0F0F0F0Fu;
                }
            }
            else if constexpr (CB == 6)
            {
                wf_sc = __half2float(__ushort_as_half(sl.sc));
                const std::uint32_t r[4] = {sl.p0.x, sl.p0.y, sl.p0.z, sl.p0.w};
                const std::uint32_t qh = sl.qh;
                #pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    w[g]     = grpQ50DecodeWord(r[g] & 0x0F0F0F0Fu, (qh >> (g * 4)) & 0xFu);
                    w[g + 4] = grpQ50DecodeWord((r[g] >> 4u) & 0x0F0F0F0Fu, (qh >> (g * 4 + 16)) & 0xFu);
                }
            }
            else if constexpr (CB == 8)
            {
                wf_sc = device_fp32_contract::multiply(cur_d, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(sl.sc)));
                wf_mn = device_fp32_contract::multiply(cur_d, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(sl.sc)));
                if constexpr (UseQ6Lut)
                {
                    w[0] = (sl.p0.x & 0x0F0F0F0Fu) | iq3_lds[(sl.qh.x >> 0u) & 0xFFu];
                    w[1] = (sl.p0.y & 0x0F0F0F0Fu) | iq3_lds[(sl.qh.x >> 8u) & 0xFFu];
                    w[2] = (sl.p0.z & 0x0F0F0F0Fu) | iq3_lds[(sl.qh.x >> 16u) & 0xFFu];
                    w[3] = (sl.p0.w & 0x0F0F0F0Fu) | iq3_lds[(sl.qh.x >> 24u) & 0xFFu];
                    w[4] = ((sl.p0.x >> 4u) & 0x0F0F0F0Fu) | iq3_lds[(sl.qh.y >> 0u) & 0xFFu];
                    w[5] = ((sl.p0.y >> 4u) & 0x0F0F0F0Fu) | iq3_lds[(sl.qh.y >> 8u) & 0xFFu];
                    w[6] = ((sl.p0.z >> 4u) & 0x0F0F0F0Fu) | iq3_lds[(sl.qh.y >> 16u) & 0xFFu];
                    w[7] = ((sl.p0.w >> 4u) & 0x0F0F0F0Fu) | iq3_lds[(sl.qh.y >> 24u) & 0xFFu];
                }
                else
                {
                    w[0] = static_cast<std::uint32_t>(fastDecodeQ6Word(sl.p0.x, (sl.qh.x >> 0u) & 0xFFu));
                    w[1] = static_cast<std::uint32_t>(fastDecodeQ6Word(sl.p0.y, (sl.qh.x >> 8u) & 0xFFu));
                    w[2] = static_cast<std::uint32_t>(fastDecodeQ6Word(sl.p0.z, (sl.qh.x >> 16u) & 0xFFu));
                    w[3] = static_cast<std::uint32_t>(fastDecodeQ6Word(sl.p0.w, (sl.qh.x >> 24u) & 0xFFu));
                    w[4] = static_cast<std::uint32_t>(fastDecodeQ6Word(sl.p0.x >> 4u, (sl.qh.y >> 0u) & 0xFFu));
                    w[5] = static_cast<std::uint32_t>(fastDecodeQ6Word(sl.p0.y >> 4u, (sl.qh.y >> 8u) & 0xFFu));
                    w[6] = static_cast<std::uint32_t>(fastDecodeQ6Word(sl.p0.z >> 4u, (sl.qh.y >> 16u) & 0xFFu));
                    w[7] = static_cast<std::uint32_t>(fastDecodeQ6Word(sl.p0.w >> 4u, (sl.qh.y >> 24u) & 0xFFu));
                }
            }
            else if constexpr (CB == 9)
            {
                const std::uint32_t code = (static_cast<std::uint32_t>(sl.sc) >> sc_shift) & 0xFFFu;
                const float raw_lo = cur_d * static_cast<float>(static_cast<int>(code & 63u) - 32);
                const float raw_hi = cur_d * static_cast<float>(static_cast<int>((code >> 6u) & 63u) - 32);
                fastPreparedHalfPairF32(raw_lo, raw_hi, wf_sc, wf_mn);
                const std::uint32_t r2[2] = {sl.p01.x, sl.p01.y};
                const std::uint32_t hbits = sl.p2;
                #pragma unroll
                for (int half = 0; half < 2; ++half)
                {
                    const std::uint32_t rv = r2[half];
                    #pragma unroll
                    for (int g = 0; g < 4; ++g)
                    {
                        const std::uint32_t hb4 = (hbits >> ((half * 4 + g) * 4)) & 0xFu;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        std::uint32_t spread;
                        __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(spread) : "s"(0x00204081u), "v"(hb4));
                        const std::uint32_t hb_packed = (spread & 0x01010101u) << 2u;
#else
                        const std::uint32_t hb_packed = ((hb4 & 1u) << 2u) | ((hb4 & 2u) << 9u) |
                                                        ((hb4 & 4u) << 16u) | ((hb4 & 8u) << 23u);
#endif
                        const std::uint32_t packed = ((rv >> (g * 2)) & 0x03030303u) | hb_packed;
                        w[half * 4 + g] = (packed + 0x7C7C7C7Cu) ^ 0x80808080u;
                    }
                }
            }
            else if constexpr (CB == 11)
            {
                const std::uint16_t nibble = static_cast<std::uint16_t>((static_cast<std::uint32_t>(sl.sc) >> sc_shift) & 15u);
                wf_sc = device_fp32_contract::multiply(cur_d, static_cast<float>(::llaminar2::native_quantised_iq3s_scale::coefficient(nibble)));
                const std::uint32_t idx_lo = sl.p0.x, idx_hi = sl.p0.y, qh_byte = sl.p0.z, signs32 = sl.p0.w;
                std::uint32_t g0[4], g1[4];
                #pragma unroll
                for (int g = 0; g < 4; ++g)
                    g0[g] = iq3_lds[((idx_lo >> (g * 8)) & 0xFFu) | (((qh_byte >> g) & 1u) << 8u)];
                #pragma unroll
                for (int g = 0; g < 4; ++g)
                    g1[g] = iq3_lds[((idx_hi >> (g * 8)) & 0xFFu) | (((qh_byte >> (g + 4)) & 1u) << 8u)];
                #pragma unroll
                for (int g = 0; g < 4; ++g) w[g] = fastIQApplySigns4(g0[g], (signs32 >> (g * 4)) & 0xFu);
                #pragma unroll
                for (int g = 0; g < 4; ++g) w[g + 4] = fastIQApplySigns4(g1[g], (signs32 >> ((g + 4) * 4)) & 0xFu);
            }
            else if constexpr (CB == 12)
            {
                const std::uint32_t raw_signs = sl.p2;
                const std::uint32_t code =
                    ((raw_signs >> 7u) & 1u) | ((raw_signs >> 14u) & 2u) |
                    ((raw_signs >> 21u) & 4u) | ((raw_signs >> 28u) & 8u);
                wf_sc = fastPreparedHalfF32(device_fp32_contract::multiply(
                    device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code)), 0.5f));
                std::uint32_t g0[4], g1[4];
                #pragma unroll
                for (int g = 0; g < 4; ++g) g0[g] = iq3_lds[(sl.p01.x >> (g * 8)) & 0xFFu];
                const std::uint32_t low = raw_signs & 0x7F7F7F7Fu;
                std::uint32_t parity = low ^ (low >> 4u);
                parity ^= parity >> 2u;
                parity ^= parity >> 1u;
                const std::uint32_t signs32 = low | ((parity & 0x01010101u) << 7u);
                #pragma unroll
                for (int g = 0; g < 4; ++g) g1[g] = iq3_lds[(sl.p01.y >> (g * 8)) & 0xFFu];
                #pragma unroll
                for (int g = 0; g < 4; ++g) w[g] = fastIQApplySigns4(g0[g], (signs32 >> (g * 4)) & 0xFu);
                #pragma unroll
                for (int g = 0; g < 4; ++g) w[g + 4] = fastIQApplySigns4(g1[g], (signs32 >> ((g + 4) * 4)) & 0xFu);
            }
            else if constexpr (CB == 13)
            {
                const std::uint32_t code = sl.sc & 0xFFu;
                wf_sc = device_fp32_contract::multiply(device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code & 15u)), 0.25f);
                wf_mn = device_fp32_contract::multiply(device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>((code >> 4u) & 15u)), 0.25f);
                const std::uint32_t idx_lo = sl.p01.x, qh_s012 = sl.p01.y, qh_byte = qh_s012 & 0xFFu, s3 = sl.p2 & 0xFFu;
                uint2 grid8[4];
                #pragma unroll
                for (int l = 0; l < 4; ++l)
                    grid8[l] = iq2_lds[((idx_lo >> (l * 8)) & 0xFFu) | (((qh_byte >> (2 * l)) & 3u) << 8u)];
                #pragma unroll
                for (int l = 0; l < 4; ++l)
                {
                    const std::uint32_t signs = (l < 3) ? ((qh_s012 >> ((l + 1) * 8)) & 0xFFu) : s3;
                    w[l * 2] = fastIQApplySigns4(grid8[l].x, signs & 0xFu);
                    w[l * 2 + 1] = fastIQApplySigns4(grid8[l].y, signs >> 4u);
                }
            }
            else if constexpr (CB == 14)
            {
                const std::uint32_t idx_lo = sl.p01.x, qh_s012 = sl.p01.y, qh_byte = qh_s012 & 0xFFu;
                const std::uint32_t code_lo =
                    ((qh_s012 >> 15u) & 1u) | ((qh_s012 >> 22u) & 2u) |
                    ((qh_s012 >> 29u) & 4u) | ((sl.p2 >> 4u) & 8u);
                const std::uint32_t code_hi = (qh_s012 >> 4u) & 15u;
                const float raw_lo = device_fp32_contract::multiply(device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code_lo)), 0.25f);
                const float raw_hi = device_fp32_contract::multiply(device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code_hi)), 0.25f);
                fastPreparedHalfPairF32(raw_lo, raw_hi, wf_sc, wf_mn);
                uint2 grid8[4];
                #pragma unroll
                for (int l = 0; l < 4; ++l)
                    grid8[l] = iq2_lds[((idx_lo >> (l * 8)) & 0xFFu) | (((qh_byte >> l) & 1u) << 8u)];
                const std::uint32_t raw_signs32 = ((qh_s012 >> 8u) & 0x00FFFFFFu) | ((sl.p2 & 0xFFu) << 24u);
                const std::uint32_t low = raw_signs32 & 0x7F7F7F7Fu;
                std::uint32_t parity = low ^ (low >> 4u);
                parity ^= parity >> 2u;
                parity ^= parity >> 1u;
                const std::uint32_t signs32 = low | ((parity & 0x01010101u) << 7u);
                #pragma unroll
                for (int l = 0; l < 4; ++l)
                {
                    const std::uint32_t signs = (signs32 >> (l * 8)) & 0xFFu;
                    w[l * 2] = fastIQApplySigns4(grid8[l].x, signs & 0xFu);
                    w[l * 2 + 1] = fastIQApplySigns4(grid8[l].y, signs >> 4u);
                }
            }
            else if constexpr (CB == 15)
            {
                const std::uint32_t raw_signs = sl.p01.y;
                const std::uint32_t code =
                    ((raw_signs >> 7u) & 1u) | ((raw_signs >> 14u) & 2u) |
                    ((raw_signs >> 21u) & 4u) | ((raw_signs >> 28u) & 8u);
                wf_sc = fastPreparedHalfF32(device_fp32_contract::multiply(
                    device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code)), 0.25f));
                uint2 grid8[4];
                #pragma unroll
                for (int l = 0; l < 4; ++l) grid8[l] = iq2_lds[(sl.p01.x >> (l * 8)) & 0xFFu];
                const std::uint32_t low = raw_signs & 0x7F7F7F7Fu;
                std::uint32_t parity = low ^ (low >> 4u);
                parity ^= parity >> 2u;
                parity ^= parity >> 1u;
                const std::uint32_t signs32 = low | ((parity & 0x01010101u) << 7u);
                #pragma unroll
                for (int l = 0; l < 4; ++l)
                {
                    const std::uint32_t signs = (signs32 >> (l * 8)) & 0xFFu;
                    w[l * 2] = fastIQApplySigns4(grid8[l].x, signs & 0xFu);
                    w[l * 2 + 1] = fastIQApplySigns4(grid8[l].y, signs >> 4u);
                }
            }
            else if constexpr (CB == 16)
            {
                const std::uint32_t code = (sl.p2 >> 12u) & 15u;
                const float dl = device_fp32_contract::multiply(cur_d, static_cast<float>(2u * (code & 7u) + 1u));
                const float delta = (code & 8u) ? -0.125f : 0.125f;
                fastPreparedHalfPairF32(dl, device_fp32_contract::multiply(dl, delta), wf_sc, wf_mn);
                #pragma unroll
                for (int l = 0; l < 4; ++l)
                {
                    const std::uint32_t idx = ((sl.p0 >> (l * 8)) & 0xFFu) | (((sl.p2 >> (3 * l)) & 0x7u) << 8u);
                    const uint2 g8 = loadSAddrU2(iq1_glb, idx * 8u);
                    w[l * 2] = g8.x;
                    w[l * 2 + 1] = g8.y;
                }
            }
            else if constexpr (CB == 19)
            {
                wf_sc = __half2float(__ushort_as_half(sl.sc));
            }
            else if constexpr (CB == 24)
            {
                const std::uint32_t ls = (static_cast<std::uint32_t>(sl.sc) >> sc_shift) & 63u;
                wf_sc = device_fp32_contract::multiply(cur_d, static_cast<float>(static_cast<int>(ls) - 32));
                fastIQ4NLDecodeWord(sl.p0.x, w[0], w[4]);
                fastIQ4NLDecodeWord(sl.p0.y, w[1], w[5]);
                fastIQ4NLDecodeWord(sl.p0.z, w[2], w[6]);
                fastIQ4NLDecodeWord(sl.p0.w, w[3], w[7]);
            }
            else if constexpr (CB == 25)
            {
                wf_sc = ::llaminar2::native_quantised_scale::e8m0Scale(sl.sc);
                fastMXFP4DecodeWord(sl.p0.x, w[0], w[4]);
                fastMXFP4DecodeWord(sl.p0.y, w[1], w[5]);
                fastMXFP4DecodeWord(sl.p0.z, w[2], w[6]);
                fastMXFP4DecodeWord(sl.p0.w, w[3], w[7]);
            }
            else if constexpr (CB == 26)
            {
                wf_sc = __half2float(__ushort_as_half(sl.sc));
                const std::uint32_t words[2] = {sl.p01.x, sl.p01.y};
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi)
                {
#if defined(__HIP_DEVICE_COMPILE__)
                    const std::uint32_t wd = words[wi];
                    constexpr std::uint32_t kQ2Signed = 0x020100FFu;
                    const std::uint32_t s0 = __builtin_amdgcn_perm(0u, kQ2Signed, wd & 0x03030303u);
                    const std::uint32_t s1 = __builtin_amdgcn_perm(0u, kQ2Signed, (wd >> 2u) & 0x03030303u);
                    const std::uint32_t s2 = __builtin_amdgcn_perm(0u, kQ2Signed, (wd >> 4u) & 0x03030303u);
                    const std::uint32_t s3 = __builtin_amdgcn_perm(0u, kQ2Signed, (wd >> 6u) & 0x03030303u);
                    const std::uint32_t t01 = __builtin_amdgcn_perm(s1, s0, 0x05010400u);
                    const std::uint32_t t23 = __builtin_amdgcn_perm(s3, s2, 0x05010400u);
                    w[wi * 4 + 0] = __builtin_amdgcn_perm(t23, t01, 0x05040100u);
                    w[wi * 4 + 1] = __builtin_amdgcn_perm(t23, t01, 0x07060302u);
                    const std::uint32_t u01 = __builtin_amdgcn_perm(s1, s0, 0x07030602u);
                    const std::uint32_t u23 = __builtin_amdgcn_perm(s3, s2, 0x07030602u);
                    w[wi * 4 + 2] = __builtin_amdgcn_perm(u23, u01, 0x05040100u);
                    w[wi * 4 + 3] = __builtin_amdgcn_perm(u23, u01, 0x07060302u);
#else
                    #pragma unroll
                    for (int bi = 0; bi < 4; ++bi)
                    {
                        const std::uint32_t bv = (words[wi] >> (bi * 8)) & 0xFFu;
                        const std::uint32_t u = (bv & 0x03u) | ((bv & 0x0Cu) << 6u) | ((bv & 0x30u) << 12u) | ((bv & 0xC0u) << 18u);
                        w[wi * 4 + bi] = (u + 0x7F7F7F7Fu) ^ 0x80808080u;
                    }
#endif
                }
            }

            auto getW = [&](int k) __attribute__((always_inline)) -> std::uint32_t {
                if constexpr (RMax == 1 && CB == 5)
                {
                    if (k == 0) return sl.p0.x & 0x0F0F0F0Fu;
                    if (k == 1) return sl.p0.y & 0x0F0F0F0Fu;
                    if (k == 2) return sl.p0.z & 0x0F0F0F0Fu;
                    if (k == 3) return sl.p0.w & 0x0F0F0F0Fu;
                    if (k == 4) return (sl.p0.x >> 4u) & 0x0F0F0F0Fu;
                    if (k == 5) return (sl.p0.y >> 4u) & 0x0F0F0F0Fu;
                    if (k == 6) return (sl.p0.z >> 4u) & 0x0F0F0F0Fu;
                    return (sl.p0.w >> 4u) & 0x0F0F0F0Fu;
                }
                else if constexpr (RMax == 1 && CB == 7)
                {
                    const std::uint32_t qh = sl.qh;
                    if (k == 0) return (sl.p0.x & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 0u) & 0xFu);
                    if (k == 1) return (sl.p0.y & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 4u) & 0xFu);
                    if (k == 2) return (sl.p0.z & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 8u) & 0xFu);
                    if (k == 3) return (sl.p0.w & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 12u) & 0xFu);
                    if (k == 4) return ((sl.p0.x >> 4u) & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 16u) & 0xFu);
                    if (k == 5) return ((sl.p0.y >> 4u) & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 20u) & 0xFu);
                    if (k == 6) return ((sl.p0.z >> 4u) & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 24u) & 0xFu);
                    return ((sl.p0.w >> 4u) & 0x0F0F0F0Fu) | grpQ5HiMask((qh >> 28u) & 0xFu);
                }
                else if constexpr (CB == 19)
                {
                    if (k == 0) return sl.p0.x;
                    if (k == 1) return sl.p0.y;
                    if (k == 2) return sl.p0.z;
                    if (k == 3) return sl.p0.w;
                    if (k == 4) return sl.p1.x;
                    if (k == 5) return sl.p1.y;
                    if (k == 6) return sl.p1.z;
                    return sl.p1.w;
                }
                else
                {
                    return w[k];
                }
            };

            const std::uint32_t bu = static_cast<std::uint32_t>(b);
            #pragma unroll
            for (int r = 0; r < RMax; ++r)
            {
                if (ExactRows || r < rows)
                {
                    const std::uint32_t alin = s_row_base[r] + bu;
                    if constexpr (CB == 5 || CB == 7 || CB == 19)
                    {
                        const GrpActU8 xq = *reinterpret_cast<GrpActU8Ptr>(s_q8_base + alin * 32u);
                        const float sc = __uint_as_float(*reinterpret_cast<GrpActU1Ptr>(s_sc_base + alin * 4u));
                        int dv = grpDot4SV(xq[0], getW(0), 0);
                        dv = grpDot4SV(xq[1], getW(1), dv);
                        dv = grpDot4SV(xq[2], getW(2), dv);
                        dv = grpDot4SV(xq[3], getW(3), dv);
                        dv = grpDot4SV(xq[4], getW(4), dv);
                        dv = grpDot4SV(xq[5], getW(5), dv);
                        dv = grpDot4SV(xq[6], getW(6), dv);
                        dv = grpDot4SV(xq[7], getW(7), dv);
                        if constexpr (kFastIsAsym<CB>)
                        {
                            const int sm = static_cast<int>(*reinterpret_cast<GrpActU1Ptr>(s_sm_base + alin * 4u));
                            const float c0 = device_fp32_contract::multiply(device_fp32_contract::multiply(sc, wf_sc), static_cast<float>(dv));
                            const float c1 = device_fp32_contract::multiply(device_fp32_contract::multiply(sc, wf_mn), static_cast<float>(sm));
                            pacc[r] = device_fp32_contract::add(pacc[r], device_fp32_contract::add(c0, c1));
                        }
                        else
                        {
                            pacc[r] = device_fp32_contract::add(
                                pacc[r], device_fp32_contract::multiply(device_fp32_contract::multiply(sc, wf_sc), static_cast<float>(dv)));
                        }
                    }
                    else
                    {
                        grpScalarAccumRow<CB>(s_q8_base, s_sc_base, s_sm_base, alin, w, wf_sc, wf_mn, pacc[r]);
                    }
                }
            }
        };

        if constexpr (BppConst == 5)
        {
            #pragma unroll 1
            for (int pi = 0; pi < n_parts; ++pi)
            {
                const int bo0 = pi * 5;
                float pacc[RMax]{};
                if constexpr (Pipe == 3)
                {
                    doB(bo0 + 0, sl0, pacc); ldB(bo0 + 3, sl0);
                    doB(bo0 + 1, sl1, pacc); ldB(bo0 + 4, sl1);
                    doB(bo0 + 2, sl2, pacc); if (bo0 + 5 < n_blk) ldB(bo0 + 5, sl2);
                    doB(bo0 + 3, sl0, pacc); if (bo0 + 6 < n_blk) ldB(bo0 + 6, sl0);
                    doB(bo0 + 4, sl1, pacc); if (bo0 + 7 < n_blk) ldB(bo0 + 7, sl1);
                    const V6WeightSlot<CB> tmp = sl2; sl2 = sl1; sl1 = sl0; sl0 = tmp;
                }
                else
                {
                    #pragma unroll 1
                    for (int bi = 0; bi < 4; bi += 2)
                    {
                        ldB(bo0 + bi + 1, sl1); doB(bo0 + bi + 0, sl0, pacc);
                        ldB(bo0 + bi + 2, sl0); doB(bo0 + bi + 1, sl1, pacc);
                    }
                    if (bo0 + 5 < n_blk) ldB(bo0 + 5, sl1);
                    doB(bo0 + 4, sl0, pacc);
                    sl0 = sl1;
                }
                emit_part(pi, pacc);
            }
        }
        else if constexpr (BppConst == 2)
        {
            #pragma unroll 1
            for (int pi = 0; pi < n_parts; ++pi)
            {
                const int bo0 = pi * 2;
                float pacc[RMax]{};
                if constexpr (Pipe == 3)
                {
                    doB(bo0 + 0, sl0, pacc); if (bo0 + 3 < n_blk) ldB(bo0 + 3, sl0);
                    doB(bo0 + 1, sl1, pacc); if (bo0 + 4 < n_blk) ldB(bo0 + 4, sl1);
                    const V6WeightSlot<CB> tmp = sl2; sl2 = sl1; sl1 = sl0; sl0 = tmp;
                }
                else
                {
                    ldB(bo0 + 1, sl1); doB(bo0 + 0, sl0, pacc);
                    if (bo0 + 2 < n_blk) ldB(bo0 + 2, sl0);
                    doB(bo0 + 1, sl1, pacc);
                }
                emit_part(pi, pacc);
            }
        }
    }

    // =========================================================================
    // V6 General Scalar-K$ Core: arbitrary (bpr, k_parts, bpp, w_lay, sb_phase, code_shift)
    // Used cleanly for any non-QFN shape (e.g. H=256/4096, F=64/1024) or non-0x80 metadata layout!
    // =========================================================================
    template <int CB, bool UseQ6Lut, typename EmitPartFn>
    __device__ __forceinline__ void v6ScalarKCoreGeneral(
        const std::uint8_t *wp,
        const std::uint16_t *ws,
        const std::uint16_t *wm,
        std::uint8_t w_lay,
        std::uint32_t ucol,
        std::uint32_t uN,
        int b_beg,
        int b_end,
        int p_beg,
        int bpp,
        int rows,
        const std::uint32_t (&s_row_base)[kGroupedMaxC],
        GrpActBytePtr s_q8_base,
        GrpActBytePtr s_sc_base,
        GrpActBytePtr s_sm_base,
        const std::uint32_t *iq3_lds,
        const uint2 *iq2_lds,
        const std::uint64_t *iq2_glb,
        EmitPartFn &&emit_part) noexcept
    {
        if (b_beg >= b_end) return;
        constexpr bool kUseIq3 = (CB == 11 || CB == 12 || (CB == 8 && UseQ6Lut));
        constexpr bool kUseIq2 = (CB == 13 || CB == 14 || CB == 15);
        int my_p = p_beg;
        int part_end = min(b_end, (my_p + 1) * bpp);
        std::uint32_t lin = static_cast<std::uint32_t>(b_beg) * uN + ucol;
        float pacc[kGroupedMaxC]{};

        #pragma unroll 1
        for (int b = b_beg; b < b_end; ++b)
        {
            FastWeightBlock<CB> wcur{};
            fetchFastWeightBlockPtrsU32<CB, true, true, true, false>(
                wp, ws, wm, w_lay, lin, static_cast<std::uint32_t>(b), uN, wcur);
            std::int32_t wi[8];
            float wf_sc = 0.0f, wf_mn = 0.0f;
            unpackFastWeightBlock<CB, true, false, kUseIq3, true, kUseIq2, false>(
                wcur, wi, wf_sc, wf_mn, wm, w_lay, lin, static_cast<std::uint32_t>(b), uN,
                false, 0u, iq3_lds, iq2_glb, iq2_lds, 0.0f, 0.0f);
            std::uint32_t wu[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) wu[k] = static_cast<std::uint32_t>(wi[k]);
            const std::uint32_t bu = static_cast<std::uint32_t>(b);
            #pragma unroll
            for (int r = 0; r < kGroupedMaxC; ++r)
            {
                if (r < rows)
                    grpScalarAccumRow<CB>(s_q8_base, s_sc_base, s_sm_base, s_row_base[r] + bu, wu, wf_sc, wf_mn, pacc[r]);
            }
            lin += uN;
            if (b + 1 == part_end)
            {
                emit_part(my_p - p_beg, pacc);
                #pragma unroll
                for (int r = 0; r < kGroupedMaxC; ++r) pacc[r] = 0.0f;
                ++my_p;
                part_end = min(b_end, (my_p + 1) * bpp);
            }
        }
    }

    // =========================================================================
    // Phase 1 Fast:
    //   - GateCB == UpCB (V9b 32-col x 4-K-quarter): lanes 0..31 = Gate, lanes 32..63 = Up,
    //     dual-base 32-bit raw_buffer_load, 20 claims/group on F=640, 13.06 KB LDS (4 CTAs/CU!),
    //     4-wave parallel epilogue (0-ULP across arbitrary H/F/w_lay/pointer distance!).
    //   - GateCB != UpCB (V6 64-col x 2-K-half): Wave0/1 = Gate, Wave2/3 = Up (100% wave-uniform!).
    // =========================================================================
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB>
    __device__ __forceinline__ void runGroupedPhase1Fast(
        const MappedFollowerMoEGroupedArgs &args,
        GroupedSharedLds<GateCB, DownCB, UpCB> &smem,
        const GroupedSoAViews &soa,
        const NativeEmbeddingIQTables &iq_tables) noexcept
    {
        (void)args;
        grpInvScalarKCache();
        const unsigned num_groups = __builtin_amdgcn_readfirstlane(smem.hdr.num_groups);
        if (num_groups == 0u) return;

        const unsigned tid = static_cast<unsigned>(freshTid());
        const unsigned w_id = __builtin_amdgcn_readfirstlane(tid >> 6u);
        const unsigned lane = tid & 63u;

        const int N = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(routed_columns));
        const int K = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(hidden_columns));
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int bpr_n = __builtin_amdgcn_readfirstlane(N >> 5);
        const int k_parts = __builtin_amdgcn_readfirstlane(
            min(bpr, MoEProjectionNumericalContract::ordered_k_partitions));
        const int bpp = __builtin_amdgcn_readfirstlane(k_parts > 0 ? ((bpr + k_parts - 1) / k_parts) : 1);
        const int active_parts = __builtin_amdgcn_readfirstlane(bpp > 0 ? min(k_parts, (bpr + bpp - 1) / bpp) : 0);
        const bool is_hot_shape = (bpr == 80 && k_parts == 16 && bpp == 5);

        auto *gh = readfirstlaneMutPtr(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
        const auto *bank_experts = readfirstlanePtr(smem.hdr.experts_table);

        // Load per-codebook LDS LUTs (256 threads in parallel -> 1-4 cycles!).
        constexpr bool kGateQ6Lut = (GateCB == 8u && UpCB == 8u);
        constexpr bool kGateIq3Lds = (GateCB == 11u || GateCB == 12u || kGateQ6Lut);
        constexpr bool kGateIq2Lds = (GateCB == 13u || GateCB == 14u || GateCB == 15u);
        constexpr bool kUpIq2xxsLds = (GateCB != UpCB && UpCB == 15u);
        if constexpr (kGateQ6Lut)
        {
            const std::uint32_t gt = tid;
            smem.u.gu.lut.iq3[gt] =
                ((((gt & 0x03u) << 4u) - 0x20u) & 0xFFu) |
                (((((gt & 0x0Cu) << 2u) - 0x20u) & 0xFFu) << 8u) |
                (((((gt & 0x30u)      ) - 0x20u) & 0xFFu) << 16u) |
                (((((gt & 0xC0u) >> 2u) - 0x20u) & 0xFFu) << 24u);
        }
        else if constexpr (GateCB == 12u)
        {
            smem.u.gu.lut.iq3[tid] = readfirstlanePtr(iq_tables.iq3xxs)[tid];
        }
        else if constexpr (GateCB == 11u)
        {
            const auto *s = readfirstlanePtr(iq_tables.iq3s);
            smem.u.gu.lut.iq3[tid] = s[tid];
            smem.u.gu.lut.iq3[tid + 256u] = s[tid + 256u];
        }
        else if constexpr (GateCB == 13u)
        {
            const auto *s = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2s));
            #pragma unroll
            for (unsigned i = 0u; i < 4u; ++i) smem.u.gu.lut.iq2[i * 256u + tid] = s[i * 256u + tid];
        }
        else if constexpr (GateCB == 14u)
        {
            const auto *s = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xs));
            smem.u.gu.lut.iq2[tid] = s[tid];
            smem.u.gu.lut.iq2[tid + 256u] = s[tid + 256u];
        }
        else if constexpr (GateCB == 15u)
        {
            smem.u.gu.lut.iq2[tid] = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xxs))[tid];
        }
        if constexpr (kUpIq2xxsLds)
            smem.u.gu.lut.up_iq2xxs[tid] = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xxs))[tid];
        if constexpr (kGateIq3Lds || kGateIq2Lds || kUpIq2xxsLds)
            __syncthreads();

        const std::uint32_t *iq3_lds = nullptr;
        const uint2 *iq2_lds = nullptr;
        const uint2 *up_iq2_lds = nullptr;
        if constexpr (kGateIq3Lds) iq3_lds = smem.u.gu.lut.iq3;
        if constexpr (kGateIq2Lds) iq2_lds = smem.u.gu.lut.iq2;
        if constexpr (kUpIq2xxsLds) up_iq2_lds = smem.u.gu.lut.up_iq2xxs;
        const std::uint64_t *gate_iq2_glb =
            (GateCB == 16u) ? readfirstlanePtr(iq_tables.iq1s)
            : (GateCB == 13u) ? readfirstlanePtr(iq_tables.iq2s)
            : (GateCB == 14u) ? readfirstlanePtr(iq_tables.iq2xs)
            : (GateCB == 15u) ? readfirstlanePtr(iq_tables.iq2xxs) : nullptr;
        const std::uint64_t *up_iq2_glb =
            (UpCB == 16u) ? readfirstlanePtr(iq_tables.iq1s)
            : (UpCB == 13u) ? readfirstlanePtr(iq_tables.iq2s)
            : (UpCB == 14u) ? readfirstlanePtr(iq_tables.iq2xs)
            : (UpCB == 15u) ? readfirstlanePtr(iq_tables.iq2xxs) : nullptr;

        const GrpActBytePtr s_q8_base = toGrpActPtr(soa.hq8);
        const GrpActBytePtr s_sc_base = toGrpActPtr(soa.hsc);
        const GrpActBytePtr s_sm_base = toGrpActPtr(soa.hsm);
        const std::uint32_t uN = static_cast<std::uint32_t>(N);
        const std::uint32_t bpr_u = static_cast<std::uint32_t>(bpr);

        if constexpr (kGroupedUseV9bP1<GateCB, UpCB>)
        {
            // V9b 32-col x 4-K-quarter: lanes 0..31 = Gate, lanes 32..63 = Up!
            constexpr int CB = static_cast<int>(GateCB);
            constexpr bool kHasScales = (CB != 12 && CB != 14 && CB != 15 && CB != 16);
            constexpr bool kUseQ6L = (CB == 8 && kGateQ6Lut);
            constexpr bool kBaseSlc = !kGroupedAlwaysL2CB<CB>;

            const unsigned c32 = lane & 31u;
            const bool is_up = (lane >= 32u);
            const unsigned q_base = static_cast<unsigned>(active_parts) >> 2u;
            const unsigned q_rem = static_cast<unsigned>(active_parts) & 3u;
            const unsigned q0_n = q_base + (q_rem > 0u ? 1u : 0u);
            const unsigned hi_total = static_cast<unsigned>(active_parts) - q0_n;
            const int my_n_parts = static_cast<int>(q_base + (w_id < q_rem ? 1u : 0u));
            const int my_p_beg = static_cast<int>(w_id * q_base + min(w_id, q_rem));
            const int my_b_beg = min(bpr, my_p_beg * bpp);
            const int my_b_end = min(bpr, (my_p_beg + my_n_parts) * bpp);
            const unsigned my_slot_base = (w_id > 0u) ? (static_cast<unsigned>(my_p_beg) - q0_n) : 0u;
            const unsigned claims_per_group = __builtin_amdgcn_readfirstlane(static_cast<unsigned>((N + 31) >> 5));
            const unsigned total_claims = __builtin_amdgcn_readfirstlane(num_groups * claims_per_group);

            #pragma unroll 1
            while (true)
            {
                if (tid == 0u) smem.hdr.work_item = atomicAdd(&gh->next_gu_tile, 1u);
                __syncthreads();
                const unsigned claim_id = __builtin_amdgcn_readfirstlane(smem.hdr.work_item);
                if (claim_id >= total_claims) break;

                const unsigned g = __builtin_amdgcn_readfirstlane(grpDivClaims(claim_id, claims_per_group));
                const unsigned tile32 = __builtin_amdgcn_readfirstlane(claim_id - g * claims_per_group);
                const int eid = __builtin_amdgcn_readfirstlane(gh->group_expert[g]);
                const unsigned g_begin = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(gh->group_begin[g]));
                const std::uint8_t raw_cnt = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gh->group_cnt[g]));
                const int rows = __builtin_amdgcn_readfirstlane(static_cast<int>(raw_cnt & 0x7Fu));
                const bool is_split = ((raw_cnt & 0x80u) != 0u);

                const int col = static_cast<int>(tile32 * 32u + c32);
                const std::uint32_t ucol = static_cast<std::uint32_t>(min(col, N - 1));
                const DeviceNativeQuantisedMatrixDesc wg = bank_experts[eid].gate;
                const DeviceNativeQuantisedMatrixDesc wu = bank_experts[eid].up;
                const auto *pg = readfirstlanePtr(wg.payload);
                const auto *pu = readfirstlanePtr(wu.payload);
                const auto *sg = readfirstlanePtr(static_cast<const std::uint8_t *>(wg.scales));
                const auto *su = readfirstlanePtr(static_cast<const std::uint8_t *>(wu.scales));
                const auto *mg = readfirstlanePtr(static_cast<const std::uint8_t *>(wg.mins));
                const auto *mu = readfirstlanePtr(static_cast<const std::uint8_t *>(wu.mins));
                const std::uint8_t wg_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(wg.metadata_layout));
                const std::uint8_t wu_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(wu.metadata_layout));

                const std::uintptr_t pg_a = reinterpret_cast<std::uintptr_t>(pg);
                const std::uintptr_t pu_a = reinterpret_cast<std::uintptr_t>(pu);
                const std::uintptr_t sg_a = reinterpret_cast<std::uintptr_t>(sg);
                const std::uintptr_t su_a = reinterpret_cast<std::uintptr_t>(su);
                const std::uintptr_t mg_a = reinterpret_cast<std::uintptr_t>(mg);
                const std::uintptr_t mu_a = reinterpret_cast<std::uintptr_t>(mu);
                constexpr std::uintptr_t kMaxDelta = 0x70000000ULL;
                const bool p_near = ((pu_a >= pg_a) ? (pu_a - pg_a) : (pg_a - pu_a)) < kMaxDelta;
                const bool s_near = !kHasScales || (((su_a >= sg_a) ? (su_a - sg_a) : (sg_a - su_a)) < kMaxDelta);
                const bool m_near = !kFastIsSBCodedCapable<CB> ||
                    (((mu_a >= mg_a) ? (mu_a - mg_a) : (mg_a - mu_a)) < kMaxDelta);
                const bool hot_sb_ok = is_hot_shape && (wg_lay == wu_lay) &&
                    p_near && s_near && m_near && (!kFastIsSBCodedCapable<CB> || wg_lay == 0x80u);

                float acc[kGroupedMaxC]{};
                if (__builtin_expect(hot_sb_ok, 1))
                {
                    const std::uint8_t *p_base = (pg_a <= pu_a) ? pg : pu;
                    const std::uint8_t *s_base = (sg_a <= su_a) ? sg : su;
                    const std::uint8_t *m_base = (mg_a <= mu_a) ? mg : mu;
                    const std::uint32_t p_delta = is_up ? static_cast<std::uint32_t>(pu - p_base) : static_cast<std::uint32_t>(pg - p_base);
                    const std::uint32_t s_delta = is_up ? static_cast<std::uint32_t>(su - s_base) : static_cast<std::uint32_t>(sg - s_base);
                    const std::uint32_t m_delta = is_up ? static_cast<std::uint32_t>(mu - m_base) : static_cast<std::uint32_t>(mg - m_base);
                    auto runHot = [&]<int RMax, int Pipe, bool UseSlc, bool Exact>() __attribute__((always_inline)) {
                        std::uint32_t s_row_base[RMax];
                        #pragma unroll
                        for (int r = 0; r < RMax; ++r)
                        {
                            const unsigned idx_r = (r < rows) ? static_cast<unsigned>(r) : 0u;
                            const int ei = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->grouped_entry_idx[g_begin + idx_r]));
                            s_row_base[r] = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(gh->entry_row[ei])) * bpr_u;
                        }
                        v6ScalarKCoreHot<CB, RMax, Pipe, 5, kUseQ6L, UseSlc, false, true, Exact>(
                            p_base, s_base, m_base,
                            ucol, uN, static_cast<int>(w_id * 20u), 4, rows, s_row_base,
                            s_q8_base, s_sc_base, s_sm_base, iq3_lds, iq2_lds, gate_iq2_glb,
                            [&](int pi, const float (&pacc)[RMax]) __attribute__((always_inline)) {
                                if (w_id == 0u)
                                {
                                    #pragma unroll
                                    for (int r = 0; r < RMax; ++r)
                                        if (Exact || r < rows) acc[r] = device_fp32_contract::add(acc[r], pacc[r]);
                                }
                                else
                                {
                                    const unsigned slot_p = (w_id - 1u) * 4u + static_cast<unsigned>(pi);
                                    #pragma unroll
                                    for (int r = 0; r < RMax; ++r)
                                        if (Exact || r < rows)
                                            smem.u.gu.st.part[((static_cast<unsigned>(r) * 12u + slot_p) << 6u) + lane] = pacc[r];
                                }
                            },
                            p_delta, s_delta, m_delta);
                    };
                    if (rows == 1)
                    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        runHot.template operator()<1, kGroupedR1Pipe<CB>, kBaseSlc, true>();
#else
                        runHot.template operator()<1, kGroupedR1Pipe<CB>, false, true>();
#endif
                    }
                    else if (rows == 2)
                    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        if constexpr (kGroupedSplitL2CB<CB> && kBaseSlc)
                        {
                            if (!is_split) runHot.template operator()<2, 2, true, true>();
                            else           runHot.template operator()<2, 2, false, true>();
                        }
                        else
                        {
                            runHot.template operator()<2, 2, kBaseSlc, true>();
                        }
#else
                        runHot.template operator()<2, 2, false, true>();
#endif
                    }
                    else
                    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        if constexpr (kGroupedSplitL2CB<CB> && kBaseSlc)
                        {
                            if (!is_split) runHot.template operator()<kGroupedMaxC, 2, true, false>();
                            else           runHot.template operator()<kGroupedMaxC, 2, false, false>();
                        }
                        else
                        {
                            runHot.template operator()<kGroupedMaxC, 2, kBaseSlc, false>();
                        }
#else
                        runHot.template operator()<kGroupedMaxC, 2, false, false>();
#endif
                    }
                }
                else
                {
                    std::uint32_t s_row_base[kGroupedMaxC];
                    #pragma unroll
                    for (int r = 0; r < kGroupedMaxC; ++r)
                    {
                        const unsigned idx_r = (r < rows) ? static_cast<unsigned>(r) : 0u;
                        const int ei = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->grouped_entry_idx[g_begin + idx_r]));
                        s_row_base[r] = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(gh->entry_row[ei])) * bpr_u;
                    }
                    const std::uint8_t *wp_l = is_up ? pu : pg;
                    const std::uint16_t *ws_l = reinterpret_cast<const std::uint16_t *>(is_up ? su : sg);
                    const std::uint16_t *wm_l = reinterpret_cast<const std::uint16_t *>(is_up ? mu : mg);
                    const std::uint8_t w_lay_l = is_up ? wu_lay : wg_lay;
                    v6ScalarKCoreGeneral<CB, kUseQ6L>(
                        wp_l, ws_l, wm_l, w_lay_l, ucol, uN, my_b_beg, my_b_end, my_p_beg, bpp, rows, s_row_base,
                        s_q8_base, s_sc_base, s_sm_base, iq3_lds, iq2_lds, gate_iq2_glb,
                        [&](int pi, const float (&pacc)[kGroupedMaxC]) __attribute__((always_inline)) {
                            if (w_id == 0u)
                            {
                                #pragma unroll
                                for (int r = 0; r < kGroupedMaxC; ++r)
                                    if (r < rows)
                                        acc[r] = (k_parts == 1) ? pacc[r] : device_fp32_contract::add(acc[r], pacc[r]);
                            }
                            else
                            {
                                const unsigned slot_p = my_slot_base + static_cast<unsigned>(pi);
                                #pragma unroll
                                for (int r = 0; r < kGroupedMaxC; ++r)
                                    if (r < rows)
                                        smem.u.gu.st.part[((static_cast<unsigned>(r) * 12u + slot_p) << 6u) + lane] = pacc[r];
                            }
                        });
                }

                if (w_id == 0u && rows > 1)
                {
                    smem.u.gu.st.w0_acc[0u * 64u + lane] = acc[1];
                    if (rows > 2) smem.u.gu.st.w0_acc[1u * 64u + lane] = acc[2];
                    if (rows > 3) smem.u.gu.st.w0_acc[2u * 64u + lane] = acc[3];
                }
                __syncthreads();

                if (w_id < static_cast<unsigned>(rows))
                {
                    float a = (w_id == 0u) ? acc[0] : smem.u.gu.st.w0_acc[(w_id - 1u) * 64u + lane];
                    const float *base = smem.u.gu.st.part + ((w_id * 12u) << 6u) + lane;
                    if (__builtin_expect(hi_total == 12u, 1))
                    {
                        #pragma unroll
                        for (unsigned p = 0u; p < 12u; ++p)
                            a = device_fp32_contract::add(a, base[p << 6u]);
                    }
                    else
                    {
                        #pragma unroll 1
                        for (unsigned p = 0u; p < hi_total; ++p)
                            a = device_fp32_contract::add(a, base[p << 6u]);
                        if (k_parts > 1 && active_parts < k_parts)
                            a = device_fp32_contract::add(a, 0.0f);
                    }
                    const float uv = __shfl_down(a, 32, 64);
                    if (!is_up && col < N)
                    {
                        const float sw = m1BranchlessSwiGLU(a, uv);
                        const int ei = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->grouped_entry_idx[g_begin + w_id]));
                        const std::size_t slot = static_cast<std::size_t>(ei);
                        const std::size_t blk = slot * static_cast<std::size_t>(bpr_n) + static_cast<std::size_t>(tile32);
                        m1Quantize32ToSoA(
                            sw, c32,
                            soa.aq8 + slot * static_cast<std::size_t>(N) + static_cast<std::size_t>(tile32) * 32u,
                            soa.asc + blk, soa.asm_ + blk);
                    }
                }
            }
        }
        else
        {
            // Heterogeneous GateCB != UpCB (e.g. IQ2_S Gate + IQ2_XXS Up): 100% wave-uniform 64-col x 2-K-half!
            constexpr int kHiP = kGroupedV6HiParts<GateCB, UpCB>;
            const bool is_up = (w_id >= 2u);
            const bool is_hi = (w_id & 1u) != 0u;
            const unsigned gu_idx = is_up ? 1u : 0u;
            const int hi_parts = __builtin_amdgcn_readfirstlane(min(kHiP, active_parts >> 1));
            const int lo_parts = __builtin_amdgcn_readfirstlane(active_parts - hi_parts);
            const int mid_b = __builtin_amdgcn_readfirstlane(min(bpr, lo_parts * bpp));
            const unsigned claims_per_group = __builtin_amdgcn_readfirstlane(static_cast<unsigned>((N + 63) >> 6));
            const unsigned total_claims = __builtin_amdgcn_readfirstlane(num_groups * claims_per_group);

            #pragma unroll 1
            while (true)
            {
                if (tid == 0u) smem.hdr.work_item = atomicAdd(&gh->next_gu_tile, 1u);
                __syncthreads();
                const unsigned claim_id = __builtin_amdgcn_readfirstlane(smem.hdr.work_item);
                if (claim_id >= total_claims) break;

                const unsigned g = __builtin_amdgcn_readfirstlane(grpDivClaims(claim_id, claims_per_group));
                const unsigned tile64 = __builtin_amdgcn_readfirstlane(claim_id - g * claims_per_group);
                const int eid = __builtin_amdgcn_readfirstlane(gh->group_expert[g]);
                const unsigned g_begin = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(gh->group_begin[g]));
                const std::uint8_t raw_cnt = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gh->group_cnt[g]));
                const int rows = __builtin_amdgcn_readfirstlane(static_cast<int>(raw_cnt & 0x7Fu));
                const bool is_split = ((raw_cnt & 0x80u) != 0u);

                const int col = static_cast<int>(tile64 * 64u + lane);
                const std::uint32_t ucol = static_cast<std::uint32_t>(min(col, N - 1));
                const DeviceNativeQuantisedMatrixDesc wdesc = is_up ? bank_experts[eid].up : bank_experts[eid].gate;
                const auto *wp = readfirstlanePtr(wdesc.payload);
                const auto *ws16 = readfirstlanePtr(static_cast<const std::uint16_t *>(wdesc.scales));
                const auto *wm16 = readfirstlanePtr(static_cast<const std::uint16_t *>(wdesc.mins));
                const std::uint8_t w_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(wdesc.metadata_layout));

                float acc[kGroupedMaxC]{};
                const int my_b_beg = is_hi ? mid_b : 0;
                const int my_b_end = is_hi ? bpr : mid_b;
                const int my_p_beg = is_hi ? lo_parts : 0;
                const int my_n_parts = is_hi ? hi_parts : lo_parts;

                auto runWaveCB = [&]<int CB>(
                    const std::uint32_t *i3, const uint2 *i2, const std::uint64_t *i_glb) __attribute__((always_inline))
                {
                    constexpr bool kUseQ6L = (CB == 8 && kGateQ6Lut);
                    constexpr bool kCanFlatAsym = (CB == 5 || CB == 7);
                    const bool hot_sb_ok = is_hot_shape && (!kFastIsSBCodedCapable<CB> || w_lay == 0x80u);
                    const bool hot_flat_ok = kCanFlatAsym && is_hot_shape && (w_lay == 0u);
                    auto runHotMode = [&]<bool FlatAsym>() __attribute__((always_inline)) {
                        auto runHot = [&]<int RMax, int Pipe, bool UseSlc, bool Exact>() __attribute__((always_inline)) {
                            std::uint32_t s_row_base[RMax];
                            #pragma unroll
                            for (int r = 0; r < RMax; ++r)
                            {
                                const unsigned idx_r = (r < rows) ? static_cast<unsigned>(r) : 0u;
                                const int ei = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->grouped_entry_idx[g_begin + idx_r]));
                                s_row_base[r] = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(gh->entry_row[ei])) * bpr_u;
                            }
                            v6ScalarKCoreHot<CB, RMax, Pipe, 5, kUseQ6L, UseSlc, FlatAsym, false, Exact>(
                                wp,
                                reinterpret_cast<const std::uint8_t *>(ws16),
                                reinterpret_cast<const std::uint8_t *>(wm16),
                                ucol, uN, my_b_beg, my_n_parts, rows, s_row_base,
                                s_q8_base, s_sc_base, s_sm_base, i3, i2, i_glb,
                                [&](int pi, const float (&pacc)[RMax]) __attribute__((always_inline)) {
                                    if (is_hi)
                                    {
                                        #pragma unroll
                                        for (int r = 0; r < RMax; ++r)
                                            if (Exact || r < rows)
                                                smem.u.gu.st.part[(((gu_idx * 4u + static_cast<unsigned>(r)) * kHiP + static_cast<unsigned>(pi)) << 6u) + lane] = pacc[r];
                                    }
                                    else
                                    {
                                        #pragma unroll
                                        for (int r = 0; r < RMax; ++r)
                                            if (Exact || r < rows) acc[r] = device_fp32_contract::add(acc[r], pacc[r]);
                                    }
                                });
                        };
                        if (rows == 1)
                        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            runHot.template operator()<1, kGroupedR1Pipe<CB>, true, true>();
#else
                            runHot.template operator()<1, kGroupedR1Pipe<CB>, false, true>();
#endif
                        }
                        else if (rows == 2)
                        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            if constexpr (kGroupedSplitL2CB<CB>)
                            {
                                if (!is_split) runHot.template operator()<2, 2, true, true>();
                                else           runHot.template operator()<2, 2, false, true>();
                            }
                            else
                            {
                                runHot.template operator()<2, 2, true, true>();
                            }
#else
                            runHot.template operator()<2, 2, false, true>();
#endif
                        }
                        else
                        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            if constexpr (kGroupedSplitL2CB<CB>)
                            {
                                if (!is_split) runHot.template operator()<kGroupedMaxC, 2, true, false>();
                                else           runHot.template operator()<kGroupedMaxC, 2, false, false>();
                            }
                            else
                            {
                                runHot.template operator()<kGroupedMaxC, 2, true, false>();
                            }
#else
                            runHot.template operator()<kGroupedMaxC, 2, false, false>();
#endif
                        }
                    };
                    if (__builtin_expect(hot_sb_ok, 1))
                    {
                        runHotMode.template operator()<false>();
                    }
                    else if (hot_flat_ok)
                    {
                        if constexpr (kCanFlatAsym)
                            runHotMode.template operator()<true>();
                    }
                    else
                    {
                        std::uint32_t s_row_base[kGroupedMaxC];
                        #pragma unroll
                        for (int r = 0; r < kGroupedMaxC; ++r)
                        {
                            const unsigned idx_r = (r < rows) ? static_cast<unsigned>(r) : 0u;
                            const int ei = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->grouped_entry_idx[g_begin + idx_r]));
                            s_row_base[r] = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(gh->entry_row[ei])) * bpr_u;
                        }
                        v6ScalarKCoreGeneral<CB, kUseQ6L>(
                            wp, ws16, wm16, w_lay, ucol, uN, my_b_beg, my_b_end, my_p_beg, bpp, rows, s_row_base,
                            s_q8_base, s_sc_base, s_sm_base, i3, i2, i_glb,
                            [&](int pi, const float (&pacc)[kGroupedMaxC]) __attribute__((always_inline)) {
                                if (is_hi)
                                {
                                    #pragma unroll
                                    for (int r = 0; r < kGroupedMaxC; ++r)
                                        if (r < rows)
                                            smem.u.gu.st.part[(((gu_idx * 4u + static_cast<unsigned>(r)) * kHiP + static_cast<unsigned>(pi)) << 6u) + lane] = pacc[r];
                                }
                                else
                                {
                                    #pragma unroll
                                    for (int r = 0; r < kGroupedMaxC; ++r)
                                        if (r < rows)
                                            acc[r] = (k_parts == 1) ? pacc[r] : device_fp32_contract::add(acc[r], pacc[r]);
                                }
                            });
                    }
                };

                if constexpr (GateCB == UpCB) runWaveCB.template operator()<GateCB>(iq3_lds, iq2_lds, gate_iq2_glb);
                else if (!is_up)              runWaveCB.template operator()<GateCB>(iq3_lds, iq2_lds, gate_iq2_glb);
                else                          runWaveCB.template operator()<UpCB>(nullptr, up_iq2_lds, up_iq2_glb);

                __syncthreads();
                if (!is_hi)
                {
                    #pragma unroll 1
                    for (int pi = 0; pi < hi_parts; ++pi)
                    {
                        #pragma unroll
                        for (int r = 0; r < kGroupedMaxC; ++r)
                            if (r < rows)
                                acc[r] = device_fp32_contract::add(
                                    acc[r], smem.u.gu.st.part[(((gu_idx * 4u + static_cast<unsigned>(r)) * kHiP + static_cast<unsigned>(pi)) << 6u) + lane]);
                    }
                    if (k_parts > 1 && active_parts < k_parts)
                    {
                        #pragma unroll
                        for (int r = 0; r < kGroupedMaxC; ++r)
                            if (r < rows) acc[r] = device_fp32_contract::add(acc[r], 0.0f);
                    }
                    #pragma unroll
                    for (int r = 0; r < kGroupedMaxC; ++r)
                        if (r < rows)
                            smem.u.gu.st.part[(((gu_idx * 4u + static_cast<unsigned>(r)) * kHiP) << 6u) + lane] = acc[r];
                }
                __syncthreads();

                if (w_id < static_cast<unsigned>(rows))
                {
                    const float gv = smem.u.gu.st.part[(((0u * 4u + w_id) * kHiP) << 6u) + lane];
                    const float uv = smem.u.gu.st.part[(((1u * 4u + w_id) * kHiP) << 6u) + lane];
                    const unsigned half = lane >> 5u;
                    const unsigned l32 = lane & 31u;
                    const unsigned tile32 = tile64 * 2u + half;
                    if (static_cast<int>(tile32 * 32u + l32) < N)
                    {
                        const float sw = m1BranchlessSwiGLU(gv, uv);
                        const int ei = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->grouped_entry_idx[g_begin + w_id]));
                        const std::size_t slot = static_cast<std::size_t>(ei);
                        const std::size_t blk = slot * static_cast<std::size_t>(bpr_n) + static_cast<std::size_t>(tile32);
                        m1Quantize32ToSoA(
                            sw, l32,
                            soa.aq8 + slot * static_cast<std::size_t>(N) + static_cast<std::size_t>(tile32) * 32u,
                            soa.asc + blk, soa.asm_ + blk);
                    }
                }
            }
        }
    }

    // =========================================================================
    // Phase 2 Fast (Wave-Autonomous 64-Col Full-K):
    //   - 40 wave-independent claims/group on H=2560 (ZERO __syncthreads(), ZERO LDS partials!)
    //   - Full 20-block (10-partition) steady-state pipeline per wave (eliminates 6/6/4/4
    //     33% wave imbalance and 7-partial LDS reductions), exact rows==1 & rows==2 fast paths,
    //     complete general fallback for arbitrary (H, F, bpr, w_lay), and direct L2 row_fixed32
    //     (FixedPoint) OR direct NT PCIe stores (FP32Canonical).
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
        grpInvScalarKCache();
        const unsigned num_groups = __builtin_amdgcn_readfirstlane(smem.hdr.num_groups);
        if (num_groups == 0u) return;

        const unsigned tid = static_cast<unsigned>(freshTid());
        const unsigned lane = tid & 63u;
        const int H = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(hidden_columns));
        const int F = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(routed_columns));
        const int bpr = __builtin_amdgcn_readfirstlane(F >> 5);
        const int k_parts = __builtin_amdgcn_readfirstlane(
            min(bpr, MoEProjectionNumericalContract::ordered_k_partitions));
        const int bpp = __builtin_amdgcn_readfirstlane(k_parts > 0 ? ((bpr + k_parts - 1) / k_parts) : 1);
        const int active_parts = __builtin_amdgcn_readfirstlane(bpp > 0 ? min(k_parts, (bpr + bpp - 1) / bpp) : 0);
        const bool is_hot_shape = (bpr == 20 && k_parts == 16 && bpp == 2);
        const bool need_tail_zero = (k_parts > 1 && active_parts < k_parts);

        auto *gh = readfirstlaneMutPtr(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
        const auto *bank_experts = readfirstlanePtr(smem.hdr.experts_table);

        constexpr bool kDnIq3OrQ6Lds = (DownCB == 11u || DownCB == 12u || DownCB == 8u);
        constexpr bool kDnIq2Lds = (DownCB == 13u || DownCB == 14u || DownCB == 15u);
        if constexpr (DownCB == 8u)
        {
            const std::uint32_t gt = tid;
            smem.u.dn.lut.iq3[gt] =
                ((((gt & 0x03u) << 4u) - 0x20u) & 0xFFu) |
                (((((gt & 0x0Cu) << 2u) - 0x20u) & 0xFFu) << 8u) |
                (((((gt & 0x30u)      ) - 0x20u) & 0xFFu) << 16u) |
                (((((gt & 0xC0u) >> 2u) - 0x20u) & 0xFFu) << 24u);
        }
        else if constexpr (DownCB == 12u)
        {
            smem.u.dn.lut.iq3[tid] = readfirstlanePtr(iq_tables.iq3xxs)[tid];
        }
        else if constexpr (DownCB == 11u)
        {
            const auto *s = readfirstlanePtr(iq_tables.iq3s);
            smem.u.dn.lut.iq3[tid] = s[tid];
            smem.u.dn.lut.iq3[tid + 256u] = s[tid + 256u];
        }
        else if constexpr (DownCB == 13u)
        {
            const auto *s = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2s));
            #pragma unroll
            for (unsigned i = 0u; i < 4u; ++i) smem.u.dn.lut.iq2[i * 256u + tid] = s[i * 256u + tid];
        }
        else if constexpr (DownCB == 14u)
        {
            const auto *s = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xs));
            smem.u.dn.lut.iq2[tid] = s[tid];
            smem.u.dn.lut.iq2[tid + 256u] = s[tid + 256u];
        }
        else if constexpr (DownCB == 15u)
        {
            smem.u.dn.lut.iq2[tid] = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xxs))[tid];
        }
        if constexpr (kDnIq3OrQ6Lds || kDnIq2Lds)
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

        const GrpActBytePtr s_q8_base = toGrpActPtr(soa.aq8);
        const GrpActBytePtr s_sc_base = toGrpActPtr(soa.asc);
        const GrpActBytePtr s_sm_base = toGrpActPtr(soa.asm_);
        const std::uint32_t uH = static_cast<std::uint32_t>(H);
        const std::uint32_t bpr_u = static_cast<std::uint32_t>(bpr);
        const unsigned claims_per_group = __builtin_amdgcn_readfirstlane(static_cast<unsigned>((H + 63) >> 6));
        const unsigned total_claims = __builtin_amdgcn_readfirstlane(num_groups * claims_per_group);

        #pragma unroll 1
        while (true)
        {
            unsigned wi = 0u;
            if (lane == 0u) wi = atomicAdd(&gh->next_dn_tile, 1u);
            const unsigned claim_id = __builtin_amdgcn_readfirstlane(wi);
            if (claim_id >= total_claims) break;

            const unsigned g = __builtin_amdgcn_readfirstlane(grpDivClaims(claim_id, claims_per_group));
            const unsigned tile64 = __builtin_amdgcn_readfirstlane(claim_id - g * claims_per_group);
            const int eid = __builtin_amdgcn_readfirstlane(gh->group_expert[g]);
            const unsigned g_begin = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(gh->group_begin[g]));
            const std::uint8_t raw_cnt = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gh->group_cnt[g]));
            const int rows = __builtin_amdgcn_readfirstlane(static_cast<int>(raw_cnt & 0x7Fu));
            const bool is_split = ((raw_cnt & 0x80u) != 0u);

            const int col = static_cast<int>(tile64 * 64u + lane);
            const bool col_valid = (col < H);
            const std::uint32_t ucol = static_cast<std::uint32_t>(min(col, H - 1));
            const DeviceNativeQuantisedMatrixDesc wdesc = bank_experts[eid].down;
            const auto *wp = readfirstlanePtr(wdesc.payload);
            const auto *ws16 = readfirstlanePtr(static_cast<const std::uint16_t *>(wdesc.scales));
            const auto *wm16 = readfirstlanePtr(static_cast<const std::uint16_t *>(wdesc.mins));
            const std::uint8_t w_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(wdesc.metadata_layout));

            auto emitRows = [&]<int RMax, bool Exact>(const float (&acc)[RMax]) __attribute__((always_inline)) {
                if (!col_valid) return;
                #pragma unroll
                for (int r = 0; r < RMax; ++r)
                {
                    if (Exact || r < rows)
                    {
                        float a = acc[r];
                        if (need_tail_zero)
                            a = device_fp32_contract::add(a, 0.0f);
                        const int ei_out = __builtin_amdgcn_readfirstlane(
                            static_cast<int>(gh->grouped_entry_idx[g_begin + static_cast<unsigned>(r)]));
                        const float swt_out = __uint_as_float(
                            __builtin_amdgcn_readfirstlane(__float_as_uint(gh->weights[ei_out])));
                        const float out_v = rocm_native_quantised_weight_route_rn(swt_out, a);
                        if (__builtin_expect(use_wire_now != 0u, 1))
                        {
                            const std::int32_t q = moe_activation_packet_device::quantizePrefillFixed32(out_v);
                            const std::size_t srow = static_cast<std::size_t>(
                                __builtin_amdgcn_readfirstlane(gh->entry_row[ei_out]));
                            atomicAdd(row_fixed32 + srow * static_cast<std::size_t>(H) + static_cast<std::size_t>(col), q);
                        }
                        else
                        {
                            const int orig_slot = __builtin_amdgcn_readfirstlane(gh->original_slots[ei_out]);
                            if (orig_slot >= 0 && static_cast<unsigned>(orig_slot) < slot_cap)
                            {
                                __builtin_nontemporal_store(
                                    out_v, dst_base + static_cast<std::size_t>(orig_slot) * static_cast<std::size_t>(H) +
                                               static_cast<std::size_t>(col));
                            }
                        }
                    }
                }
            };

            const bool hot_sb_ok = is_hot_shape && (!kFastIsSBCodedCapable<DownCB> || w_lay == 0x80u);
            if (__builtin_expect(hot_sb_ok, 1))
            {
                auto runDnHot = [&]<int RMax, int Pipe, bool UseSlc, bool Exact>() __attribute__((always_inline)) {
                    std::uint32_t s_eidx_base[RMax];
                    #pragma unroll
                    for (int r = 0; r < RMax; ++r)
                    {
                        const unsigned idx_r = (r < rows) ? static_cast<unsigned>(r) : 0u;
                        const int ei = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->grouped_entry_idx[g_begin + idx_r]));
                        s_eidx_base[r] = static_cast<std::uint32_t>(ei) * bpr_u;
                    }
                    float acc[RMax]{};
                    v6ScalarKCoreHot<DownCB, RMax, Pipe, 2, (DownCB == 8u), UseSlc, false, false, Exact>(
                        wp,
                        reinterpret_cast<const std::uint8_t *>(ws16),
                        reinterpret_cast<const std::uint8_t *>(wm16),
                        ucol, uH, 0, 10, rows, s_eidx_base,
                        s_q8_base, s_sc_base, s_sm_base, dn_iq3_lds, dn_iq2_lds, dn_iq2_glb,
                        [&](int, const float (&pacc)[RMax]) __attribute__((always_inline)) {
                            #pragma unroll
                            for (int r = 0; r < RMax; ++r)
                                if (Exact || r < rows) acc[r] = device_fp32_contract::add(acc[r], pacc[r]);
                        });
                    emitRows.template operator()<RMax, Exact>(acc);
                };
                if (rows == 1)
                {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    runDnHot.template operator()<1, kGroupedR1Pipe<DownCB>, true, true>();
#else
                    runDnHot.template operator()<1, kGroupedR1Pipe<DownCB>, false, true>();
#endif
                }
                else if (rows == 2)
                {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    if constexpr (kGroupedSplitL2CB<DownCB>)
                    {
                        if (!is_split) runDnHot.template operator()<2, 2, true, true>();
                        else           runDnHot.template operator()<2, 2, false, true>();
                    }
                    else
                    {
                        runDnHot.template operator()<2, 2, true, true>();
                    }
#else
                    runDnHot.template operator()<2, 2, false, true>();
#endif
                }
                else
                {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    if constexpr (kGroupedSplitL2CB<DownCB>)
                    {
                        if (!is_split) runDnHot.template operator()<kGroupedMaxC, 2, true, false>();
                        else           runDnHot.template operator()<kGroupedMaxC, 2, false, false>();
                    }
                    else
                    {
                        runDnHot.template operator()<kGroupedMaxC, 2, true, false>();
                    }
#else
                    runDnHot.template operator()<kGroupedMaxC, 2, false, false>();
#endif
                }
            }
            else
            {
                std::uint32_t s_eidx_base[kGroupedMaxC];
                #pragma unroll
                for (int r = 0; r < kGroupedMaxC; ++r)
                {
                    const unsigned idx_r = (r < rows) ? static_cast<unsigned>(r) : 0u;
                    const int ei = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->grouped_entry_idx[g_begin + idx_r]));
                    s_eidx_base[r] = static_cast<std::uint32_t>(ei) * bpr_u;
                }
                float acc[kGroupedMaxC]{};
                v6ScalarKCoreGeneral<DownCB, (DownCB == 8u)>(
                    wp, ws16, wm16, w_lay, ucol, uH, 0, bpr, 0, bpp, rows, s_eidx_base,
                    s_q8_base, s_sc_base, s_sm_base, dn_iq3_lds, dn_iq2_lds, dn_iq2_glb,
                    [&](int, const float (&pacc)[kGroupedMaxC]) __attribute__((always_inline)) {
                        #pragma unroll
                        for (int r = 0; r < kGroupedMaxC; ++r)
                            if (r < rows)
                                acc[r] = (k_parts == 1) ? pacc[r] : device_fp32_contract::add(acc[r], pacc[r]);
                    });
                emitRows.template operator()<kGroupedMaxC, false>(acc);
            }
        }
    }

    // =========================================================================
    // Slow / Compat all-19-codebook path (Q2_K(10), IQ1_M(17), Compat(255), 256 thr!)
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
        const int N = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(routed_columns));
        const int K = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(hidden_columns));
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int bpr_n = __builtin_amdgcn_readfirstlane(N >> 5);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6); // 0,1 = Gate cols 0..127; 2,3 = Up cols 0..127
        const bool is_up = (wave >= 2);
        const int el = tid & 127;
        const unsigned claims_per_group = __builtin_amdgcn_readfirstlane(static_cast<unsigned>((N + 127) >> 7));
        const unsigned total_claims = __builtin_amdgcn_readfirstlane(num_groups * claims_per_group);
        auto *gh = readfirstlaneMutPtr(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
        const auto *bank_experts = readfirstlanePtr(smem.hdr.experts_table);
        rocm_q8_residual::NativeDecoder decoder(iq_tables);

        #pragma unroll 1
        while (true)
        {
            if (tid == 0) smem.hdr.work_item = atomicAdd(&gh->next_gu_tile, 1u);
            __syncthreads();
            const unsigned claim_id = __builtin_amdgcn_readfirstlane(smem.hdr.work_item);
            if (claim_id >= total_claims) break;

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

            const int col = static_cast<int>(ch) * 128 + el;
            const bool col_ok = (col < N);
            const DeviceNativeQuantisedMatrixDesc wdesc = is_up ? bank_experts[eid].up : bank_experts[eid].gate;
            const int k_parts = __builtin_amdgcn_readfirstlane(
                min(bpr, MoEProjectionNumericalContract::ordered_k_partitions));
            const int bpp = __builtin_amdgcn_readfirstlane(k_parts > 0 ? ((bpr + k_parts - 1) / k_parts) : 1);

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

            const int gu_half = is_up ? 1 : 0;
            smem.u.slow.sExch[gu_half][0][el] = a0;
            if (rows > 1) smem.u.slow.sExch[gu_half][1][el] = a1;
            if (rows > 2) smem.u.slow.sExch[gu_half][2][el] = a2;
            if (rows > 3) smem.u.slow.sExch[gu_half][3][el] = a3;
            __syncthreads();

            const unsigned sub = static_cast<unsigned>(tid >> 5); // 0..7
            const unsigned l32 = static_cast<unsigned>(tid & 31);
            const unsigned c32 = sub & 3u; // 4 x 32-col chunks across 128 cols
            const int r_beg = static_cast<int>(sub >> 2u); // 0 or 1
            const int nc = static_cast<int>(ch) * 4 + static_cast<int>(c32);
            if (nc * 32 + static_cast<int>(l32) < N)
            {
                #pragma unroll 1
                for (int r = r_beg; r < rows; r += 2)
                {
                    const int col128 = static_cast<int>(c32 * 32u + l32);
                    const float sw = m1BranchlessSwiGLU(smem.u.slow.sExch[0][r][col128], smem.u.slow.sExch[1][r][col128]);
                    const std::size_t slot = static_cast<std::size_t>(smem.u.slow.sEntryIdx[r]);
                    const std::size_t blk = slot * static_cast<std::size_t>(bpr_n) + static_cast<std::size_t>(nc);
                    m1Quantize32ToSoA(
                        sw, l32,
                        soa.aq8 + slot * static_cast<std::size_t>(N) + static_cast<std::size_t>(nc) * 32u,
                        soa.asc + blk, soa.asm_ + blk);
                }
            }
            __syncthreads();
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
        const int H = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(hidden_columns));
        const int F = __builtin_amdgcn_readfirstlane(LLAMINAR_GFOLLOWER_FIELD(routed_columns));
        const int bpr = __builtin_amdgcn_readfirstlane(F >> 5);
        const unsigned sub = static_cast<unsigned>(tid >> 5);
        const unsigned l32 = static_cast<unsigned>(tid & 31);
        const unsigned claims_per_group = __builtin_amdgcn_readfirstlane(static_cast<unsigned>((H + 255) >> 8));
        const unsigned total_claims = __builtin_amdgcn_readfirstlane(num_groups * claims_per_group);
        const bool dst_aligned =
            __builtin_amdgcn_readfirstlane((reinterpret_cast<std::uintptr_t>(dst_base) & 15u) == 0u) && ((H & 3) == 0);
        auto *gh = readfirstlaneMutPtr(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
        const auto *bank_experts = readfirstlanePtr(smem.hdr.experts_table);
        rocm_q8_residual::NativeDecoder decoder(iq_tables);

        #pragma unroll 1
        while (true)
        {
            if (tid == 0) smem.hdr.work_item = atomicAdd(&gh->next_dn_tile, 1u);
            __syncthreads();
            const unsigned claim_id = __builtin_amdgcn_readfirstlane(smem.hdr.work_item);
            if (claim_id >= total_claims) break;

            const unsigned g = __builtin_amdgcn_readfirstlane(claim_id / claims_per_group);
            const unsigned h_tile = __builtin_amdgcn_readfirstlane(claim_id - g * claims_per_group);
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

            const int first_sub = static_cast<int>(h_tile) * 256 + static_cast<int>(sub) * 32;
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
            __syncthreads();
        }
    }

    // =========================================================================
    // Main 1-kernel 256-thread V6 resident grouped follower body (M = 2..16)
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

        const bool can_early_p0b =
            !args.p2p.active() && (gridDim.x > 1u) && (args.dispatch_packet.grant != nullptr);
        std::uint32_t *early_sig_word = asGlobal(LLAMINAR_GFOLLOWER_FIELD(barrier_state) + 1u);

        // =====================================================================
        // Phase 0a (Block 0) || Early Phase 0b + row_fixed32 zero (CTAs 1..gdim-1)!
        // =====================================================================
        if (blockIdx.x == 0u)
        {
            const unsigned tid = threadIdx.x;
            const unsigned wave = tid >> 6u;
            const unsigned lane = tid & 63u;
            auto *p0 = &smem.u.p0;
            auto *gh = asGlobal(LLAMINAR_GFOLLOWER_FIELD(scratch_header));

            // Overlap Wave-0 PCIe acquire poll with Wave-1 trap-free bank + local_mask prefetch & Wave-2/3 hist clear!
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
                p0->dispatch_timeline = observed;
                p0->val_bad = 0u;
            }
            else if (wave == 1u)
            {
                const std::uint8_t *lmask = nullptr;
                std::uint32_t bank_e = 0u;
                if (lane == 0u)
                {
                    const bool ok = tryGroupedFollowerAcquireBankMetadata(
                        smem.hdr,
                        LLAMINAR_GFOLLOWER_FIELD(scratch_header),
                        reinterpret_cast<DeviceMoELayerRuntimeView *>(LLAMINAR_GFOLLOWER_FIELD(runtime)),
                        static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(experts)));
                    p0->bank_ok_flag = ok ? 1u : 0u;
                    if (ok)
                    {
                        lmask = smem.hdr.local_compute_mask;
                        bank_e = smem.hdr.expert_count;
                    }
                }
                lmask = readfirstlanePtr(lmask);
                bank_e = __builtin_amdgcn_readfirstlane(bank_e);
                if (lmask && bank_e <= kGroupedHistMaxE)
                {
                    for (unsigned e = lane; e < bank_e; e += 64u)
                        p0->local_mask[e] = globalWeight<std::uint8_t>(lmask + e);
                }
            }
            else if (tid >= 128u)
            {
                const unsigned e0 = tid - 128u;
                p0->u.hist.exp_cnt[e0] = 0u;
                p0->u.hist.exp_cnt[e0 + 128u] = 0u;
                p0->u.hist.exp_cnt[e0 + 256u] = 0u;
                p0->u.hist.exp_cnt[e0 + 384u] = 0u;
                if (e0 < 5u) p0->u.hist.bkt_uniq_cnt[e0] = 0u;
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
                    p0->desc_words[lane] = moe_activation_packet_device::loadPeerPublished(desc_src + lane);
                }
                else if (lane >= 16u && lane < 16u + row_cap)
                {
                    const unsigned r = lane - 16u;
                    p0->row_ids[r] = moe_activation_packet_device::loadPeerPublished(pkt.row_ids + r);
                }
                else if (lane >= 32u && lane < 32u + row_cap + 1u)
                {
                    const unsigned r = lane - 32u;
                    p0->entry_offsets[r] = moe_activation_packet_device::loadPeerPublished(pkt.entry_offsets + r);
                }
            }
            __syncthreads();

            constexpr unsigned kLiveRowsWord =
                offsetof(MoEOverlayActivationPayloadDescriptor, live_rows) / sizeof(std::uint64_t);
            constexpr unsigned kLiveEntriesWord =
                offsetof(MoEOverlayActivationPayloadDescriptor, live_entries) / sizeof(std::uint64_t);
            const std::uint64_t peek_lr64 = p0->desc_words[kLiveRowsWord];
            const std::uint64_t peek_le64 = p0->desc_words[kLiveEntriesWord];
            const unsigned peek_lr = (peek_lr64 <= static_cast<std::uint64_t>(row_cap))
                ? static_cast<unsigned>(peek_lr64) : (row_cap + 1u);
            const unsigned peek_le = (peek_le64 <= static_cast<std::uint64_t>(entry_cap))
                ? static_cast<unsigned>(peek_le64) : (entry_cap + 1u);

            if (can_early_p0b)
            {
                const bool peek_ok = (peek_lr > 0u && peek_lr <= row_cap && peek_le > 0u && peek_le <= entry_cap);
                if (peek_ok)
                {
                    if (tid < peek_lr) gh->row_ids[tid] = p0->row_ids[tid];
                    __syncthreads();
                }
                if (tid == 0u)
                {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#else
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
                    __hip_atomic_store(early_sig_word, peek_ok ? ((peek_lr << 1u) | 1u) : 2u,
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            if (peek_lr > 0u && peek_lr <= row_cap && peek_le > 0u && peek_le <= entry_cap)
            {
                // 4-wave coalesced uint4 PCIe metadata burst (with unaligned scalar safety fallback).
                const unsigned n_u4 = peek_le >> 2u;
                const unsigned tail_start = n_u4 << 2u;
                const bool u4_ok =
                    (((reinterpret_cast<std::uintptr_t>(pkt.expert_ids) |
                       reinterpret_cast<std::uintptr_t>(pkt.route_weights) |
                       reinterpret_cast<std::uintptr_t>(pkt.original_route_slots) |
                       reinterpret_cast<std::uintptr_t>(pkt.compact_route_slots)) & 15u) == 0u);
                if (__builtin_expect(u4_ok, 1))
                {
                    if (wave == 0u)
                    {
                        if (lane < n_u4)
                            reinterpret_cast<uint4 *>(p0->expert_ids)[lane] =
                                moe_activation_packet_device::loadPeerPublishedUint4(
                                    reinterpret_cast<const uint4 *>(pkt.expert_ids) + lane);
                        else if (lane >= 60u && tail_start + (lane - 60u) < peek_le)
                            p0->expert_ids[tail_start + (lane - 60u)] =
                                moe_activation_packet_device::loadPeerPublished(pkt.expert_ids + tail_start + (lane - 60u));
                    }
                    else if (wave == 1u)
                    {
                        if (lane < n_u4)
                            reinterpret_cast<uint4 *>(p0->route_weights)[lane] =
                                moe_activation_packet_device::loadPeerPublishedUint4(
                                    reinterpret_cast<const uint4 *>(pkt.route_weights) + lane);
                        else if (lane >= 60u && tail_start + (lane - 60u) < peek_le)
                            p0->route_weights[tail_start + (lane - 60u)] =
                                moe_activation_packet_device::loadPeerPublished(pkt.route_weights + tail_start + (lane - 60u));
                    }
                    else if (wave == 2u)
                    {
                        if (lane < n_u4)
                            reinterpret_cast<uint4 *>(p0->original_slots)[lane] =
                                moe_activation_packet_device::loadPeerPublishedUint4(
                                    reinterpret_cast<const uint4 *>(pkt.original_route_slots) + lane);
                        else if (lane >= 60u && tail_start + (lane - 60u) < peek_le)
                            p0->original_slots[tail_start + (lane - 60u)] =
                                moe_activation_packet_device::loadPeerPublished(pkt.original_route_slots + tail_start + (lane - 60u));
                    }
                    else
                    {
                        if (lane < n_u4)
                            reinterpret_cast<uint4 *>(p0->compact_slots)[lane] =
                                moe_activation_packet_device::loadPeerPublishedUint4(
                                    reinterpret_cast<const uint4 *>(pkt.compact_route_slots) + lane);
                        else if (lane >= 60u && tail_start + (lane - 60u) < peek_le)
                            p0->compact_slots[tail_start + (lane - 60u)] =
                                moe_activation_packet_device::loadPeerPublished(pkt.compact_route_slots + tail_start + (lane - 60u));
                    }
                }
                else
                {
                    if (wave == 0u)
                        for (unsigned idx = lane; idx < peek_le; idx += 64u)
                            p0->expert_ids[idx] = moe_activation_packet_device::loadPeerPublished(pkt.expert_ids + idx);
                    else if (wave == 1u)
                        for (unsigned idx = lane; idx < peek_le; idx += 64u)
                            p0->route_weights[idx] = moe_activation_packet_device::loadPeerPublished(pkt.route_weights + idx);
                    else if (wave == 2u)
                        for (unsigned idx = lane; idx < peek_le; idx += 64u)
                            p0->original_slots[idx] = moe_activation_packet_device::loadPeerPublished(pkt.original_route_slots + idx);
                    else
                        for (unsigned idx = lane; idx < peek_le; idx += 64u)
                            p0->compact_slots[idx] = moe_activation_packet_device::loadPeerPublished(pkt.compact_route_slots + idx);
                }
                __syncthreads();

                // 256-thread parallel validation + coalesced gh->row_ids/entry_offsets/entry_row/weights/slots writes!
                const unsigned top_k = static_cast<unsigned>(pkt.top_k);
                const unsigned phys_rows = static_cast<unsigned>(args.dispatch_packet.physical_rows);
                unsigned local_bad = 0u;
                if (tid < peek_lr)
                {
                    const int rid = p0->row_ids[tid];
                    const int beg = p0->entry_offsets[tid];
                    const int end = p0->entry_offsets[tid + 1u];
                    if (rid < 0 || static_cast<unsigned>(rid) >= phys_rows ||
                        (tid > 0u && rid <= p0->row_ids[tid - 1u]) ||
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
                if (tid < peek_le)
                {
                    unsigned lo = 0u, hi = peek_lr - 1u;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s)
                    {
                        const unsigned mid = (lo + hi) >> 1u;
                        if (static_cast<unsigned>(p0->entry_offsets[mid + 1u]) <= tid) lo = mid + 1u;
                        else hi = mid;
                    }
                    const unsigned r = lo;
                    const int rid = p0->row_ids[r];
                    const int beg = p0->entry_offsets[r];
                    const int os = p0->original_slots[tid];
                    const int cs = p0->compact_slots[tid];
                    const float rw = p0->route_weights[tid];
                    const int row_base = rid * static_cast<int>(top_k);
                    if (p0->expert_ids[tid] < 0 || !isfinite(rw) ||
                        os < row_base || os >= row_base + static_cast<int>(top_k) ||
                        (static_cast<int>(tid) > beg && os <= p0->original_slots[tid - 1u]) ||
                        cs != static_cast<int>(r * top_k) + (static_cast<int>(tid) - beg))
                        local_bad = 1u;
                    gh->entry_row[tid] = static_cast<std::int32_t>(r);
                    gh->weights[tid] = rw;
                    gh->original_slots[tid] = os;
                    // Fuse LDS-cached local_mask + histogram directly into the validation pass!
                    if (__builtin_expect(p0->bank_ok_flag != 0u, 1))
                    {
                        const unsigned be_v = smem.hdr.expert_count;
                        if (__builtin_expect(be_v <= kGroupedHistMaxE, 1))
                        {
                            const int eid_v = p0->expert_ids[tid];
                            const bool loc_v = (eid_v >= 0 && static_cast<unsigned>(eid_v) < be_v &&
                                                p0->local_mask[eid_v] != 0u);
                            p0->is_local_flag[tid] = loc_v ? 1u : 0u;
                            gh->experts[tid] = loc_v ? eid_v : -1;
                            if (loc_v)
                                p0->entry_rank[tid] = static_cast<std::uint8_t>(atomicAdd(&p0->u.hist.exp_cnt[eid_v], 1u));
                        }
                    }
                }
                if (local_bad) atomicOr(&p0->val_bad, 1u);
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
                        std::uint64_t dispatch_timeline = p0->dispatch_timeline;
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
                                desc_tmp[w] = p0->desc_words[w];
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
                                     ? (desc.live_entries == 0u && p0->entry_offsets[0] == 0)
                                     : (desc.live_entries > 0u && p0->val_bad == 0u));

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
                                launch.grant->single_row_id = (desc.live_rows == 1u) ? p0->row_ids[0] : -1;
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
                p0->valid_active_flag = valid_active ? 1u : 0u;
                p0->valid_empty_flag = valid_empty ? 1u : 0u;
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
                    if (__builtin_expect(p0->bank_ok_flag == 0u, 0))
                        __builtin_trap();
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
                }
            }
            else if (wave >= 1u && p0->bank_ok_flag != 0u &&
                     peek_lr > 0u && peek_lr <= row_cap && peek_le > 0u && peek_le <= entry_cap)
            {
                const unsigned be_b = smem.hdr.expert_count;
                if (__builtin_expect(be_b <= kGroupedHistMaxE, 1))
                {
                    const unsigned req_mc = (args.max_group_c > 0u) ? args.max_group_c : 4u;
                    const unsigned mc_b = max(1u, min(static_cast<unsigned>(kGroupedMaxC), req_mc));
                    const unsigned b_tid = tid - 64u;
                    for (unsigned e = b_tid; e < be_b; e += 192u)
                    {
                        const unsigned cnt = p0->u.hist.exp_cnt[e];
                        if (cnt == 0u) continue;
                        const unsigned n_chunks = grpCeilDivSmall(cnt, mc_b);
                        const unsigned bkt = (n_chunks > 1u) ? 0u : ((cnt == 4u) ? 1u : ((cnt == 3u) ? 2u : ((cnt == 2u) ? 3u : 4u)));
                        const unsigned slot = atomicAdd(&p0->u.hist.bkt_uniq_cnt[bkt], 1u);
                        p0->u.hist.bkt_eids[bkt][slot] = static_cast<std::uint16_t>(e);
                    }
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
                const bool valid_active_p0 = (p0->valid_active_flag != 0u);
                const bool valid_empty_p0 = (p0->valid_empty_flag != 0u);
                const bool aborted_p0 = (!valid_active_p0) && (!valid_empty_p0);

                p2pBlock0Phase0aExchange<static_cast<unsigned>(kMaxMappedFollowerSmallGroupedRows), 256u>(
                    args.p2p, args.dispatch_packet.control, gh, phys_p0,
                    valid_active_p0 ? smem.hdr.live_rows : 0u,
                    p0->row_ids, p0->entry_offsets,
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
                const unsigned bank_experts = smem.hdr.expert_count;
                const std::uint8_t *local_mask = smem.hdr.local_compute_mask;
                const bool obs_hist = (LLAMINAR_GFOLLOWER_FIELD(observe_histogram) != 0u);
                std::uint64_t *h_sel = smem.hdr.hist_sel;
                std::uint64_t *h_loc = smem.hdr.hist_loc;
                const unsigned req_max_c = (args.max_group_c > 0u) ? args.max_group_c : 4u;
                const unsigned max_c = max(1u, min(static_cast<unsigned>(kGroupedMaxC), req_max_c));

                if (__builtin_expect(bank_experts <= kGroupedHistMaxE, 1))
                {
                    // exp_cnt & bkt_eids were already built in parallel with validation + tid==0 grant check!

                    if (wave == 0u)
                    {
                        const unsigned c0 = p0->u.hist.bkt_uniq_cnt[0], c1 = p0->u.hist.bkt_uniq_cnt[1];
                        const unsigned c2 = p0->u.hist.bkt_uniq_cnt[2], c3 = p0->u.hist.bkt_uniq_cnt[3];
                        const unsigned c4 = p0->u.hist.bkt_uniq_cnt[4];
                        const unsigned o1 = c0, o2 = o1 + c1, o3 = o2 + c2, o4 = o3 + c3, total_u = o4 + c4;
                        if (__builtin_expect(total_u <= 64u, 1))
                        {
                            unsigned e = 0u, cnt = 0u, n_ch = 0u;
                            if (lane < total_u)
                            {
                                const unsigned bkt = (lane < o1) ? 0u : ((lane < o2) ? 1u : ((lane < o3) ? 2u : ((lane < o4) ? 3u : 4u)));
                                const unsigned off = (bkt == 0u) ? 0u : ((bkt == 1u) ? o1 : ((bkt == 2u) ? o2 : ((bkt == 3u) ? o3 : o4)));
                                e = p0->u.hist.bkt_eids[bkt][lane - off];
                                cnt = p0->u.hist.exp_cnt[e];
                                n_ch = grpCeilDivSmall(cnt, max_c);
                            }
                            unsigned p_pos = cnt, p_grp = n_ch;
                            #pragma unroll
                            for (unsigned d = 1u; d < 64u; d <<= 1u)
                            {
                                const unsigned up_pos = __shfl_up(p_pos, d, 64);
                                const unsigned up_grp = __shfl_up(p_grp, d, 64);
                                if (lane >= d) { p_pos += up_pos; p_grp += up_grp; }
                            }
                            if (lane < total_u)
                            {
                                unsigned pos0 = p_pos - cnt, grp0 = p_grp - n_ch;
                                p0->u.hist.exp_out_pos[e] = static_cast<std::uint16_t>(pos0);
                                const unsigned base = grpDivSmall(cnt, n_ch);
                                const unsigned rem = cnt - base * n_ch;
                                const std::uint8_t sflag = (n_ch > 1u) ? 0x80u : 0x00u;
                                #pragma unroll 1
                                for (unsigned ch = 0u; ch < n_ch; ++ch)
                                {
                                    const unsigned c_here = base + (ch < rem ? 1u : 0u);
                                    gh->group_expert[grp0 + ch] = static_cast<std::int32_t>(e);
                                    gh->group_begin[grp0 + ch] = static_cast<std::uint16_t>(pos0);
                                    gh->group_cnt[grp0 + ch] = static_cast<std::uint8_t>(c_here | sflag);
                                    pos0 += c_here;
                                }
                            }
                            if (lane == 63u)
                            {
                                gh->local_live_count = p_pos;
                                gh->num_groups = p_grp;
                                gh->next_gu_tile = 0u;
                                gh->next_dn_tile = 0u;
                            }
                        }
                        else if (lane == 0u)
                        {
                            // Exact fallback for > 64 distinct active local experts in one M=16 batch.
                            unsigned num_groups = 0u;
                            unsigned pos = 0u;
                            #pragma unroll
                            for (unsigned bkt = 0u; bkt < 5u; ++bkt)
                            {
                                const unsigned nu = p0->u.hist.bkt_uniq_cnt[bkt];
                                #pragma unroll 1
                                for (unsigned u = 0u; u < nu; ++u)
                                {
                                    const unsigned e = p0->u.hist.bkt_eids[bkt][u];
                                    const unsigned cnt = p0->u.hist.exp_cnt[e];
                                    p0->u.hist.exp_out_pos[e] = static_cast<std::uint16_t>(pos);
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
                    }
                    __syncthreads();

                    if (tid < le && p0->is_local_flag[tid] != 0u)
                    {
                        const unsigned e = static_cast<unsigned>(p0->expert_ids[tid]);
                        const unsigned dst_pos = static_cast<unsigned>(p0->u.hist.exp_out_pos[e]) +
                                                 static_cast<unsigned>(p0->entry_rank[tid]);
                        gh->grouped_entry_idx[dst_pos] = static_cast<std::uint16_t>(tid);
                        if (obs_hist)
                        {
                            if (h_sel)
                                __hip_atomic_fetch_add(
                                    asGlobal(reinterpret_cast<unsigned long long *>(h_sel + e)),
                                    1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                            if (h_loc)
                                __hip_atomic_fetch_add(
                                    asGlobal(reinterpret_cast<unsigned long long *>(h_loc + e)),
                                    1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                    __syncthreads();
                }
                else
                {
                    // Arbitrary expert count (> 512) fallback with identical balanced max_c <= 4 chunking!
                    if (tid < le)
                    {
                        const int eid = p0->expert_ids[tid];
                        const bool loc = (eid >= 0 && static_cast<unsigned>(eid) < bank_experts &&
                                          globalWeight<std::uint8_t>(local_mask + eid) != 0u);
                        p0->is_local_flag[tid] = loc ? 1u : 0u;
                        gh->experts[tid] = loc ? eid : -1;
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
                            if (p0->is_local_flag[i] == 0u) continue;
                            const int eid = p0->expert_ids[i];
                            unsigned match = num_uniq;
                            #pragma unroll 1
                            for (unsigned u = 0u; u < num_uniq; ++u)
                            {
                                if (p0->u.fallback.uniq_eid[u] == eid) { match = u; break; }
                            }
                            p0->u.fallback.next_in_grp[i] = 0xFFFFu;
                            if (match < num_uniq)
                            {
                                const unsigned prev_tail = p0->u.fallback.uniq_tail[match];
                                p0->u.fallback.next_in_grp[prev_tail] = static_cast<std::uint16_t>(i);
                                p0->u.fallback.uniq_tail[match] = static_cast<std::uint16_t>(i);
                                p0->u.fallback.uniq_cnt[match] += 1u;
                            }
                            else
                            {
                                p0->u.fallback.uniq_eid[num_uniq] = eid;
                                p0->u.fallback.uniq_cnt[num_uniq] = 1u;
                                p0->u.fallback.uniq_head[num_uniq] = static_cast<std::uint16_t>(i);
                                p0->u.fallback.uniq_tail[num_uniq] = static_cast<std::uint16_t>(i);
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
                                const unsigned cnt = p0->u.fallback.uniq_cnt[u];
                                const unsigned n_chunks = grpCeilDivSmall(cnt, max_c);
                                const unsigned ubkt = (n_chunks > 1u) ? 0u : ((cnt == 4u) ? 1u : ((cnt == 3u) ? 2u : ((cnt == 2u) ? 3u : 4u)));
                                if (ubkt != bkt) continue;
                                const int eid = p0->u.fallback.uniq_eid[u];
                                const unsigned base = grpDivSmall(cnt, n_chunks);
                                const unsigned rem = cnt - base * n_chunks;
                                const std::uint8_t split_flag = (n_chunks > 1u) ? 0x80u : 0x00u;
                                unsigned cur = p0->u.fallback.uniq_head[u];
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
                                        cur = p0->u.fallback.next_in_grp[cur];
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

            // Reset lightweight sub-grid P0b/P2b agent sync counters once before Barrier 0.
            if (tid == 0u)
            {
                gh->p0b_push_done = 0u;
                gh->p0b_peer_ready = 0u;
                gh->p2b_push_done = 0u;
                gh->p2b_mask_ready = 0u;
                gh->p2b_fold_done = 0u;
            }
        }

        else if (can_early_p0b)
        {
            const unsigned H_e = static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(hidden_columns));
            const unsigned F_e = static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(routed_columns));
            const unsigned phys_e = static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(physical_rows));
            const unsigned topk_e = static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(top_k));
            const unsigned tid_e = threadIdx.x;
            const unsigned bid_e = blockIdx.x;
            const unsigned workers = gridDim.x - 1u;
            const unsigned w_idx = bid_e - 1u;
            const auto role_e = args.dispatch_packet.grant->graph_role;
            const bool use_fp_e = moeOverlayUsesFixedPointReturnWire(
                args.return_packet.prefill_wire_policy, role_e, args.return_packet.physical_rows);
            auto *rf32 = LLAMINAR_GFOLLOWER_FIELD(scratch_row_fixed32);
            if (use_fp_e && rf32 != nullptr)
            {
                if ((H_e & 3u) == 0u)
                {
                    const unsigned total_u4 = (phys_e * H_e) >> 2u;
                    auto *z4 = reinterpret_cast<uint4 *>(rf32);
                    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                    for (unsigned i = w_idx * 256u + tid_e; i < total_u4; i += workers * 256u)
                        z4[i] = zero4;
                }
                else
                {
                    const unsigned total_i = phys_e * H_e;
                    for (unsigned i = w_idx * 256u + tid_e; i < total_i; i += workers * 256u)
                        rf32[i] = 0;
                }
            }
            const unsigned p0b_workers = min(phys_e, workers);
            if (w_idx < p0b_workers)
            {
                std::uint32_t sig = 0u;
                if (tid_e == 0u)
                {
                    while ((sig = __hip_atomic_load(early_sig_word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) == 0u)
                        __builtin_amdgcn_s_sleep(1u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    asm volatile("buffer_wbinvl1_vol" ::: "memory");
#endif
                    smem.hdr.work_item = sig;
                }
                __syncthreads();
                sig = smem.hdr.work_item;
                const unsigned early_lr = (sig & 1u) ? (sig >> 1u) : 0u;
                const float *pkt_h = args.dispatch_packet.packet.hidden_rows_fp32;
                if (early_lr > 0u && pkt_h != nullptr)
                {
                    const GroupedSoAViews soa_e = makeGroupedSoAViews(
                        LLAMINAR_GFOLLOWER_FIELD(scratch_hidden_q8),
                        LLAMINAR_GFOLLOWER_FIELD(scratch_gate_partials),
                        phys_e, topk_e, H_e, F_e);
                    const auto *gh_e = LLAMINAR_GFOLLOWER_FIELD(scratch_header);
                    const bool shared_e =
                        (args.dispatch_packet.hidden_payload_layout ==
                         MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows);
                    const bool use_q8_e = moeOverlayUsesExactQ8DispatchWire(
                        args.dispatch_packet.prefill_wire_policy, role_e, args.dispatch_packet.physical_rows);
                    const bool exact_q8_ok = use_q8_e && ((H_e & 31u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(pkt_h) & 15u) == 0u);
                    const unsigned blocks_e = H_e >> 5u;
                    if (exact_q8_ok)
                    {
                        for (unsigned r = w_idx; r < early_lr; r += p0b_workers)
                        {
                            const int rid_i = globalWeight<std::int32_t>(&gh_e->row_ids[r]);
                            if (shared_e && (rid_i < 0 || static_cast<unsigned>(rid_i) >= phys_e)) continue;
                            const std::size_t src_row_idx = shared_e ? static_cast<std::size_t>(rid_i) : static_cast<std::size_t>(r);
                            p2pCoalescedExactQ8DirectRow<256u>(
                                pkt_h + src_row_idx * H_e,
                                soa_e.hq8 + std::size_t(r) * H_e,
                                soa_e.hsc + std::size_t(r) * blocks_e,
                                soa_e.hsm + std::size_t(r) * blocks_e,
                                smem.u.p0b.q8_stage, H_e);
                        }
                    }
                    else
                    {
                        const unsigned sub = tid_e >> 5u;
                        const unsigned l32 = tid_e & 31u;
                        const unsigned chunk_blocks = (blocks_e + 7u) >> 3u;
                        const unsigned total_cb = early_lr * chunk_blocks;
                        const bool aligned_f = ((reinterpret_cast<std::uintptr_t>(pkt_h) & 15u) == 0u) && ((H_e & 3u) == 0u);
                        for (unsigned cb = w_idx; cb < total_cb; cb += p0b_workers)
                        {
                            const unsigned r = cb / chunk_blocks;
                            const unsigned c = cb - r * chunk_blocks;
                            const unsigned b0 = c * 8u;
                            const unsigned nb = min(8u, blocks_e - b0);
                            const int rid_i = globalWeight<std::int32_t>(&gh_e->row_ids[r]);
                            if (shared_e && (rid_i < 0 || static_cast<unsigned>(rid_i) >= phys_e)) continue;
                            const std::size_t src_row_idx = shared_e ? static_cast<std::size_t>(rid_i) : static_cast<std::size_t>(r);
                            const float *src_row = pkt_h + src_row_idx * H_e;
                            if (aligned_f)
                            {
                                const unsigned n_f4 = (nb * 32u) >> 2u;
                                if (tid_e < n_f4)
                                    reinterpret_cast<uint4 *>(smem.u.p0b.fbuf)[tid_e] =
                                        moe_activation_packet_device::loadPeerPublishedUint4(
                                            reinterpret_cast<const uint4 *>(src_row + b0 * 32u) + tid_e);
                                __syncthreads();
                                if (sub < nb)
                                {
                                    const unsigned gb = b0 + sub;
                                    const std::size_t alin = std::size_t(r) * blocks_e + gb;
                                    m1Quantize32ToSoA(smem.u.p0b.fbuf[sub][l32], l32, soa_e.hq8 + alin * 32u, soa_e.hsc + alin, soa_e.hsm + alin);
                                }
                                if (cb + p0b_workers < total_cb) __syncthreads();
                            }
                            else if (sub < nb)
                            {
                                const unsigned gb = b0 + sub;
                                const std::size_t alin = std::size_t(r) * blocks_e + gb;
                                m1Quantize32ToSoA(
                                    moe_activation_packet_device::loadPeerPublished(src_row + gb * 32u + l32),
                                    l32, soa_e.hq8 + alin * 32u, soa_e.hsc + alin, soa_e.hsm + alin);
                            }
                        }
                    }
                }
            }
        }

        // Barrier 0: Block 0 published header + balanced expert groups AND CTAs 1..gdim-1 finished P0b + row_fixed32 zero!
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<0>();
        if (can_early_p0b && blockIdx.x == 0u && threadIdx.x == 0u)
            __hip_atomic_store(early_sig_word, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);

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

        // =====================================================================
        // Phase 0b (P2P / gridDim==1 fallback only; non-P2P already completed in parallel with Phase 0a!)
        // =====================================================================
        if (!can_early_p0b)
        {
            const GroupedSoAViews soa = makeGroupedSoAViews(
                LLAMINAR_GFOLLOWER_FIELD(scratch_hidden_q8),
                LLAMINAR_GFOLLOWER_FIELD(scratch_gate_partials),
                phys_rows, top_k, H, F);
            auto *row_fixed32 = LLAMINAR_GFOLLOWER_FIELD(scratch_row_fixed32);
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

            // Zero active rows of L2-resident row_fixed32 across ALL CTAs (256 thr/CTA!).
            if (((use_wire & 2u) != 0u) && lr > 0u)
            {
                const unsigned total_u4 = (lr * H) >> 2u;
                auto *z4 = reinterpret_cast<uint4 *>(row_fixed32);
                const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                for (unsigned i = bid * 256u + tid; i < total_u4; i += gdim * 256u)
                    z4[i] = zero4;
            }

            if ((smem.hdr.p2p_active_flags & kP2PActiveP0b) != 0u)
            {
                const unsigned K = args.p2p.peer_count;
                const unsigned my_peer = args.p2p.my_peer_id;
                const unsigned union_cnt = smem.hdr.p2p_union_count;
                auto *gh_mut = LLAMINAR_GFOLLOWER_FIELD(scratch_header);
                const unsigned push_total =
                    (union_cnt > my_peer) ? ((union_cnt - 1u - my_peer) / K + 1u) : 0u;
                const unsigned push_ctas = min(push_total, gdim);

                if (bid < push_ctas)
                {
                    #pragma unroll 1
                    for (unsigned u = my_peer + bid * K; u < union_cnt; u += gdim * K)
                    {
                        const unsigned rid = static_cast<unsigned>(gh->p2p_union_rows[u]);
                        const unsigned other_peers =
                            static_cast<unsigned>(gh->p2p_rid_peer_mask[rid]) & ~(1u << my_peer);
                        const int my_local_row = static_cast<int>(gh->p2p_rid_to_local_row[rid]);
                        const float *src_row = pkt_hidden + std::size_t(rid) * H;
                        p2pExactQ8PushRow<256u>(
                            args.p2p, other_peers, my_local_row, rid, src_row,
                            soa.hq8, soa.hsc, soa.hsm, smem.u.p0b.q8_stage, H);
                    }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#else
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
                    __syncthreads();
                    if (tid == 0u)
                        __hip_atomic_fetch_add(
                            asGlobal(&gh_mut->p0b_push_done), 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }

                // Only Block 0 waits on the <= 4 pushing CTAs and executes the cross-GPU P2P sync!
                // Eliminates 2 full-grid barriers across all 162..216 CTAs.
                if (bid == 0u)
                {
                    if (tid == 0u && push_ctas > 0u)
                    {
                        while (__hip_atomic_load(
                                   asGlobal(&gh_mut->p0b_push_done), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < push_ctas)
                            __builtin_amdgcn_s_sleep(1u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        asm volatile("buffer_wbinvl1_vol" ::: "memory");
#endif
                    }
                    __syncthreads();
                    p2pBlock0SyncPeers<0u>(args.p2p, args.dispatch_packet.control);
                    if (tid == 0u)
                        __hip_atomic_store(
                            asGlobal(&gh_mut->p0b_peer_ready), 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }

                // Only the <= lr (<= 16) consuming CTAs wait on p0b_peer_ready; idle CTAs skip straight to Barrier 1!
                if (bid < lr)
                {
                    if (bid != 0u)
                    {
                        if (tid == 0u)
                        {
                            while (__hip_atomic_load(
                                       asGlobal(&gh_mut->p0b_peer_ready), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u)
                                __builtin_amdgcn_s_sleep(1u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            asm volatile("buffer_wbinvl1_vol" ::: "memory");
#endif
                        }
                        __syncthreads();
                    }
                    std::uint8_t *own_slab = args.p2p.peer_slabs[my_peer];
                    #pragma unroll 1
                    for (unsigned r = bid; r < lr; r += gdim)
                    {
                        const unsigned rid = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->row_ids[r]));
                        if (gh->p2p_rid_reader[rid] == static_cast<std::int8_t>(my_peer))
                            continue;
                        p2pExactQ8ConsumeRow<256u>(
                            own_slab, rid,
                            soa.hq8 + std::size_t(r) * H,
                            soa.hsc + std::size_t(r) * blocks,
                            soa.hsm + std::size_t(r) * blocks,
                            smem.u.p0b.q8_stage, H);
                    }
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
                        p2pCoalescedExactQ8DirectRow<256u>(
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
                    const unsigned ctas_per_row = (blocks + 7u) >> 3u;
                    const unsigned total_cb = lr * ctas_per_row;
                    const bool f4_ok = ((reinterpret_cast<std::uintptr_t>(pkt_hidden) & 15u) == 0u) && ((H & 3u) == 0u);
                    for (unsigned cb = bid; cb < total_cb; cb += gdim)
                    {
                        const unsigned r = grpDivClaims(cb, ctas_per_row);
                        const unsigned b0 = (cb - r * ctas_per_row) * 8u;
                        const unsigned nb = min(8u, blocks - b0);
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
            // Barrier 1: All live_rows SoA hidden Q8 + zeroed row_fixed32 visible in L2.
            FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<1>();
        }

        // =====================================================================
        // Phase 1: V9b 32-Col x 4-K-Quarter (or V6 64-Col) Gate+Up + Branchless SwiGLU -> SoA Q8
        // =====================================================================
        {
            const GroupedSoAViews soa = makeGroupedSoAViews(
                LLAMINAR_GFOLLOWER_FIELD(scratch_hidden_q8),
                LLAMINAR_GFOLLOWER_FIELD(scratch_gate_partials),
                phys_rows, top_k, H, F);
            if constexpr (kGroupedFastCB<GateCB> && kGroupedFastCB<UpCB>)
                runGroupedPhase1Fast<GateCB, DownCB, UpCB>(args, smem, soa, iq_tables);
            else
                runGroupedPhase1Slow<GateCB, DownCB, UpCB>(args, smem, soa, iq_tables);
        }

        // Barrier 2: All local_live_count SoA SwiGLU activations visible in L2.
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<2>();

        // =====================================================================
        // Phase 2: V9b 64-Col x 4-K-Quarter Scalar-K$ Down -> Direct L2 row_fixed32 OR Direct Mapped FP32
        // =====================================================================
        {
            const GroupedSoAViews soa = makeGroupedSoAViews(
                LLAMINAR_GFOLLOWER_FIELD(scratch_hidden_q8),
                LLAMINAR_GFOLLOWER_FIELD(scratch_gate_partials),
                phys_rows, top_k, H, F);
            auto *row_fixed32 = LLAMINAR_GFOLLOWER_FIELD(scratch_row_fixed32);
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
                            for (unsigned c = threadIdx.x; c < H; c += 256u)
                                __builtin_nontemporal_store(0.0f, dst + c);
                        }
                    }
                }
            }
        }

        // Barrier 3: Drain all Down accumulations / direct FP32 stores.
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<3>();

        // Early-exit all excess CTAs (92%+ of grid!) right after Barrier 3:
        // Only <= max(1, min(live_rows, gridDim.x)) CTAs (<= 16) participate in Phase 2b & Phase 3,
        // eliminating ALL 3 full-grid barriers in Phase 2b (9 -> 4 full-grid barriers/layer)!
        const unsigned p2b_lr = smem.hdr.live_rows;
        const unsigned p2b_active_ctas = max(1u, min(p2b_lr, gridDim.x));
        if (blockIdx.x >= p2b_active_ctas)
            return;

        auto *row_fixed32 = LLAMINAR_GFOLLOWER_FIELD(scratch_row_fixed32);

        // =====================================================================
        // Phase 2b (FixedPoint32Adaptive16): In-Switch P2P Pre-Fold OR 1-Pass Coalesced PCIe Pack!
        // =====================================================================
        if ((smem.hdr.p2p_active_flags & kP2PActiveP2b) != 0u)
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned lr = p2b_lr;
            const unsigned my_peer = args.p2p.my_peer_id;
            auto *gh = LLAMINAR_GFOLLOWER_FIELD(scratch_header);
            auto *mapped_out = asGlobal(args.return_packet.returned.canonical_route_contributions_fp32);
            auto *wide_flags = asGlobal(args.return_packet.returned.row_wide_flags);

            #pragma unroll 1
            for (unsigned row = bid; row < lr; row += p2b_active_ctas)
            {
                const unsigned rid = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->row_ids[row]));
                const int owner = static_cast<int>(gh->p2p_rid_owner[rid]);
                if (owner < 0 || static_cast<unsigned>(owner) == my_peer)
                    continue;
                p2pPushNonOwnerReturnRow<256u>(
                    args.p2p, static_cast<unsigned>(owner), rid, row,
                    row_fixed32 + std::size_t(row) * H,
                    gh->p2p_my_pushed_wide_mask, wide_flags,
                    nullptr, smem.u.p2b.wi, H);
            }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#else
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
            __syncthreads();
            if (tid == 0u)
                __hip_atomic_fetch_add(
                    asGlobal(&gh->p2b_push_done), 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);

            if (bid == 0u)
            {
                if (tid == 0u)
                {
                    while (__hip_atomic_load(
                               asGlobal(&gh->p2b_push_done), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < p2b_active_ctas)
                        __builtin_amdgcn_s_sleep(1u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    asm volatile("buffer_wbinvl1_vol" ::: "memory");
#endif
                }
                __syncthreads();
                p2pBlock0PublishWideMaskAndSync(args.p2p, args.dispatch_packet.control, gh->p2p_my_pushed_wide_mask);
                if (tid == 0u)
                    __hip_atomic_store(
                        asGlobal(&gh->p2b_mask_ready), 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
            else
            {
                if (tid == 0u)
                {
                    while (__hip_atomic_load(
                               asGlobal(&gh->p2b_mask_ready), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u)
                        __builtin_amdgcn_s_sleep(1u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    asm volatile("buffer_wbinvl1_vol" ::: "memory");
#endif
                }
                __syncthreads();
            }

            #pragma unroll 1
            for (unsigned row = bid; row < lr; row += p2b_active_ctas)
            {
                const unsigned rid = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->row_ids[row]));
                if (gh->p2p_rid_owner[rid] != static_cast<std::int8_t>(my_peer))
                    continue;
                const unsigned e_begin = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->entry_offsets[row]));
                const unsigned orig0 = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->original_slots[e_begin]));
                const unsigned other_peers =
                    static_cast<unsigned>(gh->p2p_rid_peer_mask[rid]) & ~(1u << my_peer);
                p2pFoldAndWriteOwnerReturnRow<256u>(
                    args.p2p, other_peers, rid, row, orig0,
                    row_fixed32 + std::size_t(row) * H,
                    mapped_out, wide_flags,
                    nullptr, smem.u.p2b.wi, H);
            }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#else
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
            __syncthreads();
            if (tid == 0u)
                __hip_atomic_fetch_add(
                    asGlobal(&gh->p2b_fold_done), 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (bid == 0u && tid == 0u)
            {
                while (__hip_atomic_load(
                           asGlobal(&gh->p2b_fold_done), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < p2b_active_ctas)
                    __builtin_amdgcn_s_sleep(1u);
            }
        }
        else if (__builtin_expect(((smem.hdr.use_prefill_wire & 2u) != 0u) && smem.hdr.live_entries > 0u, 0))
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned lr = p2b_lr;
            auto *gh = LLAMINAR_GFOLLOWER_FIELD(scratch_header);
            auto *mapped_out = asGlobal(args.return_packet.returned.canonical_route_contributions_fp32);
            auto *wide_flags = asGlobal(args.return_packet.returned.row_wide_flags);
            const unsigned chunks = H >> 3u;
            const unsigned total_i4 = H >> 2u;
            const bool aligned_vec = ((H & 7u) == 0u) && wide_flags != nullptr &&
                ((reinterpret_cast<std::uintptr_t>(mapped_out) & 15u) == 0u);

            #pragma unroll 1
            for (unsigned row = bid; row < lr; row += p2b_active_ctas)
            {
                const unsigned e_begin = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->entry_offsets[row]));
                const unsigned e_end = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->entry_offsets[row + 1u]));
                if (e_end <= e_begin) continue;
                const unsigned orig0 = static_cast<unsigned>(globalWeight<std::int32_t>(&gh->original_slots[e_begin]));
                float *dst_slot = mapped_out + std::size_t(orig0) * H;
                const auto *src_i4 = reinterpret_cast<const int4 *>(row_fixed32 + std::size_t(row) * H);
                if (aligned_vec)
                {
                    if (__builtin_expect(chunks <= 512u, 1))
                    {
                        // 1-pass register-resident wide-check + 100% contiguous coalesced wide/narrow NT stores!
                        int local_wide = 0;
                        int4 a0{}, a1{}, b0{}, b1{};
                        const bool has0 = (tid < chunks);
                        const bool has1 = (tid + 256u < chunks);
                        if (has0)
                        {
                            a0 = src_i4[tid * 2u];
                            a1 = src_i4[tid * 2u + 1u];
                            if (p2pPairWide(a0, a1)) local_wide = 1;
                        }
                        if (has1)
                        {
                            b0 = src_i4[(tid + 256u) * 2u];
                            b1 = src_i4[(tid + 256u) * 2u + 1u];
                            if (p2pPairWide(b0, b1)) local_wide = 1;
                        }
                        if (tid == 0u) smem.u.p2b.wi = 0;
                        __syncthreads();
                        if (__ballot(local_wide != 0) != 0ULL && (tid & 63u) == 0u)
                            atomicOr(&smem.u.p2b.wi, 1);
                        __syncthreads();
                        const int any_wide = smem.u.p2b.wi;
                        if (tid == 0u) wide_flags[row] = any_wide ? 1 : 0;
                        if (!any_wide)
                        {
                            auto *dst_u4 = reinterpret_cast<UInt4Vec *>(dst_slot);
                            if (has0) __builtin_nontemporal_store(p2pPack8Int16(a0, a1), dst_u4 + tid);
                            if (has1) __builtin_nontemporal_store(p2pPack8Int16(b0, b1), dst_u4 + tid + 256u);
                        }
                        else
                        {
                            auto *dst_i4 = reinterpret_cast<Int4Vec *>(dst_slot);
                            for (unsigned i4 = tid; i4 < total_i4; i4 += 256u)
                            {
                                const int4 v = src_i4[i4];
                                __builtin_nontemporal_store(Int4Vec{v.x, v.y, v.z, v.w}, dst_i4 + i4);
                            }
                        }
                    }
                    else
                    {
                        // Arbitrary H > 4096 2-pass coalesced fallback (still contiguous wide NT stores!).
                        int local_wide = 0;
                        for (unsigned c_idx = tid; c_idx < chunks; c_idx += 256u)
                        {
                            if (p2pPairWide(src_i4[c_idx * 2u], src_i4[c_idx * 2u + 1u]))
                                local_wide = 1;
                        }
                        if (tid == 0u) smem.u.p2b.wi = 0;
                        __syncthreads();
                        if (__ballot(local_wide != 0) != 0ULL && (tid & 63u) == 0u)
                            atomicOr(&smem.u.p2b.wi, 1);
                        __syncthreads();
                        const int any_wide = smem.u.p2b.wi;
                        if (tid == 0u) wide_flags[row] = any_wide ? 1 : 0;
                        if (!any_wide)
                        {
                            auto *dst_u4 = reinterpret_cast<UInt4Vec *>(dst_slot);
                            for (unsigned c_idx = tid; c_idx < chunks; c_idx += 256u)
                                __builtin_nontemporal_store(
                                    p2pPack8Int16(src_i4[c_idx * 2u], src_i4[c_idx * 2u + 1u]), dst_u4 + c_idx);
                        }
                        else
                        {
                            auto *dst_i4 = reinterpret_cast<Int4Vec *>(dst_slot);
                            for (unsigned i4 = tid; i4 < total_i4; i4 += 256u)
                            {
                                const int4 v = src_i4[i4];
                                __builtin_nontemporal_store(Int4Vec{v.x, v.y, v.z, v.w}, dst_i4 + i4);
                            }
                        }
                    }
                }
                else
                {
                    if (tid == 0u && wide_flags) wide_flags[row] = 1;
                    auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst_slot);
                    const auto *src_i32 = row_fixed32 + std::size_t(row) * H;
                    for (unsigned col = tid; col < H; col += 256u)
                        __builtin_nontemporal_store(src_i32[col], dst_i32 + col);
                }
            }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#else
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
            __syncthreads();
            if (tid == 0u)
                __hip_atomic_fetch_add(
                    asGlobal(&gh->p2b_fold_done), 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (bid == 0u && tid == 0u)
            {
                while (__hip_atomic_load(
                           asGlobal(&gh->p2b_fold_done), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < p2b_active_ctas)
                    __builtin_amdgcn_s_sleep(1u);
            }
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

    /** @brief Specialized 256-thread (4 Wave64, up to 4 CTAs/CU = 216 CTAs on gfx906) V9b grouped follower megakernel. */
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB = GateCB>
#if defined(__GFX9__)
    __global__ __launch_bounds__(
        256,
        (!kGroupedFastCB<GateCB> || !kGroupedFastCB<DownCB> || !kGroupedFastCB<UpCB>)
            ? 1
            : (kGroupedOcc4Eligible<GateCB, DownCB, UpCB> ? 4 : 3))
#else
    __global__ __launch_bounds__(
        256,
        (!kGroupedFastCB<GateCB> || !kGroupedFastCB<DownCB> || !kGroupedFastCB<UpCB>) ? 1 : 2)
#endif
    void fastMappedFollowerMoEGroupedKernel(
        MappedFollowerMoEGroupedArgs args,
        NativeEmbeddingIQTables iq_tables)
    {
        static_assert(!kGroupedOcc4Eligible<GateCB, DownCB, UpCB> ||
                          sizeof(GroupedSharedLds<GateCB, DownCB, UpCB>) <= 16384u,
                      "4-CTA/CU grouped follower specializations must fit within 16 KB LDS");
        __shared__ GroupedSharedLds<GateCB, DownCB, UpCB> smem;
        fastMappedFollowerMoEGroupedBody<GateCB, DownCB, UpCB>(args, iq_tables, smem);
    }

} // namespace llaminar2::rocm::mapped_follower_moe_grouped
