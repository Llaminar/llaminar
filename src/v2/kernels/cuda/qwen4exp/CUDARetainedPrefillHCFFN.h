/**
 * @file CUDARetainedPrefillHCFFN.h
 * @brief Host admission and launch ABI for persistent cooperative CUDA Post-Attention HC+MoE FFN Prefill.
 */
#pragma once

#include "execution/moe/MoERuntimeTable.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchangeABI.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.h"
#include "backends/DeviceId.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::mapped_overlay
{
    struct MappedDispatchLane;
    struct Region1OverlayBinding;
}

namespace llaminar2::cuda::retained_prefill_hc_ffn
{
    using retained_prefill::alignUp64;
    using retained_prefill::PrefillMatrixOperand;
    using retained_prefill::WeightEncoding;

    /** @brief Output publication policy for routed experts inside CUDA Prefill HC+FFN. */
    enum class PrefillHCFFNRoutePublicationMode : std::uint8_t
    {
        FoldAndCombine = 0,               ///< Existing TensorSharded path: fold routes + shared gate -> combined_out.
        PublishPreweightedRouteSlots = 1, ///< TieredOverlay Apportioned: preweight local slots in route_partials, zero non-local.
        PublishRawRouteSlots = 2,         ///< TieredOverlay raw slots: retain raw local slots in route_partials, zero non-local.
    };

    /** @brief Compiled kernel shard selected for one CUDA prefill HC+FFN layer. */
    enum class PrefillHCFFNCodebookShard : std::uint8_t
    {
        ShardQ45a = 0,
        ShardQ45b,
        ShardIQa,
        ShardIQb,
        ShardIQc,
        ShardQ6,
        ShardIQd,
        ShardIQ2,
        ShardHomA1,
        ShardHomA2,
        ShardHomB1,
        ShardHomB2,
        ShardIQ1,
        ShardQ3X,
        ShardIQ3S,
        ShardQ4All,
        FloatMixed,
        GeneralCompat,
    };

    /** @brief Pure codebook-shard selector matching ROCmRetainedPrefillHCFFN.h across all 14 Unsloth mixes. */
    [[nodiscard]] constexpr PrefillHCFFNCodebookShard selectPrefillHCFFNCodebookShard(
        int hc_down_cb,
        int hc_up_cb,
        int shared_gate_cb,
        int shared_up_cb,
        int shared_down_cb,
        std::uint64_t routed_gate_up_mask,
        std::uint64_t routed_down_mask,
        bool hc_injection_quantised = false,
        bool router_quantised = false,
        int router_cb = 19,
        int hc_injection_cb = 19) noexcept
    {
        const bool hc_inj_q8_ok = (!hc_injection_quantised || hc_injection_cb == 19);
        const bool hc_inj_iq4_ok = (hc_inj_q8_ok || hc_injection_cb == 4);
        if (!hc_inj_iq4_ok || (router_quantised && router_cb != 19) ||
            shared_gate_cb != shared_up_cb)
            return PrefillHCFFNCodebookShard::GeneralCompat;

        const bool hc_q8 = (hc_down_cb == 19 && hc_up_cb == 19 && hc_inj_q8_ok);
        const bool hc_iq4nl_ok = (hc_down_cb == 19 || hc_down_cb == 4) && (hc_up_cb == 19 || hc_up_cb == 4);
        const bool sh_q8_only = (shared_gate_cb == 19 && shared_up_cb == 19 && shared_down_cb == 19);
        const bool sh_gu_q86_dn_q8 =
            (shared_gate_cb == 19 || shared_gate_cb == 8) &&
            (shared_up_cb == 19 || shared_up_cb == 8) &&
            shared_down_cb == 19;
        const bool sh_q86 =
            (shared_gate_cb == 19 || shared_gate_cb == 8) &&
            (shared_up_cb == 19 || shared_up_cb == 8) &&
            (shared_down_cb == 19 || shared_down_cb == 8);
        const auto isQ8645 = [](int cb) noexcept { return cb == 19 || cb == 8 || cb == 7 || cb == 5; };
        const bool sh_q8645 = isQ8645(shared_gate_cb) && isQ8645(shared_up_cb) && isQ8645(shared_down_cb);
        const auto isQ864 = [](int cb) noexcept { return cb == 19 || cb == 8 || cb == 4; };
        const bool sh_q864 = isQ864(shared_gate_cb) && isQ864(shared_up_cb) && isQ864(shared_down_cb);

        constexpr auto bit = [](int cb) noexcept -> std::uint64_t { return std::uint64_t{1} << cb; };
        const std::uint64_t gu = routed_gate_up_mask;
        const std::uint64_t dn = routed_down_mask;

        if (hc_q8 && sh_q8_only)
        {
            if (gu == bit(5) && (dn == bit(7) || dn == bit(19)))
                return PrefillHCFFNCodebookShard::ShardQ45a;
            if ((gu == bit(7) && (dn == bit(7) || dn == bit(19))) || (gu == bit(19) && dn == bit(19)))
                return PrefillHCFFNCodebookShard::ShardQ45b;
            if ((gu == bit(11) || gu == bit(24)) && dn == bit(5))
                return PrefillHCFFNCodebookShard::ShardQ3X;
        }
        if (hc_down_cb == 5 && hc_up_cb == 5 && hc_inj_q8_ok &&
            shared_gate_cb == 5 && shared_up_cb == 5 && shared_down_cb == 5 &&
            gu == bit(5) && dn == bit(5))
            return PrefillHCFFNCodebookShard::ShardQ4All;
        if (hc_down_cb == 19 && (hc_up_cb == 8 || hc_up_cb == 19) && hc_inj_q8_ok && sh_q86)
        {
            if ((gu == bit(12) && dn == bit(11)) ||
                (gu == bit(11) && dn == bit(24)) ||
                (gu == bit(24) && dn == bit(5)))
                return PrefillHCFFNCodebookShard::ShardIQ3S;
        }
        if (hc_q8 && sh_gu_q86_dn_q8)
        {
            if (gu == bit(12) && (dn == bit(6) || dn == bit(4))) return PrefillHCFFNCodebookShard::ShardIQa;
            if (gu == bit(24) && (dn == bit(6) || dn == bit(4))) return PrefillHCFFNCodebookShard::ShardIQb;
            if (gu == bit(13) && (dn == bit(26) || dn == bit(4))) return PrefillHCFFNCodebookShard::ShardIQc;
        }
        if (hc_q8 && sh_q86)
        {
            if ((gu == bit(8) && (dn == bit(19) || dn == bit(8))) ||
                ((gu == bit(5) || gu == bit(7)) && dn == bit(8)))
                return PrefillHCFFNCodebookShard::ShardQ6;
            if ((gu == bit(13) && dn == bit(6)) || (gu == bit(12) && dn == bit(26)))
                return PrefillHCFFNCodebookShard::ShardIQd;
            if ((gu == bit(15) && (dn == bit(26) || dn == bit(4))) ||
                (gu == bit(14) && dn == bit(26)) ||
                (gu == (bit(13) | bit(15)) && dn == bit(26)))
                return PrefillHCFFNCodebookShard::ShardIQ2;
        }
        if (hc_iq4nl_ok && sh_q864 && gu == bit(4) && dn == bit(4))
            return PrefillHCFFNCodebookShard::ShardIQd;
        if (hc_q8 && sh_q8645 &&
            ((gu == bit(0) && dn == bit(0)) || (gu == bit(5) && dn == bit(5)) || (gu == bit(6) && dn == bit(6))))
            return PrefillHCFFNCodebookShard::ShardHomA1;
        if (hc_q8 && sh_q86)
        {
            if ((gu == bit(24) && dn == bit(24)) || (gu == bit(25) && dn == bit(25)) || (gu == bit(26) && dn == bit(26)))
                return PrefillHCFFNCodebookShard::ShardHomA2;
            if ((gu == bit(9) && dn == bit(9)) || (gu == bit(11) && dn == bit(11)) || (gu == bit(12) && dn == bit(12)))
                return PrefillHCFFNCodebookShard::ShardHomB1;
            if ((gu == bit(13) && dn == bit(13)) || (gu == bit(14) && dn == bit(14)) || (gu == bit(15) && dn == bit(15)))
                return PrefillHCFFNCodebookShard::ShardHomB2;
            if ((gu == bit(10) && dn == bit(10)) || (gu == bit(16) && dn == bit(16)) || (gu == bit(17) && dn == bit(17)))
                return PrefillHCFFNCodebookShard::ShardIQ1;
        }
        return PrefillHCFFNCodebookShard::GeneralCompat;
    }

    /** @brief Complete immutable participant-local CUDA prefill HC+FFN invocation sealed before capture. */
    struct PrefillHCFFNInvocation
    {
        int row_capacity = 0;
        const std::int32_t *live_rows = nullptr;
        int hidden = 2560;
        int low_rank = 320;
        int num_experts = 512;
        int top_k = 10;
        int routed_intermediate = 160;
        int shared_intermediate = 256;
        float hc_eps = 1e-6f;
        float ffn_eps = 1e-6f;
        bool norm_topk_prob = true;
        bool ffn_norm_subtract_one = false;

        bool has_previous_write = false;
        ///< Sequence-parallel HC mode: skip Phases 1..3b and quantize pre-mixed `hc_mixed_out` directly.
        bool skip_hc_prefix = false;
        const float *prev_write_residual = nullptr;
        const float *prev_write_block = nullptr;
        const float *prev_write_gates = nullptr;
        float *trunk_out = nullptr;
        const float *hc_norm_gain = nullptr;
        float *hc_normalized_out = nullptr;
        PrefillMatrixOperand hc_injection{};
        float *hc_injection_out = nullptr;

        PrefillMatrixOperand hc_down{};
        float *hc_raw_down_out = nullptr;
        float *hc_activated_down_out = nullptr;
        PrefillMatrixOperand hc_up{};
        float *hc_read_logits_out = nullptr;
        float *hc_mixed_out = nullptr;
        const float *ffn_norm_gain = nullptr;
        float *ffn_normalized_out = nullptr;

        PrefillMatrixOperand router_weights{};
        float *routing_indices_out = nullptr;
        float *routing_weights_out = nullptr;

        PrefillMatrixOperand shared_gate{};
        PrefillMatrixOperand shared_up{};
        PrefillMatrixOperand shared_down{};
        const float *shared_gate_inp = nullptr;
        float *shared_output = nullptr;

        DeviceMoELayerRuntime *runtime_layer = nullptr;
        bool record_prefill_demand = false;
        const DeviceNativeQuantisedMatrixDesc *direct_gate_descs = nullptr;
        const DeviceNativeQuantisedMatrixDesc *direct_up_descs = nullptr;
        const DeviceNativeQuantisedMatrixDesc *direct_down_descs = nullptr;
        const DeviceMoEFloatingMatrixDesc *direct_floating_gate_descs = nullptr;
        const DeviceMoEFloatingMatrixDesc *direct_floating_up_descs = nullptr;
        const DeviceMoEFloatingMatrixDesc *direct_floating_down_descs = nullptr;
        DeviceMoEWeightFormat direct_floating_format = DeviceMoEWeightFormat::NativeQuantised;
        const std::uint8_t *direct_local_mask = nullptr;
        std::uint64_t routed_gate_up_codebook_mask = 0;
        std::uint64_t routed_down_codebook_mask = 0;
        bool routed_gate_up_all_coded = false;
        bool routed_has_floating = false;

        float *route_partials = nullptr;
        float *routed_out = nullptr;
        float *combined_out = nullptr;

        /** @brief Optional device-resident TieredOverlay Region-1 binding (nullptr -> ordinary FoldAndCombine). */
        const mapped_overlay::Region1OverlayBinding *overlay = nullptr;

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[24] = {};
        bool overlay_routed_in_partials = false;
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @brief Compute exact 64B-aligned overlaid scratch offsets & total bytes for CUDA Prefill HC+FFN. */
    [[nodiscard]] inline std::size_t populateCUDAPrefillHCFFNScratchOffsets(
        int row_capacity,
        int hidden,
        int low_rank,
        int num_experts,
        int top_k,
        int routed_intermediate,
        int shared_intermediate,
        std::size_t (&off)[24],
        bool *overlay_routed_in_partials = nullptr,
        bool routed_has_floating = false) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_capacity);
        const std::size_t H = static_cast<std::size_t>(hidden);
        const std::size_t R = static_cast<std::size_t>(low_rank);
        const std::size_t E = static_cast<std::size_t>(num_experts);
        const std::size_t K = static_cast<std::size_t>(top_k);
        const std::size_t Fr = static_cast<std::size_t>(routed_intermediate);
        const std::size_t Fs = static_cast<std::size_t>(shared_intermediate);
        const std::size_t MK = M * K;

        std::size_t cur = 0u;
        auto alloc = [&](int idx, std::size_t bytes) { off[idx] = cur; cur = alignUp64(cur + bytes); };
        // Persistent FFN Q8 + routing directory (Phases 3b..9):
        alloc(7,  M * H * sizeof(std::int8_t));
        alloc(8,  M * (H / 32u) * sizeof(float));
        alloc(9,  M * (H / 32u) * 4u * sizeof(std::int16_t));
        alloc(10, M * sizeof(float));
        alloc(11, M * E * sizeof(float));
        alloc(12, E * sizeof(std::uint32_t));
        alloc(13, (E + 1u) * sizeof(std::uint32_t));
        alloc(14, E * sizeof(std::int32_t));
        alloc(15, (2u * (E + 1u) + 8u) * sizeof(std::uint32_t));
        alloc(16, MK * sizeof(std::int32_t));
        const std::size_t overlay_base = cur;

        // Region A (Phases 1..3a HC Write/Norm/Down/Up — strictly dead after Phase 3b):
        alloc(0,  M * (4u * H) * sizeof(std::int8_t));
        alloc(1,  M * (4u * H / 32u) * sizeof(float));
        alloc(2,  M * (4u * H / 32u) * 4u * sizeof(std::int16_t));
        alloc(3,  M * R * sizeof(std::int8_t));
        alloc(4,  M * (R / 32u) * sizeof(float));
        alloc(5,  M * R * sizeof(std::int8_t));
        alloc(6,  M * (R / 32u) * sizeof(float));
        const std::size_t region_a_end = cur;

        // Region B (Phases 5b..8 SwiGLU — strictly disjoint from Region A AND inv.route_partials):
        // When routed_has_floating, slot 22 holds FP32 SwiGLU [max(M*Fs, MK*Fr)] disjoint from route_partials,
        // and slot 23 holds optional Q8 codes+scales+sums if a layer mixes quantised & floating experts.
        cur = overlay_base;
        const std::size_t max_sw_elems = std::max(M * Fs, MK * Fr);
        const std::size_t max_sw_blks = std::max(M * (Fs / 32u), MK * (Fr / 32u));
        alloc(22, max_sw_elems * (routed_has_floating ? sizeof(float) : sizeof(std::int8_t)));
        alloc(23, max_sw_blks * (sizeof(float) + 4u * sizeof(std::int16_t)) +
                  (routed_has_floating ? alignUp64(max_sw_elems * sizeof(std::int8_t)) : 0u));

        // Slots 17..21 (scattered Q8 + Compat FP32 gate/up, live ONLY in Phases 5a..7) are strictly
        // time-disjoint from `inv.route_partials` (live ONLY in Phase 4a..4b Router Split-K and Phase 8..9).
        // Overlay them into `inv.route_partials` whenever they fit inside `MK * H * sizeof(float)`!
        std::size_t rp_cur = 0u;
        std::size_t rp_off[5]{};
        auto rp_alloc = [&](int rel, std::size_t bytes) { rp_off[rel] = rp_cur; rp_cur = alignUp64(rp_cur + bytes); };
        rp_alloc(0, MK * H * sizeof(std::int8_t));
        rp_alloc(1, MK * (H / 32u) * sizeof(float));
        rp_alloc(2, MK * (H / 32u) * 4u * sizeof(std::int16_t));
        rp_alloc(3, max_sw_elems * sizeof(float));
        rp_alloc(4, max_sw_elems * sizeof(float));
        const std::size_t rp_cap = MK * H * sizeof(float);
        const bool fit_in_rp = (rp_cur <= rp_cap);
        if (overlay_routed_in_partials != nullptr)
            *overlay_routed_in_partials = fit_in_rp;
        if (fit_in_rp)
        {
            for (int i = 0; i < 5; ++i)
                off[17 + i] = rp_off[i];
        }
        else
        {
            alloc(17, MK * H * sizeof(std::int8_t));
            alloc(18, MK * (H / 32u) * sizeof(float));
            alloc(19, MK * (H / 32u) * 4u * sizeof(std::int16_t));
            alloc(20, max_sw_elems * sizeof(float));
            alloc(21, max_sw_elems * sizeof(float));
        }
        return (cur > region_a_end) ? cur : region_a_end;
    }

    [[nodiscard]] inline std::size_t retainedCUDAPrefillHCFFNScratchBytes(
        int row_capacity, int hidden, int low_rank, int num_experts, int top_k,
        int routed_intermediate, int shared_intermediate,
        bool routed_has_floating = false) noexcept
    {
        std::size_t off[24]{};
        return populateCUDAPrefillHCFFNScratchOffsets(
            row_capacity, hidden, low_rank, num_experts, top_k, routed_intermediate, shared_intermediate,
            off, nullptr, routed_has_floating);
    }

    struct PrefillHCFFNAdmission
    {
        PrefillHCFFNInvocation invocation{};
        NativeCooperativeKernelAdmission native;
        unsigned grid = 0u;
        PrefillHCFFNCodebookShard shard = PrefillHCFFNCodebookShard::GeneralCompat;
    };

    [[nodiscard]] PrefillHCFFNAdmission prepareCUDARetainedPrefillHCFFN(
        DeviceId device, PrefillHCFFNInvocation invocation, std::uint64_t workspace_generation);

    void launchCUDARetainedPrefillHCFFN(
        const PrefillHCFFNAdmission &admission, void *stream, std::uint64_t workspace_generation);
} // namespace llaminar2::cuda::retained_prefill_hc_ffn
