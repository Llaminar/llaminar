/**
 * @file ROCmRetainedPrefillHCFFN.h
 * @brief Persistent cooperative per-layer ROCm Post-Attention HC+Router+Shared+Routed MoE Prefill megakernel ABI.
 *
 * Replaces an entire participant-local post-attention FFN prefill region
 * (HC attention residual write, HC FFN branch RMSNorm, HC FFN injection export,
 * HC FFN down /4-SiLU + 2-term Q8, HC FFN up, fused HC FFN residual read +
 * FFN RMSNorm + SingleQ8 + shared-gate dot, MoE router + top-k softmax +
 * compact active-expert directory, token scatter + shared expert FFN,
 * dynamic-claimed routed MoE Gate/Up [KB=5 zero-gpr_idx + all 18 codebooks],
 * SwiGLU-SingleQ8, dynamic-claimed routed MoE Down [Q5_1/Q8_0 + all 18 codebooks],
 * and fused deterministic RouteFold + SharedGateAdd) with ONE resident cooperative
 * megakernel launch per layer across all 48 layers.
 *
 * Supports ALL 18 NativeQuantised codebooks via the general entry point plus a
 * 3-CTA/CU (<=84 VGPR, 0B spill, 180 CTAs on MI50) fast entry point, respecting
 * live DeviceMoELayerRuntime placement epochs and device-owned live row counts.
 */
#pragma once

#include "kernels/common/DeviceMoEFloatingMatrixDesc.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/rocm/moe/ROCmMappedOverlayDeviceHelpers.cuh"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2
{
    struct DeviceMoELayerRuntime;
    namespace rocm::mapped_overlay_return_fold_gate
    {
        struct MappedOverlayDispatchBatchLane;
    }
}

namespace llaminar2::rocm::retained_prefill_hc_ffn
{
    /** @brief Encoding of a projection or router weight matrix. */
    enum class WeightEncoding : std::uint8_t
    {
        Absent = 0,
        NativeQuantised,
        FP16,
        BF16,
        FP32
    };

    /** @brief Immutable prepared weight matrix operand. */
    struct MatrixOperand
    {
        WeightEncoding encoding = WeightEncoding::Absent;
        DeviceNativeQuantisedMatrixDesc quantised{}; ///< Valid when encoding == NativeQuantised (any of 18 codebooks).
        const void *floating_weights = nullptr;      ///< Valid when encoding == FP16/BF16/FP32, row-major [N, K].
        int n = 0;
        int k = 0;
    };

    /**
     * @brief Complete immutable participant-local prefill HC+FFN invocation sealed before capture.
     */
    struct PrefillHCFFNInvocation
    {
        // Geometry & live row authority
        int row_capacity = 0;                     ///< Captured prefill bucket capacity (e.g. 512 or 128).
        const std::int32_t *live_rows = nullptr;  ///< Device-owned live token count; null => row_capacity.
        int hidden = 2560;                        ///< Model hidden width H.
        int low_rank = 320;                       ///< HC bottleneck width R.
        int num_experts = 512;                    ///< Total routed expert count E.
        int top_k = 10;                           ///< Experts selected per token.
        int routed_intermediate = 160;            ///< Participant-local routed F slice.
        int shared_intermediate = 256;            ///< Participant-local shared F slice.
        float hc_eps = 1e-6f;
        float ffn_eps = 1e-6f;
        bool norm_topk_prob = true;
        bool ffn_norm_subtract_one = false;
        ///< Internal optimization: pack hc_mixed_out as L2-cached FP16 when router_weights is FP16 and no external stage reads hc_mixed_out.
        bool hc_mixed_internal_fp16 = false;
        ///< Internal optimization: store unweighted FP16 route_partials between Phase 8 and Phase 9 (50% less HBM traffic, FP32 weighted fold in Phase 9).
        bool route_partials_internal_fp16 = false;

        // Phase 1: Optional HC attention write + HC FFN BranchRMSNorm + HC FFN injection export
        bool has_previous_write = false;
        ///< Sequence-parallel HC mode: skip Phases 1..3b and quantize pre-mixed FP32 `hc_mixed_out` directly.
        bool skip_hc_prefix = false;
        const float *prev_write_residual = nullptr; ///< [M, 4H] FP32 retained trunk.
        const float *prev_write_block = nullptr;    ///< [M, H] FP32 post-AllReduce attention output.
        const float *prev_write_gates = nullptr;    ///< [M, 4] FP32 attention injection logits.
        float *trunk_out = nullptr;                 ///< [M, 4H] FP32 updated trunk.
        const float *hc_norm_gain = nullptr;        ///< [4H] FP32 branch norm gain.
        float *hc_normalized_out = nullptr;         ///< [M, 4H] FP32 normalized branches.
        MatrixOperand hc_injection{};               ///< Optional [4, 4H] FFN injection projection.
        float *hc_injection_out = nullptr;          ///< [M, 4] FP32 exported FFN injection logits.

        // Phase 2-3: HC Down + HC Up + Fused ResidualRead + FFN RMSNorm + SingleQ8 + SharedGateDot
        MatrixOperand hc_down{};                    ///< [R, 4H] NativeQuantised (all 18 codebooks).
        float *hc_raw_down_out = nullptr;           ///< [M, R] FP32 raw down output.
        float *hc_activated_down_out = nullptr;     ///< [M, R] FP32 /4-SiLU down output.
        MatrixOperand hc_up{};                      ///< [4H, R] NativeQuantised (all 18 codebooks) or FP16/BF16/FP32.
        bool hc_up_two_term = true;                 ///< True for TwoTermQ8 quantised hc_up; false for SingleQ8 / FloatingNative.
        float *hc_read_logits_out = nullptr;        ///< [M, 4H] FP32 HC up logits.
        float *hc_mixed_out = nullptr;              ///< [M, H] FP32 branch-mixed FFN input.
        const float *ffn_norm_gain = nullptr;       ///< [H] FP32 FFN RMSNorm gain.
        float *ffn_normalized_out = nullptr;        ///< [M, H] FP32 FFN normalized hidden.

        // Phase 4: Router [E, H] (FP32/FP16/BF16) -> Top-K + Compact Active-Expert Directory
        MatrixOperand router_weights{};             ///< [E, H] router gate weights.
        float *routing_indices_out = nullptr;       ///< [M, top_k] FP32 expert IDs.
        float *routing_weights_out = nullptr;       ///< [M, top_k] FP32 normalized routing weights.

        // Phase 5: Shared Expert FFN (all 18 codebooks) + Shared Gate
        MatrixOperand shared_gate{};                ///< [F_shared, H] NativeQuantised.
        MatrixOperand shared_up{};                  ///< [F_shared, H] NativeQuantised.
        MatrixOperand shared_down{};                ///< [H, F_shared] NativeQuantised.
        const float *shared_gate_inp = nullptr;     ///< [H] FP32 shared expert gate vector.
        float *shared_output = nullptr;             ///< [M, H] FP32 participant-local shared partial.

        // Phase 6-8: Routed MoE Experts (DeviceMoELayerRuntime or direct descriptor tables, all 18 codebooks)
        DeviceMoELayerRuntime *runtime_layer = nullptr; ///< Live placement-epoch bank authority.
        bool record_prefill_demand = false;             ///< Record prefill selected/local demand histograms in runtime_layer.
        const DeviceNativeQuantisedMatrixDesc *direct_gate_descs = nullptr; ///< Optional when runtime_layer == nullptr.
        const DeviceNativeQuantisedMatrixDesc *direct_up_descs = nullptr;
        const DeviceNativeQuantisedMatrixDesc *direct_down_descs = nullptr;
        const DeviceMoEFloatingMatrixDesc *direct_floating_gate_descs = nullptr; ///< Optional floating direct descriptors.
        const DeviceMoEFloatingMatrixDesc *direct_floating_up_descs = nullptr;
        const DeviceMoEFloatingMatrixDesc *direct_floating_down_descs = nullptr;
        DeviceMoEWeightFormat routed_weight_format = DeviceMoEWeightFormat::NativeQuantised; ///< NativeQuantised or FP16/BF16/FP32.
        std::uint64_t routed_gate_up_codebook_mask = 0; ///< Bitmask of codebooks present in routed gate/up.
        std::uint64_t routed_down_codebook_mask = 0;    ///< Bitmask of codebooks present in routed down.

        // Outputs: route_partials [M, top_k, H], routed_out [M, H], combined_out [M, H]
        float *route_partials = nullptr;            ///< [M, top_k, H] FP32 per-slot routed partials.
        float *routed_out = nullptr;                ///< [M, H] FP32 folded routed partial.
        float *combined_out = nullptr;              ///< [M, H] FP32 routed + sigmoid(gate)*shared ready for AllReduce.

        // Serial-graph-family overlaid scratch bank
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::uint32_t scratch_off[24] = {}; ///< Precomputed 64B-aligned byte offsets (filled by prepare).

        // IQ lookup tables for IQ1/IQ2/IQ3/IQ4 codebooks in the general entry point
        NativeEmbeddingIQTables iq_tables{};

        // Optional mapped-overlay continuation mode (ROCm+CPU IntermediateShard & ROCm->CUDA CompleteExpert):
        // skips Phase-9 local fold+shared gate, publishes device runtime route_participant_ids/weights,
        // optionally publishes early CPU dispatch ticket inline right after Top-K, and leaves
        // unweighted (IntermediateShard) or preweighted (CompleteExpert) slots in route_partials.
        bool mapped_route_slots_mode = false;
        bool route_partials_unweighted = false;
        bool mapped_intermediate_shard_runtime = false;
        rocm::mapped_overlay_device::MappedTicketPublishDeviceArgs mapped_ticket_publish{};
        /// Non-null when inline mapped ticket publication may send 0-ULP ExactQ8 wire (`[qs | scales]`)
        /// straight from already-quantized scratch (points to mapped header `hidden_wire_encoding`).
        std::uint32_t *mapped_ticket_wire_encoding_dst = nullptr;
        /// Optional device-resident flag released to 1 once Phase 4b Top-K routes + hidden
        /// are published, waking a co-resident `DispatchPackBatch` on reserved CUs so CPU/remote
        /// MoE overlaps 100% with GPU Shared Down + Routed MoE strictly within the 56-CU ceiling.
        std::uint32_t *routes_ready_flag = nullptr;
        /// Optional zero-node inline early FP32 dispatch-pack batch lanes (wakes CPU:1/remote
        /// peers right after Top-K inside the full 56-CU grid with zero CUs stolen and zero
        /// trailing DispatchPackBatch HIP graph node).
        const rocm::mapped_overlay_return_fold_gate::MappedOverlayDispatchBatchLane *dispatch_batch_lanes = nullptr;
        std::uint32_t dispatch_batch_lane_count = 0u;
    };

    /** @brief Compiled kernel shard selected for one ROCm prefill HC+FFN layer. */
    enum class PrefillHCFFNCodebookShard : std::uint8_t
    {
        ShardQ45a = 0,     ///< (Q4_K, Q5_K/Q8_0), hc=Q8_0, sh=Q8_0
        ShardQ45b,         ///< (Q5_K, Q5_K/Q8_0) or (Q8_0, Q8_0), hc=Q8_0, sh=Q8_0
        ShardIQa,          ///< (IQ3_XXS, Q5_0/IQ4_NL), hc=Q8_0, sh_gu in {Q8_0,Q6_K}, sh_dn=Q8_0
        ShardIQb,          ///< (IQ4_XS, Q5_0/IQ4_NL), hc=Q8_0, sh_gu in {Q8_0,Q6_K}, sh_dn=Q8_0
        ShardIQc,          ///< (IQ2_S, Q2_0/IQ4_NL), hc=Q8_0, sh_gu in {Q8_0,Q6_K}, sh_dn=Q8_0
        ShardQ6,           ///< (Q6_K, Q8_0/Q6_K) or (Q4_K/Q5_K, Q6_K), hc=Q8_0, sh in {Q8_0,Q6_K}
        ShardIQd,          ///< (IQ2_S, Q5_0), (IQ3_XXS, Q2_0), or (IQ4_NL, IQ4_NL) [hc in {Q8_0,IQ4_NL}], sh in {Q8_0,Q6_K,IQ4_NL}
        ShardIQ2,          ///< (IQ2_XXS, Q2_0/IQ4_NL), (IQ2_XS, Q2_0), or mixed ({IQ2_S,IQ2_XXS}, Q2_0), hc=Q8_0, sh in {Q8_0,Q6_K}
        ShardHomA1,        ///< Homogeneous (Q4_0, Q4_0), (Q4_K, Q4_K), (Q5_0, Q5_0), hc=Q8_0, sh in {Q8_0,Q6_K,Q5_K,Q4_K}
        ShardHomA2,        ///< Homogeneous (IQ4_XS, IQ4_XS), (MXFP4, MXFP4), (Q2_0, Q2_0), hc=Q8_0, sh in {Q8_0,Q6_K}
        ShardHomB1,        ///< Homogeneous (Q3_K, Q3_K), (IQ3_S, IQ3_S), (IQ3_XXS, IQ3_XXS), hc=Q8_0, sh in {Q8_0,Q6_K}
        ShardHomB2,        ///< Homogeneous (IQ2_S, IQ2_S), (IQ2_XS, IQ2_XS), (IQ2_XXS, IQ2_XXS), hc=Q8_0, sh in {Q8_0,Q6_K}
        ShardIQ1,          ///< Homogeneous (Q2_K, Q2_K), (IQ1_S, IQ1_S), (IQ1_M, IQ1_M), hc=Q8_0, sh in {Q8_0,Q6_K}
        ShardFlexIQ12,     ///< Flex HC/Shared {Q4_K,Q5_K,Q6_K,Q8_0} + low-bit asymmetric (IQ1/IQ2) routed pairs
        ShardFlexIQ23,     ///< Flex HC/Shared {Q4_K,Q5_K,Q6_K,Q8_0} + mid-bit IQ2/IQ3 routed pairs
        ShardFlexQ4,       ///< Flex HC/Shared {Q4_K,Q5_K,Q6_K,Q8_0} + IQ4_XS/Q4_K routed pairs
        ShardFlexQ58,      ///< Flex HC/Shared {Q4_K,Q5_K,Q6_K,Q8_0} + Q5_K/Q6_K/Q8_0 routed pairs
        ShardFloat,        ///< Floating BF16/FP16/FP32 mixed with Q8_0 across HC, Shared, and/or Routed MoE
        GeneralCompat,     ///< Guarded all-19-codebook compatibility shard (ShardGen; warns + PerfStats)
    };

    /** @brief Pure codebook-shard selector shared by host admission and device-free unit tests. */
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
        int hc_injection_cb = -1) noexcept
    {
        if (router_quantised && router_cb != 19)
            return PrefillHCFFNCodebookShard::GeneralCompat;
        const bool inj_fast_ok = !hc_injection_quantised ||
            (hc_injection_cb == 19 && routed_gate_up_mask == (std::uint64_t{1} << 19)) ||
            (hc_injection_cb == 4 && routed_gate_up_mask == (std::uint64_t{1} << 4));

        const bool hc_q8 = (hc_down_cb == 19 && hc_up_cb == 19);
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
        const auto isQ8645 = [](int cb) noexcept {
            return cb == 19 || cb == 8 || cb == 7 || cb == 5;
        };
        const bool sh_q8645 = isQ8645(shared_gate_cb) && isQ8645(shared_up_cb) && isQ8645(shared_down_cb);
        const auto isQ864 = [](int cb) noexcept {
            return cb == 19 || cb == 8 || cb == 4;
        };
        const bool sh_q864 = isQ864(shared_gate_cb) && isQ864(shared_up_cb) && isQ864(shared_down_cb);

        constexpr auto bit = [](int cb) noexcept -> std::uint64_t {
            return std::uint64_t{1} << cb;
        };
        const std::uint64_t gu = routed_gate_up_mask;
        const std::uint64_t dn = routed_down_mask;

        if (inj_fast_ok)
        {
            if (hc_q8 && sh_q8_only)
            {
                if (gu == bit(5) && (dn == bit(7) || dn == bit(19)))
                    return PrefillHCFFNCodebookShard::ShardQ45a;
                if ((gu == bit(7) && (dn == bit(7) || dn == bit(19))) ||
                    (gu == bit(19) && dn == bit(19)))
                    return PrefillHCFFNCodebookShard::ShardQ45b;
            }
            if (hc_q8 && sh_gu_q86_dn_q8)
            {
                if (gu == bit(12) && (dn == bit(6) || dn == bit(4)))
                    return PrefillHCFFNCodebookShard::ShardIQa;
                if (gu == bit(24) && (dn == bit(6) || dn == bit(4)))
                    return PrefillHCFFNCodebookShard::ShardIQb;
                if (gu == bit(13) && (dn == bit(26) || dn == bit(4)))
                    return PrefillHCFFNCodebookShard::ShardIQc;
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
                ((gu == bit(0) && dn == bit(0)) ||
                 (gu == bit(5) && dn == bit(5)) ||
                 (gu == bit(6) && dn == bit(6))))
                return PrefillHCFFNCodebookShard::ShardHomA1;
            if (hc_q8 && sh_q86)
            {
                if ((gu == bit(24) && dn == bit(24)) ||
                    (gu == bit(25) && dn == bit(25)) ||
                    (gu == bit(26) && dn == bit(26)))
                    return PrefillHCFFNCodebookShard::ShardHomA2;
                if ((gu == bit(9) && dn == bit(9)) ||
                    (gu == bit(11) && dn == bit(11)) ||
                    (gu == bit(12) && dn == bit(12)))
                    return PrefillHCFFNCodebookShard::ShardHomB1;
                if ((gu == bit(13) && dn == bit(13)) ||
                    (gu == bit(14) && dn == bit(14)) ||
                    (gu == bit(15) && dn == bit(15)))
                    return PrefillHCFFNCodebookShard::ShardHomB2;
                if ((gu == bit(10) && dn == bit(10)) ||
                    (gu == bit(16) && dn == bit(16)) ||
                    (gu == bit(17) && dn == bit(17)))
                    return PrefillHCFFNCodebookShard::ShardIQ1;
            }
        }
        const bool hc_q8645 = isQ8645(hc_down_cb) && isQ8645(hc_up_cb);
        const bool inj_q8645 = !hc_injection_quantised || isQ8645(hc_injection_cb);
        if (hc_q8645 && sh_q8645 && inj_q8645)
        {
            if ((gu == bit(16) && dn == bit(15)) ||
                (gu == bit(17) && dn == bit(15)) ||
                (gu == bit(15) && dn == bit(14)) ||
                (gu == bit(15) && dn == bit(13)) ||
                (gu == bit(14) && dn == bit(13)))
                return PrefillHCFFNCodebookShard::ShardFlexIQ12;
            if ((gu == bit(13) && dn == bit(12)) ||
                (gu == bit(13) && dn == bit(11)) ||
                (gu == bit(12) && dn == bit(11)) ||
                (gu == bit(12) && dn == bit(24)) ||
                (gu == bit(11) && dn == bit(24)) ||
                (gu == bit(11) && dn == bit(5)))
                return PrefillHCFFNCodebookShard::ShardFlexIQ23;
            if ((gu == bit(24) && dn == bit(5)) ||
                (gu == bit(24) && dn == bit(7)) ||
                (gu == bit(5) && dn == bit(5)) ||
                (gu == bit(5) && dn == bit(7)) ||
                (gu == bit(5) && dn == bit(8)))
                return PrefillHCFFNCodebookShard::ShardFlexQ4;
            if ((gu == bit(7) && dn == bit(7)) ||
                (gu == bit(7) && dn == bit(8)) ||
                (gu == bit(8) && dn == bit(8)) ||
                (gu == bit(19) && dn == bit(19)))
                return PrefillHCFFNCodebookShard::ShardFlexQ58;
        }
        return PrefillHCFFNCodebookShard::GeneralCompat;
    }

    /** @brief True iff the selected HC+FFN prefill shard is the guarded ShardGen compatibility layer. */
    [[nodiscard]] constexpr bool isPrefillHCFFNCompatShard(PrefillHCFFNCodebookShard shard) noexcept
    {
        return shard == PrefillHCFFNCodebookShard::GeneralCompat;
    }

    /** @brief Stable human-readable label for a selected HC+FFN prefill shard. */
    [[nodiscard]] constexpr const char *prefillHCFFNCodebookShardName(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardQ45a: return "ShardQ45a";
        case PrefillHCFFNCodebookShard::ShardQ45b: return "ShardQ45b";
        case PrefillHCFFNCodebookShard::ShardIQa: return "ShardIQa";
        case PrefillHCFFNCodebookShard::ShardIQb: return "ShardIQb";
        case PrefillHCFFNCodebookShard::ShardIQc: return "ShardIQc";
        case PrefillHCFFNCodebookShard::ShardQ6: return "ShardQ6";
        case PrefillHCFFNCodebookShard::ShardIQd: return "ShardIQd";
        case PrefillHCFFNCodebookShard::ShardIQ2: return "ShardIQ2";
        case PrefillHCFFNCodebookShard::ShardHomA1: return "ShardHomA1";
        case PrefillHCFFNCodebookShard::ShardHomA2: return "ShardHomA2";
        case PrefillHCFFNCodebookShard::ShardHomB1: return "ShardHomB1";
        case PrefillHCFFNCodebookShard::ShardHomB2: return "ShardHomB2";
        case PrefillHCFFNCodebookShard::ShardIQ1: return "ShardIQ1";
        case PrefillHCFFNCodebookShard::ShardFlexIQ12: return "ShardFlexIQ12";
        case PrefillHCFFNCodebookShard::ShardFlexIQ23: return "ShardFlexIQ23";
        case PrefillHCFFNCodebookShard::ShardFlexQ4: return "ShardFlexQ4";
        case PrefillHCFFNCodebookShard::ShardFlexQ58: return "ShardFlexQ58";
        case PrefillHCFFNCodebookShard::ShardFloat: return "ShardFloat";
        case PrefillHCFFNCodebookShard::GeneralCompat: return "ShardGenCompat";
        }
        return "ShardGenCompat";
    }

    /** @brief Admitted ROCm prefill HC+FFN persistent megakernel sealed before HIP graph capture. */
    struct PrefillHCFFNAdmission
    {
        PrefillHCFFNInvocation invocation{};
        const void *function = nullptr;
        int device = -1;
        unsigned grid = 0;
        bool general_codebooks = false;
        PrefillHCFFNCodebookShard shard = PrefillHCFFNCodebookShard::GeneralCompat;
    };

    /** @brief Compute exact overlaid scratch byte requirement for one serial-graph-family bank. */
    [[nodiscard]] std::size_t retainedROCmPrefillHCFFNScratchBytes(
        int row_capacity,
        int hidden,
        int low_rank,
        int num_experts,
        int top_k,
        int routed_intermediate,
        int shared_intermediate,
        bool floating_routed = false) noexcept;

    /** @brief Validate geometry/codebooks, query resident occupancy, and seal the spill-free admission. */
    hipError_t prepareROCmRetainedPrefillHCFFN(
        const PrefillHCFFNInvocation &invocation,
        int device,
        PrefillHCFFNAdmission &admission);

    /** @brief Enqueue the admitted persistent prefill HC+FFN megakernel on an exact non-null stream. */
    hipError_t launchROCmRetainedPrefillHCFFN(
        const PrefillHCFFNAdmission &admission,
        hipStream_t stream) noexcept;

    /**
     * @brief Quantize an immutable FP32 router gate matrix [num_experts, hidden] into
     *        transposed block-major Q8_0 (codebook 19) layout [hidden/32, num_experts].
     *
     * Used once at setup time via DeviceWorkspaceManager persistent publication so
     * prefill router GEMM executes via v_dot4_i32_i8 against already-staged mixed_q8.
     */
    hipError_t launchROCmQuantizeRouterGateTransposedQ8(
        const float *src_fp32,
        std::int8_t *dst_q8,
        std::uint16_t *dst_scales_f16,
        int num_experts,
        int hidden,
        hipStream_t stream) noexcept;
} // namespace llaminar2::rocm::retained_prefill_hc_ffn
