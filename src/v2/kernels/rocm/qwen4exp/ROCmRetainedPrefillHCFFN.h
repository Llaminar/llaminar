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

#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/NativeEmbeddingIQTables.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2
{
    struct DeviceMoELayerRuntime;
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
        MatrixOperand hc_up{};                      ///< [4H, R] NativeQuantised (all 18 codebooks).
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
    };

    /** @brief Admitted ROCm prefill HC+FFN persistent megakernel sealed before HIP graph capture. */
    struct PrefillHCFFNAdmission
    {
        PrefillHCFFNInvocation invocation{};
        const void *function = nullptr;
        int device = -1;
        unsigned grid = 0;
        bool general_codebooks = false;
    };

    /** @brief Compute exact overlaid scratch byte requirement for one serial-graph-family bank. */
    [[nodiscard]] std::size_t retainedROCmPrefillHCFFNScratchBytes(
        int row_capacity,
        int hidden,
        int low_rank,
        int num_experts,
        int top_k,
        int routed_intermediate,
        int shared_intermediate) noexcept;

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
