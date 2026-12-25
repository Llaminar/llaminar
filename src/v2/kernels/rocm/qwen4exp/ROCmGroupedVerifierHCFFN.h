/**
 * @file ROCmGroupedVerifierHCFFN.h
 * @brief Persistent cooperative per-layer ROCm Grouped MTP Verifier Post-Attention HC+Router+Shared+Routed MoE ABI.
 *
 * Collapses the entire participant-local grouped verifier post-attention FFN region
 * (optional previous HC ResidualWrite, BranchRMSNorm, optional HC injection export,
 * HC down /4-SiLU + TwoTermQ8, HC up, ResidualRead + SingleQ8, exact M1-equivalent
 * MoE router + Top-K + compact active-expert directory, SharedGateDot, multi-row
 * active-expert Routed Gate/Up + Shared Gate/Up + SwiGLU-SingleQ8, multi-row
 * active-expert Routed Down + Shared Down, and deterministic ascending RouteFold +
 * SharedGateAdd) into ONE resident cooperative megakernel launch per layer.
 *
 * Preserves 0-ULP serial-M1 equivalence across 1..16 live rows, covers all 19
 * NativeQuantised codebooks via fast specialized shards plus a universal all-19
 * shard, and compiles with 0B memory register spills on gfx906 and gfx1100.
 */
#pragma once

#include "collective/PeerPushReduction.h"
#include "kernels/common/DeviceMoEFloatingMatrixDesc.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierCommon.cuh"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2
{
    struct DeviceMoELayerRuntime;
}

namespace llaminar2::rocm::grouped_verifier_hc_ffn
{
    using grouped_verifier::VerifierHCPrefixArgs;
    using grouped_verifier::VerifierMatrixOperand;
    using grouped_verifier::WeightEncoding;

    /** @brief Complete immutable invocation for one ROCm grouped verifier HC+FFN layer. */
    struct GroupedVerifierHCFFNInvocation
    {
        // Geometry & live row authority
        int row_capacity = 0;                     ///< Captured physical row capacity (2..16).
        const std::int32_t *live_rows = nullptr;  ///< Device-owned live row count; null => row_capacity.
        int num_experts = 512;                    ///< Total routed expert count E (<= 512).
        int top_k = 10;                           ///< Selected routes per row (<= 16).
        int routed_intermediate = 160;            ///< Participant-local routed F slice (multiple of 32).
        int shared_intermediate = 256;            ///< Participant-local shared F slice (multiple of 32).
        bool norm_topk_prob = true;               ///< Exact serial Top-K weight normalization flag.

        // Phases 1-3: HyperConnection prefix
        VerifierHCPrefixArgs hc{};

        // Phase 4: Router [E, H] (FP16 / FP32 / BF16) + Top-K
        VerifierMatrixOperand router_weights{};
        float *routing_indices_out = nullptr;     ///< [row_capacity, top_k] FP32 expert IDs.
        float *routing_weights_out = nullptr;     ///< [row_capacity, top_k] FP32 normalized weights.

        // Phase 5-6: Shared Expert FFN + Shared Input Gate
        VerifierMatrixOperand shared_gate{};      ///< [shared_intermediate, H] NativeQuantised + serial-M1 KB.
        VerifierMatrixOperand shared_up{};        ///< [shared_intermediate, H] NativeQuantised + serial-M1 KB.
        VerifierMatrixOperand shared_down{};      ///< [H, shared_intermediate] NativeQuantised + serial-M1 KB.
        const float *shared_gate_inp = nullptr;   ///< [H] FP32 shared expert gate vector.
        float *shared_gate_scratch = nullptr;     ///< Optional [row_capacity, shared_intermediate] FP32 scratch.
        float *shared_up_scratch = nullptr;       ///< Optional [row_capacity, shared_intermediate] FP32 scratch.
        float *shared_output = nullptr;           ///< [row_capacity, H] FP32 gated shared output.

        // Phase 5-6: Routed MoE Experts via live placement-epoch DeviceMoELayerRuntime
        DeviceMoELayerRuntime *runtime_layer = nullptr;
        int routed_gate_k_partitions = 1;         ///< Exact serial-M1 KB for routed Gate projection.
        int routed_up_k_partitions = 1;           ///< Exact serial-M1 KB for routed Up projection.
        int routed_down_k_partitions = 1;         ///< Exact serial-M1 KB for routed Down projection.
        std::uint64_t routed_gate_up_codebook_mask = 0; ///< Execution codebook bitmask for routed Gate/Up.
        std::uint64_t routed_down_codebook_mask = 0;    ///< Execution codebook bitmask for routed Down.
        DeviceMoEWeightFormat routed_weight_format = DeviceMoEWeightFormat::NativeQuantised; ///< Contiguous floating format for BF16/FP16/FP32 routed experts.

        // Phase 7: Outputs
        float *route_partials = nullptr;          ///< [row_capacity, top_k, H] FP32 weighted per-slot partials.
        float *routed_out = nullptr;              ///< [row_capacity, H] FP32 folded routed output.
        float *combined_out = nullptr;            ///< [row_capacity, H] FP32 routed + gated shared output.

        // Serial-graph-family overlaid scratch bank
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;

        // Optional inline Mode-1 P==4 2560-float PeerPush AllReduce on combined_out (60th-CTA epilogue)
        bool inline_out_peer_push_enabled = false;
        PeerPushBinding inline_out_peer_push{};

        // IQ lookup tables for universal / IQ codebook shards
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @brief Prepared resident launch admission for one ROCm grouped verifier HC+FFN layer. */
    struct GroupedVerifierHCFFNAdmission
    {
        GroupedVerifierHCFFNInvocation invocation{};
        const void *function = nullptr;
        unsigned grid_blocks = 0u;
        unsigned block_threads = 256u;
        int device_ordinal = -1;
        bool uses_general_compat_shard = false;
    };

    /** @brief Compute required scratch bytes for the grouped verifier HC+FFN megakernel. */
    [[nodiscard]] std::size_t groupedVerifierHCFFNScratchBytes(
        int row_capacity,
        int hidden,
        int low_rank,
        int num_experts,
        int top_k,
        int routed_intermediate,
        int shared_intermediate,
        bool floating_routed = false,
        bool floating_shared = false) noexcept;

    /**
     * @brief Device-free pure host kernel selector shared by admission and unit tests.
     *
     * Resolves the exact compiled specialized (1024-thread Compact8 / HCFFN16 / M1Q8) or
     * guarded compatibility-layer (`ShardGen`) kernel pointer without touching any GPU.
     */
    [[nodiscard]] const void *resolveROCmGroupedVerifierHCFFNKernel(
        const GroupedVerifierHCFFNInvocation &invocation,
        int arch_major,
        int warp_size,
        int cu_count,
        bool &needs_iq,
        bool &uses_compat) noexcept;

    /** @brief True iff the exact M=1 TP=4 HCFFN fast kernel supporting inline 2560-float PeerPush AR is selected. */
    [[nodiscard]] bool isROCmHCFFNM1TP4InlinePeerPushKernel(const void *fn) noexcept;

    /** @brief Validate, bind IQ tables, resolve occupancy-capped grid, and seal launch admission. */
    [[nodiscard]] hipError_t prepareROCmGroupedVerifierHCFFN(
        const GroupedVerifierHCFFNInvocation &invocation,
        int device_ordinal,
        GroupedVerifierHCFFNAdmission &admission) noexcept;

    /** @brief Launch the sealed grouped verifier HC+FFN megakernel on an exact non-null stream. */
    [[nodiscard]] hipError_t launchROCmGroupedVerifierHCFFN(
        const GroupedVerifierHCFFNAdmission &admission,
        hipStream_t stream) noexcept;

} // namespace llaminar2::rocm::grouped_verifier_hc_ffn
