/**
 * @file ROCmMappedGroupedVerifierHCFFN.h
 * @brief Single-kernel 256-thread persistent cooperative ROCm mapped-overlay Grouped Verifier
 *        (M=1..16) HC + Router + TopK + Inline CPU Ticket + Shared/Routed FFN megakernel.
 *
 * Collapses the entire Region-1 post-attention mapped continuation subgraph across
 * `M=1..16` grouped verifier rows into ONE resident cooperative megakernel launch per layer:
 *   - Phase 1: Multi-row 0-ULP HyperConnection prefix (`executeVerifierHCPrefix<-1, -1, true>`)
 *     covering optional `ResidualWrite`, `BranchRMSNorm`, optional `HC_Injection`,
 *     `HC_Down`, `/4-SiLU + TwoTermQ8`, `HC_Up`, `ResidualRead`, and Q8/half2 mixed staging
 *     across all 19 NativeQuantised codebooks in 3 barriers total.
 *   - Phase 2 + 3: Multi-row exact K_PART=8 FP16/FP32/BF16 Router, parallel 1-CTA-per-row
 *     canonical TopK + device runtime route-slot publication, tail sentinel clear, and
 *     zero-node inline early CPU dispatch ticket publication (wakes CPU immediately!).
 *   - Phase 4 + 5: Compact active local routed + shared 4-wave Gate/Up/SwiGLU and direct
 *     coalesced Down (`IntermediateShard` raw unweighted or `CompleteExpert` pre-weighted)
 *     plus remote-slot and tail-row zeroing.
 *
 * Guarantees strict 0-ULP (`memcmp == 0`) serial-row byte equivalence against M=1
 * `ROCmMappedRetainedHCFFN`, covers all 18+1 NativeQuantised codebooks via compile-time
 * specialized shards + dynamic compat, and enforces 0B spills on gfx906 & gfx1100.
 */
#pragma once

#include "ROCmFullNativeHCFFN.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/rocm/moe/ROCmMappedOverlayDeviceHelpers.cuh"
#include "kernels/rocm/moe/ROCmMappedOverlayReturnFoldGate.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierCommon.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace llaminar2::rocm
{
    /** @brief Supported router weight encodings for mapped grouped verifier HC/FFN. */
    enum class MappedGroupedRouterWeightType : std::uint8_t
    {
        FP16 = 0u,
        FP32 = 1u,
        BF16 = 2u,
    };

    /** @brief Compute total device scratch bytes needed for barrier + HC + router + gate partials. */
    inline constexpr std::size_t mappedGroupedVerifierHCFFNScratchBytes(
        int row_capacity,
        int hidden,
        int low_rank,
        int num_experts,
        int top_k,
        int routed_intermediate,
        int shared_intermediate,
        bool floating_routed = false,
        bool floating_shared = false) noexcept
    {
        using grouped_verifier::align64;
        const std::size_t m = static_cast<std::size_t>(row_capacity > 0 ? row_capacity : 1);
        const std::size_t e = static_cast<std::size_t>(num_experts > 0 ? num_experts : 1);
        const std::size_t k = static_cast<std::size_t>(top_k > 0 ? top_k : 1);
        const std::size_t fr = static_cast<std::size_t>(routed_intermediate > 0 ? routed_intermediate : 1);
        const std::size_t fs = static_cast<std::size_t>(shared_intermediate > 0 ? shared_intermediate : 1);
        const std::size_t h = static_cast<std::size_t>(hidden > 0 ? hidden : 64);
        std::size_t total = grouped_verifier::hcPrefixScratchBytes(row_capacity, hidden, low_rank);
        total += align64(m * e * sizeof(float));        // router_logits [M, E]
        total += align64(m * k * fr * sizeof(float));   // routed_gate_partials [M*K, Fr]
        total += align64(m * fs * sizeof(float));       // shared_gate_partials [M, Fs]
        // Also ensure scratch satisfies the 1024-thread HCFFN1024ScratchLayout (overlaid in
        // kPrefillHCFFNScratchBank -> zero extra VRAM).
        std::size_t total1024 = grouped_verifier::hcPrefixScratchBytes(row_capacity, hidden, low_rank);
        total1024 += align64(m * e * sizeof(float));
        total1024 += align64(m * sizeof(float));
        total1024 += align64(m * k * sizeof(std::int32_t));
        total1024 += align64(m * k * sizeof(float));
        total1024 += align64(m * k * sizeof(std::uint8_t));
        total1024 += align64(sizeof(std::uint32_t));
        total1024 += align64(m * k * sizeof(std::int32_t));
        total1024 += align64(m * k * sizeof(std::int32_t));
        total1024 += align64(m * k * m * sizeof(std::int16_t));
        total1024 += align64(m * k * fr * sizeof(std::int8_t));
        total1024 += align64(m * k * ((fr + 31u) >> 5u) * sizeof(float) * 2u);
        total1024 += align64(m * fs * sizeof(std::int8_t));
        total1024 += align64(m * ((fs + 31u) >> 5u) * sizeof(float) * 2u);
        total1024 += align64(m * h * sizeof(float));
        if (floating_routed)
            total1024 += align64(m * k * fr * sizeof(float));
        if (floating_shared)
            total1024 += align64(m * fs * sizeof(float));
        return total > total1024 ? total : total1024;
    }

    /** @brief Complete immutable invocation envelope for one ROCm mapped grouped verifier HC/FFN layer. */
    struct MappedGroupedVerifierHCFFNArgs
    {
        grouped_verifier::VerifierHCPrefixArgs hc{};
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0u;
        const std::int32_t *live_rows = nullptr; ///< Optional device live-row count (`nullptr` => `row_capacity`).
        int row_capacity = 1;                    ///< Physical row capacity `1..16`.

        DeviceMoELayerRuntime *runtime = nullptr;
        DeviceMoEIntermediateShardBinding original{};
        bool intermediate_shard_runtime = true; ///< True => `route_expert_ids`; false => CompleteExpert runtime mask.
        bool route_partials_unweighted = true;  ///< True => raw unweighted local slots; false => weight * down.

        const void *router_weights = nullptr;
        MappedGroupedRouterWeightType router_weight_type = MappedGroupedRouterWeightType::FP16;
        float *router_indices = nullptr;        ///< [M, K] FP32
        float *router_weights_output = nullptr; ///< [M, K] FP32
        int experts = 0;
        int top_k = 0;
        bool normalize_router_weights = false;
        bool observe_histogram = false;

        int routed_columns = 0;
        int shared_columns = 0;
        DeviceMoEWeightFormat routed_weight_format = DeviceMoEWeightFormat::NativeQuantised;
        DeviceNativeQuantisedMatrixDesc shared_gate{};
        DeviceNativeQuantisedMatrixDesc shared_up{};
        DeviceNativeQuantisedMatrixDesc shared_down{};
        grouped_verifier::VerifierMatrixOperand shared_gate_op{};
        grouped_verifier::VerifierMatrixOperand shared_up_op{};
        grouped_verifier::VerifierMatrixOperand shared_down_op{};
        ResidentMoEPartitionPolicy routed_gate_policy{};
        ResidentMoEPartitionPolicy routed_down_policy{};
        ResidentMoEPartitionPolicy shared_gate_policy{};
        ResidentMoEPartitionPolicy shared_down_policy{};
        ResidentMoEFFNExecutionMasks execution{};

        float *route_contributions = nullptr; ///< [M, K, H] FP32
        float *shared_output = nullptr;       ///< [M, H] FP32
        mapped_overlay_device::MappedTicketPublishDeviceArgs ticket_publish{};
        const mapped_overlay_return_fold_gate::MappedOverlayDispatchBatchLane *dispatch_batch_lanes = nullptr;
        std::uint32_t dispatch_batch_lane_count = 0u;
        std::uint32_t dynamic_lds_bytes = 0u; ///< Dynamic LDS bytes admitted by prepare().
        NativeEmbeddingIQTables iq_tables{};
    };
    static_assert(std::is_trivially_copyable_v<MappedGroupedVerifierHCFFNArgs>);

    /** @brief Cold-admitted ROCm mapped grouped verifier HC/FFN program handle. */
    struct PreparedMappedGroupedVerifierHCFFN
    {
        DeviceId device = DeviceId::invalid();
        std::uint64_t generation = 0u;
        const void *kernel_fn = nullptr;
        const void *chunk2_kernel_fn = nullptr; ///< Optional second-chunk (`rows 8..15`) 1024-thread kernel.
        unsigned grid = 0u;
        unsigned block_threads = 256u;
        unsigned dynamic_bytes = 0u;
        bool handles_inline_dispatch_batch = true;
        NativeCooperativeKernelResources resources{};
        NativeEmbeddingIQTables iq_tables{};
        bool is_compat = false;
    };

    /** @brief Lookup 1024-thread L1I-resident M=1 TP=4 (Fr=Fs=160, Q8_0) mapped fast kernel. */
    const void *fastMappedGroupedVerifierHCFFNM1TP4Q8Function(bool router_fp16) noexcept;

    /** @brief Lookup 1024-thread L1I-resident M=1 TP=4 Qwen4-35B (H=2048, Fr=Fs=128, Q8_0) mapped fast kernel. */
    const void *fastMappedGroupedVerifierHCFFNM1TP4Qwen4Q8Function(bool router_fp16) noexcept;

    /** @brief Lookup 1024-thread L1I-compact M=2..16 TP=4 Qwen4-35B (H=2048, Fr=Fs=128, Q8_0) mapped fast kernel. */
    const void *fastMappedGroupedVerifierHCFFNCompact8TP4Qwen4Q8Function(bool router_fp16) noexcept;
    /** @brief Lookup second-chunk (`rows 8..15`) companion kernel for `row_capacity == 9..16`. */
    const void *fastMappedGroupedVerifierHCFFNCompact8TP4Qwen4Q8Chunk2Function(bool router_fp16) noexcept;

    /** @brief Lookup 1024-thread L1I-compact M=2..8 TP=4 (Fr=Fs=160, Q8_0) mapped fast kernel. */
    const void *fastMappedGroupedVerifierHCFFNCompact8TP4Q8Function(bool router_fp16) noexcept;
    const void *fastMappedGroupedVerifierHCFFNCompact8TP4Q6KFunction(bool router_fp16) noexcept;

    /** @brief Lookup 1024-thread BF16/FP16/FP32 + Q8_0 mixed shard for mapped grouped verifier. */
    const void *fastMappedGroupedVerifierHCFFNShardFloatFunction(bool floating_routed) noexcept;

    /** @brief Lookup Shard 0 specializations (core K-quants & Q8_0). */
    const void *fastMappedGroupedVerifierHCFFNShard0Function(
        const ResidentMoEFFNExecutionMasks &execution) noexcept;
    /** @brief Lookup Shard 1 specializations (legacy & Q2_K/Q3_K/IQ4_NL/IQ4_XS mixed tuples). */
    const void *fastMappedGroupedVerifierHCFFNShard1Function(
        const ResidentMoEFFNExecutionMasks &execution) noexcept;
    /** @brief Lookup Shard 2a specializations (Unsloth IQ1/IQ2/IQ3/IQ4 mixed tuples + split 13/15x26). */
    const void *fastMappedGroupedVerifierHCFFNShard2aFunction(
        const ResidentMoEFFNExecutionMasks &execution) noexcept;
    /** @brief Lookup Shard 2b specializations (homogeneous IQ1/IQ2/IQ3/IQ4_XS/MXFP4/Q2_0). */
    const void *fastMappedGroupedVerifierHCFFNShard2bFunction(
        const ResidentMoEFFNExecutionMasks &execution) noexcept;
    /** @brief Dynamic all-codebook compatibility fallback for arbitrary unseen weight mixes. */
    const void *fastMappedGroupedVerifierHCFFNCompatFunction(
        const ResidentMoEFFNExecutionMasks &execution) noexcept;
    /** @brief Return true iff @p fn is the dynamic compatibility-layer entry. */
    bool isFastMappedGroupedVerifierHCFFNCompatFunction(const void *fn) noexcept;

    /** @brief Resolve a compile-time specialized grouped verifier kernel (nullptr if unspecialized). */
    inline const void *fastMappedGroupedVerifierHCFFNSpecializedFunction(
        const ResidentMoEFFNExecutionMasks &execution) noexcept
    {
        if (const void *fn = fastMappedGroupedVerifierHCFFNShard0Function(execution)) return fn;
        if (const void *fn = fastMappedGroupedVerifierHCFFNShard1Function(execution)) return fn;
        if (const void *fn = fastMappedGroupedVerifierHCFFNShard2aFunction(execution)) return fn;
        return fastMappedGroupedVerifierHCFFNShard2bFunction(execution);
    }

    /** @brief Resolve the exact all-codebook grouped verifier kernel (specialized first, compat last). */
    inline const void *fastMappedGroupedVerifierHCFFNKernelFunction(
        const ResidentMoEFFNExecutionMasks &execution) noexcept
    {
        if (const void *fn = fastMappedGroupedVerifierHCFFNSpecializedFunction(execution)) return fn;
        return fastMappedGroupedVerifierHCFFNCompatFunction(execution);
    }

    /**
     * @brief Validate geometry, resolve ordered-K policies, and admit the cooperative kernel cold.
     */
    PreparedMappedGroupedVerifierHCFFN prepareMappedGroupedVerifierHCFFN(
        DeviceId device,
        MappedGroupedVerifierHCFFNArgs &args,
        std::uint64_t generation,
        bool dispatch_batch_is_stage0 = false);

    /**
     * @brief Enqueue the single-kernel mapped grouped verifier HC/FFN megakernel on @p stream.
     */
    void launchMappedGroupedVerifierHCFFN(
        const PreparedMappedGroupedVerifierHCFFN &program,
        const MappedGroupedVerifierHCFFNArgs &args,
        void *stream,
        std::uint64_t generation);

} // namespace llaminar2::rocm
