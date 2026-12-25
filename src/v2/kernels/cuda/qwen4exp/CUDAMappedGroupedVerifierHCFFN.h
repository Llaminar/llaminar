/**
 * @file CUDAMappedGroupedVerifierHCFFN.h
 * @brief Host admission and launch ABI for persistent cooperative CUDA TieredOverlay
 *        Continuation M = 1..16 Grouped Verifier HC+MoE FFN (Region 1 megakernel).
 *
 * Collapses participant-local pre-collective MoE work on TieredOverlay continuation
 * GPUs (`2xCUDA+4xROCm`, `1xCUDA+NxROCm`, `2xCUDA+2xCPU`, etc.) into one resident
 * cooperative kernel per layer:
 *   Phase 1: HC Write + BranchRMSNorm + optional Injection + HCDown + HCUp + HCRead + Q8
 *   Phase 2: WideFP16/FP32/BF16 Router + Top-K + softmax/norm + DeviceMoELayerRuntime ledger
 *            publication (overlapped with Shared Gate/Up)
 *   Phase 2b (CUDA root, optional inline): O(1)-in-lanes multi-lane mapped DispatchPackBatch
 *            (optional stage-0 OriginalNativeBegin + admission wait + metadata compaction +
 *             compact or shared-physical union hidden copy + 1 system fence + timeline release)
 *   Phase 3: Shared Down (-> shared_output) + Local Routed Gate/Up/SwiGLU-Q8/Down
 *            (-> DenseOriginalRouteSlots `route_partials`, Raw or Preweighted `__fmul_rn`,
 *             with non-local slots strictly zeroed)
 *   Phase 3c (CUDA non-root peer, optional inline): MappedSparse node-local route publish
 *
 * Strictly 0-ULP serial-row byte equivalent across all 19 NativeQuantised codebooks + Q8_0,
 * zero host mirrors, zero blocking syncs, zero hot-path allocations, and 0B register spills.
 */
#pragma once

#include "backends/DeviceId.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/moe/MoEOverlayNativeInvocationABI.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchangeABI.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/common/DeviceMoEFloatingMatrixDesc.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.h"
#include "kernels/cuda/qwen4exp/CUDAMappedOverlayDeviceHelpers.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn
{
    using grouped_verifier::kMaxVerifierRows;
    using grouped_verifier::VerifierProjection;
    using retained_prefill::alignUp64;
    using retained_prefill::PrefillMatrixOperand;
    using retained_prefill::WeightEncoding;
    using retained_prefill_hc_ffn::PrefillHCFFNCodebookShard;
    using retained_prefill_hc_ffn::selectPrefillHCFFNCodebookShard;

    /** @brief Canonical route-slot scaling policy published to `route_partials`. */
    enum class MappedRoutePublicationMode : std::uint8_t
    {
        Raw = 0,         ///< Publish unweighted expert Down rows (cohort root applies router weights).
        Preweighted = 1, ///< Publish `__fmul_rn(route_weight, down_row)` for local slots and `0.0f` for non-local slots.
    };

    /** @brief Runtime placement bank layout consumed by router ledger publication. */
    enum class MappedRuntimeProjectionKind : std::uint8_t
    {
        WholeExpert = 0,       ///< Apportioned whole-expert bank (`bank.experts[eid].owner_participant`).
        IntermediateShard = 1, ///< Intermediate-shard fragment bank (`intermediate_shard` cohort table).
    };

    /**
     * @brief Device-resident per-remote-lane descriptor for inline Region-1 dispatch pack.
     *
     * Stored in one immutable persistent device array per layer so Region 1 stays strictly
     * O(1) kernels across arbitrary remote follower counts (`N = 0, 1, 2, 4, 8, ...`).
     */
    struct MappedDispatchLaneDescriptor
    {
        MoEOverlayActivationDispatchPackLaunch packet{};
        MoEOverlayActivationTimelinePublishDeviceBinding publication{};
        MoEOverlayActivationTimelineWaitDeviceBinding admission_wait{};
        MoEOverlayOriginalNativeBeginLaunch begin_original{};
        std::uint8_t has_begin_original = 0u;
        std::uint8_t has_admission_wait = 0u;
        std::uint8_t publishes_shared_hidden = 0u;
        std::uint8_t uses_shared_physical_hidden = 0u;
    };
    static_assert(std::is_trivially_copyable_v<MappedDispatchLaneDescriptor>);

    /** @brief Complete immutable M = 1..16 TieredOverlay Continuation HC+MoE FFN Region-1 invocation. */
    struct MappedGroupedVerifierHCFFNInvocation
    {
        int row_capacity = 16;
        const std::int32_t *live_rows = nullptr;
        int hidden = 2560;
        int low_rank = 320;
        int num_experts = 512;
        int top_k = 10;
        int routed_intermediate = 160;
        int shared_intermediate = 256;
        float hc_eps = 1e-6f;
        bool norm_topk_prob = true;

        MappedRoutePublicationMode route_publication = MappedRoutePublicationMode::Preweighted;
        MappedRuntimeProjectionKind runtime_projection = MappedRuntimeProjectionKind::WholeExpert;
        bool publish_runtime_route_ledger = false;
        bool filter_to_local_runtime_experts = true;
        bool retain_routes_for_deferred_commit = false;
        bool collect_decode_histogram = false;

        bool has_previous_write = false;
        const float *prev_write_residual = nullptr;
        const float *prev_write_block = nullptr;
        const float *prev_write_gates = nullptr;
        float *trunk_out = nullptr;
        const float *hc_norm_gain = nullptr;
        float *hc_normalized_out = nullptr;
        PrefillMatrixOperand hc_injection{};
        VerifierProjection hc_injection_quant{};
        float *hc_injection_out = nullptr;
        VerifierProjection hc_down{};
        float *hc_activated_down_out = nullptr;
        DeviceNativeQuantisedMatrixDesc hc_up_weights{};
        PrefillMatrixOperand hc_up_float{};
        float *hc_read_logits_out = nullptr;
        float *hc_mixed_out = nullptr;

        PrefillMatrixOperand router_weights_alt{};
        float *routing_indices_out = nullptr;
        float *routing_weights_out = nullptr;

        VerifierProjection shared_gate{};
        VerifierProjection shared_up{};
        VerifierProjection shared_down{};
        float *shared_output = nullptr;

        DeviceMoELayerRuntime *runtime_layer = nullptr;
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
        bool routed_has_floating = false;
        int routed_gate_up_k_partitions = 16;
        int routed_down_k_partitions = 1;

        float *route_partials = nullptr;

        /** Optional device-resident inline colocated-CPU dispatch ticket publication (continuation root only). */
        const mapped_overlay::MappedTicketPublishBinding *ticket_publish = nullptr;

        /** Optional inline multi-lane remote dispatch batch (continuation root only). */
        const MappedDispatchLaneDescriptor *dispatch_lanes = nullptr;
        std::uint32_t dispatch_lane_count = 0u;
        bool dispatch_has_begin_original = false;
        bool dispatch_uses_shared_physical_hidden = false;

        /** Optional inline node-local peer sparse route publish (non-root peer only). */
        bool has_node_local_publish = false;
        bool node_local_publish_shared = false;
        MoENodeLocalRoutePublishLaunch node_local_publish{};

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[19] = {};
    };
    static_assert(std::is_trivially_copyable_v<MappedGroupedVerifierHCFFNInvocation>);

    /** @brief Compute exact 64B-aligned overlaid scratch offsets for Region-1 Mapped Grouped Verifier. */
    [[nodiscard]] inline std::size_t populateCUDAMappedGroupedVerifierHCFFNScratchOffsets(
        int row_capacity,
        int hidden,
        int low_rank,
        int num_experts,
        int top_k,
        int routed_intermediate,
        int shared_intermediate,
        std::size_t (&off)[19]) noexcept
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
        alloc(0,  M * (4u * H) * sizeof(std::int8_t));
        alloc(1,  M * (4u * H / 32u) * sizeof(float));
        alloc(2,  M * R * sizeof(std::int8_t));
        alloc(3,  M * (R / 32u) * sizeof(float));
        alloc(4,  M * R * sizeof(std::int8_t));
        alloc(5,  M * (R / 32u) * sizeof(float));
        alloc(6,  M * H * sizeof(std::int8_t));
        alloc(7,  M * (H / 32u) * sizeof(float));
        alloc(8,  0u);
        alloc(9,  M * sizeof(float));
        alloc(10, M * E * sizeof(float));
        alloc(11, E * sizeof(std::uint32_t));
        alloc(12, (E + 1u) * sizeof(std::uint32_t));
        alloc(13, E * sizeof(std::int32_t));
        alloc(14, (MK + 8u) * sizeof(std::int32_t));
        alloc(15, std::max(M * Fs, MK * Fr) * sizeof(std::int8_t));
        alloc(16, std::max(M * (Fs / 32u), MK * (Fr / 32u)) * sizeof(float));
        alloc(17, std::max(M * Fs, MK * Fr) * 2u * sizeof(float));
        alloc(18, 64u); // Grid-shared protocol scratch (node-local publish next_epoch & ready flag).
        return cur;
    }

    [[nodiscard]] inline std::size_t mappedGroupedVerifierHCFFNScratchBytes(
        int row_capacity, int hidden, int low_rank, int num_experts, int top_k,
        int routed_intermediate, int shared_intermediate) noexcept
    {
        std::size_t off[19]{};
        return populateCUDAMappedGroupedVerifierHCFFNScratchOffsets(
            row_capacity, hidden, low_rank, num_experts, top_k,
            routed_intermediate, shared_intermediate, off);
    }

    /** @brief Admitted cooperative launch bundle for Region-1 Mapped Grouped Verifier HC+MoE FFN. */
    struct MappedGroupedVerifierHCFFNAdmission
    {
        MappedGroupedVerifierHCFFNInvocation invocation{};
        NativeCooperativeKernelAdmission native;
        unsigned grid = 0u;
        PrefillHCFFNCodebookShard shard = PrefillHCFFNCodebookShard::GeneralCompat;
        bool uses_m1_kernel = false;
    };

    /**
     * @brief Validate operands, resolve the specialized or GeneralCompat codebook shard,
     *        and admit the cooperative launch on @p device.
     */
    [[nodiscard]] MappedGroupedVerifierHCFFNAdmission prepareCUDAMappedGroupedVerifierHCFFN(
        DeviceId device,
        MappedGroupedVerifierHCFFNInvocation invocation,
        std::uint64_t workspace_generation);

    /**
     * @brief Enqueue the admitted persistent Region-1 megakernel on an exact non-null CUDA stream.
     */
    void launchCUDAMappedGroupedVerifierHCFFN(
        const MappedGroupedVerifierHCFFNAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation);
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn
