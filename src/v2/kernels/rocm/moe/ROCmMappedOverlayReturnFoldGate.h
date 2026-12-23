/**
 * @file ROCmMappedOverlayReturnFoldGate.h
 * @brief Persistent cooperative ROCm Region-2 Return + Peer Sparse Fold + SharedGate megakernel ABI.
 *
 * Collapses the entire post-return mapped-overlay completion chain into ONE
 * O(1)-in-lanes persistent cooperative HIP kernel per layer across M=1..512:
 *   - 0..L mapped remote GPU return lanes (timeline wait + validate + materialize
 *     in FP32 or FixedPoint32Adaptive16 + final-stage native retirement)
 *   - 0..T colocated CPU canonical-route return tickets (await + materialize +
 *     acknowledge in FP32 or FixedPoint32Adaptive16)
 *   - 0..P node-local continuation peer sparse lanes (acquire + stage + validate
 *     + exact ascending 0..top_k-1 FP32 / ContinuationCohort / FixedPoint32 fold
 *     + release-acknowledge)
 *   - Optional fused SharedExpertGate (exact 256-lane `gateValue256` +
 *     `device_fp32_contract::multiply/add` -> `combined_output`)
 *
 * Also exposes:
 *   - `launchROCmMappedOverlayBeginOriginalInvocationBatch`: 1-kernel Stage-0
 *     rearm across all remote mapped lanes (O(1) across 48 layers).
 *   - `launchROCmMappedOverlayDispatchPackBatch`: 1-kernel O(1)-in-lanes
 *     cooperative multi-lane mapped dispatch pack + release for ROCm -> CUDA.
 *   - `prepareROCmMappedOverlayPeerPublish` / `launchROCmMappedOverlayPeerPublish`:
 *     1-kernel cooperative NonRootParticipant peer sparse route publish
 *     (collapsing begin + payload + finish from 3 kernels/layer to 1).
 */
#pragma once

#include "backends/DeviceId.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/moe/MoEOverlayNativeInvocationABI.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchangeABI.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::mapped_overlay_return_fold_gate
{
    inline constexpr std::uint32_t kMaxInlineCanonicalTickets = 8u;
    inline constexpr std::size_t kBarrierStateBytes = 512u; ///< 16 phases * 4 uint32 words + margin.

    /** @brief Frozen invocation for ONE O(1)-in-lanes ROCm Region-2 ReturnFoldGate layer. */
    struct MappedOverlayReturnFoldGateInvocation
    {
        // Geometry & live row authority
        std::uint32_t physical_rows = 0u;
        const std::int32_t *live_rows = nullptr; ///< Optional device live-row scalar (for SharedGate).
        std::uint32_t top_k = 0u;
        std::uint32_t d_model = 0u;

        // 0..L mapped remote GPU return lanes (device array of MoEOverlayActivationSingleRowReturnConsumeLaunch
        // carrying both `packet` and `acquire` timeline binding, valid for M=1..512!)
        const MoEOverlayActivationSingleRowReturnConsumeLaunch *remote_lanes = nullptr;
        std::int32_t *remote_lane_valid = nullptr;
        std::uint32_t remote_lane_count = 0u;
        bool retire_remote_lanes_on_final_stage = false;

        // 0..T colocated CPU canonical-route return tickets (inline fixed array <= 8)
        MoEOverlayCanonicalRouteTicketConsumeLaunch canonical_tickets[kMaxInlineCanonicalTickets]{};
        std::uint32_t canonical_ticket_count = 0u;

        // 0..P node-local continuation peer sparse lanes (RootOwner)
        const MoENodeLocalRoutePeerDeviceBinding *peers = nullptr;
        std::uint32_t peer_count = 0u;
        MoEDomainRouteAssignmentLedger domain_assignment{};
        MoEExternalCanonicalRouteSource external_route_source =
            MoEExternalCanonicalRouteSource::Unspecified;
        std::int32_t root_participant = -1;
        MoENodeLocalRouteOwnership ownership =
            MoENodeLocalRouteOwnership::ExclusiveParticipant;
        const float *cohort_route_weights = nullptr;
        std::uint32_t cohort_route_capacity = 0u;
        bool prefolded_cohort_rows = false; ///< Prefill ContinuationCohort: peers publish pre-weighted [M, H] row sums instead of [M*K, H] slots.
        MoENodeLocalRoutePayloadPrecision payload_precision =
            MoENodeLocalRoutePayloadPrecision::FP32;
        std::int32_t *validation_status = nullptr;

        // Canonical bank & routed fold output
        float *canonical_route_contributions = nullptr; ///< [physical_rows, top_k, d_model]
        float *routed_output = nullptr;                 ///< [physical_rows, d_model]

        // Optional fused SharedExpertGate (when adjacent after ordered_reduce, e.g. ROCm -> CUDA)
        bool fuse_shared_expert_gate = false;
        bool fuse_peer_shared_reduce = false;           ///< Sum peer `shared_payload` into `shared_output` in ascending rank order.
        const float *shared_gate_input = nullptr;       ///< [physical_rows, d_model] normalized hidden
        const float *shared_gate_weights = nullptr;     ///< [d_model] FP32 gate_inp
        float *shared_output = nullptr;                 ///< [physical_rows, d_model] gated in-place
        float *combined_output = nullptr;               ///< [physical_rows, d_model] routed + gated shared

        // Optional fused mapped dense broadcast of `combined_output` to continuation peers
        bool fuse_mapped_dense_broadcast = false;
        bool dense_pub_fp16 = false;
        MoENodeLocalDensePublicationDeviceBinding dense_pub{};
        /** Optional root-VRAM pointer table (`dense_pub.peer_count` entries) for ROCm PeerPush dense broadcast. */
        float *const *dense_pub_peer_push_payloads = nullptr;

        // Persistent zero-initialized barrier words (>= kBarrierStateBytes)
        std::uint32_t *barrier_state = nullptr;
    };

    /** @brief Prepared cold launch admission for Region-2 ReturnFoldGate. */
    struct MappedOverlayReturnFoldGateAdmission
    {
        DeviceId device = DeviceId::invalid();
        std::uint64_t generation = 0u;
        MappedOverlayReturnFoldGateInvocation invocation{};
        const void *kernel_fn = nullptr;
        unsigned grid_blocks = 0u;
        unsigned block_threads = 256u;
    };

    /** @brief Prepared cold launch admission for NonRootParticipant 1-kernel peer sparse publish. */
    struct MappedOverlayPeerPublishAdmission
    {
        DeviceId device = DeviceId::invalid();
        std::uint64_t generation = 0u;
        MoENodeLocalRoutePublishLaunch launch{};
        const float *shared_output = nullptr; ///< Optional peer partial shared_output `[physical_rows, d_model]`
        const float *shared_gate_input = nullptr; ///< Optional replicated `mixed_out` for fused CombinedFP16 peer publish
        const float *shared_gate_weights = nullptr; ///< Optional replicated `ffn_gate_inp_shexp.weight`
        const std::int32_t *live_rows = nullptr;
        std::uint32_t physical_rows = 0u;
        const float *cohort_route_weights = nullptr;
        std::uint32_t top_k = 0u;
        bool prefolded_cohort_rows = false;
        bool prefill_peer_fp16 = false;
        std::uint32_t *barrier_state = nullptr;
        std::uint32_t *routes_ready_flag = nullptr;
        bool co_resident_launch = false;
        unsigned grid_blocks = 0u;
        unsigned block_threads = 256u;
    };

    /** @brief Capture-stable non-root peer receiver for fused mapped dense combined broadcast. */
    struct MappedOverlayPeerReceiveCombinedInvocation
    {
        std::uint32_t physical_rows = 0u;
        std::uint32_t d_model = 0u;
        const std::int32_t *live_rows = nullptr;
        float *combined_output = nullptr;
        bool dense_pub_fp16 = false;
        MoENodeLocalDensePublicationDeviceBinding dense_pub{};
        std::uint32_t *barrier_state = nullptr;
    };

    /** @brief Prepared cold launch admission for non-root peer combined broadcast receiver. */
    struct MappedOverlayPeerReceiveCombinedAdmission
    {
        DeviceId device = DeviceId::invalid();
        std::uint64_t generation = 0u;
        MappedOverlayPeerReceiveCombinedInvocation invocation{};
        unsigned grid_blocks = 0u;
        unsigned block_threads = 256u;
    };

    /** @brief Prepared cold launch admission for fused NonRootParticipant publish+receive exchange (M <= 16). */
    struct MappedOverlayPeerExchangeAdmission
    {
        DeviceId device = DeviceId::invalid();
        std::uint64_t generation = 0u;
        MoENodeLocalRoutePublishLaunch launch{};
        const float *shared_output = nullptr;
        const std::int32_t *live_rows = nullptr;
        std::uint32_t physical_rows = 0u;
        const float *cohort_route_weights = nullptr;
        std::uint32_t top_k = 0u;
        bool prefolded_cohort_rows = false;
        MappedOverlayPeerReceiveCombinedInvocation receive{};
        std::uint32_t *barrier_state = nullptr;
        unsigned grid_blocks = 0u;
        unsigned block_threads = 256u;
    };

    /** @brief Frozen multi-lane mapped dispatch batch descriptor (1-kernel O(1) in L). */
    struct MappedOverlayDispatchBatchLane
    {
        MoEOverlayActivationDispatchPackLaunch pack{};
        MoEOverlayActivationTimelinePublishDeviceBinding publish{};
        MoEOverlayActivationTimelineWaitDeviceBinding stage0_admission_wait{};
        bool wait_stage0_admission = false;
    };

    /** @brief Prepared cold launch admission for 1-kernel O(1)-in-lanes dispatch pack batch. */
    struct MappedOverlayDispatchBatchAdmission
    {
        DeviceId device = DeviceId::invalid();
        std::uint64_t generation = 0u;
        const MappedOverlayDispatchBatchLane *lanes = nullptr;
        std::uint32_t lane_count = 0u;
        std::uint32_t physical_rows = 0u;
        std::uint32_t *barrier_state = nullptr;
        std::uint32_t *routes_ready_flag = nullptr;
        bool co_resident_launch = false;
        unsigned grid_blocks = 0u;
        unsigned block_threads = 256u;
    };

    /** @brief Admit and size the Region-2 ReturnFoldGate cooperative megakernel cold. */
    MappedOverlayReturnFoldGateAdmission prepareROCmMappedOverlayReturnFoldGate(
        DeviceId device,
        const MappedOverlayReturnFoldGateInvocation &invocation,
        std::uint64_t workspace_generation);

    /** @brief Launch the prepared Region-2 ReturnFoldGate megakernel on an exact non-null stream. */
    void launchROCmMappedOverlayReturnFoldGate(
        const MappedOverlayReturnFoldGateAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation);

    /** @brief Admit and size the 1-kernel NonRootParticipant peer sparse publish megakernel cold. */
    MappedOverlayPeerPublishAdmission prepareROCmMappedOverlayPeerPublish(
        DeviceId device,
        const MoENodeLocalRoutePublishLaunch &launch,
        std::uint32_t *barrier_state,
        std::uint64_t workspace_generation,
        const float *shared_output = nullptr,
        const std::int32_t *live_rows = nullptr,
        std::uint32_t physical_rows = 0u,
        const float *cohort_route_weights = nullptr,
        std::uint32_t top_k = 0u,
        bool prefolded_cohort_rows = false,
        bool prefill_peer_fp16 = false,
        const float *shared_gate_input = nullptr,
        const float *shared_gate_weights = nullptr);

    /** @brief Launch the prepared 1-kernel NonRootParticipant peer sparse publish megakernel. */
    void launchROCmMappedOverlayPeerPublish(
        const MappedOverlayPeerPublishAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation);

    /** @brief Admit and size the 1-kernel NonRootParticipant mapped dense combined broadcast receiver cold. */
    MappedOverlayPeerReceiveCombinedAdmission prepareROCmMappedOverlayPeerReceiveCombined(
        DeviceId device,
        const MappedOverlayPeerReceiveCombinedInvocation &invocation,
        std::uint64_t workspace_generation);

    /** @brief Launch the prepared NonRootParticipant mapped dense combined broadcast receiver. */
    void launchROCmMappedOverlayPeerReceiveCombined(
        const MappedOverlayPeerReceiveCombinedAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation);

    /** @brief Admit and size the fused 1-kernel NonRootParticipant publish+receive exchange (M <= 16). */
    MappedOverlayPeerExchangeAdmission prepareROCmMappedOverlayPeerExchange(
        DeviceId device,
        const MoENodeLocalRoutePublishLaunch &launch,
        const MappedOverlayPeerReceiveCombinedInvocation &receive,
        std::uint32_t *barrier_state,
        std::uint64_t workspace_generation,
        const float *shared_output = nullptr,
        const std::int32_t *live_rows = nullptr,
        std::uint32_t physical_rows = 0u,
        const float *cohort_route_weights = nullptr,
        std::uint32_t top_k = 0u,
        bool prefolded_cohort_rows = false);

    /** @brief Launch the prepared fused 1-kernel NonRootParticipant publish+receive exchange. */
    void launchROCmMappedOverlayPeerExchange(
        const MappedOverlayPeerExchangeAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation);

    /** @brief Admit and size the 1-kernel O(1)-in-lanes mapped dispatch pack batch megakernel cold. */
    MappedOverlayDispatchBatchAdmission prepareROCmMappedOverlayDispatchPackBatch(
        DeviceId device,
        const MappedOverlayDispatchBatchLane *lanes,
        std::uint32_t lane_count,
        std::uint32_t physical_rows,
        std::uint32_t *barrier_state,
        std::uint64_t workspace_generation,
        std::uint32_t *routes_ready_flag = nullptr,
        bool co_resident_launch = false);

    /** @brief Launch the prepared 1-kernel O(1)-in-lanes mapped dispatch pack batch megakernel. */
    void launchROCmMappedOverlayDispatchPackBatch(
        const MappedOverlayDispatchBatchAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation);

    /**
     * @brief Launch 1-kernel Stage-0 batch rearm across all remote mapped lanes.
     * @param device_launches Device pointer to @p lane_count `MoEOverlayOriginalNativeBeginLaunch` items.
     */
    bool launchROCmMappedOverlayBeginOriginalInvocationBatch(
        const MoEOverlayOriginalNativeBeginLaunch *device_launches,
        std::uint32_t lane_count,
        int device_ordinal,
        void *stream);

    /** @brief Persistent non-null secondary stream + fork/join events for co-resident PrefillHCFFN overlap. */
    struct MappedOverlayCoResidentOverlapHandles
    {
        int device_ordinal = -1;
        void *overlap_stream = nullptr;
        void *fork_event = nullptr;
        void *join_event = nullptr;

        [[nodiscard]] bool valid() const noexcept
        {
            return device_ordinal >= 0 && overlap_stream != nullptr &&
                   fork_event != nullptr && join_event != nullptr;
        }
    };

    /** @brief Create persistent non-null overlap stream + fork/join events cold (outside graph capture). */
    MappedOverlayCoResidentOverlapHandles createROCmMappedOverlayCoResidentOverlap(int device_ordinal);

    /** @brief Destroy persistent overlap stream + fork/join events safely. */
    void destroyROCmMappedOverlayCoResidentOverlap(MappedOverlayCoResidentOverlapHandles &handles) noexcept;

    /** @brief Record fork event on @p primary_stream and make @p handles.overlap_stream wait on it. */
    void forkROCmMappedOverlayCoResidentOverlap(
        const MappedOverlayCoResidentOverlapHandles &handles,
        void *primary_stream);

    /** @brief Record join event on @p handles.overlap_stream and make @p primary_stream wait on it. */
    void joinROCmMappedOverlayCoResidentOverlap(
        const MappedOverlayCoResidentOverlapHandles &handles,
        void *primary_stream);

} // namespace llaminar2::rocm::mapped_overlay_return_fold_gate
