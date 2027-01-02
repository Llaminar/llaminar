/**
 * @file CUDAMappedOverlayReturnFoldGate.h
 * @brief Persistent cooperative CUDA Region-2 megakernel and Stage-0 prelude for TieredOverlay.
 *
 * Collapses the entire post-attention continuation-root return path on `CUDA:0`
 * (per-lane mapped timeline acquire + return validation + remote return materialization +
 * node-local peer sparse acquire/stage/validate/canonical-fold + optional SharedExpertGate
 * + residual combine + peer epoch acknowledge + final-stage native invocation retirement)
 * into ONE capture-safe cooperative kernel launch per MoE layer (`O(1)` in remote lane count
 * `N` and node-local peer count `P`), eliminating all per-lane MEM_OP wait nodes and keeping
 * 48-layer `TieredOverlay` graphs well within both `<= 1,024` and `<= 416` compute-node budgets.
 *
 * Shared cleanly by BOTH:
 * - MainPrefill (`M = 1..512`, `FixedPoint32Adaptive16` and `FP32` canonical fold), and
 * - GroupedVerifier / Decode (`M = 1..16`, `FP32` strict ascending-slot `0-ULP` fold).
 */
#pragma once

#include "backends/DeviceId.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/moe/MoEOverlayNativeInvocationABI.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchangeABI.h"

#include <cstdint>

namespace llaminar2::cuda::mapped_overlay_return_fold_gate
{
    inline constexpr std::uint32_t kMaxInlineCanonicalTickets = 8u;

    /** @brief Immutable per-lane Stage-0 rearm + admission wait + grant-acquire descriptor. */
    struct MappedOverlayStage0Lane
    {
        MoEOverlayOriginalNativeBeginLaunch begin{};
        MoEOverlayActivationDispatchPackLaunch pack{};
        MoEOverlayActivationTimelineWaitDeviceBinding admission_wait{};
    };

    /** @brief Immutable per-lane mapped return acquire + consume descriptor. */
    struct MappedOverlayReturnLane
    {
        MoEOverlayActivationReturnConsumeLaunch packet{};
        MoEOverlayActivationTimelineWaitDeviceBinding wait{};
    };

    /**
     * @brief Complete capture-stable Region-2 Return + Canonical Route Fold + Shared Gate invocation.
     *
     * Supports arbitrary `row_capacity >= 1` (`M = 1..512+`), `0..N` remote mapped return lanes,
     * `0..P` node-local continuation peers (both direct-P2P and staged), both
     * `FixedPoint32Adaptive16` and `FP32` strict ascending-slot `0-ULP` fold, and optional fused
     * `SharedExpertGate` + `ResidualAdd` matching `shared_expert_gate_add_kernel` bit-for-bit.
     */
    struct MappedOverlayReturnFoldGateInvocation
    {
        int row_capacity = 0;                 ///< Admitted physical row capacity (`>= 1`).
        int top_k = 0;                        ///< Top-k routes per row (required when `has_route_fold`).
        int d_model = 0;                      ///< Hidden width per row (`>= 1`).
        const int *live_rows = nullptr;       ///< Optional device-owned live row count (nullptr -> `row_capacity`).

        const MappedOverlayReturnLane *return_lanes = nullptr; ///< Device array `[return_lane_count]`.
        std::int32_t *lane_valid = nullptr;                    ///< Device scratch `[return_lane_count]`.
        std::uint8_t *slot_remote_tag = nullptr;               ///< Optional `[row_capacity * top_k]` zero-copy direct-from-mapped remote slot tag (`0`=none, `(li+1)|wide_bit`).
        std::uint32_t return_lane_count = 0u;                  ///< Number of remote mapped return lanes (`>= 0`).
        bool retire_final_stage = false;                       ///< True on final MoE layer to publish native receipts.

        MoEOverlayCanonicalRouteTicketConsumeLaunch canonical_tickets[kMaxInlineCanonicalTickets]{};
        /** Number of inline colocated CPU canonical tickets (`0..8`). A raw cohort takes them only with
         * `live_rows`: the control node that sizes its grid is also the one that awaits the CPU. */
        std::uint32_t canonical_ticket_count = 0u;

        bool has_route_fold = false;                           ///< Perform node-local peer consume + canonical fold.
        bool prefolded_cohort_rows = false;                    ///< ContinuationCohort peers publish pre-weighted `[M, H]` row sums instead of `[M*K, H]` raw slots.
        MoENodeLocalRouteConsumeLaunch route_consume{};        ///< Canonical route consume descriptor (0..P peers).
        /** In-place collective destination instead of a dense fold. Only GPU-owned
         * slots are reduced. The original CPU packet values are never modified. */
        float *cohort_slot_sums = nullptr;

        bool has_shared_gate = false;                          ///< Fuse SharedExpertGate + ResidualAdd into output.
        bool fuse_peer_shared_reduce = false;                  ///< Reduce node-local peer `shared_payload` into `shared_output` before gating.
        const float *normalized_input = nullptr;               ///< `[row_capacity, d_model]` norm output for gate dot.
        const float *shared_gate_inp = nullptr;                ///< `[d_model]` shared expert gate weight vector.
        const float *routed_residual = nullptr;                ///< Optional routed input when `!has_route_fold`.
        float *shared_output = nullptr;                        ///< `[row_capacity, d_model]` in/out (gated in place).
        float *combined_output = nullptr;                      ///< `[row_capacity, d_model]` routed + gated_shared.
        float *gate_factors_scratch = nullptr;                 ///< Device scratch `[row_capacity]` for sigmoid gates.

        bool fuse_direct_p2p_broadcast = false;                ///< Stream `combined_output` over direct P2P TX during Phase 3.
        bool direct_p2p_broadcast_fp16 = false;                ///< True: RN FP32->FP16->FP32 (upper-half P2P TX); False: lossless FP32.
        MoENodeLocalDensePublicationDeviceBinding dense_pub{}; ///< Root dense publication binding (incl. local-VRAM direct-P2P mailboxes).
    };

    /** @brief Capture-stable 1-kernel non-root peer sparse route + shared-partial publisher. */
    struct MappedOverlayPeerPublishInvocation
    {
        MoENodeLocalRoutePublishLaunch publish{};
        const float *peer_shared_output = nullptr;
        const float *cohort_route_weights = nullptr; ///< Optional `[row_capacity * top_k]` weights when `prefolded_cohort_rows` is true.
        const int *live_rows = nullptr;
        std::uint64_t *epoch_slot = nullptr;
        int row_capacity = 0;
        int top_k = 0;
        int d_model = 0;
        bool prefolded_cohort_rows = false;
    };

    /**
     * @brief Capture-stable non-root peer receiver for overlapped direct-P2P combined broadcast.
     *
     * Optionally executes the non-root peer sparse route + shared-partial publish in Phase 1
     * (`has_peer_publish == true`) before publishing this peer's `combined_output` VRAM mailbox,
     * polling its local-VRAM `done_epoch` with zero host-RAM reads, and unpacking/tail-zeroing
     * `[0 .. cap_elems)` in one cooperative kernel.
     */
    struct MappedOverlayPeerReceiveCombinedInvocation
    {
        int row_capacity = 0;                                  ///< Admitted physical row capacity (`>= 1`).
        int d_model = 0;                                       ///< Hidden width per row (`>= 1`).
        const int *live_rows = nullptr;                        ///< Optional device-owned live row count (nullptr -> `row_capacity`).
        float *combined_output = nullptr;                      ///< `[row_capacity, d_model]` peer FP32 output buffer.
        bool use_fp16 = false;                                 ///< True: unpack RN FP16 from upper half; False: FP32 already written directly.
        MoENodeLocalDensePublicationDeviceBinding dense_pub{}; ///< Peer dense publication binding (incl. local-VRAM direct-P2P mailboxes).
        bool has_peer_publish = false;                         ///< True: execute `peer_publish` before waiting for combined broadcast.
        MappedOverlayPeerPublishInvocation peer_publish{};     ///< Optional fused peer sparse route + shared-partial publish payload.
    };

    /**
     * @brief Stage-0 batched native rearm + mapped admission wait + cold grant acquisition.
     *
     * Launches ONE kernel (`<<<lane_count, 64>>>`) once before Layer-0 Region 1 so all `N`
     * remote lanes rearm concurrently, acquire their admission timeline without MEM_OP nodes,
     * and populate their device-local grants outside hot per-layer megakernel shards.
     */
    bool launchCUDAMappedOverlayStage0BeginAndAcquireBatch(
        DeviceId device,
        const MappedOverlayStage0Lane *d_lanes,
        std::uint32_t lane_count,
        void *stream);

    /**
     * @brief Stage-0 batched native rearm ONLY (`<<<lane_count, 64>>>`), without grant acquire.
     *
     * Provided for callers whose own Stage-0 dispatch kernel performs admission wait and grant
     * acquisition independently (e.g., GroupedVerifier Region 1).
     */
    bool launchCUDAMappedOverlayBeginOriginalInvocationBatch(
        DeviceId device,
        const MoEOverlayOriginalNativeBeginLaunch *d_launches,
        std::uint32_t lane_count,
        void *stream);

    /**
     * @brief Validate geometry and pre-warm cooperative occupancy cache before capture.
     */
    bool prepareCUDAMappedOverlayReturnFoldGate(
        DeviceId device,
        const MappedOverlayReturnFoldGateInvocation &inv,
        std::uint64_t workspace_generation);

    /**
     * @brief Launch the persistent cooperative Region-2 Return + Fold + SharedGate megakernel.
     *
     * Enqueues exactly ONE capture-safe cooperative kernel on the caller's exact non-null stream.
     * A raw cohort with a device row count adds one control kernel, which awaits the inline CPU
     * tickets and sizes the cooperative grid from live rows.
     */
    bool launchCUDAMappedOverlayReturnFoldGate(
        DeviceId device,
        const MappedOverlayReturnFoldGateInvocation &inv,
        void *stream);

    /** @brief Validate peer publish geometry and pre-warm cooperative occupancy cache before capture. */
    bool prepareCUDAMappedOverlayPeerPublish(
        DeviceId device,
        const MappedOverlayPeerPublishInvocation &inv,
        std::uint64_t workspace_generation);

    /** @brief Launch the 1-kernel cooperative non-root peer sparse route + shared-partial publisher. */
    bool launchCUDAMappedOverlayPeerPublish(
        DeviceId device,
        const MappedOverlayPeerPublishInvocation &inv,
        void *stream);

    /**
     * @brief Validate peer receive geometry and pre-warm cooperative occupancy cache before capture.
     */
    bool prepareCUDAMappedOverlayPeerReceiveCombined(
        DeviceId device,
        const MappedOverlayPeerReceiveCombinedInvocation &inv,
        std::uint64_t workspace_generation);

    /**
     * @brief Launch the non-root peer receiver for overlapped direct-P2P combined broadcast.
     *
     * Enqueues exactly ONE capture-safe cooperative kernel on the caller's exact non-null stream.
     */
    bool launchCUDAMappedOverlayPeerReceiveCombined(
        DeviceId device,
        const MappedOverlayPeerReceiveCombinedInvocation &inv,
        void *stream);
} // namespace llaminar2::cuda::mapped_overlay_return_fold_gate
