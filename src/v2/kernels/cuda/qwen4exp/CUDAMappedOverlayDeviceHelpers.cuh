/**
 * @file CUDAMappedOverlayDeviceHelpers.cuh
 * @brief Out-of-line leaf zero-spill device helpers for fused CUDA TieredOverlay Region-1 megakernels.
 *
 * Included by persistent CUDA megakernels (`CUDARetainedPrefillHCFFN.cuh` and
 * `CUDAGroupedVerifierHCFFN`) so runtime route ledger publication, mapped remote
 * dispatch packing, canonical route-slot publication, and node-local peer sparse
 * route publication execute inside Region 1 with zero extra kernel nodes,
 * `< 1 KB` `.text` overhead per codebook shard, and `STACK:0 / LOCAL:0` on sm_86.
 */
#pragma once

#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchangeABI.h"
#include "execution/moe/MoERuntimeTable.h"

#include <cstdint>

namespace llaminar2::cuda::mapped_overlay
{
    /** @brief Per-CTA device scratch stride inside `Region1OverlayBinding::cta_scratch` (16 KB). */
    inline constexpr std::size_t kRegion1OverlayCtaScratchStrideBytes = 16384u;

    /** @brief Immutable per-lane mapped dispatch binding consumed inside Region-1 megakernels. */
    struct MappedDispatchLane
    {
        MoEOverlayActivationDispatchPackLaunch pack{};
        MoEOverlayActivationTimelinePublishDeviceBinding publish{};
    };

    /** @brief Immutable colocated-CPU dispatch ticket binding consumed inside Region-1 megakernels. */
    struct MappedTicketPublishBinding
    {
        std::int32_t *logical_row_count_dst = nullptr;
        const std::int32_t *logical_row_count_src = nullptr;
        std::uint64_t *residency_epoch_dst = nullptr;
        const std::uint64_t *residency_epoch_src = nullptr;
        float *routing_indices_dst = nullptr;
        const float *routing_indices_src = nullptr;
        float *routing_weights_dst = nullptr;
        const float *routing_weights_src = nullptr;
        float *hidden_rows_dst = nullptr;
        const float *hidden_rows_src = nullptr;
        std::uint32_t *hidden_wire_encoding_dst = nullptr;
        std::uint64_t *publication_signal_dst = nullptr;
        int bucket_rows = 0;
        int top_k = 0;
        int d_model = 0;
        int reserved_pad = 0;

#if defined(__CUDACC__)
        __host__ __device__ __forceinline__
#else
        inline
#endif
        bool valid() const noexcept
        {
            return routing_indices_dst != nullptr &&
                   routing_weights_dst != nullptr &&
                   hidden_rows_dst != nullptr &&
                   hidden_rows_src != nullptr &&
                   publication_signal_dst != nullptr &&
                   bucket_rows > 0 && top_k > 0 && d_model > 0;
        }
    };

    /**
     * @brief Device-resident immutable overlay descriptor passed as a single pointer into Region 1.
     *
     * Every leaf device helper takes at most `(const Region1OverlayBinding *, int)` without
     * taking a generic address of caller `__shared__` memory, preserving `STACK:0 / LOCAL:0`
     * and `0B` register spills across all specialized sm_86 codebook shards.
     */
    struct Region1OverlayBinding
    {
        DeviceMoELayerRuntime *runtime_layer = nullptr;
        const std::uint8_t *direct_local_mask = nullptr;
        const float *routing_indices = nullptr;
        const float *routing_weights = nullptr;
        float *route_partials = nullptr;
        const MappedDispatchLane *mapped_dispatch_lanes = nullptr;
        const MoENodeLocalRoutePublishLaunch *peer_route_publish = nullptr;
        const float *peer_shared_output = nullptr; ///< Optional peer shared-expert partial `[row_capacity, hidden]`.
        const int *live_rows_device = nullptr;     ///< Optional device live-row scalar (nullptr -> `row_capacity`).
        void *cta_scratch = nullptr;       ///< Overlaid workspace slice (`>= num_ctas * 16 KB + 64 B`).
        std::uint64_t *epoch_slot = nullptr; ///< Device scalar holding acquired peer `next_epoch`.
        MappedTicketPublishBinding ticket_publish{}; ///< Optional inline colocated-CPU dispatch ticket publication.
        std::uint32_t mapped_dispatch_lane_count = 0u;
        int row_capacity = 0;
        int top_k = 0;
        int hidden = 0;
        std::uint8_t publish_runtime_route_ledger = 0u;
        std::uint8_t preweight_route_slots = 1u;
        std::uint8_t record_prefill_demand = 0u;
        std::uint8_t skip_nonlocal_zero = 0u;
        std::uint8_t direct_peer_shared_down = 0u; ///< When 1, Phase 5b SharedDown writes directly to peer `lane.shared_payload`.
        std::uint8_t intermediate_shard_runtime = 0u; ///< When 1, resolve route participants via `rt->intermediate_shard` (`TensorSharded` TieredOverlay).
        std::uint8_t prefolded_cohort_rows = 0u; ///< When 1, ContinuationCohort peer pre-folds GPU-owned weighted slots into `[M, H]` row sums (5.6-10x less P2P traffic, 0-ULP serial-vs-grouped).
        std::uint8_t prefill_peer_fp16 = 0u; ///< When 1 and `eff_rows > 16`, ContinuationCohort peer packs prefill `route_payload` & `shared_payload` as FP16 (2x less PCIe traffic, self-described via `kMoENodeLocalSlotEpochFP16Bit`).
    };

    static_assert(sizeof(Region1OverlayBinding) % sizeof(std::int32_t) == 0u);

#if defined(__CUDACC__)
    /** @brief Phase 4b-tail (leaf): Overlap peer sparse epoch acquire (`produced == consumed`) with Router. */
    extern __device__ void phasePeerRouteBeginEarly(
        const Region1OverlayBinding *overlay) noexcept;

    /**
     * @brief Phase 4c-1 (leaf): Publish runtime route ledger + compact remote dispatch metadata.
     * @return `1u` on Meta CTAs when 1-wave overlap is active (skip middle sync),
     *         `2u` on Hidden CTAs when 1-wave overlap is active (call `phaseMappedDispatchHidden` immediately),
     *         `0u` for 2-wave execution (caller syncs then calls `phaseMappedDispatchHidden(..., 0u)`).
     */
    extern __device__ std::uint32_t phasePostRouterLedgerAndMeta(
        const Region1OverlayBinding *overlay,
        int live_rows) noexcept;

    /** @brief Phase 4c-2 (leaf): Pack remote dispatch hidden rows (`Q8` wire or `FP32`). */
    extern __device__ void phaseMappedDispatchHidden(
        const Region1OverlayBinding *overlay,
        int live_rows,
        std::uint32_t cta_offset = 0u) noexcept;

    /** @brief Phase 4c-3 (leaf): Single system-fence + mapped 64-bit timeline release. */
    extern __device__ void phaseMappedDispatchRelease(
        const Region1OverlayBinding *overlay) noexcept;

    /** @brief Phase 4c-4 (leaf): Cooperatively publish colocated-CPU dispatch ticket payload (ExactQ8 or FP32). */
    extern __device__ void phaseMappedTicketPublishPayload(
        const Region1OverlayBinding *overlay,
        int live_rows) noexcept;

    /** @brief Phase 4c-5 (leaf): System-fence + release colocated-CPU ticket publication signal. */
    extern __device__ void phaseMappedTicketPublishRelease(
        const Region1OverlayBinding *overlay) noexcept;

    /** @brief Phase 9+10a (leaf): Publish local canonical route slots + acquire peer epoch. */
    extern __device__ void phasePublishRouteSlotsAndPeerBegin(
        const Region1OverlayBinding *overlay,
        int live_rows) noexcept;

    /** @brief Phase 10b (leaf): Cooperative peer sparse route payload publication. */
    extern __device__ void phasePeerRoutePublishPayload(
        const Region1OverlayBinding *overlay) noexcept;

    /** @brief Phase 10c (leaf): System-fence + release peer sparse `produced_epoch`. */
    extern __device__ void phasePeerRoutePublishFinish(
        const Region1OverlayBinding *overlay) noexcept;
#endif
} // namespace llaminar2::cuda::mapped_overlay
