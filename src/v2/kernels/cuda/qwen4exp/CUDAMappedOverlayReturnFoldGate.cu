/**
 * @file CUDAMappedOverlayReturnFoldGate.cu
 * @brief Persistent cooperative CUDA Region-2 megakernel, Stage-0 prelude, and shared Region-1 device helpers.
 *
 * Single canonical CUDA implementation for `TieredOverlay`:
 * 1. Out-of-line `extern __device__` Region-1 helpers (`phaseMappedDispatch*`, `phasePeerRoutePublish*`)
 *    called by `CUDARetainedPrefillHCFFN` (and reusable by `CUDAGroupedVerifierHCFFN`) with
 *    `STACK:0 / LOCAL:0` and `< 1 KB` `.text` impact on codebook shards.
 * 2. Stage-0 prelude kernels (`beginAndAcquireOriginalOverlayBatchKernel`,
 *    `beginOriginalOverlayBatchKernel`) that rearm all remote lanes and acquire Stage-0 grants in
 *    ONE launch per forward graph.
 * 3. Persistent cooperative Region-2 megakernel (`cudaMappedOverlayReturnFoldGateKernel`) that
 *    fuses concurrent remote return acquire/validate/materialize, node-local peer sparse
 *    acquire/stage/validate/canonical-fold (`FixedPoint32Adaptive16` AND `FP32` `0-ULP`),
 *    optional `SharedExpertGate` + `ResidualAdd`, peer epoch acknowledge, and final-stage native
 *    invocation retirement into ONE launch per MoE layer.
 */
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceCohortRouteFold.h"
#include "kernels/common/MoEIntermediateShardRowExecution.h"
#include "kernels/common/MoEOverlayActivationPacketDevice.inl"
#include "kernels/common/MoEOverlayNativeInvocationDevice.inl"
#include "kernels/common/MoEOverlayNodeLocalRouteExchangeDevice.inl"

#include "kernels/cuda/qwen4exp/CUDAMappedOverlayReturnFoldGate.h"
#include "kernels/cuda/qwen4exp/CUDAMappedOverlayDeviceHelpers.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace llaminar2::cuda::mapped_overlay
{
    namespace
    {
        using namespace moe_activation_packet_device;

        struct alignas(16) DispatchMetaSmem
        {
            std::uint32_t scan_e[2][256];
            std::uint32_t scan_r[2][256];
            std::int32_t row_ids[256];
            std::int32_t entry_offsets[256];
            const std::int32_t *volatile route_participants;
            volatile std::uint64_t compact_rows;
            volatile std::uint64_t compact_entries;
            volatile std::uint32_t lane_idx;
            volatile std::uint32_t chunk;
            volatile std::int32_t active_rows;
            volatile std::int32_t first_row_id;
            volatile std::uint32_t packet_valid;
            std::uint32_t chunk_invalid;
            volatile std::uint32_t lane_ok;
            volatile std::uint32_t tot_e;
            volatile std::uint32_t tot_r;
            volatile std::uint32_t pad0;
        };
        static_assert(sizeof(DispatchMetaSmem) <= kRegion1OverlayCtaScratchStrideBytes);

        struct alignas(16) DispatchHiddenSmem
        {
            volatile std::uint32_t li;
            volatile std::int32_t r;
            volatile std::int32_t row_bound;
            volatile std::uint32_t active;
            volatile std::uint32_t use_q8;
            volatile std::uint32_t is_shared;
            volatile std::uint32_t cached_member_count;
            volatile std::size_t width;
            const float *volatile src_row;
            float *volatile dst_row;
            unsigned long long *volatile shared_bytes_ptr;
            MoEOverlayCachedSharedMember cached_members[16];
            float4 fbuf4[64][8];
            uint4 qs_u4[128];
        };
        static_assert(sizeof(DispatchHiddenSmem) <= kRegion1OverlayCtaScratchStrideBytes);

        /**
         * @brief True-leaf, 5-barrier coalesced 0-ULP ExactQ8 packer matching `DeviceQ8ActivationNumericalContract`.
         *
         * Processes 64 Q8 blocks (2,048 floats) per chunk: all 256 threads issue coalesced 16B `float4`
         * reads into L1-resident `sm.fbuf4`, 64 threads quantize their 32-element block in registers
         * (zero warp shuffles -> zero `-rdc=true` ABI spills, `STACK:0 / LOCAL:0`), and 128 threads
         * blast coalesced 16B `uint4` writes over PCIe Write-Combining (5 barriers/row at H=2560 vs 70).
         */
        __device__ __forceinline__ void packRowFP32ToExactQ8WireLeaf(
            const float *__restrict__ src_row,
            float *__restrict__ dst_row,
            std::size_t width,
            DispatchHiddenSmem &sm) noexcept
        {
            const std::size_t num_blocks = width >> 5u;
            const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(src_row);
            auto *__restrict__ dst_qs_u4 = reinterpret_cast<uint4 *>(dst_row);
            auto *__restrict__ dst_scales = reinterpret_cast<float *>(
                reinterpret_cast<std::uint8_t *>(dst_row) + width);
            const std::uint32_t tid = threadIdx.x;

            auto pack4q = [](float4 t, float inv_s) -> std::uint32_t {
                const std::uint32_t b0 = static_cast<std::uint32_t>(
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(
                        device_q8_activation_contract::quantizePreparedInverse(t.x, inv_s))));
                const std::uint32_t b1 = static_cast<std::uint32_t>(
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(
                        device_q8_activation_contract::quantizePreparedInverse(t.y, inv_s))));
                const std::uint32_t b2 = static_cast<std::uint32_t>(
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(
                        device_q8_activation_contract::quantizePreparedInverse(t.z, inv_s))));
                const std::uint32_t b3 = static_cast<std::uint32_t>(
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(
                        device_q8_activation_contract::quantizePreparedInverse(t.w, inv_s))));
                return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            };

#pragma unroll 1
            for (std::size_t b0 = 0u; b0 < num_blocks; b0 += 64u)
            {
                const std::uint32_t chunk_blocks = static_cast<std::uint32_t>(
                    (num_blocks - b0) < 64u ? (num_blocks - b0) : 64u);
                const std::uint32_t vecs = chunk_blocks << 3u;
#pragma unroll 1
                for (std::uint32_t i = tid; i < vecs; i += blockDim.x)
                    sm.fbuf4[i >> 3u][i & 7u] = src4[(b0 << 3u) + i];
                __syncthreads();

                if (tid < chunk_blocks)
                {
                    float abs_v = 0.0f;
#pragma unroll 1
                    for (std::uint32_t v = 0u; v < 8u; ++v)
                    {
                        const float4 t = sm.fbuf4[tid][v];
                        abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.x);
                        abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.y);
                        abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.z);
                        abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.w);
                    }
                    const float s = device_q8_activation_contract::scale(abs_v);
                    const float inv_s = device_fp32_contract::reciprocalPositive(s);
                    dst_scales[b0 + tid] = s;
#pragma unroll 1
                    for (std::uint32_t h = 0u; h < 2u; ++h)
                    {
                        const std::uint32_t v0 = h << 2u;
                        sm.qs_u4[tid * 2u + h] = make_uint4(
                            pack4q(sm.fbuf4[tid][v0 + 0u], inv_s),
                            pack4q(sm.fbuf4[tid][v0 + 1u], inv_s),
                            pack4q(sm.fbuf4[tid][v0 + 2u], inv_s),
                            pack4q(sm.fbuf4[tid][v0 + 3u], inv_s));
                    }
                }
                __syncthreads();

                const std::uint32_t q_vecs = chunk_blocks << 1u;
#pragma unroll 1
                for (std::uint32_t i = tid; i < q_vecs; i += blockDim.x)
                    dst_qs_u4[(b0 << 1u) + i] = sm.qs_u4[i];
                if (b0 + 64u < num_blocks)
                    __syncthreads();
            }
        }

        /** @brief Leaf-safe exact equivalent of `moeOverlayDispatchPayloadBytes` without 64-bit runtime division. */
        __device__ __forceinline__ std::uint64_t dispatchPayloadBytesLeaf(
            std::uint64_t live_rows,
            std::uint64_t live_entries,
            std::uint32_t d_model) noexcept
        {
            if (d_model == 0u || live_rows == 0u || live_entries < live_rows)
                return 0u;
            const std::uint64_t row_bytes = static_cast<std::uint64_t>(d_model) * sizeof(float);
            if (__umul64hi(live_rows, row_bytes) != 0u)
                return 0u;
            constexpr std::uint64_t kMax = ~std::uint64_t{0};
            if (live_rows > (kMax >> 2u) - 1u || live_entries > (kMax >> 4u))
                return 0u;
            const std::uint64_t row_meta = (live_rows * 2u + 1u) * sizeof(std::int32_t);
            const std::uint64_t entry_meta = live_entries * (3u * sizeof(std::int32_t) + sizeof(float));
            const std::uint64_t hidden_bytes = live_rows * row_bytes;
            if (row_meta > kMax - entry_meta || row_meta + entry_meta > kMax - hidden_bytes)
                return 0u;
            return row_meta + entry_meta + hidden_bytes;
        }

        __device__ __forceinline__ void copyRowLocalToMapped(
            const float *__restrict__ src_row,
            float *__restrict__ dst_row,
            std::size_t width) noexcept
        {
            std::size_t copied = 0u;
            if ((width & 3u) == 0u &&
                (((reinterpret_cast<std::uintptr_t>(src_row) |
                   reinterpret_cast<std::uintptr_t>(dst_row)) &
                  15u) == 0u))
            {
                const std::size_t vecs = width >> 2u;
                const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(src_row);
                auto *__restrict__ dst4 = reinterpret_cast<float4 *>(dst_row);
                for (std::size_t v = threadIdx.x; v < vecs; v += blockDim.x)
                    dst4[v] = src4[v];
                copied = vecs << 2u;
            }
            for (std::size_t col = copied + threadIdx.x; col < width; col += blockDim.x)
                dst_row[col] = src_row[col];
        }
        __device__ __forceinline__ void abortDispatchInline(
            MoEOverlayActivationEpochControl *control,
            MoEOverlayActivationDeviceEpochGrant *grant,
            MoEOverlayActivationStatusCode code,
            std::uint32_t stage_ordinal,
            std::int32_t model_layer_index) noexcept
        {
            if (grant && grant->state == raw(MoEOverlayActivationEndpointState::Aborted))
                return;
            if (grant)
            {
                grant->state = raw(MoEOverlayActivationEndpointState::Aborted);
                grant->code = raw(code);
            }
            if (!control)
                return;
            auto *status = &control->continuation_status;
            if (grant)
            {
                status->digest = grant->digest;
                status->generation = grant->generation;
                status->last_consumed_stage = grant->last_consumed_stage;
                status->last_published_stage = grant->last_published_stage;
                status->published_payload_bytes = grant->published_payload_bytes;
                status->published_shared_hidden_bytes = grant->published_shared_hidden_bytes;
                status->published_live_rows = grant->published_live_rows;
                status->published_live_entries = grant->published_live_entries;
                status->published_stage_count = grant->published_stage_count;
            }
            status->observed_timeline = 0u;
            status->operation = raw(MoEOverlayActivationOperation::PublishDispatch);
            status->code = raw(code);
            status->last_model_layer = model_layer_index;
            status->failure_diagnostic = stage_ordinal;
            status->failure_auxiliary = 0u;
            __threadfence_system();
            status->state = raw(MoEOverlayActivationEndpointState::Aborted);
        }

        __device__ __forceinline__ void *ctaScratchSlice(const Region1OverlayBinding *overlay) noexcept
        {
            return static_cast<std::uint8_t *>(overlay->cta_scratch) +
                   static_cast<std::size_t>(blockIdx.x) * kRegion1OverlayCtaScratchStrideBytes;
        }

        __device__ __forceinline__ const DeviceMoEPlacementBank *resolveRegion1PlacementBank(
            const DeviceMoELayerRuntime *rt) noexcept
        {
            if (!rt)
                return nullptr;
            const DeviceMoEPlacementBank *banks =
                (rt->current_batch_llep_transient_bank_active != 0u)
                    ? rt->banks
                    : (rt->overlay_placement_banks ? rt->overlay_placement_banks : rt->banks);
            const std::uint32_t bank_idx = rt->overlay_epoch_ticket
                ? static_cast<std::uint32_t>(rt->overlay_epoch_ticket->selector & 1u)
                : (rt->active_bank & 1u);
            return &banks[bank_idx];
        }
        __device__ __forceinline__ void runMappedDispatchHidden(
            const Region1OverlayBinding *overlay,
            int live_rows,
            std::uint32_t cta_rank,
            std::uint32_t cta_stride) noexcept
        {
            auto &sm = *reinterpret_cast<DispatchHiddenSmem *>(ctaScratchSlice(overlay));
            if (threadIdx.x == 0u)
                sm.li = 0u;
            __syncthreads();

            bool wrote_mapped = false;

#pragma unroll 1
            while (sm.li < overlay->mapped_dispatch_lane_count)
            {
                if (threadIdx.x == 0u)
                {
                    const MoEOverlayActivationDispatchPackLaunch &launch =
                        overlay->mapped_dispatch_lanes[sm.li].pack;
                    const bool is_compact =
                        (launch.hidden_payload_layout == MoEOverlayActivationHiddenPayloadLayout::CompactRows);
                    const bool is_shared_writer = launch.shared_row_writer;
                    sm.is_shared = is_shared_writer ? 1u : 0u;
                    sm.row_bound = (is_compact || is_shared_writer)
                        ? (is_compact ? launch.physical_rows : live_rows)
                        : 0;
                    sm.r = static_cast<std::int32_t>(cta_rank);
                    sm.cached_member_count = 0u;
                    if (is_shared_writer && !is_compact &&
                        launch.shared_row_target_count == overlay->mapped_dispatch_lane_count &&
                        overlay->mapped_dispatch_lane_count > 0u &&
                        overlay->mapped_dispatch_lane_count <= 16u)
                    {
                        sm.cached_member_count = overlay->mapped_dispatch_lane_count;
                    }
                }
                __syncthreads();
                if (sm.cached_member_count != 0u && threadIdx.x < sm.cached_member_count)
                {
                    const auto &ml = overlay->mapped_dispatch_lanes[threadIdx.x].pack;
                    const bool is_joint = ml.joint_route_target.enabled();
                    sm.cached_members[threadIdx.x] = {
                        .target_participant_id = ml.target_participant_id,
                        .cohort_target = is_joint ? ml.joint_route_target.cohortTarget() : -1,
                        .is_joint = is_joint ? std::uint8_t{1u} : std::uint8_t{0u},
                    };
                }
                __syncthreads();

#pragma unroll 1
                while (sm.r < sm.row_bound)
                {
                    if (threadIdx.x == 0u)
                    {
                        const MoEOverlayActivationDispatchPackLaunch &launch =
                            overlay->mapped_dispatch_lanes[sm.li].pack;
                        const int r = sm.r;
                        sm.active = 0u;
                        sm.use_q8 = 0u;
                        sm.src_row = nullptr;
                        sm.dst_row = nullptr;
                        sm.shared_bytes_ptr = nullptr;
                        const bool ok =
                            launch.grant != nullptr &&
                            launch.grant->state == raw(MoEOverlayActivationEndpointState::Active) &&
                            launch.grant->code == raw(MoEOverlayActivationStatusCode::Success);
                        const bool is_compact =
                            (launch.hidden_payload_layout == MoEOverlayActivationHiddenPayloadLayout::CompactRows);
                        std::int32_t src_row_idx = r;
                        bool want = false;
                        if (ok && is_compact)
                        {
                            if (static_cast<std::uint64_t>(r) < launch.grant->live_rows)
                            {
                                src_row_idx = (launch.grant->live_rows == 1u)
                                    ? launch.grant->single_row_id
                                    : loadPeerPublished(launch.packet.row_ids + r);
                                want = true;
                            }
                        }
                        else if (ok && launch.shared_row_writer && launch.placement.ticket != nullptr)
                        {
                            const DeviceMoEOverlayEpochTicket ticket{
                                .epoch = launch.placement.ticket->epoch,
                                .selector = launch.placement.ticket->selector,
                            };
                            const std::uint32_t pbank = static_cast<std::uint32_t>(ticket.selector & 1u);
                            const auto sel = selectPlacementBank(launch.placement, pbank);
                            if (sel.valid() && ticket.epoch != 0u && (ticket.selector >> 1u) != 0u &&
                                ticket.epoch == launch.grant->placement_epoch &&
                                static_cast<std::uint64_t>(*sel.epoch) == ticket.epoch)
                            {
                                const auto decision = (sm.cached_member_count != 0u)
                                    ? selectMoEOverlaySharedRowWithCachedMembers(
                                          launch, sel.route_participants, launch.grant->placement_epoch, r,
                                          sm.cached_members, sm.cached_member_count)
                                    : selectMoEOverlaySharedRow(
                                          launch, sel.route_participants, launch.grant->placement_epoch, r);
                                want = (decision == MoEOverlaySharedRowDecision::Needed);
                            }
                        }
                        if (want)
                        {
                            const std::size_t width = static_cast<std::size_t>(launch.packet.d_model);
                            sm.width = width;
                            sm.src_row = launch.hidden_rows_fp32 + static_cast<std::size_t>(src_row_idx) * width;
                            sm.dst_row = launch.packet.hidden_rows_fp32 + static_cast<std::size_t>(r) * width;
                            sm.use_q8 = moeOverlayUsesExactQ8DispatchWire(
                                            launch.prefill_wire_policy, launch.grant->graph_role, launch.physical_rows)
                                            ? 1u
                                            : 0u;
                            sm.shared_bytes_ptr = launch.shared_row_writer
                                ? reinterpret_cast<unsigned long long *>(&launch.grant->published_shared_hidden_bytes)
                                : nullptr;
                            sm.active = 1u;
                        }
                    }
                    __syncthreads();

                    if (sm.active != 0u)
                    {
                        wrote_mapped = true;
                        const float *const src_row = const_cast<const float *>(sm.src_row);
                        float *const dst_row = const_cast<float *>(sm.dst_row);
                        const std::size_t width = sm.width;
                        std::size_t wire_bytes = width * sizeof(float);
                        if (sm.use_q8 != 0u && (width & 31u) == 0u &&
                            blockDim.x <= 256u && blockDim.x >= 64u &&
                            (((reinterpret_cast<std::uintptr_t>(src_row) |
                               reinterpret_cast<std::uintptr_t>(dst_row)) &
                              15u) == 0u))
                        {
                            packRowFP32ToExactQ8WireLeaf(src_row, dst_row, width, sm);
                            wire_bytes = prefillQ8DispatchWireBytes(width);
                        }
                        else
                        {
                            copyRowLocalToMapped(src_row, dst_row, width);
                        }
                        __syncthreads();
                        if (threadIdx.x == 0u && sm.shared_bytes_ptr != nullptr)
                        {
                            atomicAdd(const_cast<unsigned long long *>(sm.shared_bytes_ptr),
                                      static_cast<unsigned long long>(wire_bytes));
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u)
                        sm.r = sm.r + static_cast<std::int32_t>(cta_stride);
                    __syncthreads();
                }

                if (threadIdx.x == 0u)
                    sm.li = sm.li + 1u;
                __syncthreads();
            }
            if (wrote_mapped)
            {
                __syncthreads();
                __threadfence_system();
            }
        }
    } // namespace

    __device__ void phasePeerRouteBeginEarly(
        const Region1OverlayBinding *overlay) noexcept
    {
        if (!overlay || !overlay->peer_route_publish || !overlay->epoch_slot)
            return;
        // Run on the highest CTA (idle during Phase 4b Router on CTAs 0..63) to hide wait latency.
        if (blockIdx.x != (gridDim.x - 1u) || threadIdx.x != 0u)
            return;
        const MoENodeLocalRoutePublishLaunch *const pub_ptr = overlay->peer_route_publish;
        std::uint64_t *const epoch_out = overlay->epoch_slot;
        *epoch_out = 0u;
        if (!pub_ptr->valid())
            return;
        const auto &lane = pub_ptr->lane;
        const std::uint64_t produced =
            moe_node_local_route_device::loadSystemAcquire64(&lane.control->produced_epoch);
        if (produced == kMoENodeLocalRouteExchangeAbortEpoch ||
            moe_node_local_route_device::laneAborted(lane))
            return;
        while (true)
        {
            const std::uint64_t consumed =
                moe_node_local_route_device::loadSystemAcquire64(&lane.control->consumed_epoch);
            if (consumed == kMoENodeLocalRouteExchangeAbortEpoch ||
                moe_node_local_route_device::laneAborted(lane))
                return;
            if (produced == consumed)
            {
                if (produced + 1u != kMoENodeLocalRouteExchangeAbortEpoch)
                    *epoch_out = produced + 1u;
                return;
            }
            __nanosleep(64u);
        }
    }

    __device__ std::uint32_t phasePostRouterLedgerAndMeta(
        const Region1OverlayBinding *overlay,
        int live_rows) noexcept
    {
        if (!overlay)
            return 0u;

        if (overlay->publish_runtime_route_ledger && overlay->runtime_layer != nullptr)
        {
            DeviceMoELayerRuntime *const rt = overlay->runtime_layer;
            const DeviceMoEPlacementBank *const rt_bank = resolveRegion1PlacementBank(rt);
            std::uint64_t *sel_hist = nullptr;
            std::uint64_t *loc_hist = nullptr;
            if (overlay->record_prefill_demand != 0u)
            {
                if (rt->runtime_histogram_banks || rt->runtime_histogram_active_bank)
                {
                    if (!rt->runtime_histogram_banks || !rt->runtime_histogram_active_bank)
                        asm("trap;");
                    const std::uint32_t state = *rt->runtime_histogram_active_bank;
                    if ((state & ~llaminar2::moe_runtime_abi::kHistogramWriterStateMask) != 0u)
                        asm("trap;");
                    if ((state & llaminar2::moe_runtime_abi::kHistogramWriterQuarantineBit) == 0u)
                    {
                        const std::uint32_t bank =
                            state & llaminar2::moe_runtime_abi::kHistogramWriterBankMask;
                        sel_hist = rt->runtime_histogram_banks[bank].selected[1];
                        loc_hist = rt->runtime_histogram_banks[bank].local[1];
                    }
                }
                else
                {
                    sel_hist = rt->prefill_histogram;
                    loc_hist = rt->prefill_local_histogram;
                }
            }
            const int top_k = overlay->top_k;
            const int live_slots = live_rows * top_k;
            const int cap_slots = overlay->row_capacity * top_k;
            const int stride = static_cast<int>(gridDim.x * blockDim.x);
#pragma unroll 1
            for (int flat = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
                 flat < cap_slots;
                 flat += stride)
            {
                if (flat < live_slots)
                {
                    const std::int32_t eid = static_cast<std::int32_t>(overlay->routing_indices[flat]);
                    const float w = overlay->routing_weights[flat];
                    int participant_id = -1;
                    bool local_ok = false;
                    if (overlay->intermediate_shard_runtime != 0u)
                    {
                        const auto sel = selectMoEIntermediateShardRow(
                            rt->intermediate_shard, *rt_bank, eid, static_cast<int>(rt->participant_id));
                        participant_id = sel.participant;
                        local_ok = (sel.disposition == MoEIntermediateShardRowDisposition::Local);
                    }
                    else
                    {
                        participant_id = rt_bank->experts[eid].owner_participant;
                        local_ok = (rt_bank->local_compute_mask[eid] != 0u);
                    }
                    if (rt->route_expert_ids != nullptr)
                        rt->route_expert_ids[flat] = eid;
                    if (rt->route_weights != nullptr)
                        rt->route_weights[flat] =
                            (overlay->intermediate_shard_runtime != 0u) ? (local_ok ? w : 0.0f) : w;
                    if (rt->route_participant_ids != nullptr)
                        rt->route_participant_ids[flat] = participant_id;
                    if (sel_hist != nullptr)
                    {
                        atomicAdd(reinterpret_cast<unsigned long long *>(&sel_hist[eid]), 1ULL);
                        if (loc_hist != nullptr && local_ok)
                            atomicAdd(reinterpret_cast<unsigned long long *>(&loc_hist[eid]), 1ULL);
                    }
                }
                else
                {
                    if (rt->route_expert_ids != nullptr)
                        rt->route_expert_ids[flat] = -1;
                    if (rt->route_weights != nullptr)
                        rt->route_weights[flat] = 0.0f;
                    if (rt->route_participant_ids != nullptr)
                        rt->route_participant_ids[flat] = -1;
                }
            }
        }

        if (overlay->mapped_dispatch_lane_count == 0u ||
            !overlay->mapped_dispatch_lanes || !overlay->cta_scratch)
            return 0u;

        // Overlap Meta [CTAs 0..L-1] || Hidden [CTAs L..gridDim-1] in 1 wave whenever all lanes
        // use SharedPhysicalRows (grid-uniform decision reading immutable lane descriptors only).
        const std::uint32_t lane_count = overlay->mapped_dispatch_lane_count;
        bool can_overlap_hidden = (gridDim.x > lane_count) && (lane_count > 0u);
        if (can_overlap_hidden)
        {
#pragma unroll 1
            for (std::uint32_t li = 0u; li < lane_count; ++li)
            {
                const auto &lp = overlay->mapped_dispatch_lanes[li].pack;
                if (lp.hidden_payload_layout != MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows ||
                    !lp.control || !lp.grant || !lp.placement.ticket)
                {
                    can_overlap_hidden = false;
                    break;
                }
            }
        }

        if (can_overlap_hidden && blockIdx.x >= lane_count)
            return 2u;

        auto &sm = *reinterpret_cast<DispatchMetaSmem *>(ctaScratchSlice(overlay));
        if (threadIdx.x == 0u)
            sm.lane_idx = blockIdx.x;
        __syncthreads();

        bool wrote_mapped = false;
#pragma unroll 1
        while (sm.lane_idx < lane_count)
        {
            wrote_mapped = true;
            if (threadIdx.x == 0u)
            {
                const MoEOverlayActivationDispatchPackLaunch &launch =
                    overlay->mapped_dispatch_lanes[sm.lane_idx].pack;
                sm.packet_valid = 0u;
                sm.lane_ok = 1u;
                sm.route_participants = nullptr;
                sm.compact_rows = 0u;
                sm.compact_entries = 0u;
                sm.first_row_id = -1;
                sm.active_rows = 0;
                sm.chunk = 0u;

                auto *const grant = launch.grant;
                const DeviceMoEOverlayEpochTicket ticket{
                    .epoch = launch.placement.ticket ? launch.placement.ticket->epoch : 0u,
                    .selector = launch.placement.ticket ? launch.placement.ticket->selector : 0u,
                };
                const std::uint32_t pbank = static_cast<std::uint32_t>(ticket.selector & 1u);
                const auto sel = selectPlacementBank(launch.placement, pbank);
                const bool grant_ok =
                    launch.control && grant && grant->digest.valid() && grant->generation != 0u &&
                    grant->placement_epoch != 0u && grant->stage_count > launch.stage_ordinal &&
                    grant->physical_rows == launch.physical_rows &&
                    grant->endpoint == raw(MoEOverlayActivationEndpoint::Continuation) &&
                    grant->graph_role != MoEOverlayInferenceGraphRole::None &&
                    grant->state == raw(MoEOverlayActivationEndpointState::Active) &&
                    grant->code == raw(MoEOverlayActivationStatusCode::Success) &&
                    ticket.epoch != 0u && (ticket.selector >> 1u) != 0u &&
                    ticket.epoch == grant->placement_epoch &&
                    launch.joint_route_target.cohortTarget() == grant->channel_cohort_target &&
                    launch.joint_route_target.enabled() ==
                        (grant->channel_return_role != raw(MoEOverlayActivationReturnRole::Ordinary)) &&
                    sel.valid() && static_cast<std::uint64_t>(*sel.epoch) == ticket.epoch;

                if (!grant_ok)
                {
                    abortDispatchInline(launch.control, grant,
                                        MoEOverlayActivationStatusCode::InvalidControl,
                                        launch.stage_ordinal, launch.model_layer_index);
                }
                else
                {
                    const std::int32_t exp_prev =
                        launch.stage_ordinal == 0u ? -1 : static_cast<std::int32_t>(launch.stage_ordinal - 1u);
                    const std::int32_t act =
                        launch.active_row_count_device ? *launch.active_row_count_device : launch.physical_rows;
                    if (grant->last_published_stage != exp_prev ||
                        (launch.stage_ordinal >= kMoEOverlayActivationBufferCount &&
                         grant->last_consumed_stage <
                             static_cast<std::int32_t>(launch.stage_ordinal - kMoEOverlayActivationBufferCount)))
                    {
                        abortDispatchInline(launch.control, grant,
                                            MoEOverlayActivationStatusCode::OutOfOrder,
                                            launch.stage_ordinal, launch.model_layer_index);
                    }
                    else if (act < 0 || act > launch.physical_rows)
                    {
                        abortDispatchInline(launch.control, grant,
                                            MoEOverlayActivationStatusCode::PayloadMismatch,
                                            launch.stage_ordinal, launch.model_layer_index);
                    }
                    else
                    {
                        sm.route_participants = sel.route_participants;
                        sm.active_rows = act;
                        sm.packet_valid = 1u;
                        launch.packet.entry_offsets[0] = 0;
                    }
                }
            }
            __syncthreads();

            if (sm.packet_valid != 0u)
            {
#pragma unroll 1
                while (sm.chunk < static_cast<std::uint32_t>(sm.active_rows) && sm.lane_ok != 0u)
                {
                    if (threadIdx.x == 0u)
                        sm.chunk_invalid = 0u;
                    __syncthreads();

                    std::uint32_t matches = 0u;
                    {
                        const MoEOverlayActivationDispatchPackLaunch &launch =
                            overlay->mapped_dispatch_lanes[sm.lane_idx].pack;
                        const std::uint32_t row = sm.chunk + threadIdx.x;
                        if (row < static_cast<std::uint32_t>(sm.active_rows))
                        {
                            const std::int32_t *const rp =
                                const_cast<const std::int32_t *>(sm.route_participants);
                            for (std::int32_t slot = 0; slot < launch.packet.top_k; ++slot)
                            {
                                const std::size_t rs =
                                    static_cast<std::size_t>(row) * launch.packet.top_k + slot;
                                std::int32_t eid = -1, part = -1;
                                float w = 0.0f;
                                if (!decodeDispatchRoute(launch, rp, rs, &eid, &w, &part))
                                {
                                    atomicExch(&sm.chunk_invalid, 1u);
                                    continue;
                                }
                                matches += (part == launch.target_participant_id) ? 1u : 0u;
                            }
                        }
                    }

                    // True-leaf 16-slice hierarchical inclusive scan (3 barriers vs 9, 0 shuffles / 0 spills).
                    const std::uint32_t tid = threadIdx.x;
                    sm.scan_e[0][tid] = matches;
                    sm.scan_r[0][tid] = (matches != 0u) ? 1u : 0u;
                    __syncthreads();
                    if (tid < 16u)
                    {
                        const std::uint32_t base = tid << 4u;
                        std::uint32_t acc_e = 0u;
                        std::uint32_t acc_r = 0u;
#pragma unroll 1
                        for (std::uint32_t i = 0u; i < 16u; ++i)
                        {
                            acc_e += sm.scan_e[0][base + i];
                            acc_r += sm.scan_r[0][base + i];
                            sm.scan_e[0][base + i] = acc_e;
                            sm.scan_r[0][base + i] = acc_r;
                        }
                        sm.scan_e[1][tid] = acc_e;
                        sm.scan_r[1][tid] = acc_r;
                    }
                    __syncthreads();
                    if (tid == 0u)
                    {
                        std::uint32_t pe = 0u;
                        std::uint32_t pr = 0u;
                        for (std::uint32_t s = 0u; s < 16u; ++s)
                        {
                            pe += sm.scan_e[1][s];
                            pr += sm.scan_r[1][s];
                            sm.scan_e[1][s] = pe;
                            sm.scan_r[1][s] = pr;
                        }
                        const MoEOverlayActivationDispatchPackLaunch &launch =
                            overlay->mapped_dispatch_lanes[sm.lane_idx].pack;
                        sm.tot_e = pe;
                        sm.tot_r = pr;
                        if (sm.chunk_invalid != 0u ||
                            sm.compact_entries + pe > launch.packet.entry_capacity ||
                            sm.compact_rows + pr > launch.packet.row_capacity)
                        {
                            abortDispatchInline(launch.control, launch.grant,
                                                MoEOverlayActivationStatusCode::PayloadMismatch,
                                                launch.stage_ordinal, launch.model_layer_index);
                            sm.lane_ok = 0u;
                        }
                    }
                    __syncthreads();
                    if (sm.lane_ok == 0u)
                        break;

                    const std::uint32_t slice = tid >> 4u;
                    const std::uint32_t se = sm.scan_e[0][tid] + ((slice > 0u) ? sm.scan_e[1][slice - 1u] : 0u);
                    const std::uint32_t sr = sm.scan_r[0][tid] + ((slice > 0u) ? sm.scan_r[1][slice - 1u] : 0u);

                    if (matches != 0u)
                    {
                        const std::uint32_t local_row = sr - 1u;
                        const std::uint64_t row_off = sm.compact_rows + local_row;
                        const std::uint64_t entry_off = sm.compact_entries + (se - matches);
                        const std::uint32_t row = sm.chunk + tid;
                        if (row_off == 0u)
                            sm.first_row_id = static_cast<std::int32_t>(row);
                        sm.row_ids[local_row] = static_cast<std::int32_t>(row);
                        sm.entry_offsets[local_row] = static_cast<std::int32_t>(entry_off);

                        const MoEOverlayActivationDispatchPackLaunch &launch =
                            overlay->mapped_dispatch_lanes[sm.lane_idx].pack;
                        const std::int32_t *const rp =
                            const_cast<const std::int32_t *>(sm.route_participants);
                        std::uint32_t rm = 0u;
                        for (std::int32_t slot = 0; slot < launch.packet.top_k; ++slot)
                        {
                            const std::size_t rs =
                                static_cast<std::size_t>(row) * launch.packet.top_k + slot;
                            std::int32_t eid = -1, part = -1;
                            float w = 0.0f;
                            if (!decodeDispatchRoute(launch, rp, rs, &eid, &w, &part) ||
                                part != launch.target_participant_id)
                                continue;
                            const std::uint64_t dst = entry_off + rm;
                            launch.packet.expert_ids[dst] = eid;
                            launch.packet.route_weights[dst] = w;
                            launch.packet.original_route_slots[dst] = static_cast<std::int32_t>(rs);
                            launch.packet.compact_route_slots[dst] =
                                static_cast<std::int32_t>(row_off * launch.packet.top_k + rm);
                            ++rm;
                        }
                    }
                    __syncthreads();

                    if (tid < sm.tot_r)
                    {
                        const MoEOverlayActivationDispatchPackLaunch &launch =
                            overlay->mapped_dispatch_lanes[sm.lane_idx].pack;
                        const std::uint64_t rb = sm.compact_rows;
                        launch.packet.row_ids[rb + tid] = sm.row_ids[tid];
                        launch.packet.entry_offsets[rb + tid] = sm.entry_offsets[tid];
                    }
                    __syncthreads();
                    if (tid == 0u)
                    {
                        sm.compact_entries = sm.compact_entries + sm.tot_e;
                        sm.compact_rows = sm.compact_rows + sm.tot_r;
                        sm.chunk = sm.chunk + 256u;
                    }
                    __syncthreads();
                }

                if (sm.lane_ok != 0u && threadIdx.x == 0u)
                {
                    const MoEOverlayActivationDispatchPackLaunch &launch =
                        overlay->mapped_dispatch_lanes[sm.lane_idx].pack;
                    const std::uint64_t cr = sm.compact_rows;
                    const std::uint64_t ce = sm.compact_entries;
                    launch.packet.entry_offsets[cr] = static_cast<std::int32_t>(ce);
                    const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
                        moeOverlayActivationBufferVisit(launch.stage_ordinal));
                    const std::uint32_t bank = moeOverlayActivationBufferIndex(launch.stage_ordinal);
                    auto *const grant = launch.grant;
                    if (timeline == 0u)
                    {
                        abortDispatchInline(launch.control, grant,
                                            MoEOverlayActivationStatusCode::StaleGeneration,
                                            launch.stage_ordinal, launch.model_layer_index);
                    }
                    else
                    {
                        const std::uint64_t pbytes = dispatchPayloadBytesLeaf(
                            cr, ce, static_cast<std::uint32_t>(launch.packet.d_model));
                        grant->live_rows = static_cast<std::uint32_t>(cr);
                        grant->live_entries = static_cast<std::uint32_t>(ce);
                        grant->single_row_id = (cr == 1u) ? sm.first_row_id : -1;
                        launch.control->buffers[bank].dispatch_descriptor = {
                            .digest = grant->digest,
                            .timeline = timeline,
                            .placement_epoch = grant->placement_epoch,
                            .live_rows = cr,
                            .live_entries = ce,
                            .payload_bytes = pbytes,
                            .stage_ordinal = launch.stage_ordinal,
                            .model_layer_index = launch.model_layer_index,
                        };
                        grant->code = raw(MoEOverlayActivationStatusCode::Success);
                        grant->last_published_stage = static_cast<std::int32_t>(launch.stage_ordinal);
                        grant->published_payload_bytes += pbytes;
                        grant->published_live_rows += cr;
                        grant->published_live_entries += ce;
                        ++grant->published_stage_count;
                    }
                }
                __syncthreads();
            }

            if (threadIdx.x == 0u)
                sm.lane_idx = sm.lane_idx + gridDim.x;
            __syncthreads();
        }
        if (wrote_mapped)
        {
            __syncthreads();
            __threadfence_system();
        }
        return can_overlap_hidden ? 1u : 0u;
    }

    __device__ void phaseMappedDispatchHidden(
        const Region1OverlayBinding *overlay,
        int live_rows,
        std::uint32_t cta_offset) noexcept
    {
        if (!overlay || overlay->mapped_dispatch_lane_count == 0u ||
            !overlay->mapped_dispatch_lanes || !overlay->cta_scratch ||
            blockIdx.x < cta_offset || gridDim.x <= cta_offset)
            return;
        runMappedDispatchHidden(
            overlay, live_rows, blockIdx.x - cta_offset, gridDim.x - cta_offset);
    }

    __device__ void phaseMappedDispatchRelease(
        const Region1OverlayBinding *overlay) noexcept
    {
        if (!overlay || blockIdx.x != 0u || !overlay->mapped_dispatch_lanes ||
            overlay->mapped_dispatch_lane_count == 0u)
            return;
        __threadfence_system();
        const MappedDispatchLane *const lanes = overlay->mapped_dispatch_lanes;
        const std::uint32_t lane_count = overlay->mapped_dispatch_lane_count;
        for (std::uint32_t li = threadIdx.x; li < lane_count; li += blockDim.x)
        {
            const auto pub = lanes[li].publish;
            if (pub.valid())
                storeSystemRelease64(pub);
        }
    }

    __device__ void phaseMappedTicketPublishPayload(
        const Region1OverlayBinding *overlay,
        int live_rows) noexcept
    {
        if (!overlay || !overlay->ticket_publish.valid() || !overlay->cta_scratch)
            return;
        const MappedTicketPublishBinding &tp = overlay->ticket_publish;
        const int clamped_rows =
            live_rows < 0 ? 0 : (live_rows > tp.bucket_rows ? tp.bucket_rows : live_rows);
        const bool use_exact_q8 =
            (tp.hidden_wire_encoding_dst != nullptr) &&
            (clamped_rows > 1) &&
            ((tp.d_model & 31) == 0);

        if (blockIdx.x == 0u && threadIdx.x == 0u)
        {
            if (tp.logical_row_count_dst != nullptr)
            {
                const std::int32_t published_rows = tp.logical_row_count_src != nullptr
                    ? *tp.logical_row_count_src
                    : static_cast<std::int32_t>(clamped_rows);
                *tp.logical_row_count_dst = published_rows;
            }
            if (tp.residency_epoch_dst != nullptr && tp.residency_epoch_src != nullptr)
            {
                *tp.residency_epoch_dst = *tp.residency_epoch_src;
            }
            if (tp.hidden_wire_encoding_dst != nullptr)
            {
                *tp.hidden_wire_encoding_dst = use_exact_q8 ? 1u : 0u;
            }
        }

        const std::size_t global_tid =
            static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
            static_cast<std::size_t>(threadIdx.x);
        const std::size_t global_stride =
            static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
        const std::size_t route_elems =
            static_cast<std::size_t>(clamped_rows) * static_cast<std::size_t>(tp.top_k);
#pragma unroll 1
        for (std::size_t i = global_tid; i < route_elems; i += global_stride)
        {
            tp.routing_indices_dst[i] = overlay->routing_indices[i];
            tp.routing_weights_dst[i] = overlay->routing_weights[i];
        }

        const DeviceMoELayerRuntime *const rt = overlay->runtime_layer;
        const DeviceMoEPlacementBank *const rt_bank = resolveRegion1PlacementBank(rt);
        const std::uint8_t *const local_mask = rt_bank ? rt_bank->local_compute_mask : overlay->direct_local_mask;
        const std::size_t width = static_cast<std::size_t>(tp.d_model);
        const std::uint32_t urows = static_cast<std::uint32_t>(clamped_rows);
        if (use_exact_q8)
        {
            auto &sm = *reinterpret_cast<DispatchHiddenSmem *>(ctaScratchSlice(overlay));
#pragma unroll 1
            for (std::uint32_t r = blockIdx.x; r < urows; r += gridDim.x)
            {
                if (rt_bank != nullptr || local_mask != nullptr)
                {
                    int has_ext = 0;
                    if (threadIdx.x < static_cast<std::uint32_t>(tp.top_k))
                    {
                        const std::size_t slot =
                            static_cast<std::size_t>(r) * static_cast<std::size_t>(tp.top_k) + threadIdx.x;
                        const float rw = overlay->routing_weights[slot];
                        if (rw != 0.0f)
                        {
                            const int eid = static_cast<int>(overlay->routing_indices[slot]);
                            if (overlay->intermediate_shard_runtime != 0u && rt != nullptr && rt_bank != nullptr)
                            {
                                const auto sel = selectMoEIntermediateShardRow(
                                    rt->intermediate_shard, *rt_bank, eid, static_cast<int>(rt->participant_id));
                                has_ext = (sel.disposition != MoEIntermediateShardRowDisposition::Local) ? 1 : 0;
                            }
                            else if (local_mask != nullptr)
                            {
                                has_ext = (local_mask[eid] == 0u) ? 1 : 0;
                            }
                            else
                            {
                                has_ext = 1;
                            }
                        }
                    }
                    if (!__syncthreads_or(has_ext))
                        continue;
                }
                const float *src_row = tp.hidden_rows_src + static_cast<std::size_t>(r) * width;
                float *dst_row = tp.hidden_rows_dst + static_cast<std::size_t>(r) * width;
                packRowFP32ToExactQ8WireLeaf(src_row, dst_row, width, sm);
            }
        }
        else
        {
            const std::size_t hidden_elems = static_cast<std::size_t>(clamped_rows) * width;
            const bool vec4_ok =
                ((tp.d_model & 3) == 0) &&
                (((reinterpret_cast<std::uintptr_t>(tp.hidden_rows_src) |
                   reinterpret_cast<std::uintptr_t>(tp.hidden_rows_dst)) & 15u) == 0u);
            if (vec4_ok)
            {
                const auto *src4 = reinterpret_cast<const float4 *>(tp.hidden_rows_src);
                auto *dst4 = reinterpret_cast<float4 *>(tp.hidden_rows_dst);
                const std::size_t vecs = hidden_elems >> 2u;
#pragma unroll 1
                for (std::size_t i = global_tid; i < vecs; i += global_stride)
                    dst4[i] = src4[i];
            }
            else
            {
#pragma unroll 1
                for (std::size_t i = global_tid; i < hidden_elems; i += global_stride)
                    tp.hidden_rows_dst[i] = tp.hidden_rows_src[i];
            }
        }
        __syncthreads();
        if (threadIdx.x == 0u)
            __threadfence_system();
    }

    __device__ void phaseMappedTicketPublishRelease(
        const Region1OverlayBinding *overlay) noexcept
    {
        if (!overlay || blockIdx.x != 0u || threadIdx.x != 0u || !overlay->ticket_publish.valid())
            return;
        __threadfence_system();
        const MoEOverlayActivationTimelinePublishDeviceBinding pub{
            .signal = overlay->ticket_publish.publication_signal_dst,
            .value = std::uint64_t{1u},
        };
        storeSystemRelease64(pub);
    }

    __device__ void phasePublishRouteSlotsAndPeerBegin(
        const Region1OverlayBinding *overlay,
        int live_rows) noexcept
    {
        if (!overlay || overlay->skip_nonlocal_zero != 0u)
            return;
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        const int tid = static_cast<int>(threadIdx.x);
        const DeviceMoELayerRuntime *const runtime_layer = overlay->runtime_layer;
        const DeviceMoEPlacementBank *const rt_bank = resolveRegion1PlacementBank(runtime_layer);
        const std::uint8_t *local_mask = rt_bank
            ? rt_bank->local_compute_mask
            : overlay->direct_local_mask;
        if (local_mask == nullptr)
            return;
        const int top_k = overlay->top_k;
        const int hidden = overlay->hidden;
        const float *const routing_indices = overlay->routing_indices;
        float *const route_partials = overlay->route_partials;
        const int total_slots = live_rows * top_k;
        const bool aligned4 = ((hidden & 3) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(route_partials) & 15u) == 0u);
        const int hidden4 = hidden >> 2;
        const float z = 0.0f;
#pragma unroll 1
        for (int flat_slot = cta_id; flat_slot < total_slots; flat_slot += num_ctas)
        {
            const std::int32_t eid = static_cast<std::int32_t>(routing_indices[flat_slot]);
            if (__ldg(local_mask + eid) != 0u)
                continue;
            float *slot_ptr = route_partials + static_cast<std::size_t>(flat_slot) * hidden;
            if (aligned4)
            {
                auto *slot4 = reinterpret_cast<float4 *>(slot_ptr);
                for (int c4 = tid; c4 < hidden4; c4 += static_cast<int>(blockDim.x))
                {
                    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                                 :: "l"(slot4 + c4), "f"(z), "f"(z), "f"(z), "f"(z)
                                 : "memory");
                }
            }
            else
            {
                for (int c = tid; c < hidden; c += static_cast<int>(blockDim.x))
                    slot_ptr[c] = 0.0f;
            }
        }
    }

    __device__ void phasePeerRoutePublishPayload(
        const Region1OverlayBinding *overlay) noexcept
    {
        if (!overlay || !overlay->peer_route_publish || !overlay->epoch_slot)
            return;
        const std::uint64_t next_epoch = *overlay->epoch_slot;
        if (next_epoch == 0u)
            return;
        const auto &launch = *overlay->peer_route_publish;
        const std::uint32_t width = static_cast<std::uint32_t>(launch.lane.d_model);
        const bool fixed_pt =
            (launch.payload_precision == MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16 &&
             launch.ownership != MoENodeLocalRouteOwnership::ContinuationCohort);
        const bool can_use_scratch_i32 =
            fixed_pt && overlay->cta_scratch != nullptr &&
            (width & 1u) == 0u &&
            static_cast<std::size_t>(width) * sizeof(std::int32_t) <= kRegion1OverlayCtaScratchStrideBytes;

        bool wrote_peer = false;
        const std::uint32_t top_k_u = (overlay->top_k > 0) ? static_cast<std::uint32_t>(overlay->top_k) : 0u;
        const bool prefold_cohort =
            (overlay->prefolded_cohort_rows != 0u) &&
            (launch.ownership == MoENodeLocalRouteOwnership::ContinuationCohort) &&
            (overlay->routing_weights != nullptr) &&
            (top_k_u > 0u) && (top_k_u <= 32u) &&
            (overlay->row_capacity > 0);
        const bool can_prefold_rows =
            fixed_pt && top_k_u > 1u && top_k_u <= 32u &&
            (launch.live_route_slots % top_k_u) == 0u;
        if (prefold_cohort)
        {
            // ContinuationCohort per-row weighted pre-fold: accumulate all GPU-cohort-owned
            // slots for each live token in strict ascending route order (`0-ULP` serial-vs-grouped!)
            // and emit ONE `[1, width]` FP32 row per live token (`5.6-10x` less PCIe P2P traffic!).
            __shared__ std::uint8_t s_row_owned[32];
            __shared__ float s_row_weights[32];
            int raw_live = overlay->live_rows_device ? *overlay->live_rows_device : overlay->row_capacity;
            if (raw_live < 0) raw_live = 0;
            if (raw_live > overlay->row_capacity) raw_live = overlay->row_capacity;
            const std::uint32_t eff_rows = static_cast<std::uint32_t>(raw_live);
            const bool vec4_ok =
                ((width & 3u) == 0u) &&
                (((reinterpret_cast<std::uintptr_t>(launch.canonical_route_contributions) |
                   reinterpret_cast<std::uintptr_t>(launch.lane.route_payload)) &
                  15u) == 0u);
            const std::uint32_t vecs = width >> 2u;
            if (eff_rows > 0u)
            {
                wrote_peer = true;
                if (eff_rows <= 16u && vec4_ok && gridDim.x >= eff_rows)
                {
                    const std::uint32_t ctas_per_row = gridDim.x / eff_rows;
                    const std::uint32_t row = blockIdx.x / ctas_per_row;
                    const std::uint32_t sub = blockIdx.x - row * ctas_per_row;
                    if (row < eff_rows)
                    {
                        const std::uint32_t vecs_per_sub = (vecs + ctas_per_row - 1u) / ctas_per_row;
                        const std::uint32_t vc_begin = sub * vecs_per_sub;
                        const std::uint32_t vc_end =
                            (vc_begin + vecs_per_sub < vecs) ? (vc_begin + vecs_per_sub) : vecs;
                        if (threadIdx.x < top_k_u)
                        {
                            const std::uint32_t slot = row * top_k_u + threadIdx.x;
                            const std::int32_t part = moe_node_local_route_device::routeParticipantForSlot(
                                launch.domain_assignment, slot);
                            s_row_owned[threadIdx.x] = (part >= 0) ? 1u : 0u;
                            s_row_weights[threadIdx.x] = overlay->routing_weights[slot];
                        }
                        __syncthreads();
                        auto *__restrict__ dst4 = reinterpret_cast<float4 *>(
                            launch.lane.route_payload + static_cast<std::size_t>(row) * width);
#pragma unroll 1
                        for (std::uint32_t vc = vc_begin + threadIdx.x; vc < vc_end; vc += blockDim.x)
                        {
                            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 1
                            for (std::uint32_t r = 0u; r < top_k_u; ++r)
                            {
                                if (s_row_owned[r] == 0u)
                                    continue;
                                const float w = s_row_weights[r];
                                const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(
                                    launch.canonical_route_contributions +
                                    static_cast<std::size_t>(row * top_k_u + r) * width);
                                const float4 v = src4[vc];
                                s0 = device_fp32_contract::add(s0, device_fp32_contract::multiply(v.x, w));
                                s1 = device_fp32_contract::add(s1, device_fp32_contract::multiply(v.y, w));
                                s2 = device_fp32_contract::add(s2, device_fp32_contract::multiply(v.z, w));
                                s3 = device_fp32_contract::add(s3, device_fp32_contract::multiply(v.w, w));
                            }
                            dst4[vc] = make_float4(s0, s1, s2, s3);
                        }
                        if (sub == 0u && threadIdx.x == 0u)
                            launch.lane.slot_epochs[row] = next_epoch;
                        __syncthreads();
                    }
                }
                else
                {
                    const bool prefill_fp16 =
                        vec4_ok && (eff_rows > 16u) && (overlay->prefill_peer_fp16 != 0u);
                    const bool fuse_sh_fp16 =
                        prefill_fp16 &&
                        (overlay->direct_peer_shared_down == 0u) &&
                        (overlay->peer_shared_output != nullptr) &&
                        (launch.lane.shared_payload != nullptr) &&
                        (((reinterpret_cast<std::uintptr_t>(overlay->peer_shared_output) |
                           reinterpret_cast<std::uintptr_t>(launch.lane.shared_payload)) &
                          15u) == 0u);
#pragma unroll 1
                    for (std::uint32_t row = blockIdx.x; row < eff_rows; row += gridDim.x)
                    {
                        if (threadIdx.x < top_k_u)
                        {
                            const std::uint32_t slot = row * top_k_u + threadIdx.x;
                            const std::int32_t part = moe_node_local_route_device::routeParticipantForSlot(
                                launch.domain_assignment, slot);
                            s_row_owned[threadIdx.x] = (part >= 0) ? 1u : 0u;
                            s_row_weights[threadIdx.x] = overlay->routing_weights[slot];
                        }
                        __syncthreads();
                        if (prefill_fp16)
                        {
                            auto *__restrict__ dst_h4 = reinterpret_cast<uint2 *>(
                                reinterpret_cast<__half *>(launch.lane.route_payload) +
                                static_cast<std::size_t>(row) * width);
                            const auto *__restrict__ sh_src4 = fuse_sh_fp16
                                ? reinterpret_cast<const float4 *>(
                                      overlay->peer_shared_output + static_cast<std::size_t>(row) * width)
                                : nullptr;
                            auto *__restrict__ sh_dst_h4 = fuse_sh_fp16
                                ? reinterpret_cast<uint2 *>(
                                      reinterpret_cast<__half *>(launch.lane.shared_payload) +
                                      static_cast<std::size_t>(row) * width)
                                : nullptr;
#pragma unroll 1
                            for (std::uint32_t vc = threadIdx.x; vc < vecs; vc += blockDim.x)
                            {
                                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 1
                                for (std::uint32_t r = 0u; r < top_k_u; ++r)
                                {
                                    if (s_row_owned[r] == 0u)
                                        continue;
                                    const float w = s_row_weights[r];
                                    const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(
                                        launch.canonical_route_contributions +
                                        static_cast<std::size_t>(row * top_k_u + r) * width);
                                    const float4 v = src4[vc];
                                    s0 = device_fp32_contract::add(s0, device_fp32_contract::multiply(v.x, w));
                                    s1 = device_fp32_contract::add(s1, device_fp32_contract::multiply(v.y, w));
                                    s2 = device_fp32_contract::add(s2, device_fp32_contract::multiply(v.z, w));
                                    s3 = device_fp32_contract::add(s3, device_fp32_contract::multiply(v.w, w));
                                }
                                const __half2 h0 = __floats2half2_rn(s0, s1);
                                const __half2 h1 = __floats2half2_rn(s2, s3);
                                std::uint32_t u0 = 0u, u1 = 0u;
                                __builtin_memcpy(&u0, &h0, sizeof(u0));
                                __builtin_memcpy(&u1, &h1, sizeof(u1));
                                dst_h4[vc] = make_uint2(u0, u1);
                                if (sh_src4 != nullptr)
                                {
                                    const float4 sv = sh_src4[vc];
                                    const __half2 sh0 = __floats2half2_rn(sv.x, sv.y);
                                    const __half2 sh1 = __floats2half2_rn(sv.z, sv.w);
                                    std::uint32_t su0 = 0u, su1 = 0u;
                                    __builtin_memcpy(&su0, &sh0, sizeof(su0));
                                    __builtin_memcpy(&su1, &sh1, sizeof(su1));
                                    sh_dst_h4[vc] = make_uint2(su0, su1);
                                }
                            }
                            __syncthreads();
                            if (threadIdx.x == 0u)
                                launch.lane.slot_epochs[row] = next_epoch | kMoENodeLocalSlotEpochFP16Bit;
                        }
                        else if (vec4_ok)
                        {
                            float *__restrict__ dst_row =
                                launch.lane.route_payload + static_cast<std::size_t>(row) * width;
                            auto *__restrict__ dst4 = reinterpret_cast<float4 *>(dst_row);
#pragma unroll 1
                            for (std::uint32_t vc = threadIdx.x; vc < vecs; vc += blockDim.x)
                            {
                                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 1
                                for (std::uint32_t r = 0u; r < top_k_u; ++r)
                                {
                                    if (s_row_owned[r] == 0u)
                                        continue;
                                    const float w = s_row_weights[r];
                                    const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(
                                        launch.canonical_route_contributions +
                                        static_cast<std::size_t>(row * top_k_u + r) * width);
                                    const float4 v = src4[vc];
                                    s0 = device_fp32_contract::add(s0, device_fp32_contract::multiply(v.x, w));
                                    s1 = device_fp32_contract::add(s1, device_fp32_contract::multiply(v.y, w));
                                    s2 = device_fp32_contract::add(s2, device_fp32_contract::multiply(v.z, w));
                                    s3 = device_fp32_contract::add(s3, device_fp32_contract::multiply(v.w, w));
                                }
                                dst4[vc] = make_float4(s0, s1, s2, s3);
                            }
                            __syncthreads();
                            if (threadIdx.x == 0u)
                                launch.lane.slot_epochs[row] = next_epoch;
                        }
                        else
                        {
                            float *__restrict__ dst_row =
                                launch.lane.route_payload + static_cast<std::size_t>(row) * width;
#pragma unroll 1
                            for (std::uint32_t col = threadIdx.x; col < width; col += blockDim.x)
                            {
                                float acc = 0.0f;
#pragma unroll 1
                                for (std::uint32_t r = 0u; r < top_k_u; ++r)
                                {
                                    if (s_row_owned[r] == 0u)
                                        continue;
                                    const float v = launch.canonical_route_contributions[
                                        static_cast<std::size_t>(row * top_k_u + r) * width + col];
                                    acc = device_fp32_contract::add(
                                        acc, device_fp32_contract::multiply(v, s_row_weights[r]));
                                }
                                dst_row[col] = acc;
                            }
                            __syncthreads();
                            if (threadIdx.x == 0u)
                                launch.lane.slot_epochs[row] = next_epoch;
                        }
                    }
                }
            }
        }
        else if (can_prefold_rows)
        {
            // Per-row FixedPoint32Adaptive16 peer pre-fold: accumulate all peer-owned
            // route contributions for each token in exact associative int32_t, emit ONE
            // adaptive int16/int32 row into owned[0], and stamp FoldedZeroBit on owned[1..cnt-1]
            // (0 payload bytes sent for folded slots, strictly 0-ULP vs per-slot FixedPoint32Adaptive16).
            const std::uint32_t live_rows_u = launch.live_route_slots / top_k_u;
            const bool base_aligned16 =
                (width & 7u) == 0u && width <= blockDim.x * 16u &&
                (((reinterpret_cast<std::uintptr_t>(launch.canonical_route_contributions) |
                   reinterpret_cast<std::uintptr_t>(launch.lane.route_payload)) & 15u) == 0u);
#pragma unroll 1
            for (std::uint32_t row = blockIdx.x; row < live_rows_u; row += gridDim.x)
            {
                std::uint32_t owned_mask = 0u;
                const std::uint32_t row_slot_base = row * top_k_u;
#pragma unroll 1
                for (std::uint32_t r = 0u; r < top_k_u; ++r)
                {
                    const std::int32_t part = moe_node_local_route_device::routeParticipantForSlot(
                        launch.domain_assignment, row_slot_base + r);
                    if (moe_node_local_route_device::ownsRouteSlot(
                            launch.ownership, part, launch.lane.producer_participant))
                    {
                        owned_mask |= (std::uint32_t{1} << r);
                    }
                }
                if (owned_mask == 0u)
                    continue;
                wrote_peer = true;
                const std::uint32_t first_r =
                    static_cast<std::uint32_t>(__ffs(static_cast<int>(owned_mask)) - 1);
                const std::uint32_t orig0 = row_slot_base + first_r;
                float *dst = launch.lane.route_payload + static_cast<std::size_t>(orig0) * width;
                bool is_wide = true;

                if (base_aligned16)
                {
                    const std::uint32_t chunks = width >> 3u;
                    std::int32_t qb[2][8] = {};
                    std::uint32_t rem = owned_mask;
#pragma unroll 1
                    while (rem != 0u)
                    {
                        const std::uint32_t r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                        rem &= (rem - 1u);
                        const auto *src4 = reinterpret_cast<const float4 *>(
                            launch.canonical_route_contributions +
                            static_cast<std::size_t>(row_slot_base + r) * width);
                        for (std::uint32_t pass = 0u; pass < 2u; ++pass)
                        {
                            const std::uint32_t c = threadIdx.x + pass * blockDim.x;
                            if (c < chunks)
                            {
                                const float4 lo = src4[c * 2u];
                                const float4 hi = src4[c * 2u + 1u];
                                qb[pass][0] += quantizePrefillFixed32(lo.x);
                                qb[pass][1] += quantizePrefillFixed32(lo.y);
                                qb[pass][2] += quantizePrefillFixed32(lo.z);
                                qb[pass][3] += quantizePrefillFixed32(lo.w);
                                qb[pass][4] += quantizePrefillFixed32(hi.x);
                                qb[pass][5] += quantizePrefillFixed32(hi.y);
                                qb[pass][6] += quantizePrefillFixed32(hi.z);
                                qb[pass][7] += quantizePrefillFixed32(hi.w);
                            }
                        }
                    }
                    int local_wide = 0;
                    for (std::uint32_t pass = 0u; pass < 2u; ++pass)
                    {
                        const std::uint32_t c = threadIdx.x + pass * blockDim.x;
                        if (c < chunks)
                        {
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                if (qb[pass][j] < -32768 || qb[pass][j] > 32767)
                                    local_wide = 1;
                        }
                    }
                    is_wide = (__syncthreads_or(local_wide) != 0);
                    if (!is_wide)
                    {
                        auto *dst_u4 = reinterpret_cast<uint4 *>(dst);
                        auto pk2 = [](std::int32_t a, std::int32_t b) -> std::uint32_t {
                            return static_cast<std::uint32_t>(static_cast<std::uint16_t>(static_cast<std::int16_t>(a))) |
                                   (static_cast<std::uint32_t>(static_cast<std::uint16_t>(static_cast<std::int16_t>(b))) << 16u);
                        };
                        for (std::uint32_t pass = 0u; pass < 2u; ++pass)
                        {
                            const std::uint32_t c = threadIdx.x + pass * blockDim.x;
                            if (c < chunks)
                            {
                                dst_u4[c] = make_uint4(
                                    pk2(qb[pass][0], qb[pass][1]),
                                    pk2(qb[pass][2], qb[pass][3]),
                                    pk2(qb[pass][4], qb[pass][5]),
                                    pk2(qb[pass][6], qb[pass][7]));
                            }
                        }
                    }
                    else
                    {
                        auto *dst_i4 = reinterpret_cast<int4 *>(dst);
                        for (std::uint32_t pass = 0u; pass < 2u; ++pass)
                        {
                            const std::uint32_t c = threadIdx.x + pass * blockDim.x;
                            if (c < chunks)
                            {
                                dst_i4[c * 2u] = make_int4(qb[pass][0], qb[pass][1], qb[pass][2], qb[pass][3]);
                                dst_i4[c * 2u + 1u] = make_int4(qb[pass][4], qb[pass][5], qb[pass][6], qb[pass][7]);
                            }
                        }
                    }
                }
                else if (can_use_scratch_i32)
                {
                    auto *const q_scratch = reinterpret_cast<std::int32_t *>(ctaScratchSlice(overlay));
                    int local_wide = 0;
#pragma unroll 1
                    for (std::uint32_t col = threadIdx.x; col < width; col += blockDim.x)
                    {
                        std::int32_t acc = 0;
                        std::uint32_t rem = owned_mask;
#pragma unroll 1
                        while (rem != 0u)
                        {
                            const std::uint32_t r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                            rem &= (rem - 1u);
                            const float *src = launch.canonical_route_contributions +
                                static_cast<std::size_t>(row_slot_base + r) * width;
                            acc += quantizePrefillFixed32(src[col]);
                        }
                        q_scratch[col] = acc;
                        if (acc < -32768 || acc > 32767)
                            local_wide = 1;
                    }
                    is_wide = (__syncthreads_or(local_wide) != 0);
                    if (!is_wide)
                    {
                        auto *dst_u32 = reinterpret_cast<std::uint32_t *>(dst);
                        const std::uint32_t pairs = width >> 1u;
#pragma unroll 1
                        for (std::uint32_t p = threadIdx.x; p < pairs; p += blockDim.x)
                        {
                            const auto a = static_cast<std::uint16_t>(static_cast<std::int16_t>(q_scratch[p * 2u]));
                            const auto b = static_cast<std::uint16_t>(static_cast<std::int16_t>(q_scratch[p * 2u + 1u]));
                            dst_u32[p] = static_cast<std::uint32_t>(a) | (static_cast<std::uint32_t>(b) << 16u);
                        }
                    }
                    else
                    {
                        auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst);
#pragma unroll 1
                        for (std::uint32_t col = threadIdx.x; col < width; col += blockDim.x)
                            dst_i32[col] = q_scratch[col];
                    }
                }
                else
                {
                    auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst);
#pragma unroll 1
                    for (std::uint32_t col = threadIdx.x; col < width; col += blockDim.x)
                    {
                        std::int32_t acc = 0;
                        std::uint32_t rem = owned_mask;
#pragma unroll 1
                        while (rem != 0u)
                        {
                            const std::uint32_t r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                            rem &= (rem - 1u);
                            const float *src = launch.canonical_route_contributions +
                                static_cast<std::size_t>(row_slot_base + r) * width;
                            acc += quantizePrefillFixed32(src[col]);
                        }
                        dst_i32[col] = acc;
                    }
                }
                __syncthreads();
                if (threadIdx.x < top_k_u && ((owned_mask & (std::uint32_t{1} << threadIdx.x)) != 0u))
                {
                    const std::uint64_t ew = (threadIdx.x == first_r)
                        ? (next_epoch | (is_wide ? kMoENodeLocalSlotEpochWideBit : 0u))
                        : (next_epoch | kMoENodeLocalSlotEpochFoldedZeroBit);
                    launch.lane.slot_epochs[row_slot_base + threadIdx.x] = ew;
                }
            }
        }
        else
        {
#pragma unroll 1
        for (std::uint32_t slot = blockIdx.x; slot < launch.live_route_slots; slot += gridDim.x)
        {
            const std::int32_t part =
                moe_node_local_route_device::routeParticipantForSlot(launch.domain_assignment, slot);
            if (!moe_node_local_route_device::ownsRouteSlot(
                    launch.ownership, part, launch.lane.producer_participant))
                continue;
            wrote_peer = true;
            const std::size_t base = static_cast<std::size_t>(slot) * width;
            const float *src = launch.canonical_route_contributions + base;
            float *dst = launch.lane.route_payload + base;
            std::uint64_t epoch_word = next_epoch;
            if (fixed_pt)
            {
                const bool fast_aligned =
                    (width & 7u) == 0u && width <= blockDim.x * 16u &&
                    (((reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst)) & 15u) == 0u);
                bool is_wide = true;
                if (fast_aligned)
                {
                    // Vectorized 128-bit float4 loads -> register buffer -> 128-bit uint4/int4 P2P stores
                    // (eliminates 20 MB/layer global cta_scratch round-trip & 4x narrower 32-bit P2P stores!).
                    const std::uint32_t chunks = width >> 3u;
                    const auto *src4 = reinterpret_cast<const float4 *>(src);
                    std::int32_t qb[2][8];
                    int local_wide = 0;
                    for (std::uint32_t pass = 0u; pass < 2u; ++pass)
                    {
                        const std::uint32_t c = threadIdx.x + pass * blockDim.x;
                        if (c < chunks)
                        {
                            const float4 lo = src4[c * 2u];
                            const float4 hi = src4[c * 2u + 1u];
                            qb[pass][0] = quantizePrefillFixed32(lo.x);
                            qb[pass][1] = quantizePrefillFixed32(lo.y);
                            qb[pass][2] = quantizePrefillFixed32(lo.z);
                            qb[pass][3] = quantizePrefillFixed32(lo.w);
                            qb[pass][4] = quantizePrefillFixed32(hi.x);
                            qb[pass][5] = quantizePrefillFixed32(hi.y);
                            qb[pass][6] = quantizePrefillFixed32(hi.z);
                            qb[pass][7] = quantizePrefillFixed32(hi.w);
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                if (qb[pass][j] < -32768 || qb[pass][j] > 32767)
                                    local_wide = 1;
                        }
                    }
                    is_wide = (__syncthreads_or(local_wide) != 0);
                    if (!is_wide)
                    {
                        auto *dst_u4 = reinterpret_cast<uint4 *>(dst);
                        auto pk2 = [](std::int32_t a, std::int32_t b) -> std::uint32_t {
                            return static_cast<std::uint32_t>(static_cast<std::uint16_t>(static_cast<std::int16_t>(a))) |
                                   (static_cast<std::uint32_t>(static_cast<std::uint16_t>(static_cast<std::int16_t>(b))) << 16u);
                        };
                        for (std::uint32_t pass = 0u; pass < 2u; ++pass)
                        {
                            const std::uint32_t c = threadIdx.x + pass * blockDim.x;
                            if (c < chunks)
                            {
                                dst_u4[c] = make_uint4(
                                    pk2(qb[pass][0], qb[pass][1]),
                                    pk2(qb[pass][2], qb[pass][3]),
                                    pk2(qb[pass][4], qb[pass][5]),
                                    pk2(qb[pass][6], qb[pass][7]));
                            }
                        }
                    }
                    else
                    {
                        auto *dst_i4 = reinterpret_cast<int4 *>(dst);
                        for (std::uint32_t pass = 0u; pass < 2u; ++pass)
                        {
                            const std::uint32_t c = threadIdx.x + pass * blockDim.x;
                            if (c < chunks)
                            {
                                dst_i4[c * 2u] = make_int4(qb[pass][0], qb[pass][1], qb[pass][2], qb[pass][3]);
                                dst_i4[c * 2u + 1u] = make_int4(qb[pass][4], qb[pass][5], qb[pass][6], qb[pass][7]);
                            }
                        }
                    }
                }
                else if (can_use_scratch_i32)
                {
                    auto *const q_scratch = reinterpret_cast<std::int32_t *>(ctaScratchSlice(overlay));
                    int local_wide = 0;
#pragma unroll 1
                    for (std::uint32_t col = threadIdx.x; col < width; col += blockDim.x)
                    {
                        const std::int32_t q = quantizePrefillFixed32(src[col]);
                        q_scratch[col] = q;
                        if (q < -32768 || q > 32767)
                            local_wide = 1;
                    }
                    is_wide = (__syncthreads_or(local_wide) != 0);
                    if (!is_wide)
                    {
                        auto *dst_u32 = reinterpret_cast<std::uint32_t *>(dst);
                        const std::uint32_t pairs = width >> 1u;
#pragma unroll 1
                        for (std::uint32_t p = threadIdx.x; p < pairs; p += blockDim.x)
                        {
                            const auto a = static_cast<std::uint16_t>(static_cast<std::int16_t>(q_scratch[p * 2u]));
                            const auto b = static_cast<std::uint16_t>(static_cast<std::int16_t>(q_scratch[p * 2u + 1u]));
                            dst_u32[p] = static_cast<std::uint32_t>(a) | (static_cast<std::uint32_t>(b) << 16u);
                        }
                    }
                    else
                    {
                        auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst);
#pragma unroll 1
                        for (std::uint32_t col = threadIdx.x; col < width; col += blockDim.x)
                            dst_i32[col] = q_scratch[col];
                    }
                }
                else
                {
                    auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst);
#pragma unroll 1
                    for (std::uint32_t col = threadIdx.x; col < width; col += blockDim.x)
                        dst_i32[col] = quantizePrefillFixed32(src[col]);
                }
                if (is_wide)
                    epoch_word |= kMoENodeLocalSlotEpochWideBit;
            }
            else
            {
                copyRowLocalToMapped(src, dst, width);
            }
            __syncthreads();
            if (threadIdx.x == 0u)
                launch.lane.slot_epochs[slot] = epoch_word;
        }
        }
        const bool shared_already_fused_fp16 =
            prefold_cohort &&
            (overlay->direct_peer_shared_down == 0u) &&
            (overlay->prefill_peer_fp16 != 0u) &&
            (overlay->peer_shared_output != nullptr) &&
            (launch.lane.shared_payload != nullptr) &&
            ((width & 3u) == 0u) &&
            (((reinterpret_cast<std::uintptr_t>(launch.canonical_route_contributions) |
               reinterpret_cast<std::uintptr_t>(launch.lane.route_payload) |
               reinterpret_cast<std::uintptr_t>(overlay->peer_shared_output) |
               reinterpret_cast<std::uintptr_t>(launch.lane.shared_payload)) &
              15u) == 0u) &&
            ([&]() {
                int r_chk = overlay->live_rows_device ? *overlay->live_rows_device : overlay->row_capacity;
                if (r_chk < 0) r_chk = 0;
                if (r_chk > overlay->row_capacity) r_chk = overlay->row_capacity;
                return r_chk > 16;
            }());
        if ((overlay->direct_peer_shared_down != 0u || shared_already_fused_fp16) &&
            launch.lane.shared_payload != nullptr)
        {
            // Phase 5b SharedDown or the fused FP16 prefold loop above already wrote lane.shared_payload;
            // still mark wrote_peer so every CTA drains P2P writes via __threadfence_system().
            wrote_peer = true;
        }
        else if (overlay->peer_shared_output != nullptr &&
                 launch.lane.shared_payload != nullptr)
        {
            int m_live = overlay->live_rows_device ? *overlay->live_rows_device : overlay->row_capacity;
            if (m_live < 0) m_live = 0;
            if (m_live > overlay->row_capacity) m_live = overlay->row_capacity;
            const std::uint32_t eff_rows = static_cast<std::uint32_t>(m_live);
            const bool sh_vec4_ok =
                ((width & 3u) == 0u) &&
                (((reinterpret_cast<std::uintptr_t>(overlay->peer_shared_output) |
                   reinterpret_cast<std::uintptr_t>(launch.lane.shared_payload)) &
                  15u) == 0u);
            if (eff_rows > 0u && eff_rows <= 16u && sh_vec4_ok && gridDim.x >= eff_rows)
            {
                const std::uint32_t ctas_per_row = gridDim.x / eff_rows;
                const std::uint32_t row = blockIdx.x / ctas_per_row;
                const std::uint32_t sub = blockIdx.x - row * ctas_per_row;
                if (row < eff_rows)
                {
                    wrote_peer = true;
                    const std::uint32_t vecs = width >> 2u;
                    const std::uint32_t vecs_per_sub = (vecs + ctas_per_row - 1u) / ctas_per_row;
                    const std::uint32_t vc_begin = sub * vecs_per_sub;
                    const std::uint32_t vc_end =
                        (vc_begin + vecs_per_sub < vecs) ? (vc_begin + vecs_per_sub) : vecs;
                    const std::size_t base = static_cast<std::size_t>(row) * width;
                    const auto *__restrict__ s4 = reinterpret_cast<const float4 *>(overlay->peer_shared_output + base);
                    auto *__restrict__ d4 = reinterpret_cast<float4 *>(launch.lane.shared_payload + base);
#pragma unroll 1
                    for (std::uint32_t vc = vc_begin + threadIdx.x; vc < vc_end; vc += blockDim.x)
                        d4[vc] = s4[vc];
                }
            }
            else
            {
#pragma unroll 1
                for (std::uint32_t row = blockIdx.x; row < eff_rows; row += gridDim.x)
                {
                    wrote_peer = true;
                    const std::size_t base = static_cast<std::size_t>(row) * width;
                    copyRowLocalToMapped(
                        overlay->peer_shared_output + base,
                        launch.lane.shared_payload + base,
                        width);
                }
            }
        }
        if (wrote_peer)
        {
            __syncthreads();
            if (threadIdx.x == 0u)
                __threadfence_system();
        }
    }

    __device__ void phasePeerRoutePublishFinish(
        const Region1OverlayBinding *overlay) noexcept
    {
        if (!overlay || blockIdx.x != 0u || threadIdx.x != 0u ||
            !overlay->peer_route_publish || !overlay->epoch_slot)
            return;
        const std::uint64_t next_epoch = *overlay->epoch_slot;
        if (next_epoch == 0u || !overlay->peer_route_publish->valid())
            return;
        if (moe_node_local_route_device::laneAborted(overlay->peer_route_publish->lane))
            return;
        __threadfence_system();
        moe_node_local_route_device::storeSystemRelease64(
            &overlay->peer_route_publish->lane.control->produced_epoch, next_epoch);
    }
} // namespace llaminar2::cuda::mapped_overlay

namespace llaminar2::cuda::mapped_overlay_return_fold_gate
{
    namespace
    {
        using namespace moe_activation_packet_device;

        constexpr unsigned int kRegion2Threads = 256u;
        constexpr unsigned int kStage0Threads = 64u;

        __device__ __forceinline__ void storeRelaxedSysU16(std::uint16_t *addr, std::uint16_t val) noexcept
        {
            asm volatile("st.relaxed.sys.global.u16 [%0], %1;" :: "l"(addr), "h"(val) : "memory");
        }

        __device__ __forceinline__ void storeRelaxedSysU32(std::uint32_t *addr, std::uint32_t val) noexcept
        {
            asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
        }

        __device__ __forceinline__ void storeRelaxedSysU64(std::uint64_t *addr, std::uint64_t val) noexcept
        {
            asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
        }

        __device__ __forceinline__ void storeRelaxedSysU128(uint4 *addr, uint4 v) noexcept
        {
            asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }

        __device__ __forceinline__ std::uint32_t loadAcquireSysU32(const std::uint32_t *addr) noexcept
        {
            std::uint32_t val = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
            return val;
        }

        __device__ __forceinline__ void storeReleaseSysU32(std::uint32_t *addr, std::uint32_t val) noexcept
        {
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
        }

        __device__ __forceinline__ void publishCombinedFloat4(
            float *__restrict__ local_combined_output,
            std::size_t v_idx,
            float4 c4,
            bool fuse_p2p,
            bool p2p_fp16,
            const std::uint64_t *p2p_scratch,
            const std::uint64_t *sh_p2p_dst,
            std::uint32_t p2p_count,
            std::size_t cap_elems) noexcept
        {
            if (!fuse_p2p)
            {
                reinterpret_cast<float4 *>(local_combined_output)[v_idx] = c4;
                return;
            }
            if (p2p_fp16)
            {
                const __half2 h0 = __floats2half2_rn(c4.x, c4.y);
                const __half2 h1 = __floats2half2_rn(c4.z, c4.w);
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                reinterpret_cast<float4 *>(local_combined_output)[v_idx] =
                    make_float4(f0.x, f0.y, f1.x, f1.y);
                std::uint32_t u0 = 0u, u1 = 0u;
                __builtin_memcpy(&u0, &h0, sizeof(u0));
                __builtin_memcpy(&u1, &h1, sizeof(u1));
                const std::uint64_t packed64 =
                    (static_cast<std::uint64_t>(u1) << 32u) | static_cast<std::uint64_t>(u0);
                const std::size_t elem_off = (v_idx << 2u);
#pragma unroll 1
                for (std::uint32_t p = 0u; p < p2p_count; ++p)
                {
                    const std::uint64_t dst_va =
                        (p < 16u) ? sh_p2p_dst[p] : p2p_scratch[1u + 2u * p];
                    if (dst_va != 0u)
                    {
                        auto *peer_h = reinterpret_cast<__half *>(dst_va) + cap_elems + elem_off;
                        storeRelaxedSysU64(reinterpret_cast<std::uint64_t *>(peer_h), packed64);
                    }
                }
                return;
            }
            reinterpret_cast<float4 *>(local_combined_output)[v_idx] = c4;
            const uint4 u4 = make_uint4(
                __float_as_uint(c4.x), __float_as_uint(c4.y),
                __float_as_uint(c4.z), __float_as_uint(c4.w));
#pragma unroll 1
            for (std::uint32_t p = 0u; p < p2p_count; ++p)
            {
                const std::uint64_t dst_va =
                    (p < 16u) ? sh_p2p_dst[p] : p2p_scratch[1u + 2u * p];
                if (dst_va != 0u)
                {
                    auto *peer_f4 = reinterpret_cast<uint4 *>(dst_va) + v_idx;
                    storeRelaxedSysU128(peer_f4, u4);
                }
            }
        }

        __device__ __forceinline__ void publishCombinedScalar(
            float *__restrict__ local_combined_output,
            std::size_t out_idx,
            float val,
            bool fuse_p2p,
            bool p2p_fp16,
            const std::uint64_t *p2p_scratch,
            const std::uint64_t *sh_p2p_dst,
            std::uint32_t p2p_count,
            std::size_t cap_elems) noexcept
        {
            if (!fuse_p2p)
            {
                local_combined_output[out_idx] = val;
                return;
            }
            if (p2p_fp16)
            {
                const __half h = __float2half_rn(val);
                local_combined_output[out_idx] = __half2float(h);
                std::uint16_t bits = 0u;
                __builtin_memcpy(&bits, &h, sizeof(bits));
#pragma unroll 1
                for (std::uint32_t p = 0u; p < p2p_count; ++p)
                {
                    const std::uint64_t dst_va =
                        (p < 16u) ? sh_p2p_dst[p] : p2p_scratch[1u + 2u * p];
                    if (dst_va != 0u)
                    {
                        auto *peer_h = reinterpret_cast<std::uint16_t *>(
                            reinterpret_cast<__half *>(dst_va) + cap_elems + out_idx);
                        storeRelaxedSysU16(peer_h, bits);
                    }
                }
                return;
            }
            local_combined_output[out_idx] = val;
            const std::uint32_t fbits = __float_as_uint(val);
#pragma unroll 1
            for (std::uint32_t p = 0u; p < p2p_count; ++p)
            {
                const std::uint64_t dst_va =
                    (p < 16u) ? sh_p2p_dst[p] : p2p_scratch[1u + 2u * p];
                if (dst_va != 0u)
                {
                    auto *peer_u32 = reinterpret_cast<std::uint32_t *>(dst_va) + out_idx;
                    storeRelaxedSysU32(peer_u32, fbits);
                }
            }
        }

        /** @brief Device helper for original-slot native rearm inside a batched block. */
        __device__ __forceinline__ void executeOriginalNativeBeginBlock(
            const MoEOverlayOriginalNativeBeginLaunch &launch) noexcept
        {
            __shared__ std::uint32_t selected;
            __shared__ bool accepted;
            __shared__ alignas(MoEOverlayActivationEpochIdentity) unsigned char
                identity_storage[sizeof(MoEOverlayActivationEpochIdentity)];
            auto &identity = *reinterpret_cast<MoEOverlayActivationEpochIdentity *>(identity_storage);

            if (threadIdx.x == 0u)
            {
                selected = kMoEOverlayNativeInvocationNoSlot;
                accepted = false;
                if (launch.valid() && !nativeLaneAborted(launch.control))
                {
                    const auto previous = launch.grant->generation;
                    std::uint64_t next_generation = kMoEOverlayActivationMaxGeneration + 1u;
                    for (std::uint32_t index = 0u; index < launch.original_invocations.original_slot_count; ++index)
                    {
                        const auto &slot = launch.original_invocations.original_slots[index];
                        const auto generation = loadSystemAcquire64(&slot.published_generation);
                        if (generation == 0u || generation <= previous || generation >= next_generation)
                            continue;
                        if (loadPeerPublished(&slot.identity.channel_nonce) != launch.control->channel.channel_nonce)
                            continue;
                        const auto rows = std::uint64_t(loadPeerPublished(&slot.identity.request_count)) *
                                          loadPeerPublished(&slot.identity.physical_rows_per_request);
                        if (rows != std::uint64_t(launch.physical_rows))
                            continue;
                        next_generation = generation;
                        selected = index;
                    }
                    accepted = selected != kMoEOverlayNativeInvocationNoSlot;
                }
                if (!accepted && launch.control)
                    nativeAbortLane(launch.control, MoEOverlayActivationStatusCode::InvalidIdentity);
            }
            __syncthreads();
            if (!accepted)
                return;

            const auto *record = launch.original_invocations.original_slots + selected;
            const auto *source = reinterpret_cast<const std::uint64_t *>(&record->identity);
            auto *destination = reinterpret_cast<std::uint64_t *>(&identity);
            for (std::uint32_t word = threadIdx.x; word < sizeof(identity) / sizeof(std::uint64_t); word += blockDim.x)
                destination[word] = loadPeerPublished(source + word);
            __syncthreads();

            if (threadIdx.x == 0u)
            {
                const auto generation = loadSystemAcquire64(&record->published_generation);
                accepted = record->abi_version == kMoEOverlayNativeInvocationABIVersion &&
                    record->reserved == 0u &&
                    record->original_slot_index == selected &&
                    identity.original_slot_index == selected &&
                    identity.stage_count == launch.retained_stage_count &&
                    record->timeout_not_before_ns != 0u &&
                    loadSystemAcquire64(&record->cancelled_generation) == 0u &&
                    moeOverlayNativeInvocationAdmissionMatches(
                        identity, generation, launch.control->channel, launch.physical_rows);
                while (accepted && !nativePreviousPayloadRetired(launch.control, launch.grant->generation))
                {
                    if (nativeLaneAborted(launch.control) ||
                        loadSystemAcquire64(&record->cancelled_generation) != 0u)
                    {
                        accepted = false;
                        break;
                    }
                    __nanosleep(64u);
                }
                if (accepted)
                {
                    const auto state = nativeAcquire32(&launch.control->admission.state);
                    accepted = moeOverlayNativeInvocationRearmStateAllowed(state) &&
                        nativeCompare32(&launch.control->admission.state, state,
                                        raw(MoEOverlayActivationAdmissionState::Idle));
                }
                if (accepted)
                {
                    accepted = closeMoEOverlayActivationAdmissionPublication(
                        [&]() { return loadSystemAcquire64(&launch.control->admission.ready_signal); },
                        [&](std::uint64_t expected, std::uint64_t desired) {
                            return nativeCompare64(&launch.control->admission.ready_signal, expected, desired);
                        });
                }
                if (accepted)
                {
                    for (auto &bank : launch.control->buffers)
                    {
                        bank.dispatch_descriptor = {};
                        bank.return_descriptor = {};
                        nativeRelease64(&bank.dispatch_signal.value, 0u);
                        nativeRelease64(&bank.return_signal.value, 0u);
                    }
                }
                else
                {
                    nativeAbortLane(launch.control, MoEOverlayActivationStatusCode::ExplicitAbort);
                }
            }
            __syncthreads();
            if (!accepted)
                return;

            auto *control_words = reinterpret_cast<std::uint64_t *>(&launch.control->identity);
            const auto *identity_words = reinterpret_cast<const std::uint64_t *>(&identity);
            for (std::uint32_t word = threadIdx.x; word < sizeof(identity) / sizeof(std::uint64_t); word += blockDim.x)
                control_words[word] = identity_words[word];
            __syncthreads();

            if (threadIdx.x == 0u)
            {
                nativeArmEndpoint(launch.control->continuation_status, identity);
                nativeArmEndpoint(launch.control->follower_status, identity);
                launch.control->admission.timeout_not_before_ns = record->timeout_not_before_ns;
                launch.control->admission.observed_timeout_ns = 0u;
                launch.control->admission.digest = identity.digest;
                nativeRelease64(&launch.control->admission.last_generation, identity.epoch_generation);
                const auto code = nativeAcquire32(&launch.control->admission.code);
                if ((code != raw(MoEOverlayActivationStatusCode::Idle) &&
                     code != raw(MoEOverlayActivationStatusCode::Success)) ||
                    !nativeCompare32(&launch.control->admission.code, code,
                                     raw(MoEOverlayActivationStatusCode::Success)) ||
                    loadSystemAcquire64(&record->cancelled_generation) != 0u ||
                    !nativeCompare32(&launch.control->admission.state,
                                     raw(MoEOverlayActivationAdmissionState::Idle),
                                     raw(MoEOverlayActivationAdmissionState::Armed)))
                {
                    nativeAbortLane(launch.control, MoEOverlayActivationStatusCode::ExplicitAbort);
                }
                else if (!publishMoEOverlayActivationAdmissionPublication(
                    [&](std::uint64_t expected, std::uint64_t desired) {
                        return nativeCompare64(&launch.control->admission.ready_signal, expected, desired);
                    }))
                {
                    nativeAbortLane(launch.control, MoEOverlayActivationStatusCode::ExplicitAbort);
                }
            }
        }

        __global__ __launch_bounds__(kStage0Threads) void beginOriginalOverlayBatchKernel(
            const MoEOverlayOriginalNativeBeginLaunch *launches,
            std::uint32_t lane_count)
        {
            if (blockIdx.x >= lane_count || !launches)
                return;
            const auto &launch = launches[blockIdx.x];
            if (launch.original_invocations.deviceOwned())
                executeOriginalNativeBeginBlock(launch);
        }

        __global__ __launch_bounds__(kStage0Threads) void beginAndAcquireOriginalOverlayBatchKernel(
            const MappedOverlayStage0Lane *lanes,
            std::uint32_t lane_count)
        {
            if (blockIdx.x >= lane_count || !lanes)
                return;
            const auto &lane = lanes[blockIdx.x];
            if (lane.begin.original_invocations.deviceOwned())
                executeOriginalNativeBeginBlock(lane.begin);
            __syncthreads();
            if (threadIdx.x != 0u)
                return;
            if (lane.admission_wait.valid())
                waitSystemAcquire64(lane.admission_wait);
            const auto &pack = lane.pack;
            if (!acquireStage0GrantCold(
                    pack.control,
                    pack.grant,
                    MoEOverlayActivationEndpoint::Continuation,
                    0u,
                    pack.physical_rows,
                    pack.target_participant_id,
                    pack.placement))
            {
                publishFailure(
                    pack.control,
                    pack.grant,
                    MoEOverlayActivationEndpoint::Continuation,
                    MoEOverlayActivationOperation::PublishDispatch,
                    MoEOverlayActivationStatusCode::InvalidControl,
                    0u,
                    pack.model_layer_index,
                    0u);
            }
        }

        /** @brief Exact 256-thread shared expert gate sigmoid dot matching shared_expert_gate_add_kernel bit-for-bit. */
        __device__ __forceinline__ void computeSharedGateRow(
            const float *__restrict__ normalized_input,
            const float *__restrict__ shared_gate_inp,
            float *__restrict__ gate_factors_scratch,
            int row,
            int d_model,
            float *__restrict__ partial) noexcept
        {
            const float *x = normalized_input + static_cast<std::size_t>(row) * d_model;
            float dot = 0.0f;
            if ((d_model & 3) == 0)
            {
                const int n4 = d_model >> 2;
                const auto *x4 = reinterpret_cast<const float4 *>(x);
                const auto *g4 = reinterpret_cast<const float4 *>(shared_gate_inp);
                for (int i = static_cast<int>(threadIdx.x); i < n4; i += static_cast<int>(blockDim.x))
                {
                    const float4 a = x4[i];
                    const float4 b = g4[i];
                    dot += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            }
            else
            {
                for (int i = static_cast<int>(threadIdx.x); i < d_model; i += static_cast<int>(blockDim.x))
                    dot += x[i] * shared_gate_inp[i];
            }
            partial[threadIdx.x] = dot;
            __syncthreads();
            if (threadIdx.x < 32u)
            {
                const int lane = static_cast<int>(threadIdx.x);
                const float low = (partial[lane] + partial[lane + 128]) +
                                  (partial[lane + 64] + partial[lane + 192]);
                const float high = (partial[lane + 32] + partial[lane + 160]) +
                                   (partial[lane + 96] + partial[lane + 224]);
                float total = low + high;
#pragma unroll
                for (int stride = 16; stride > 0; stride >>= 1)
                    total += __shfl_down_sync(0xffffffffu, total, stride);
                if (lane == 0)
                    gate_factors_scratch[row] = 1.0f / (1.0f + expf(-total));
            }
            __syncthreads();
        }

        /** @brief Read one ordinary continuation slot after the protocol acquired all peer lanes. */
        __device__ __forceinline__ float reduceCohortSlot(const MoENodeLocalRouteConsumeLaunch &rc,
            std::size_t elem) noexcept
        {
            return device_cohort_route_fold::reduceSlot(rc.root_canonical_route_contributions[elem],
                rc.root_participant, rc.peers, rc.peer_count, [=](const auto &peer) {
                    return peer.mapped_route_payload == peer.route_payload
                        ? loadPeerPublished(peer.route_payload + elem) : peer.route_payload[elem];
                });
        }

        /** @brief Stripe only the GPU slots over resident CTAs, without a compact index bank.
         * Each warp sees the same immutable ownership ballot. Its cursor counts hidden
         * tiles among winners, not among original slots, so skew cannot strand CTAs.
         * A ballot can supply many tiles to each CTA, including in a one-CTA grid. */
        __device__ __forceinline__ void reduceCohortTiles(const MoENodeLocalRouteConsumeLaunch &rc,
            unsigned slots, float *sums)
        {
            static_assert(kRegion2Threads % 32u == 0u);
            const unsigned tiles = 1u + (rc.d_model - 1u) / kRegion2Threads;
            std::size_t cursor = blockIdx.x;
            for (std::size_t base = 0; base < slots; base += 32u)
            {
                const auto i = base + (threadIdx.x & 31u);
                const unsigned mask = __ballot_sync(0xffffffffu,
                    i < slots && rc.domain_assignment.participant_ids[i] >= 0);
                // The width is a positive int, hence 32 * ceil(width/256) fits unsigned.
                const unsigned offered = __popc(mask) * tiles;
                for (; cursor < offered; cursor += gridDim.x)
                {
                    const unsigned task = static_cast<unsigned>(cursor);
                    const unsigned col = (task % tiles) * kRegion2Threads + threadIdx.x;
                    if (col >= rc.d_model) continue;
                    const auto slot = base + __fns(mask, 0, 1u + task / tiles);
                    const auto elem = slot * rc.d_model + col;
                    sums[elem] = reduceCohortSlot(rc, elem);
                }
                cursor -= offered;
            }
        }

#if CUDART_VERSION >= 13000
        /**
         * @brief Acquire one colocated CPU ticket and return its live payload rows to the whole block.
         * @param ticket Original mapped publication bound into the following work node.
         * @return Compact rows to materialize; zero for an empty, aborted or completion-only publication.
         * @details Accepts exactly what acknowledgeCanonicalRouteTicket() accepts. Any other record would
         * never be acknowledged and would leave stale CPU slots in the sum, so it is fatal here.
         */
        __device__ __forceinline__ unsigned acquireCohortTicketRows(
            const MoEOverlayCanonicalRouteTicketConsumeLaunch &ticket)
        {
            if (!threadIdx.x) awaitCanonicalRouteTicket(ticket.control);
            __syncthreads();
            const auto control = snapshotPeerPublishedBlock(ticket.control);
            const auto status = static_cast<MoEOverlayCanonicalRouteTicketStatus>(control.publication_status);
            const bool returned = moeOverlayCanonicalRouteTicketStatusSucceeded(status) && control.residency_epoch;
            const bool aborted = status == MoEOverlayCanonicalRouteTicketStatus::Aborted &&
                !control.residency_epoch && !control.live_entry_count;
            if (!control.valid() || !control.publicationPending() || !(returned || aborted) ||
                control.d_model != ticket.d_model ||
                static_cast<std::size_t>(control.route_capacity) != ticket.route_capacity ||
                control.live_entry_count > (ticket.metadataOnly() ? 0u : ticket.route_capacity))
                __trap();
            return static_cast<unsigned>(control.live_entry_count);
        }

        /**
         * @brief Await the local CPU tickets, then size the cooperative return from live work only.
         * @param handle The cooperative work node that follows.
         * @param inv The exact operands of that node.
         * @param resident Largest grid that can be resident at once.
         *
         * The work node spreads CPU rows and GPU slot tiles over the same blocks in two phases with a grid
         * barrier between them. The larger phase therefore sets the grid: adding both counts would submit
         * blocks without work. CPU-only and empty batches still owe one acknowledgement per lane plus peer progress.
         *
         * This node really waits. A prefill graph whose CPU stages all publish mapped tickets becomes one
         * retained parent, and submitRetainedParentWithConcurrentTicketService() launches every layer of it
         * before the CPU service has finished the first one. The wait still cannot deadlock:
         *  - the service runs on its own host worker, armed before the launch, so a submission that blocks on
         *    backpressure does not stop it, and after a CPU fault it publishes an abort to every pending ticket;
         *  - captured units are chained by full completion, so both dispatch releases of this layer precede this
         *    node, and the service waits for no later kernel of this layer on either GPU;
         *  - the acknowledgement behind the grid barrier only gates the next publication of this ticket, which
         *    follows a later dispatch on this same stream.
         * If any CPU stage declines the concurrent service, replay stays segmented and submits this unit after
         * the CPU stage has returned; the ticket is then already published. Only this one block polls.
         */
        __global__ void selectCohortReturn(cudaGraphDeviceNode_t handle,
            const __grid_constant__ MappedOverlayReturnFoldGateInvocation inv, unsigned resident)
        {
            const int live = *inv.live_rows;
            if (live < 0 || live > inv.row_capacity) __trap();
            unsigned cpuRows = 0;
#pragma unroll 1
            for (unsigned t = 0; t < inv.canonical_ticket_count; ++t)
                cpuRows = max(cpuRows, acquireCohortTicketRows(inv.canonical_tickets[t]));
            const auto *const owners = inv.route_consume.domain_assignment.participant_ids;
            const unsigned slots = static_cast<unsigned>(live) * inv.route_consume.top_k;
            const unsigned tiles = 1u + (static_cast<unsigned>(inv.d_model) - 1u) / kRegion2Threads;
            std::size_t work = 0;
            for (std::size_t base = 0; base < slots && work < resident; base += blockDim.x)
            {
                const auto i = base + threadIdx.x;
                work += static_cast<std::size_t>(__syncthreads_count(i < slots && owners[i] >= 0)) * tiles;
            }
            const unsigned owed = max(inv.return_lane_count + 1u, cpuRows);
            const unsigned blocks = work >= resident ? resident : min(resident, max(owed, static_cast<unsigned>(work)));
            if (!threadIdx.x && cudaGraphKernelNodeSetGridDim(handle, dim3(blocks)) != cudaSuccess) __trap();
        }
#endif

        /** @brief Cooperative return + sparse reduction. Only dense invocations own fold and gate. */
        __global__ __launch_bounds__(kRegion2Threads, 2) void cudaMappedOverlayReturnFoldGateKernel(
            MappedOverlayReturnFoldGateInvocation inv)
        {
            const auto grid = cooperative_groups::this_grid();
            const std::uint32_t cta_id = blockIdx.x;
            const std::uint32_t num_ctas = gridDim.x;
            const std::uint32_t tid = threadIdx.x;

            union Region2Shared
            {
                ValidateReturnBlockShared validate_ret;
                CanonicalTicketMaterializationScratch ticket_mat;
                struct
                {
                    std::uint32_t peer_failed;
                    std::uint32_t s_wide;
                    std::int32_t s_begin;
                    std::int32_t s_end;
                    std::int32_t s_row_wide;
                    std::int32_t s_orig_slots[32];
                    std::uint64_t cached_expected[32];
                    std::uint64_t live_rows_lane;
                    std::uint64_t live_entries_lane;
                    std::uint32_t use_fixed_wire;
                    std::uint32_t status_ok;
                    std::uint8_t peer_slot_tag[512];
                } work;
                struct
                {
                    std::uint8_t route_kind[32];
                    const void *route_ptr[32];
                    float route_weight[32];
                    std::int32_t tk_compact_for_orig[32];
                    std::uint8_t pcie_kind[8];
                    const void *pcie_ptr[8];
                    unsigned int slot_wide_mask;
                    std::uint32_t active_count;
                    std::uint32_t pcie_count;
                    std::uint32_t peer_fp16_mask;
                } fold;
                float gate_partial[256];
            };
            __shared__ Region2Shared sh;
            __shared__ std::uint64_t sh_p2p_dst[16];
            __shared__ std::uint32_t sh_p2p_ok;
            __shared__ std::uint32_t sh_tk0_valid;
            __shared__ std::uint32_t sh_tk0_fixed_point;
            __shared__ std::uint32_t sh_tk0_live_entries;

            const int active_rows = [&]() -> int {
                int r = inv.live_rows ? *inv.live_rows : inv.row_capacity;
                if (r < 0) r = 0;
                if (r > inv.row_capacity) r = inv.row_capacity;
                return r;
            }();
            const std::size_t cap_elems =
                static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(inv.d_model);
            const bool need_peer_cta = inv.has_route_fold || inv.fuse_direct_p2p_broadcast;

            const std::uint32_t peer_cta =
                (need_peer_cta && inv.return_lane_count < num_ctas) ? inv.return_lane_count : 0u;
            const bool has_canonical_tickets = (inv.canonical_ticket_count > 0u);
            const std::uint32_t tk_cta_raw = inv.return_lane_count + (need_peer_cta ? 1u : 0u);
            const std::uint32_t tk_cta = (has_canonical_tickets && tk_cta_raw < num_ctas) ? tk_cta_raw : 0u;
            const std::uint32_t gate_cta_base =
                inv.return_lane_count + (need_peer_cta ? 1u : 0u) + (has_canonical_tickets ? 1u : 0u);
            const bool overlap_gate_in_phase1 =
                inv.has_shared_gate && (num_ctas > gate_cta_base);
            const bool direct_remote_fold =
                (inv.slot_remote_tag != nullptr &&
                 inv.has_route_fold &&
                 inv.return_lane_count > 0u &&
                 inv.return_lane_count <= 63u &&
                 !has_canonical_tickets &&
                 inv.route_consume.peer_count > 0u &&
                 inv.route_consume.external_route_source ==
                     MoEExternalCanonicalRouteSource::RootCanonicalRouteBank &&
                 inv.route_consume.ownership != MoENodeLocalRouteOwnership::ContinuationCohort);

            bool all_peers_direct_p2p = true;
            if (inv.has_route_fold && inv.route_consume.peer_count > 0u)
            {
                for (std::uint32_t p = 0u; p < inv.route_consume.peer_count; ++p)
                {
                    if (inv.route_consume.peers[p].mapped_route_payload !=
                        inv.route_consume.peers[p].route_payload)
                    {
                        all_peers_direct_p2p = false;
                        break;
                    }
                }
            }
            bool all_lanes_fixed_wire =
                (inv.return_lane_count > 0u && inv.return_lanes != nullptr);
            if (all_lanes_fixed_wire)
            {
                for (std::uint32_t li = 0u; li < inv.return_lane_count; ++li)
                {
                    const auto &pkt = inv.return_lanes[li].packet;
                    if (!pkt.grant ||
                        !moeOverlayUsesFixedPointReturnWire(
                            pkt.prefill_wire_policy, pkt.grant->graph_role, pkt.physical_rows))
                    {
                        all_lanes_fixed_wire = false;
                        break;
                    }
                }
            }
            // On M=1 FixedPoint32Adaptive16 with direct P2P peers + overlapped SharedGate, each
            // return-lane CTA writes its own per-lane 1B record `slot_remote_tag[li]` right after
            // Phase-1 validateReturnBlock (hiding 3/4 lanes' PCIe metadata reads behind the slowest
            // follower) and `peer_cta` validates peer slot epochs in Phase 1, skipping ALL of
            // Phase 2 and grid.sync() #2 while keeping all `tiles_per_row` CTAs parallel in Phase 3!
            const bool m1_direct_skip_p2 =
                direct_remote_fold &&
                (active_rows == 1) &&
                all_peers_direct_p2p &&
                all_lanes_fixed_wire &&
                (!inv.has_shared_gate || overlap_gate_in_phase1) &&
                (inv.route_consume.payload_precision ==
                 MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16) &&
                (inv.return_lane_count <= inv.route_consume.top_k) &&
                (inv.route_consume.top_k <= 32u);
            // Generalization to M = 2..32 (TieredOverlay f7/f15 grouped verifier):
            // Each return-lane CTA `li` owns disjoint column `slot_remote_tag[row * top_k + li]`
            // (populated in Phase 1 right after validateReturnBlock, skipping entry_offsets/orig0
            // PCIe reads on the 75% in-switch peer-folded rows!) and `peer_cta` caches 2-bit peer
            // slot tags into disjoint `slot_remote_tag[row * top_k + L .. L+3]` during Phase-1
            // epoch validation — eliminating Phase 2, grid.sync() #2, AND all Phase-3 PCIe
            // `peer->slot_epochs` re-reads (strictly 0-ULP!).
            const bool small_m_direct_skip_p2 =
                direct_remote_fold &&
                (active_rows >= 2) && (active_rows <= 32) &&
                (inv.return_lane_count < num_ctas) &&
                all_peers_direct_p2p &&
                all_lanes_fixed_wire &&
                (!inv.has_shared_gate || overlap_gate_in_phase1) &&
                (inv.route_consume.validation_status != nullptr) &&
                (inv.route_consume.payload_precision ==
                 MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16) &&
                (inv.route_consume.top_k <= 16u) &&
                (inv.return_lane_count + 4u <= inv.route_consume.top_k);
            // Direct canonical-ticket fold for ContinuationCohort with prefolded peers (M=1..16 AND M>16):
            // supports 1 CanonicalRows payload ticket plus any number of metadataOnly() ContributorCompletion
            // tickets (e.g. 2-socket CPU: CPU:0 CanonicalRows + CPU:1 ContributorCompletion).
            // Reads CPU `canonical_tickets[direct_tk_idx]` directly in Phase 3 (parallel lookup for M=1,
            // O(log N) binary search for M>1) and acknowledges ALL canonical tickets after Phase 3's final
            // grid.sync(), eliminating Phase-2 `materializeCanonicalRouteTicketRows` GDDR6X round-trip + grid.sync() #2.
            std::uint32_t direct_tk_idx = 0u;
            std::uint32_t payload_tk_count = 0u;
            for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
            {
                if (!inv.canonical_tickets[t].metadataOnly())
                {
                    direct_tk_idx = t;
                    ++payload_tk_count;
                }
            }
            const bool fast_direct_tk0_eligible =
                has_canonical_tickets &&
                (payload_tk_count == 1u) &&
                (inv.canonical_tickets[direct_tk_idx].output_fixed_point_int32_bits == 0u) &&
                (inv.return_lane_count <= 1u) &&
                inv.has_route_fold &&
                (inv.route_consume.ownership == MoENodeLocalRouteOwnership::ContinuationCohort) &&
                inv.prefolded_cohort_rows &&
                (inv.route_consume.peer_count > 0u) &&
                all_peers_direct_p2p &&
                (!inv.has_shared_gate || overlap_gate_in_phase1) &&
                (inv.route_consume.top_k <= 32u) &&
                ((inv.d_model & 3) == 0);
            const bool skip_p2_phase1 = m1_direct_skip_p2 || small_m_direct_skip_p2 || fast_direct_tk0_eligible;

            // =========================================================================
            // Phase 1: Concurrent remote return acquire/validate + peer consume acquire
            //          & peer slot-epoch validation (+ overlapped SharedExpertGate dots)
            // =========================================================================
            if (direct_remote_fold && !skip_p2_phase1 && cta_id == 0u)
            {
                const std::uint32_t clear_slots =
                    static_cast<std::uint32_t>(active_rows) * inv.route_consume.top_k;
                for (std::uint32_t s = tid; s < clear_slots; s += kRegion2Threads)
                    inv.slot_remote_tag[s] = 0u;
            }
            if (inv.return_lane_count > 0u && inv.return_lanes != nullptr)
            {
#pragma unroll 1
                for (std::uint32_t li = cta_id; li < inv.return_lane_count; li += num_ctas)
                {
                    const auto &lane = inv.return_lanes[li];
                    if (tid == 0u && lane.wait.valid())
                        waitSystemAcquire64(lane.wait);
                    __syncthreads();
                    validateReturnBlock(lane.packet, sh.validate_ret);
                    __syncthreads();
                    if (small_m_direct_skip_p2)
                    {
                        const std::uint32_t top_k_u = inv.route_consume.top_k;
                        if (tid < static_cast<std::uint32_t>(active_rows))
                            inv.slot_remote_tag[tid * top_k_u + li] = 0xffu;
                        if (tid == 0u)
                        {
                            const bool valid = returnGrantPublished(lane.packet);
                            if (inv.lane_valid != nullptr)
                                inv.lane_valid[li] = valid ? 1 : 0;
                            sh.work.status_ok = valid ? 1u : 0u;
                            sh.work.live_rows_lane = valid ? lane.packet.grant->live_rows : 0u;
                            sh.work.live_entries_lane = valid ? lane.packet.grant->live_entries : 0u;
                        }
                        __syncthreads();
                        if (sh.work.status_ok != 0u)
                        {
                            const auto &pkt = lane.packet;
                            const std::uint64_t lr = sh.work.live_rows_lane;
                            const std::uint64_t le = sh.work.live_entries_lane;
                            if (le > 0u && le <= pkt.returned.route_slot_capacity && lr <= 32u)
                            {
                                // Parallel 1-RTT PCIe burst: threads 0..lr-1 read row_wide_flags and
                                // threads 32..32+lr read entry_offsets simultaneously into dead comp_chunk,
                                // then reuse orig_chunk (already staged in SMEM by validateReturnBlock when le <= 256).
                                if (tid < lr)
                                {
                                    sh.validate_ret.comp_chunk[tid] = pkt.returned.row_wide_flags
                                        ? loadPeerPublished(pkt.returned.row_wide_flags + tid)
                                        : 1;
                                }
                                else if (tid >= 32u && (tid - 32u) <= lr)
                                {
                                    sh.validate_ret.comp_chunk[tid] =
                                        loadPeerPublished(pkt.dispatch.entry_offsets + (tid - 32u));
                                }
                                __syncthreads();
                                if (tid < lr)
                                {
                                    const std::int32_t rw = sh.validate_ret.comp_chunk[tid];
                                    if (rw != kMoEOverlayRowWideFlagFoldedIntoPeer)
                                    {
                                        const std::int32_t sb = sh.validate_ret.comp_chunk[32u + tid];
                                        const std::int32_t se = sh.validate_ret.comp_chunk[33u + tid];
                                        if (se > sb && sb >= 0 && static_cast<std::uint64_t>(se) <= le)
                                        {
                                            const std::int32_t orig0 = (le <= 256u)
                                                ? sh.validate_ret.orig_chunk[1u + static_cast<std::uint32_t>(sb)]
                                                : loadPeerPublished(pkt.dispatch.original_route_slots + sb);
                                            if (orig0 >= 0 &&
                                                static_cast<std::size_t>(orig0) < pkt.returned.route_slot_capacity)
                                            {
                                                const std::uint32_t orig_row = static_cast<std::uint32_t>(orig0) / top_k_u;
                                                const std::uint32_t orig_k = static_cast<std::uint32_t>(orig0) - orig_row * top_k_u;
                                                if (orig_row < static_cast<std::uint32_t>(active_rows) && orig_k < top_k_u)
                                                {
                                                    inv.slot_remote_tag[orig_row * top_k_u + li] = static_cast<std::uint8_t>(
                                                        orig_k | (rw != 0 ? 0x80u : 0u));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                        continue;
                    }
                    if (m1_direct_skip_p2)
                    {
                        if (tid == 0u)
                        {
                            const bool valid = returnGrantPublished(lane.packet);
                            if (inv.lane_valid != nullptr)
                                inv.lane_valid[li] = valid ? 1 : 0;
                            sh.work.status_ok = valid ? 1u : 0u;
                            sh.work.live_rows_lane = valid ? lane.packet.grant->live_rows : 0u;
                            sh.work.live_entries_lane = valid ? lane.packet.grant->live_entries : 0u;
                        }
                        __syncthreads();
                        const auto &pkt = lane.packet;
                        const std::uint64_t lr = sh.work.live_rows_lane;
                        const std::uint64_t le = sh.work.live_entries_lane;
                        const bool has_m1_ret = (sh.work.status_ok != 0u && lr == 1u &&
                            le > 0u && le <= pkt.returned.route_slot_capacity);
                        if (has_m1_ret)
                        {
                            // Collapse row_wide_flags[0] + entry_offsets[0..1] into ONE parallel PCIe RTT
                            // and reuse validateReturnBlock's staged orig_chunk[1 + sb] (zero extra RTT!).
                            if (tid == 0u)
                                sh.validate_ret.comp_chunk[0] = pkt.returned.row_wide_flags
                                    ? loadPeerPublished(pkt.returned.row_wide_flags) : 1;
                            else if (tid == 1u)
                                sh.validate_ret.comp_chunk[1] = loadPeerPublished(pkt.dispatch.entry_offsets);
                            else if (tid == 2u)
                                sh.validate_ret.comp_chunk[2] = loadPeerPublished(pkt.dispatch.entry_offsets + 1u);
                        }
                        __syncthreads();
                        if (tid == 0u)
                        {
                            std::uint8_t tag = 0xffu;
                            if (has_m1_ret)
                            {
                                const std::int32_t rw = sh.validate_ret.comp_chunk[0];
                                if (rw != kMoEOverlayRowWideFlagFoldedIntoPeer)
                                {
                                    const std::int32_t sb = sh.validate_ret.comp_chunk[1];
                                    const std::int32_t se = sh.validate_ret.comp_chunk[2];
                                    if (se > sb && sb >= 0 && static_cast<std::uint64_t>(se) <= le)
                                    {
                                        const std::int32_t orig0 = (le <= 256u)
                                            ? sh.validate_ret.orig_chunk[1u + static_cast<std::uint32_t>(sb)]
                                            : loadPeerPublished(pkt.dispatch.original_route_slots + sb);
                                        if (orig0 >= 0 &&
                                            orig0 < static_cast<std::int32_t>(inv.route_consume.top_k) &&
                                            static_cast<std::size_t>(orig0) < pkt.returned.route_slot_capacity)
                                        {
                                            tag = static_cast<std::uint8_t>(
                                                static_cast<std::uint32_t>(orig0) | (rw != 0 ? 0x80u : 0u));
                                        }
                                    }
                                }
                            }
                            inv.slot_remote_tag[li] = tag;
                        }
                        __syncthreads();
                        continue;
                    }
                    if (tid == 0u)
                    {
                        const bool valid = returnGrantPublished(lane.packet);
                        if (inv.lane_valid != nullptr)
                            inv.lane_valid[li] = valid ? 1 : 0;
                    }
                    __syncthreads();
                }
            }

            if (inv.has_route_fold && cta_id == peer_cta)
            {
                const auto &rc = inv.route_consume;
                if (rc.validation_status != nullptr)
                {
                    if (tid == 0u)
                    {
                        *rc.validation_status = static_cast<std::int32_t>(
                            raw(MoENodeLocalRouteExchangeCode::Success));
                        sh.work.peer_failed = 0u;
                    }
                    __syncthreads();
                    if (rc.peer_count > 0u && !(inv.cohort_slot_sums ? rc.validCohortSum(inv.cohort_slot_sums) : rc.valid()))
                    {
                        if (tid == 0u)
                            *rc.validation_status = static_cast<std::int32_t>(
                                raw(MoENodeLocalRouteExchangeCode::InvalidControl));
                    }
                    else if (rc.peer_count > 0u)
                    {
#pragma unroll 1
                        for (std::uint32_t p = 0u; p < rc.peer_count; ++p)
                        {
                            const auto lane = rc.peers[p];
                            const auto snap = snapshotPeerPublishedBlock(lane.control);
                            if (tid == 0u)
                            {
                                if (!moe_node_local_route_device::validControlSnapshot(snap, lane) ||
                                    moe_node_local_route_device::laneAbortedSnapshot(snap) ||
                                    snap.produced_epoch == kMoENodeLocalRouteExchangeAbortEpoch ||
                                    snap.consumed_epoch == kMoENodeLocalRouteExchangeAbortEpoch)
                                {
                                    *rc.validation_status = static_cast<std::int32_t>(
                                        raw(MoENodeLocalRouteExchangeCode::PeerAborted));
                                    sh.work.peer_failed = 1u;
                                }
                                else
                                {
                                    const std::uint64_t consumed = snap.consumed_epoch;
                                    std::uint64_t produced = snap.produced_epoch;
                                    while (produced != consumed + 1u)
                                    {
                                        __nanosleep(64u);
                                        produced = moe_node_local_route_device::loadSystemAcquire64(
                                            &lane.control->produced_epoch);
                                        if (produced == kMoENodeLocalRouteExchangeAbortEpoch ||
                                            moe_node_local_route_device::laneAborted(lane))
                                        {
                                            *rc.validation_status = static_cast<std::int32_t>(
                                                raw(MoENodeLocalRouteExchangeCode::PeerAborted));
                                            sh.work.peer_failed = 1u;
                                            break;
                                        }
                                    }
                                    if (sh.work.peer_failed == 0u && p < 32u)
                                        sh.work.cached_expected[p] = consumed + 1u;
                                }
                            }
                            __syncthreads();
                            if (sh.work.peer_failed != 0u)
                                break;
                        }
                        // Validate all peer route slot epochs RIGHT HERE in Phase 1 (256 threads on
                        // peer_cta, 100% overlapped with remote follower wait time across M=1..512!).
                        if (sh.work.peer_failed == 0u)
                        {
                            const std::uint32_t live_slots =
                                static_cast<std::uint32_t>(active_rows) * rc.top_k;
                            const bool joint =
                                (rc.ownership == MoENodeLocalRouteOwnership::ContinuationCohort);
                            if (inv.prefolded_cohort_rows && joint)
                            {
                                // Prefolded ContinuationCohort: each peer publishes ONE epoch per live row
                                // (`slot_epochs[0..active_rows-1]`, 10x fewer PCIe reads than per-slot).
                                const std::uint32_t live_rows_u = static_cast<std::uint32_t>(active_rows);
#pragma unroll 1
                                for (std::uint32_t r = tid; r < live_rows_u; r += kRegion2Threads)
                                {
                                    for (std::uint32_t p = 0u; p < rc.peer_count; ++p)
                                    {
                                        const auto &peer = rc.peers[p];
                                        const std::uint64_t expected = (p < 32u)
                                            ? sh.work.cached_expected[p]
                                            : (moe_node_local_route_device::loadSystemAcquire64(
                                                   &peer.control->consumed_epoch) + 1u);
                                        const std::uint64_t raw_epoch =
                                            loadPeerPublished(peer.slot_epochs + r);
                                        const std::uint64_t observed =
                                            raw_epoch & ~kMoENodeLocalSlotEpochFlagsMask;
                                        if (observed != expected)
                                        {
                                            atomicCAS(
                                                reinterpret_cast<unsigned int *>(rc.validation_status),
                                                raw(MoENodeLocalRouteExchangeCode::Success),
                                                raw(MoENodeLocalRouteExchangeCode::RouteAssignmentMismatch));
                                        }
                                    }
                                }
                            }
                            else
                            {
                            if (small_m_direct_skip_p2)
                            {
                                for (std::uint32_t s = tid; s < live_slots; s += kRegion2Threads)
                                    sh.work.peer_slot_tag[s] = 0u;
                                __syncthreads();
                            }
#pragma unroll 1
                            for (std::uint32_t slot = tid; slot < live_slots; slot += kRegion2Threads)
                            {
                                const std::int32_t participant =
                                    moe_node_local_route_device::routeParticipantForSlot(
                                        rc.domain_assignment, slot);
                                std::uint32_t first_peer = 0u;
                                std::uint32_t peer_end = rc.peer_count;
                                if (!joint)
                                {
                                    if (participant < 0 || participant == rc.root_participant)
                                        continue;
                                    bool found = false;
                                    for (std::uint32_t p = 0u; p < rc.peer_count; ++p)
                                    {
                                        if (rc.peers[p].producer_participant == participant)
                                        {
                                            first_peer = p;
                                            peer_end = p + 1u;
                                            found = true;
                                            break;
                                        }
                                    }
                                    if (!found)
                                        continue;
                                }
                                for (std::uint32_t p = first_peer; p < peer_end; ++p)
                                {
                                    const auto &peer = rc.peers[p];
                                    const std::uint64_t expected = (p < 32u)
                                        ? sh.work.cached_expected[p]
                                        : (moe_node_local_route_device::loadSystemAcquire64(
                                               &peer.control->consumed_epoch) + 1u);
                                    const std::uint64_t raw_epoch =
                                        loadPeerPublished(peer.slot_epochs + slot);
                                    const std::uint64_t observed =
                                        raw_epoch & ~kMoENodeLocalSlotEpochFlagsMask;
                                    const bool published = (observed == expected);
                                    if (published != (participant >= 0))
                                    {
                                        atomicCAS(
                                            reinterpret_cast<unsigned int *>(rc.validation_status),
                                            raw(MoENodeLocalRouteExchangeCode::Success),
                                            raw(MoENodeLocalRouteExchangeCode::RouteAssignmentMismatch));
                                    }
                                    if (small_m_direct_skip_p2 && !joint)
                                    {
                                        const std::uint8_t tag2 =
                                            ((raw_epoch & kMoENodeLocalSlotEpochFoldedZeroBit) != 0u)
                                                ? 0u
                                                : (((raw_epoch & kMoENodeLocalSlotEpochWideBit) != 0u) ? 2u : 1u);
                                        sh.work.peer_slot_tag[slot] = tag2;
                                    }
                                }
                            }
                            }
                            __syncthreads();
                            if (small_m_direct_skip_p2)
                            {
                                const std::uint32_t total_pack = static_cast<std::uint32_t>(active_rows) * 4u;
                                for (std::uint32_t bi = tid; bi < total_pack; bi += kRegion2Threads)
                                {
                                    const std::uint32_t r = bi >> 2u;
                                    const std::uint32_t b = bi & 3u;
                                    const std::uint32_t k0 = b << 2u;
                                    std::uint8_t packed = 0u;
#pragma unroll
                                    for (std::uint32_t j = 0u; j < 4u; ++j)
                                    {
                                        if (k0 + j < rc.top_k)
                                            packed |= static_cast<std::uint8_t>(
                                                (sh.work.peer_slot_tag[r * rc.top_k + k0 + j] & 3u) << (j * 2u));
                                    }
                                    inv.slot_remote_tag[r * rc.top_k + inv.return_lane_count + b] = packed;
                                }
                                __syncthreads();
                            }
                        }
                    }
                }
            }

            if (inv.fuse_direct_p2p_broadcast && cta_id == peer_cta)
            {
                if (tid == 0u)
                {
                    bool p2p_ok = inv.dense_pub.hasDirectP2PMailbox();
                    auto *const root_mb = inv.dense_pub.direct_p2p_root_mailbox;
                    auto *const scratch = inv.dense_pub.direct_p2p_root_scratch;
                    if (p2p_ok)
                    {
                        const bool require_vec4_align = ((inv.d_model & 3) == 0);
#pragma unroll 1
                        for (std::uint32_t p = 0u; p < inv.dense_pub.peer_count; ++p)
                        {
                            auto *const peer = &inv.dense_pub.peers[p];
                            scratch[1u + 2u * p] = 0u;
                            scratch[2u + 2u * p] = 0u;
                            const std::uint64_t target = root_mb[p].done_shadow + 1u;
                            std::uint64_t ready =
                                moe_node_local_route_device::loadSystemAcquire64(&root_mb[p].ready_epoch);
                            std::uint32_t spins = 0u;
                            while (ready < target)
                            {
                                __nanosleep(32u);
                                ready = moe_node_local_route_device::loadSystemAcquire64(
                                    &root_mb[p].ready_epoch);
                                if (ready == kMoENodeLocalRouteExchangeAbortEpoch)
                                {
                                    p2p_ok = false;
                                    break;
                                }
                                if ((++spins & 255u) == 0u)
                                {
                                    if (loadAcquireSysU32(&peer->state) !=
                                            raw(MoENodeLocalDensePublicationState::Ready) ||
                                        loadAcquireSysU32(&inv.dense_pub.control->state) !=
                                            raw(MoENodeLocalDensePublicationState::Ready))
                                    {
                                        p2p_ok = false;
                                        break;
                                    }
                                }
                            }
                            if (ready == kMoENodeLocalRouteExchangeAbortEpoch)
                                p2p_ok = false;
                            if (!p2p_ok)
                                break;
                            const std::uint64_t dst_va =
                                moe_node_local_route_device::loadSystemAcquire64(&root_mb[p].dst_ptr);
                            const std::uint64_t dst_cap =
                                moe_node_local_route_device::loadSystemAcquire64(&root_mb[p].element_capacity);
                            const std::uint64_t align_mask = require_vec4_align ? 15u : (alignof(float) - 1u);
                            if (dst_va == 0u || (dst_va & align_mask) != 0u || dst_cap < cap_elems)
                            {
                                p2p_ok = false;
                                break;
                            }
                            scratch[1u + 2u * p] = dst_va;
                            scratch[2u + 2u * p] = target;
                        }
                    }
                    if (scratch != nullptr)
                        scratch[0u] = p2p_ok ? 1u : 0u;
                    if (!p2p_ok)
                    {
                        if (inv.dense_pub.control)
                        {
                            storeReleaseSysU32(
                                &inv.dense_pub.control->state,
                                raw(MoENodeLocalDensePublicationState::Aborted));
                        }
                        if (inv.has_route_fold && inv.route_consume.validation_status != nullptr)
                        {
                            *inv.route_consume.validation_status = static_cast<std::int32_t>(
                                raw(MoENodeLocalRouteExchangeCode::PeerAborted));
                        }
                    }
                }
                __syncthreads();
            }

            if (has_canonical_tickets && cta_id == tk_cta)
            {
                if (tid == 0u)
                {
#pragma unroll 1
                    for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
                    {
                        const auto &tk = inv.canonical_tickets[t];
                        const auto consumed = loadSystemAcquire64(&tk.control->consumed_sequence);
                        for (;;)
                        {
                            const auto published = loadSystemAcquire64(&tk.control->published_sequence);
                            if (published > consumed && published - consumed == 1u)
                                break;
#if __CUDA_ARCH__ >= 700
                            __nanosleep(64u);
#endif
                        }
                    }
                }
                __syncthreads();
            }

            if (overlap_gate_in_phase1 && cta_id >= gate_cta_base)
            {
                const std::uint32_t gate_ctas = num_ctas - gate_cta_base;
#pragma unroll 1
                for (int row = static_cast<int>(cta_id - gate_cta_base);
                     row < active_rows;
                     row += static_cast<int>(gate_ctas))
                {
                    computeSharedGateRow(
                        inv.normalized_input,
                        inv.shared_gate_inp,
                        inv.gate_factors_scratch,
                        row,
                        inv.d_model,
                        sh.gate_partial);
                }
            }

            grid.sync();

            const bool rem0_empty_for_fast_tk0 =
                (inv.return_lane_count == 0u) ||
                (inv.return_lanes == nullptr) ||
                (inv.lane_valid != nullptr && inv.lane_valid[0] == 0) ||
                (inv.return_lanes[0].packet.grant == nullptr) ||
                (inv.return_lanes[0].packet.grant->live_entries == 0u);
            const bool fast_direct_tk0_fold = fast_direct_tk0_eligible && rem0_empty_for_fast_tk0;
            const bool skip_p2 = m1_direct_skip_p2 || small_m_direct_skip_p2 || fast_direct_tk0_fold;

            // =========================================================================
            // Phase 2: All-CTA remote return materialization + non-P2P peer staging
            //          (+ non-overlapped gate dots; 2c already ran in Phase 1 on peer_cta;
            //           skipped completely on m1_direct_skip_p2, small_m_direct_skip_p2,
            //           and fast_direct_tk0_fold!)
            // =========================================================================
            if (!skip_p2)
            {
                if (inv.return_lane_count > 0u && inv.return_lanes != nullptr)
                {
                    if (direct_remote_fold && inv.return_lane_count > 1u &&
                        num_ctas >= inv.return_lane_count)
                    {
                        // Partition lanes across CTAs so all return lanes scatter `slot_remote_tag`
                        // simultaneously in ONE single parallel PCIe wave (4x lower latency on M=2..16).
                        const std::uint32_t li = cta_id % inv.return_lane_count;
                        const std::uint32_t sub_cta = cta_id / inv.return_lane_count;
                        const std::uint32_t sub_ctas =
                            (num_ctas - li + inv.return_lane_count - 1u) / inv.return_lane_count;
                        if (inv.lane_valid == nullptr || inv.lane_valid[li] != 0)
                        {
                            const auto &pkt = inv.return_lanes[li].packet;
                            if (tid == 0u)
                            {
                                sh.work.live_rows_lane = pkt.grant->live_rows;
                                sh.work.live_entries_lane = pkt.grant->live_entries;
                                sh.work.use_fixed_wire =
                                    moeOverlayUsesFixedPointReturnWire(
                                        pkt.prefill_wire_policy, pkt.grant->graph_role, pkt.physical_rows)
                                        ? 1u
                                        : 0u;
                            }
                            __syncthreads();

                            const std::uint64_t lane_rows = sh.work.live_rows_lane;
                            const std::uint64_t lane_entries = sh.work.live_entries_lane;
                            if (lane_entries <= pkt.returned.route_slot_capacity)
                            {
                                const std::uint32_t gtid = sub_cta * kRegion2Threads + tid;
                                const std::uint32_t gstride = sub_ctas * kRegion2Threads;
                                if (sh.work.use_fixed_wire != 0u)
                                {
                                    if (lane_rows <= 32u)
                                    {
#pragma unroll 1
                                        for (std::uint64_t row = gtid; row < lane_rows; row += gstride)
                                        {
                                            // Small-M: overlap rw + sb + se PCIe reads before branching on rw == 2.
                                            const std::int32_t rw = pkt.returned.row_wide_flags
                                                ? loadPeerPublished(pkt.returned.row_wide_flags + row)
                                                : 1;
                                            const std::int32_t sb = loadPeerPublished(pkt.dispatch.entry_offsets + row);
                                            const std::int32_t se = loadPeerPublished(pkt.dispatch.entry_offsets + row + 1u);
                                            if (rw == kMoEOverlayRowWideFlagFoldedIntoPeer)
                                                continue;
                                            if (se > sb && sb >= 0 && static_cast<std::uint64_t>(se) <= lane_entries)
                                            {
                                                const std::int32_t orig0 =
                                                    loadPeerPublished(pkt.dispatch.original_route_slots + sb);
                                                if (orig0 >= 0 &&
                                                    static_cast<std::size_t>(orig0) < pkt.returned.route_slot_capacity)
                                                {
                                                    inv.slot_remote_tag[orig0] = static_cast<std::uint8_t>(
                                                        (li + 1u) | (rw != 0 ? 0x80u : 0u));
                                                }
                                            }
                                        }
                                    }
                                    else
                                    {
#pragma unroll 1
                                        for (std::uint64_t row = gtid; row < lane_rows; row += gstride)
                                        {
                                            // Large-M (Pillar 1 P2b): check rw == FoldedIntoPeer FIRST to skip
                                            // dispatch metadata reads completely on peer-folded rows.
                                            const std::int32_t rw = pkt.returned.row_wide_flags
                                                ? loadPeerPublished(pkt.returned.row_wide_flags + row)
                                                : 1;
                                            if (rw == kMoEOverlayRowWideFlagFoldedIntoPeer)
                                                continue;
                                            const std::int32_t sb = loadPeerPublished(pkt.dispatch.entry_offsets + row);
                                            const std::int32_t se = loadPeerPublished(pkt.dispatch.entry_offsets + row + 1u);
                                            if (se > sb && sb >= 0 && static_cast<std::uint64_t>(se) <= lane_entries)
                                            {
                                                const std::int32_t orig0 =
                                                    loadPeerPublished(pkt.dispatch.original_route_slots + sb);
                                                if (orig0 >= 0 &&
                                                    static_cast<std::size_t>(orig0) < pkt.returned.route_slot_capacity)
                                                {
                                                    inv.slot_remote_tag[orig0] = static_cast<std::uint8_t>(
                                                        (li + 1u) | (rw != 0 ? 0x80u : 0u));
                                                }
                                            }
                                        }
                                    }
                                }
                                else
                                {
#pragma unroll 1
                                    for (std::uint64_t ce = gtid; ce < lane_entries; ce += gstride)
                                    {
                                        const std::int32_t orig =
                                            loadPeerPublished(pkt.dispatch.original_route_slots + ce);
                                        if (orig >= 0 &&
                                            static_cast<std::size_t>(orig) < pkt.returned.route_slot_capacity)
                                        {
                                            inv.slot_remote_tag[orig] = static_cast<std::uint8_t>(li + 1u);
                                        }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                    }
                    else
                    {
#pragma unroll 1
                        for (std::uint32_t li = 0u; li < inv.return_lane_count; ++li)
                        {
                            if (inv.lane_valid != nullptr && inv.lane_valid[li] == 0)
                            {
                                // A rejected CPU grant must not expose last replay's
                                // external slots to the next grid. Phase 4 aborts peers.
                                if (inv.cohort_slot_sums && !tid && !cta_id)
                                    atomicCAS(reinterpret_cast<unsigned *>(inv.route_consume.validation_status),
                                        raw(MoENodeLocalRouteExchangeCode::Success),
                                        raw(MoENodeLocalRouteExchangeCode::InvalidControl));
                                continue;
                            }
                            const auto &pkt = inv.return_lanes[li].packet;
                            if (tid == 0u)
                            {
                                sh.work.live_rows_lane = pkt.grant->live_rows;
                                sh.work.live_entries_lane = pkt.grant->live_entries;
                                sh.work.use_fixed_wire =
                                    moeOverlayUsesFixedPointReturnWire(
                                        pkt.prefill_wire_policy, pkt.grant->graph_role, pkt.physical_rows)
                                        ? 1u
                                        : 0u;
                            }
                            __syncthreads();

                            const std::uint64_t lane_rows = sh.work.live_rows_lane;
                            const std::uint64_t lane_entries = sh.work.live_entries_lane;
                            if (lane_entries > pkt.returned.route_slot_capacity)
                            {
                                if (inv.cohort_slot_sums && !tid && !cta_id)
                                    atomicCAS(reinterpret_cast<unsigned *>(inv.route_consume.validation_status),
                                        raw(MoENodeLocalRouteExchangeCode::Success),
                                        raw(MoENodeLocalRouteExchangeCode::InvalidControl));
                                __syncthreads();
                                continue;
                            }

                            if (direct_remote_fold)
                            {
                                const std::uint32_t gtid = cta_id * kRegion2Threads + tid;
                                const std::uint32_t gstride = num_ctas * kRegion2Threads;
                                if (sh.work.use_fixed_wire != 0u)
                                {
#pragma unroll 1
                                    for (std::uint64_t row = gtid; row < lane_rows; row += gstride)
                                    {
                                        const std::int32_t rw = pkt.returned.row_wide_flags
                                            ? loadPeerPublished(pkt.returned.row_wide_flags + row)
                                            : 1;
                                        if (rw == kMoEOverlayRowWideFlagFoldedIntoPeer)
                                            continue;
                                        const std::int32_t sb = loadPeerPublished(pkt.dispatch.entry_offsets + row);
                                        const std::int32_t se = loadPeerPublished(pkt.dispatch.entry_offsets + row + 1u);
                                        if (se > sb && sb >= 0 && static_cast<std::uint64_t>(se) <= lane_entries)
                                        {
                                            const std::int32_t orig0 =
                                                loadPeerPublished(pkt.dispatch.original_route_slots + sb);
                                            if (orig0 >= 0 &&
                                                static_cast<std::size_t>(orig0) < pkt.returned.route_slot_capacity)
                                            {
                                                inv.slot_remote_tag[orig0] = static_cast<std::uint8_t>(
                                                    (li + 1u) | (rw != 0 ? 0x80u : 0u));
                                            }
                                        }
                                    }
                                }
                                else
                                {
#pragma unroll 1
                                    for (std::uint64_t ce = gtid; ce < lane_entries; ce += gstride)
                                    {
                                        const std::int32_t orig =
                                            loadPeerPublished(pkt.dispatch.original_route_slots + ce);
                                        if (orig >= 0 &&
                                            static_cast<std::size_t>(orig) < pkt.returned.route_slot_capacity)
                                        {
                                            inv.slot_remote_tag[orig] = static_cast<std::uint8_t>(li + 1u);
                                        }
                                    }
                                }
                                __syncthreads();
                                continue;
                            }

                            const std::size_t width = static_cast<std::size_t>(pkt.returned.d_model);
                            if (sh.work.use_fixed_wire != 0u)
                            {
#pragma unroll 1
                                for (std::uint64_t row = cta_id; row < lane_rows; row += num_ctas)
                                {
                                    if (tid == 0u)
                                    {
                                        sh.work.s_begin = pkt.dispatch.entry_offsets[row];
                                        sh.work.s_end = pkt.dispatch.entry_offsets[row + 1u];
                                        sh.work.s_row_wide = pkt.returned.row_wide_flags
                                            ? loadPeerPublished(pkt.returned.row_wide_flags + row)
                                            : 1;
                                    }
                                    __syncthreads();
                                    const std::int32_t count = sh.work.s_end - sh.work.s_begin;
                                    if (count > 0 && sh.work.s_begin >= 0 &&
                                        static_cast<std::uint64_t>(sh.work.s_end) <= lane_entries)
                                    {
                                        if (count <= 32)
                                        {
                                            if (tid < static_cast<std::uint32_t>(count))
                                                sh.work.s_orig_slots[tid] =
                                                    pkt.dispatch.original_route_slots[sh.work.s_begin + tid];
                                            __syncthreads();
                                            const std::int32_t orig0 = sh.work.s_orig_slots[0];
                                            if (orig0 >= 0 &&
                                                static_cast<std::size_t>(orig0) < pkt.returned.route_slot_capacity)
                                            {
                                                const std::size_t offset = static_cast<std::size_t>(orig0) * width;
                                                const float *slot_base =
                                                    pkt.returned.canonical_route_contributions_fp32 + offset;
                                                if (sh.work.s_row_wide == 0)
                                                {
                                                    copyPeerPublishedFixed16ToInt32Bits(
                                                        reinterpret_cast<const std::int16_t *>(slot_base),
                                                        pkt.canonical_route_contributions_fp32 + offset,
                                                        width);
                                                }
                                                else if (sh.work.s_row_wide == kMoEOverlayRowWideFlagFoldedIntoPeer)
                                                {
                                                    zeroLocalFP32Row(
                                                        pkt.canonical_route_contributions_fp32 + offset,
                                                        width);
                                                }
                                                else
                                                {
                                                    copyPeerPublishedRow(
                                                        slot_base,
                                                        pkt.canonical_route_contributions_fp32 + offset,
                                                        width);
                                                }
                                            }
                                            for (std::int32_t k = 1; k < count; ++k)
                                            {
                                                const std::int32_t orig_k = sh.work.s_orig_slots[k];
                                                if (orig_k >= 0 &&
                                                    static_cast<std::size_t>(orig_k) < pkt.returned.route_slot_capacity)
                                                {
                                                    zeroLocalFP32Row(
                                                        pkt.canonical_route_contributions_fp32 +
                                                            static_cast<std::size_t>(orig_k) * width,
                                                        width);
                                                }
                                            }
                                        }
                                        else
                                        {
                                            if (tid == 0u)
                                                sh.work.s_orig_slots[0] = pkt.dispatch.original_route_slots[sh.work.s_begin];
                                            __syncthreads();
                                            const std::int32_t orig0 = sh.work.s_orig_slots[0];
                                            if (orig0 >= 0 &&
                                                static_cast<std::size_t>(orig0) < pkt.returned.route_slot_capacity)
                                            {
                                                const std::size_t offset = static_cast<std::size_t>(orig0) * width;
                                                const float *slot_base =
                                                    pkt.returned.canonical_route_contributions_fp32 + offset;
                                                if (sh.work.s_row_wide == 0)
                                                {
                                                    copyPeerPublishedFixed16ToInt32Bits(
                                                        reinterpret_cast<const std::int16_t *>(slot_base),
                                                        pkt.canonical_route_contributions_fp32 + offset,
                                                        width);
                                                }
                                                else if (sh.work.s_row_wide == kMoEOverlayRowWideFlagFoldedIntoPeer)
                                                {
                                                    zeroLocalFP32Row(
                                                        pkt.canonical_route_contributions_fp32 + offset,
                                                        width);
                                                }
                                                else
                                                {
                                                    copyPeerPublishedRow(
                                                        slot_base,
                                                        pkt.canonical_route_contributions_fp32 + offset,
                                                        width);
                                                }
                                            }
                                            for (std::int32_t k = 1; k < count; ++k)
                                            {
                                                __syncthreads();
                                                if (tid == 0u)
                                                    sh.work.s_orig_slots[0] =
                                                        pkt.dispatch.original_route_slots[sh.work.s_begin + k];
                                                __syncthreads();
                                                const std::int32_t orig_k = sh.work.s_orig_slots[0];
                                                if (orig_k >= 0 &&
                                                    static_cast<std::size_t>(orig_k) < pkt.returned.route_slot_capacity)
                                                {
                                                    zeroLocalFP32Row(
                                                        pkt.canonical_route_contributions_fp32 +
                                                            static_cast<std::size_t>(orig_k) * width,
                                                        width);
                                                }
                                            }
                                        }
                                    }
                                    __syncthreads();
                                }
                            }
                            else
                            {
#pragma unroll 1
                                for (std::uint64_t ce = cta_id; ce < lane_entries; ce += num_ctas)
                                {
                                    if (tid == 0u)
                                        sh.work.s_orig_slots[0] =
                                            loadPeerPublished(pkt.dispatch.original_route_slots + ce);
                                    __syncthreads();
                                    const std::int32_t orig = sh.work.s_orig_slots[0];
                                    if (inv.cohort_slot_sums && (orig < 0 ||
                                        static_cast<unsigned>(orig) >= static_cast<unsigned>(active_rows) * inv.top_k ||
                                        inv.route_consume.domain_assignment.participant_ids[orig] >= 0))
                                    {
                                        if (!tid) atomicCAS(reinterpret_cast<unsigned *>(inv.route_consume.validation_status),
                                            raw(MoENodeLocalRouteExchangeCode::Success),
                                            raw(MoENodeLocalRouteExchangeCode::RouteAssignmentMismatch));
                                    }
                                    else if (orig >= 0 &&
                                        static_cast<std::size_t>(orig) < pkt.returned.route_slot_capacity)
                                    {
                                        const std::size_t offset = static_cast<std::size_t>(orig) * width;
                                        copyPeerPublishedRow(
                                            pkt.returned.canonical_route_contributions_fp32 + offset,
                                            pkt.canonical_route_contributions_fp32 + offset,
                                            width);
                                    }
                                    __syncthreads();
                                }
                            }
                        }
                        __syncthreads();
                    }
                }

                // 2b: Stage non-P2P peers into root VRAM (zero work on direct P2P; 2c already ran in Phase 1).
                if (inv.has_route_fold && inv.route_consume.peer_count > 0u && !all_peers_direct_p2p)
                {
                    const auto &rc = inv.route_consume;
                    if (tid == 0u)
                    {
                        // A different CTA can still reject a CPU slot during
                        // this phase. Staging is speculative until the grid join.
                        const auto success = static_cast<std::int32_t>(raw(MoENodeLocalRouteExchangeCode::Success));
                        sh.work.status_ok = rc.validation_status && (inv.cohort_slot_sums
                            ? atomicCAS(rc.validation_status, success, success) : *rc.validation_status) == success;
                    }
                    __syncthreads();

                    if (sh.work.status_ok != 0u)
                    {
                        const std::uint32_t live_slots =
                            static_cast<std::uint32_t>(active_rows) * rc.top_k;
#pragma unroll 1
                        for (std::uint32_t p = 0u; p < rc.peer_count; ++p)
                        {
                            const auto lane = rc.peers[p];
                            if (lane.mapped_route_payload == lane.route_payload)
                                continue;
#pragma unroll 1
                            for (std::uint32_t slot = cta_id; slot < live_slots; slot += num_ctas)
                            {
                                if (!moe_node_local_route_device::ownsRouteSlot(
                                        rc.ownership,
                                        moe_node_local_route_device::routeParticipantForSlot(rc.domain_assignment, slot),
                                        lane.producer_participant))
                                    continue;
                                const std::size_t base = static_cast<std::size_t>(slot) * rc.d_model;
                                if (rc.payload_precision ==
                                    MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16)
                                {
                                    if (tid == 0u)
                                    {
                                        const std::uint64_t tag = loadPeerPublished(lane.slot_epochs + slot);
                                        sh.work.s_wide = ((tag & kMoENodeLocalSlotEpochFoldedZeroBit) != 0u)
                                            ? 2u
                                            : (((tag & kMoENodeLocalSlotEpochWideBit) != 0u) ? 1u : 0u);
                                    }
                                    __syncthreads();
                                    if (sh.work.s_wide == 2u)
                                    {
                                        zeroLocalFP32Row(lane.route_payload + base, rc.d_model);
                                    }
                                    else if (sh.work.s_wide == 0u)
                                    {
                                        copyPeerPublishedFixed16ToInt32Bits(
                                            reinterpret_cast<const std::int16_t *>(lane.mapped_route_payload + base),
                                            lane.route_payload + base,
                                            rc.d_model);
                                    }
                                    else
                                    {
                                        copyPeerPublishedRow(
                                            lane.mapped_route_payload + base,
                                            lane.route_payload + base,
                                            rc.d_model);
                                    }
                                    __syncthreads();
                                }
                                else
                                {
                                    copyPeerPublishedRow(
                                        lane.mapped_route_payload + base,
                                        lane.route_payload + base,
                                        rc.d_model);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                if (has_canonical_tickets)
                {
#pragma unroll 1
                    for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
                    {
                        const auto &tk = inv.canonical_tickets[t];
                        if (!tk.metadataOnly())
                        {
                            materializeCanonicalRouteTicketRows<false>(tk, sh.ticket_mat);
                            __syncthreads();
                        }
                    }
                }

                if (inv.has_shared_gate && !overlap_gate_in_phase1)
                {
#pragma unroll 1
                    for (int row = static_cast<int>(cta_id);
                         row < active_rows;
                         row += static_cast<int>(num_ctas))
                    {
                        computeSharedGateRow(
                            inv.normalized_input,
                            inv.shared_gate_inp,
                            inv.gate_factors_scratch,
                            row,
                            inv.d_model,
                            sh.gate_partial);
                    }
                }

                grid.sync();

                if (has_canonical_tickets && cta_id == 0u)
                {
#pragma unroll 1
                    for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
                    {
                        acknowledgeCanonicalRouteTicket(inv.canonical_tickets[t]);
                        __syncthreads();
                    }
                }
            }

            // =========================================================================
            // Phase 3: Canonical Route Fold (FixedPoint32Adaptive16 OR FP32 0-ULP)
            //          + Optional Fused SharedExpertGate -> combined_output
            //          + Padded Row Zeroing
            // =========================================================================
            const bool validation_ok =
                !inv.has_route_fold ||
                (inv.route_consume.validation_status != nullptr &&
                 *inv.route_consume.validation_status ==
                     static_cast<std::int32_t>(raw(MoENodeLocalRouteExchangeCode::Success)));
            const bool fixed_point_fold =
                inv.has_route_fold &&
                inv.route_consume.peer_count > 0u &&
                inv.route_consume.payload_precision ==
                    MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16 &&
                inv.route_consume.ownership != MoENodeLocalRouteOwnership::ContinuationCohort;
            const bool aligned_vec4 = ((inv.d_model & 3) == 0);
            const std::uint32_t tile_cols = aligned_vec4 ? (kRegion2Threads * 4u) : kRegion2Threads;
            const std::uint32_t tiles_per_row =
                (static_cast<std::uint32_t>(inv.d_model) + tile_cols - 1u) / tile_cols;
            // The barrier above joined every CPU row and remote return with this phase.
            // The raw cohort ends at the collective boundary: no dense projection,
            // route weighting or padded writes. The next cooperative consumer owns
            // those original-slot weights. Each writer first reads its local summand;
            // peer payloads remain leased until the Phase 4 grid join below.
            if (inv.cohort_slot_sums && validation_ok)
                reduceCohortTiles(inv.route_consume, static_cast<unsigned>(active_rows) * inv.route_consume.top_k,
                    inv.cohort_slot_sums);
            const std::uint32_t total_tiles = inv.cohort_slot_sums ? 0u :
                static_cast<std::uint32_t>(inv.row_capacity) * tiles_per_row;
            const float qnan = __int_as_float(0x7fc00000);

            const std::uint64_t *const p2p_scratch = inv.dense_pub.direct_p2p_root_scratch;
            const std::uint32_t p2p_count =
                (inv.fuse_direct_p2p_broadcast && inv.dense_pub.hasDirectP2PMailbox())
                    ? inv.dense_pub.peer_count
                    : 0u;
            if (p2p_count > 0u)
            {
                // Read Phase-1 validated status & peer VAs from root-local VRAM L2 cache
                // (ZERO host-RAM PCIe reads from worker CTAs!).
                if (tid == 0u)
                    sh_p2p_ok = static_cast<std::uint32_t>(p2p_scratch[0u]);
                if (tid < p2p_count && tid < 16u)
                    sh_p2p_dst[tid] = p2p_scratch[1u + 2u * tid];
                __syncthreads();
            }
            const bool p2p_active = (p2p_count > 0u) && (sh_p2p_ok != 0u);
            if (fast_direct_tk0_fold)
            {
                const auto &tk0 = inv.canonical_tickets[direct_tk_idx];
                const auto control = snapshotPeerPublishedBlock(tk0.control);
                if (tid == 0u)
                {
                    const auto pub_status =
                        static_cast<MoEOverlayCanonicalRouteTicketStatus>(control.publication_status);
                    const bool ok =
                        moeOverlayCanonicalRouteTicketStatusSucceeded(pub_status) &&
                        control.valid() &&
                        control.publicationPending() &&
                        control.residency_epoch != 0u &&
                        control.route_capacity == static_cast<std::int32_t>(tk0.route_capacity) &&
                        control.d_model == tk0.d_model &&
                        control.live_entry_count <= tk0.route_capacity;
                    sh_tk0_valid = ok ? 1u : 0u;
                    sh_tk0_fixed_point =
                        (pub_status == MoEOverlayCanonicalRouteTicketStatus::SuccessFixedPoint32Adaptive16)
                            ? 1u
                            : 0u;
                    sh_tk0_live_entries = ok ? static_cast<std::uint32_t>(control.live_entry_count) : 0u;
                }
                __syncthreads();
            }

            auto resolveDirectRemoteTag = [&](std::uint32_t row_u, std::uint32_t k_u, std::uint32_t slot) -> std::uint8_t {
                if (m1_direct_skip_p2)
                {
                    for (std::uint32_t li = 0u; li < inv.return_lane_count; ++li)
                    {
                        const std::uint8_t ltag = inv.slot_remote_tag[li];
                        if (ltag != 0xffu && static_cast<std::uint32_t>(ltag & 0x7fu) == slot)
                            return static_cast<std::uint8_t>((li + 1u) | (ltag & 0x80u));
                    }
                    return 0u;
                }
                if (small_m_direct_skip_p2)
                {
                    const std::uint32_t base = row_u * inv.route_consume.top_k;
                    for (std::uint32_t li = 0u; li < inv.return_lane_count; ++li)
                    {
                        const std::uint8_t ltag = inv.slot_remote_tag[base + li];
                        if (ltag != 0xffu && static_cast<std::uint32_t>(ltag & 0x7fu) == k_u)
                            return static_cast<std::uint8_t>((li + 1u) | (ltag & 0x80u));
                    }
                    return 0u;
                }
                return inv.slot_remote_tag[slot];
            };
            auto resolvePeerTag2 = [&](std::uint32_t row_u, std::uint32_t k_u) -> std::uint8_t {
                const std::uint8_t pb = inv.slot_remote_tag[
                    row_u * inv.route_consume.top_k + inv.return_lane_count + (k_u >> 2u)];
                return static_cast<std::uint8_t>((pb >> ((k_u & 3u) * 2u)) & 3u);
            };

            int last_resolved_row = -1;
#pragma unroll 1
            for (std::uint32_t tile = cta_id; tile < total_tiles; tile += num_ctas)
            {
                const int row = static_cast<int>(tile / tiles_per_row);
                const std::uint32_t col_tile = tile - static_cast<std::uint32_t>(row) * tiles_per_row;
                const std::size_t row_off = static_cast<std::size_t>(row) * inv.d_model;

                if (row >= active_rows)
                {
                    if (aligned_vec4)
                    {
                        const std::uint32_t vec_col = col_tile * kRegion2Threads + tid;
                        if (vec_col * 4u < static_cast<std::uint32_t>(inv.d_model))
                        {
                            const std::size_t v_idx = (row_off >> 2u) + vec_col;
                            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (inv.has_route_fold && inv.route_consume.dense_output != nullptr)
                                reinterpret_cast<float4 *>(inv.route_consume.dense_output)[v_idx] = z4;
                            if (inv.has_shared_gate)
                            {
                                reinterpret_cast<float4 *>(inv.shared_output)[v_idx] = z4;
                                reinterpret_cast<float4 *>(inv.combined_output)[v_idx] = z4;
                            }
                        }
                    }
                    else
                    {
                        const int col = static_cast<int>(col_tile * kRegion2Threads + tid);
                        if (col < inv.d_model)
                        {
                            const std::size_t idx = row_off + col;
                            if (inv.has_route_fold && inv.route_consume.dense_output != nullptr)
                                inv.route_consume.dense_output[idx] = 0.0f;
                            if (inv.has_shared_gate)
                            {
                                inv.shared_output[idx] = 0.0f;
                                inv.combined_output[idx] = 0.0f;
                            }
                        }
                    }
                    continue;
                }

                // Live row: resolve route descriptors into shared memory once per tile.
                const bool use_vec4_fixed =
                    fixed_point_fold && aligned_vec4 && inv.route_consume.top_k <= 32u;
                const bool use_vec4_cohort_prefold =
                    inv.has_route_fold && !fixed_point_fold && aligned_vec4 &&
                    inv.route_consume.top_k <= 32u &&
                    inv.route_consume.peer_count > 0u &&
                    inv.route_consume.ownership == MoENodeLocalRouteOwnership::ContinuationCohort &&
                    inv.prefolded_cohort_rows;
                const bool use_vec4_fp32 =
                    inv.has_route_fold && !fixed_point_fold && aligned_vec4 &&
                    inv.route_consume.top_k <= 32u &&
                    (inv.route_consume.peer_count == 0u ||
                     inv.route_consume.ownership != MoENodeLocalRouteOwnership::ContinuationCohort);
                if (use_vec4_cohort_prefold)
                {
                    if (validation_ok && row != last_resolved_row)
                    {
                        if (last_resolved_row >= 0)
                            __syncthreads();
                        const auto &rc = inv.route_consume;
                        if (tid < rc.top_k)
                        {
                            const std::uint32_t slot = static_cast<std::uint32_t>(row) * rc.top_k + tid;
                            const std::int32_t participant =
                                moe_node_local_route_device::routeParticipantForSlot(rc.domain_assignment, slot);
                            std::uint8_t kind = 0u;
                            if (participant >= 0)
                                kind = 1u;
                            else if (rc.external_route_source ==
                                     MoEExternalCanonicalRouteSource::RootCanonicalRouteBank)
                                kind = 2u;
                            sh.fold.route_kind[tid] = kind;
                            sh.fold.route_weight[tid] =
                                (kind == 1u && rc.cohort_route_weights != nullptr)
                                    ? rc.cohort_route_weights[slot]
                                    : 1.0f;
                            sh.fold.tk_compact_for_orig[tid] = -1;
                        }
                        if (tid == 0u)
                        {
                            std::uint32_t fp16_m = 0u;
                            const std::uint32_t n_p = rc.peer_count < 32u ? rc.peer_count : 32u;
                            for (std::uint32_t p = 0u; p < n_p; ++p)
                            {
                                if ((loadPeerPublished(rc.peers[p].slot_epochs + row) &
                                     kMoENodeLocalSlotEpochFP16Bit) != 0u)
                                {
                                    fp16_m |= (std::uint32_t{1} << p);
                                }
                            }
                            sh.fold.peer_fp16_mask = fp16_m;
                        }
                        __syncthreads();
                        if (fast_direct_tk0_fold && sh_tk0_valid != 0u)
                        {
                            const auto &tk0 = inv.canonical_tickets[direct_tk_idx];
                            const std::uint32_t n_ent = sh_tk0_live_entries;
                            if (active_rows == 1)
                            {
                                if (tid < n_ent)
                                {
                                    const std::int32_t orig = loadPeerPublished(tk0.original_route_slots + tid);
                                    const std::int32_t comp = loadPeerPublished(tk0.compact_route_slots + tid);
                                    if (orig >= 0 && static_cast<std::uint32_t>(orig) < rc.top_k)
                                        sh.fold.tk_compact_for_orig[orig] = comp;
                                }
                            }
                            else if (tid == 0u)
                            {
                                const std::int32_t slot_lo =
                                    static_cast<std::int32_t>(static_cast<std::uint32_t>(row) * rc.top_k);
                                const std::int32_t slot_hi = slot_lo + static_cast<std::int32_t>(rc.top_k);
                                std::uint32_t lo = 0u, hi = n_ent;
                                while (lo < hi)
                                {
                                    const std::uint32_t mid = (lo + hi) >> 1u;
                                    if (loadPeerPublished(tk0.original_route_slots + mid) < slot_lo)
                                        lo = mid + 1u;
                                    else
                                        hi = mid;
                                }
                                for (std::uint32_t e = lo; e < n_ent; ++e)
                                {
                                    const std::int32_t orig = loadPeerPublished(tk0.original_route_slots + e);
                                    if (orig >= slot_hi)
                                        break;
                                    if (orig >= slot_lo)
                                    {
                                        sh.fold.tk_compact_for_orig[orig - slot_lo] =
                                            loadPeerPublished(tk0.compact_route_slots + e);
                                    }
                                }
                            }
                            __syncthreads();
                        }
                        last_resolved_row = row;
                    }

                    const std::uint32_t vec_col = col_tile * kRegion2Threads + tid;
                    const std::uint32_t col4 = vec_col * 4u;
                    if (col4 < static_cast<std::uint32_t>(inv.d_model))
                    {
                        const auto &rc = inv.route_consume;
                        const std::size_t v_idx = (row_off >> 2u) + vec_col;
                        // Issue peer P2P route + shared float4 loads UPFRONT before the local route loop
                        // so both PCIe P2P RTTs overlap in ONE flight with GDDR6X local-slot reads.
                        const bool fast1_peer = (rc.peer_count == 1u);
                        float4 pr0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        float4 ps0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        const float *psh0 = nullptr;
                        if (validation_ok && fast1_peer)
                        {
                            const auto &peer0 = rc.peers[0];
                            const bool peer0_fp16 = ((sh.fold.peer_fp16_mask & 1u) != 0u);
                            if (peer0_fp16)
                            {
                                const auto *rp_h4 = reinterpret_cast<const uint2 *>(
                                    reinterpret_cast<const __half *>(peer0.route_payload) + row_off);
                                const uint2 pk = (peer0.mapped_route_payload == peer0.route_payload)
                                    ? __ldcg(rp_h4 + vec_col)
                                    : rp_h4[vec_col];
                                __half2 h0{}, h1{};
                                __builtin_memcpy(&h0, &pk.x, sizeof(h0));
                                __builtin_memcpy(&h1, &pk.y, sizeof(h1));
                                const float2 a = __half22float2(h0);
                                const float2 b = __half22float2(h1);
                                pr0 = make_float4(a.x, a.y, b.x, b.y);
                                if (inv.has_shared_gate && inv.fuse_peer_shared_reduce)
                                {
                                    psh0 = peer0.mapped_shared_payload ? peer0.mapped_shared_payload : peer0.shared_payload;
                                    if (psh0 != nullptr)
                                    {
                                        const auto *sp_h4 = reinterpret_cast<const uint2 *>(
                                            reinterpret_cast<const __half *>(psh0) + row_off);
                                        const uint2 spk = __ldcg(sp_h4 + vec_col);
                                        __half2 sh0{}, sh1{};
                                        __builtin_memcpy(&sh0, &spk.x, sizeof(sh0));
                                        __builtin_memcpy(&sh1, &spk.y, sizeof(sh1));
                                        const float2 sa = __half22float2(sh0);
                                        const float2 sb = __half22float2(sh1);
                                        ps0 = make_float4(sa.x, sa.y, sb.x, sb.y);
                                    }
                                }
                            }
                            else
                            {
                                const auto *rp4 = reinterpret_cast<const float4 *>(peer0.route_payload + row_off);
                                pr0 = (peer0.mapped_route_payload == peer0.route_payload)
                                          ? loadPeerPublishedFloat4(rp4 + vec_col)
                                          : rp4[vec_col];
                                if (inv.has_shared_gate && inv.fuse_peer_shared_reduce)
                                {
                                    psh0 = peer0.mapped_shared_payload ? peer0.mapped_shared_payload : peer0.shared_payload;
                                    if (psh0 != nullptr)
                                        ps0 = loadPeerPublishedFloat4(reinterpret_cast<const float4 *>(psh0) + v_idx);
                                }
                            }
                        }

                        float4 r4 = make_float4(qnan, qnan, qnan, qnan);
                        if (validation_ok)
                        {
                            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                            const std::uint32_t row_slot_base = static_cast<std::uint32_t>(row) * rc.top_k;
                            const bool tk0_fp = fast_direct_tk0_fold && (sh_tk0_fixed_point != 0u);
                            const auto &tk0 = inv.canonical_tickets[direct_tk_idx];
#pragma unroll 1
                            for (std::uint32_t route = 0u; route < rc.top_k; ++route)
                            {
                                const std::uint8_t kind = sh.fold.route_kind[route];
                                if (kind == 1u)
                                {
                                    const float w = sh.fold.route_weight[route];
                                    const std::size_t slot_base =
                                        static_cast<std::size_t>(row_slot_base + route) * rc.d_model;
                                    const float4 lv = reinterpret_cast<const float4 *>(
                                        rc.root_canonical_route_contributions + slot_base)[vec_col];
                                    s0 = device_fp32_contract::add(s0, device_fp32_contract::multiply(lv.x, w));
                                    s1 = device_fp32_contract::add(s1, device_fp32_contract::multiply(lv.y, w));
                                    s2 = device_fp32_contract::add(s2, device_fp32_contract::multiply(lv.z, w));
                                    s3 = device_fp32_contract::add(s3, device_fp32_contract::multiply(lv.w, w));
                                }
                                else if (kind == 2u)
                                {
                                    float4 cv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    if (fast_direct_tk0_fold)
                                    {
                                        const std::int32_t comp = sh.fold.tk_compact_for_orig[route];
                                        if (tk0_fp)
                                        {
                                            if (comp >= 0 && comp != kMoEOverlayCanonicalTicketZeroSlot)
                                            {
                                                const bool is_wide =
                                                    (comp & kMoEOverlayCanonicalTicketCompactWideFlag) != 0;
                                                const std::size_t src_row = static_cast<std::size_t>(
                                                    comp & kMoEOverlayCanonicalTicketCompactSlotMask);
                                                if (src_row < tk0.route_capacity)
                                                {
                                                    const float *src_base =
                                                        tk0.compact_preweighted_contributions_fp32 +
                                                        src_row * rc.d_model;
                                                    constexpr float kInv = kMoEPrefillFixedPointInvScale;
                                                    if (!is_wide)
                                                    {
                                                        const auto *src16 =
                                                            reinterpret_cast<const std::int16_t *>(src_base) + col4;
                                                        if ((reinterpret_cast<std::uintptr_t>(src16) & 7u) == 0u)
                                                        {
                                                            const uint2 pk = __ldcv(reinterpret_cast<const uint2 *>(src16));
                                                            cv = make_float4(
                                                                static_cast<float>(static_cast<std::int16_t>(pk.x & 0xffffu)) * kInv,
                                                                static_cast<float>(static_cast<std::int16_t>(pk.x >> 16u)) * kInv,
                                                                static_cast<float>(static_cast<std::int16_t>(pk.y & 0xffffu)) * kInv,
                                                                static_cast<float>(static_cast<std::int16_t>(pk.y >> 16u)) * kInv);
                                                        }
                                                        else
                                                        {
                                                            cv = make_float4(
                                                                static_cast<float>(loadPeerPublished(src16 + 0u)) * kInv,
                                                                static_cast<float>(loadPeerPublished(src16 + 1u)) * kInv,
                                                                static_cast<float>(loadPeerPublished(src16 + 2u)) * kInv,
                                                                static_cast<float>(loadPeerPublished(src16 + 3u)) * kInv);
                                                        }
                                                    }
                                                    else
                                                    {
                                                        const float4 raw = loadPeerPublishedFloat4(
                                                            reinterpret_cast<const float4 *>(src_base) + vec_col);
                                                        int4 vi{};
                                                        __builtin_memcpy(&vi, &raw, sizeof(vi));
                                                        cv = make_float4(
                                                            static_cast<float>(vi.x) * kInv,
                                                            static_cast<float>(vi.y) * kInv,
                                                            static_cast<float>(vi.z) * kInv,
                                                            static_cast<float>(vi.w) * kInv);
                                                    }
                                                }
                                            }
                                        }
                                        else if (comp >= 0 && static_cast<std::size_t>(comp) < tk0.route_capacity)
                                        {
                                            const float *src_base =
                                                tk0.compact_preweighted_contributions_fp32 +
                                                static_cast<std::size_t>(comp) * rc.d_model;
                                            cv = loadPeerPublishedFloat4(
                                                reinterpret_cast<const float4 *>(src_base) + vec_col);
                                        }
                                    }
                                    else
                                    {
                                        const std::size_t slot_base =
                                            static_cast<std::size_t>(row_slot_base + route) * rc.d_model;
                                        cv = reinterpret_cast<const float4 *>(
                                            rc.root_canonical_route_contributions + slot_base)[vec_col];
                                    }
                                    s0 = device_fp32_contract::add(s0, cv.x);
                                    s1 = device_fp32_contract::add(s1, cv.y);
                                    s2 = device_fp32_contract::add(s2, cv.z);
                                    s3 = device_fp32_contract::add(s3, cv.w);
                                }
                            }
                            if (fast1_peer)
                            {
                                s0 = device_fp32_contract::add(s0, pr0.x);
                                s1 = device_fp32_contract::add(s1, pr0.y);
                                s2 = device_fp32_contract::add(s2, pr0.z);
                                s3 = device_fp32_contract::add(s3, pr0.w);
                            }
                            else
                            {
#pragma unroll 1
                                for (std::uint32_t p = 0u; p < rc.peer_count; ++p)
                                {
                                    const auto &peer = rc.peers[p];
                                    float4 pv{};
                                    if (p < 32u && ((sh.fold.peer_fp16_mask >> p) & 1u) != 0u)
                                    {
                                        const auto *rp_h4 = reinterpret_cast<const uint2 *>(
                                            reinterpret_cast<const __half *>(peer.route_payload) + row_off);
                                        const uint2 pk = (peer.mapped_route_payload == peer.route_payload)
                                            ? __ldcg(rp_h4 + vec_col)
                                            : rp_h4[vec_col];
                                        __half2 h0{}, h1{};
                                        __builtin_memcpy(&h0, &pk.x, sizeof(h0));
                                        __builtin_memcpy(&h1, &pk.y, sizeof(h1));
                                        const float2 a = __half22float2(h0);
                                        const float2 b = __half22float2(h1);
                                        pv = make_float4(a.x, a.y, b.x, b.y);
                                    }
                                    else
                                    {
                                        const auto *rp4 = reinterpret_cast<const float4 *>(peer.route_payload + row_off);
                                        pv = (peer.mapped_route_payload == peer.route_payload)
                                                 ? loadPeerPublishedFloat4(rp4 + vec_col)
                                                 : rp4[vec_col];
                                    }
                                    s0 = device_fp32_contract::add(s0, pv.x);
                                    s1 = device_fp32_contract::add(s1, pv.y);
                                    s2 = device_fp32_contract::add(s2, pv.z);
                                    s3 = device_fp32_contract::add(s3, pv.w);
                                }
                            }
                            r4 = make_float4(s0, s1, s2, s3);
                        }
                        if (rc.dense_output != nullptr)
                            reinterpret_cast<float4 *>(rc.dense_output)[v_idx] = r4;
                        if (inv.has_shared_gate)
                        {
                            const float gate = inv.gate_factors_scratch[row];
                            float4 s4 = reinterpret_cast<const float4 *>(inv.shared_output)[v_idx];
                            if (inv.fuse_peer_shared_reduce && rc.peer_count > 0u)
                            {
                                if (fast1_peer)
                                {
                                    if (psh0 != nullptr)
                                    {
                                        const float4 a = (rc.root_participant < rc.peers[0].producer_participant) ? s4 : ps0;
                                        const float4 b = (rc.root_participant < rc.peers[0].producer_participant) ? ps0 : s4;
                                        s4 = make_float4(
                                            device_fp32_contract::add(a.x, b.x),
                                            device_fp32_contract::add(a.y, b.y),
                                            device_fp32_contract::add(a.z, b.z),
                                            device_fp32_contract::add(a.w, b.w));
                                    }
                                }
                                else
                                {
                                    bool added_root = false;
                                    bool added_any = false;
                                    float4 acc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                                    for (std::uint32_t p = 0u; p < rc.peer_count; ++p)
                                    {
                                        const auto &peer = rc.peers[p];
                                        if (!added_root && rc.root_participant < peer.producer_participant)
                                        {
                                            acc4 = added_any
                                                ? make_float4(
                                                      device_fp32_contract::add(acc4.x, s4.x),
                                                      device_fp32_contract::add(acc4.y, s4.y),
                                                      device_fp32_contract::add(acc4.z, s4.z),
                                                      device_fp32_contract::add(acc4.w, s4.w))
                                                : s4;
                                            added_root = true;
                                            added_any = true;
                                        }
                                        const float *psh = peer.mapped_shared_payload
                                            ? peer.mapped_shared_payload
                                            : peer.shared_payload;
                                        if (psh != nullptr)
                                        {
                                            float4 p4{};
                                            if (p < 32u && ((sh.fold.peer_fp16_mask >> p) & 1u) != 0u)
                                            {
                                                const auto *sp_h4 = reinterpret_cast<const uint2 *>(
                                                    reinterpret_cast<const __half *>(psh) + row_off);
                                                const uint2 spk = __ldcg(sp_h4 + vec_col);
                                                __half2 sh0{}, sh1{};
                                                __builtin_memcpy(&sh0, &spk.x, sizeof(sh0));
                                                __builtin_memcpy(&sh1, &spk.y, sizeof(sh1));
                                                const float2 sa = __half22float2(sh0);
                                                const float2 sb = __half22float2(sh1);
                                                p4 = make_float4(sa.x, sa.y, sb.x, sb.y);
                                            }
                                            else
                                            {
                                                p4 = loadPeerPublishedFloat4(
                                                    reinterpret_cast<const float4 *>(psh) + v_idx);
                                            }
                                            acc4 = added_any
                                                ? make_float4(
                                                      device_fp32_contract::add(acc4.x, p4.x),
                                                      device_fp32_contract::add(acc4.y, p4.y),
                                                      device_fp32_contract::add(acc4.z, p4.z),
                                                      device_fp32_contract::add(acc4.w, p4.w))
                                                : p4;
                                            added_any = true;
                                        }
                                    }
                                    if (!added_root)
                                    {
                                        acc4 = added_any
                                            ? make_float4(
                                                  device_fp32_contract::add(acc4.x, s4.x),
                                                  device_fp32_contract::add(acc4.y, s4.y),
                                                  device_fp32_contract::add(acc4.z, s4.z),
                                                  device_fp32_contract::add(acc4.w, s4.w))
                                            : s4;
                                    }
                                    s4 = acc4;
                                }
                            }
                            const float4 g4 = make_float4(
                                device_fp32_contract::multiply(gate, s4.x),
                                device_fp32_contract::multiply(gate, s4.y),
                                device_fp32_contract::multiply(gate, s4.z),
                                device_fp32_contract::multiply(gate, s4.w));
                            reinterpret_cast<float4 *>(inv.shared_output)[v_idx] = g4;
                            const float4 c4 = make_float4(
                                device_fp32_contract::add(r4.x, g4.x),
                                device_fp32_contract::add(r4.y, g4.y),
                                device_fp32_contract::add(r4.z, g4.z),
                                device_fp32_contract::add(r4.w, g4.w));
                            publishCombinedFloat4(
                                inv.combined_output,
                                v_idx,
                                c4,
                                p2p_active,
                                inv.direct_p2p_broadcast_fp16,
                                p2p_scratch,
                                sh_p2p_dst,
                                p2p_count,
                                cap_elems);
                        }
                    }
                    continue;
                }
                if (use_vec4_fixed && validation_ok && row != last_resolved_row)
                {
                    if (last_resolved_row >= 0)
                        __syncthreads();
                    const auto &rc = inv.route_consume;
                    if (tid < 32u)
                    {
                        std::uint8_t kind = 0u;
                        const void *ptr = nullptr;
                        if (tid < rc.top_k)
                        {
                            const std::uint32_t slot = static_cast<std::uint32_t>(row) * rc.top_k + tid;
                            const std::int32_t participant =
                                moe_node_local_route_device::routeParticipantForSlot(rc.domain_assignment, slot);
                            const std::size_t slot_base = static_cast<std::size_t>(slot) * rc.d_model;
                            if (participant == rc.root_participant)
                            {
                                kind = 1u;
                                ptr = rc.root_canonical_route_contributions + slot_base;
                            }
                            else if (participant < 0 &&
                                     rc.external_route_source ==
                                         MoEExternalCanonicalRouteSource::RootCanonicalRouteBank)
                            {
                                if (direct_remote_fold)
                                {
                                    const std::uint8_t rtag = resolveDirectRemoteTag(
                                        static_cast<std::uint32_t>(row), tid, slot);
                                    if (rtag != 0u)
                                    {
                                        const std::uint32_t rli = static_cast<std::uint32_t>(rtag & 0x7fu) - 1u;
                                        ptr = inv.return_lanes[rli].packet.returned.canonical_route_contributions_fp32 +
                                              slot_base;
                                        kind = ((rtag & 0x80u) != 0u) ? 4u : 3u;
                                    }
                                }
                                else
                                {
                                    kind = 2u;
                                    ptr = rc.root_canonical_route_contributions + slot_base;
                                }
                            }
                            else if (participant >= 0)
                            {
                                const auto *peer = moe_node_local_route_device::peerForParticipant(rc, participant);
                                if (peer)
                                {
                                    ptr = peer->route_payload + slot_base;
                                    if (peer->mapped_route_payload == peer->route_payload)
                                    {
                                        if (small_m_direct_skip_p2)
                                        {
                                            const std::uint8_t tag2 = resolvePeerTag2(
                                                static_cast<std::uint32_t>(row), tid);
                                            kind = (tag2 == 0u) ? 0u : ((tag2 == 2u) ? 4u : 3u);
                                        }
                                        else
                                        {
                                            const std::uint64_t tag = loadPeerPublished(peer->slot_epochs + slot);
                                            if ((tag & kMoENodeLocalSlotEpochFoldedZeroBit) != 0u)
                                                kind = 0u;
                                            else
                                                kind = ((tag & kMoENodeLocalSlotEpochWideBit) != 0u) ? 4u : 3u;
                                        }
                                    }
                                    else
                                    {
                                        kind = 5u;
                                    }
                                }
                            }
                        }
                        const bool is_pcie = (kind == 3u || kind == 4u);
                        const unsigned int pcie_mask = __ballot_sync(0xffffffffu, is_pcie);
                        const std::uint32_t pcie_total = static_cast<std::uint32_t>(__popc(pcie_mask));
                        const bool split_pcie = (pcie_total <= 8u);
                        const unsigned int local_mask = __ballot_sync(
                            0xffffffffu, split_pcie ? (kind != 0u && !is_pcie) : (kind != 0u));
                        if (split_pcie && is_pcie)
                        {
                            const std::uint32_t pidx =
                                static_cast<std::uint32_t>(__popc(pcie_mask & ((1u << tid) - 1u)));
                            sh.fold.pcie_kind[pidx] = kind;
                            sh.fold.pcie_ptr[pidx] = ptr;
                        }
                        else if (kind != 0u)
                        {
                            const std::uint32_t dst_idx =
                                static_cast<std::uint32_t>(__popc(local_mask & ((1u << tid) - 1u)));
                            sh.fold.route_kind[dst_idx] = kind;
                            sh.fold.route_ptr[dst_idx] = ptr;
                        }
                        if (tid == 0u)
                        {
                            sh.fold.active_count = static_cast<std::uint32_t>(__popc(local_mask));
                            sh.fold.pcie_count = split_pcie ? pcie_total : 0u;
                        }
                    }
                    __syncthreads();
                    last_resolved_row = row;
                }

                if (use_vec4_fixed)
                {
                    const std::uint32_t vec_col = col_tile * kRegion2Threads + tid;
                    const std::uint32_t col4 = vec_col * 4u;
                    if (col4 < static_cast<std::uint32_t>(inv.d_model))
                    {
                        const std::size_t v_idx = (row_off >> 2u) + vec_col;
                        // Pre-fire single-peer shared output PCIe load AND up to 2 PCIe route loads
                        // simultaneously BEFORE local GDDR6X accumulation (collapses 3 serial PCIe RTTs -> 1!).
                        const bool prefetch_sh0 =
                            inv.has_shared_gate && inv.fuse_peer_shared_reduce &&
                            (inv.route_consume.peer_count == 1u);
                        const float *psh0 = nullptr;
                        float4 prefetched_p4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (prefetch_sh0)
                        {
                            const auto &peer0 = inv.route_consume.peers[0];
                            psh0 = peer0.mapped_shared_payload ? peer0.mapped_shared_payload : peer0.shared_payload;
                            if (psh0 != nullptr)
                                prefetched_p4 = loadPeerPublishedFloat4(reinterpret_cast<const float4 *>(psh0) + v_idx);
                        }
                        float4 r4 = make_float4(qnan, qnan, qnan, qnan);
                        if (validation_ok)
                        {
                            const std::uint32_t pcie_routes = sh.fold.pcie_count;
                            // Issue up to 5 concurrent PCIe loads (covers 4xMI50 + 1xCUDA peer in 1 RTT burst!)
                            // packed into a single uint4/stream union (minimal register pressure, 0B spills).
                            uint4 pbuf[5]{};
                            std::uint8_t pk_kind[5]{};
                            auto issue_pcie_prefetch = [&](std::uint32_t idx) __attribute__((always_inline)) {
                                if (pcie_routes > idx)
                                {
                                    const std::uint8_t kk = sh.fold.pcie_kind[idx];
                                    const void *pp = sh.fold.pcie_ptr[idx];
                                    if (kk == 3u && ((reinterpret_cast<std::uintptr_t>(static_cast<const std::int16_t *>(pp) + col4) & 7u) == 0u))
                                    {
                                        const uint2 pk = __ldcv(reinterpret_cast<const uint2 *>(static_cast<const std::int16_t *>(pp) + col4));
                                        pbuf[idx].x = pk.x;
                                        pbuf[idx].y = pk.y;
                                        pk_kind[idx] = 3u;
                                    }
                                    else if (kk == 4u)
                                    {
                                        const float4 vf = loadPeerPublishedFloat4(reinterpret_cast<const float4 *>(pp) + vec_col);
                                        __builtin_memcpy(&pbuf[idx], &vf, sizeof(uint4));
                                        pk_kind[idx] = 4u;
                                    }
                                }
                            };
                            issue_pcie_prefetch(0u);
                            issue_pcie_prefetch(1u);
                            issue_pcie_prefetch(2u);
                            issue_pcie_prefetch(3u);
                            issue_pcie_prefetch(4u);

                            std::int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                            const std::uint32_t active_routes = sh.fold.active_count;
#pragma unroll 1
                            for (std::uint32_t route = 0u; route < active_routes; ++route)
                            {
                                const std::uint8_t kind = sh.fold.route_kind[route];
                                const void *ptr = sh.fold.route_ptr[route];
                                if (kind == 1u)
                                {
                                    const float4 v = reinterpret_cast<const float4 *>(ptr)[vec_col];
                                    a0 += quantizePrefillFixed32(v.x);
                                    a1 += quantizePrefillFixed32(v.y);
                                    a2 += quantizePrefillFixed32(v.z);
                                    a3 += quantizePrefillFixed32(v.w);
                                }
                                else if (kind == 2u || kind == 5u)
                                {
                                    const int4 v = reinterpret_cast<const int4 *>(ptr)[vec_col];
                                    a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
                                }
                                else if (kind == 3u)
                                {
                                    const auto *src16 = static_cast<const std::int16_t *>(ptr) + col4;
                                    if ((reinterpret_cast<std::uintptr_t>(src16) & 7u) == 0u)
                                    {
                                        const uint2 packed = __ldcv(reinterpret_cast<const uint2 *>(src16));
                                        a0 += static_cast<std::int32_t>(static_cast<std::int16_t>(packed.x & 0xffffu));
                                        a1 += static_cast<std::int32_t>(static_cast<std::int16_t>(packed.x >> 16u));
                                        a2 += static_cast<std::int32_t>(static_cast<std::int16_t>(packed.y & 0xffffu));
                                        a3 += static_cast<std::int32_t>(static_cast<std::int16_t>(packed.y >> 16u));
                                    }
                                    else
                                    {
                                        a0 += static_cast<std::int32_t>(loadPeerPublished(src16 + 0u));
                                        a1 += static_cast<std::int32_t>(loadPeerPublished(src16 + 1u));
                                        a2 += static_cast<std::int32_t>(loadPeerPublished(src16 + 2u));
                                        a3 += static_cast<std::int32_t>(loadPeerPublished(src16 + 3u));
                                    }
                                }
                                else if (kind == 4u)
                                {
                                    const float4 vf = loadPeerPublishedFloat4(
                                        reinterpret_cast<const float4 *>(ptr) + vec_col);
                                    int4 vi{};
                                    __builtin_memcpy(&vi, &vf, sizeof(vi));
                                    a0 += vi.x; a1 += vi.y; a2 += vi.z; a3 += vi.w;
                                }
                            }
                            auto fold_pcie_prefetched = [&](std::uint32_t idx) __attribute__((always_inline)) {
                                if (pcie_routes > idx)
                                {
                                    if (pk_kind[idx] == 3u)
                                    {
                                        a0 += static_cast<std::int32_t>(static_cast<std::int16_t>(pbuf[idx].x & 0xffffu));
                                        a1 += static_cast<std::int32_t>(static_cast<std::int16_t>(pbuf[idx].x >> 16u));
                                        a2 += static_cast<std::int32_t>(static_cast<std::int16_t>(pbuf[idx].y & 0xffffu));
                                        a3 += static_cast<std::int32_t>(static_cast<std::int16_t>(pbuf[idx].y >> 16u));
                                    }
                                    else if (pk_kind[idx] == 4u)
                                    {
                                        a0 += static_cast<std::int32_t>(pbuf[idx].x);
                                        a1 += static_cast<std::int32_t>(pbuf[idx].y);
                                        a2 += static_cast<std::int32_t>(pbuf[idx].z);
                                        a3 += static_cast<std::int32_t>(pbuf[idx].w);
                                    }
                                    else
                                    {
                                        const auto *src16 = static_cast<const std::int16_t *>(sh.fold.pcie_ptr[idx]) + col4;
                                        a0 += static_cast<std::int32_t>(loadPeerPublished(src16 + 0u));
                                        a1 += static_cast<std::int32_t>(loadPeerPublished(src16 + 1u));
                                        a2 += static_cast<std::int32_t>(loadPeerPublished(src16 + 2u));
                                        a3 += static_cast<std::int32_t>(loadPeerPublished(src16 + 3u));
                                    }
                                }
                            };
                            fold_pcie_prefetched(0u);
                            fold_pcie_prefetched(1u);
                            fold_pcie_prefetched(2u);
                            fold_pcie_prefetched(3u);
                            fold_pcie_prefetched(4u);
#pragma unroll 1
                            for (std::uint32_t pr = 5u; pr < pcie_routes; ++pr)
                            {
                                const std::uint8_t pk = sh.fold.pcie_kind[pr];
                                const void *pp = sh.fold.pcie_ptr[pr];
                                if (pk == 3u)
                                {
                                    const auto *src16 = static_cast<const std::int16_t *>(pp) + col4;
                                    if ((reinterpret_cast<std::uintptr_t>(src16) & 7u) == 0u)
                                    {
                                        const uint2 packed = __ldcv(reinterpret_cast<const uint2 *>(src16));
                                        a0 += static_cast<std::int32_t>(static_cast<std::int16_t>(packed.x & 0xffffu));
                                        a1 += static_cast<std::int32_t>(static_cast<std::int16_t>(packed.x >> 16u));
                                        a2 += static_cast<std::int32_t>(static_cast<std::int16_t>(packed.y & 0xffffu));
                                        a3 += static_cast<std::int32_t>(static_cast<std::int16_t>(packed.y >> 16u));
                                    }
                                    else
                                    {
                                        a0 += static_cast<std::int32_t>(loadPeerPublished(src16 + 0u));
                                        a1 += static_cast<std::int32_t>(loadPeerPublished(src16 + 1u));
                                        a2 += static_cast<std::int32_t>(loadPeerPublished(src16 + 2u));
                                        a3 += static_cast<std::int32_t>(loadPeerPublished(src16 + 3u));
                                    }
                                }
                                else
                                {
                                    const float4 vf = loadPeerPublishedFloat4(
                                        reinterpret_cast<const float4 *>(pp) + vec_col);
                                    int4 vi{};
                                    __builtin_memcpy(&vi, &vf, sizeof(vi));
                                    a0 += vi.x; a1 += vi.y; a2 += vi.z; a3 += vi.w;
                                }
                            }
                            constexpr float kInv = kMoEPrefillFixedPointInvScale;
                            r4 = make_float4(
                                static_cast<float>(a0) * kInv,
                                static_cast<float>(a1) * kInv,
                                static_cast<float>(a2) * kInv,
                                static_cast<float>(a3) * kInv);
                        }
                        if (inv.route_consume.dense_output != nullptr)
                            reinterpret_cast<float4 *>(inv.route_consume.dense_output)[v_idx] = r4;
                        if (inv.has_shared_gate)
                        {
                            const float gate = inv.gate_factors_scratch[row];
                            float4 s4 = reinterpret_cast<const float4 *>(inv.shared_output)[v_idx];
                            if (inv.fuse_peer_shared_reduce && inv.route_consume.peer_count > 0u)
                            {
                                const auto &rc = inv.route_consume;
                                if (prefetch_sh0)
                                {
                                    if (psh0 != nullptr)
                                    {
                                        const float4 a = (rc.root_participant < rc.peers[0].producer_participant) ? s4 : prefetched_p4;
                                        const float4 b = (rc.root_participant < rc.peers[0].producer_participant) ? prefetched_p4 : s4;
                                        s4 = make_float4(
                                            device_fp32_contract::add(a.x, b.x),
                                            device_fp32_contract::add(a.y, b.y),
                                            device_fp32_contract::add(a.z, b.z),
                                            device_fp32_contract::add(a.w, b.w));
                                    }
                                }
                                else
                                {
                                    bool added_root = false;
                                    bool added_any = false;
                                    float4 acc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                                    for (std::uint32_t p = 0u; p < rc.peer_count; ++p)
                                    {
                                        const auto &peer = rc.peers[p];
                                        if (!added_root && rc.root_participant < peer.producer_participant)
                                        {
                                            acc4 = added_any
                                                ? make_float4(
                                                      device_fp32_contract::add(acc4.x, s4.x),
                                                      device_fp32_contract::add(acc4.y, s4.y),
                                                      device_fp32_contract::add(acc4.z, s4.z),
                                                      device_fp32_contract::add(acc4.w, s4.w))
                                                : s4;
                                            added_root = true;
                                            added_any = true;
                                        }
                                        const float *psh = peer.mapped_shared_payload
                                            ? peer.mapped_shared_payload
                                            : peer.shared_payload;
                                        if (psh != nullptr)
                                        {
                                            const float4 p4 = loadPeerPublishedFloat4(
                                                reinterpret_cast<const float4 *>(psh) + v_idx);
                                            acc4 = added_any
                                                ? make_float4(
                                                      device_fp32_contract::add(acc4.x, p4.x),
                                                      device_fp32_contract::add(acc4.y, p4.y),
                                                      device_fp32_contract::add(acc4.z, p4.z),
                                                      device_fp32_contract::add(acc4.w, p4.w))
                                                : p4;
                                            added_any = true;
                                        }
                                    }
                                    if (!added_root)
                                    {
                                        acc4 = added_any
                                            ? make_float4(
                                                  device_fp32_contract::add(acc4.x, s4.x),
                                                  device_fp32_contract::add(acc4.y, s4.y),
                                                  device_fp32_contract::add(acc4.z, s4.z),
                                                  device_fp32_contract::add(acc4.w, s4.w))
                                            : s4;
                                    }
                                    s4 = acc4;
                                }
                            }
                            const float4 g4 = make_float4(
                                device_fp32_contract::multiply(gate, s4.x),
                                device_fp32_contract::multiply(gate, s4.y),
                                device_fp32_contract::multiply(gate, s4.z),
                                device_fp32_contract::multiply(gate, s4.w));
                            reinterpret_cast<float4 *>(inv.shared_output)[v_idx] = g4;
                            const float4 c4 = make_float4(
                                device_fp32_contract::add(r4.x, g4.x),
                                device_fp32_contract::add(r4.y, g4.y),
                                device_fp32_contract::add(r4.z, g4.z),
                                device_fp32_contract::add(r4.w, g4.w));
                            publishCombinedFloat4(
                                inv.combined_output,
                                v_idx,
                                c4,
                                p2p_active,
                                inv.direct_p2p_broadcast_fp16,
                                p2p_scratch,
                                sh_p2p_dst,
                                p2p_count,
                                cap_elems);
                        }
                    }
                    continue;
                }

                // Vectorized 128-bit float4 strict 0-ULP ascending-slot FP32 fold (M=1..16 decode/verifier & FP32 prefill).
                if (use_vec4_fp32)
                {
                    if (validation_ok && row != last_resolved_row)
                    {
                        if (last_resolved_row >= 0)
                            __syncthreads();
                        const auto &rc = inv.route_consume;
                        if (tid < rc.top_k)
                        {
                            const std::uint32_t slot = static_cast<std::uint32_t>(row) * rc.top_k + tid;
                            const std::size_t slot_base = static_cast<std::size_t>(slot) * rc.d_model;
                            std::uint8_t kind = 0u;
                            const void *ptr = nullptr;
                            if (rc.peer_count == 0u)
                            {
                                kind = 1u;
                                ptr = rc.root_canonical_route_contributions + slot_base;
                            }
                            else
                            {
                                const std::int32_t participant =
                                    moe_node_local_route_device::routeParticipantForSlot(rc.domain_assignment, slot);
                                if (participant == rc.root_participant)
                                {
                                    kind = 1u;
                                    ptr = rc.root_canonical_route_contributions + slot_base;
                                }
                                else if (participant < 0 &&
                                         rc.external_route_source ==
                                             MoEExternalCanonicalRouteSource::RootCanonicalRouteBank)
                                {
                                    if (direct_remote_fold)
                                    {
                                        const std::uint8_t rtag = resolveDirectRemoteTag(
                                            static_cast<std::uint32_t>(row), tid, slot);
                                        if (rtag != 0u)
                                        {
                                            const std::uint32_t rli = static_cast<std::uint32_t>(rtag & 0x7fu) - 1u;
                                            kind = 2u;
                                            ptr = inv.return_lanes[rli].packet.returned.canonical_route_contributions_fp32 +
                                                  slot_base;
                                        }
                                    }
                                    else
                                    {
                                        kind = 1u;
                                        ptr = rc.root_canonical_route_contributions + slot_base;
                                    }
                                }
                                else if (participant >= 0)
                                {
                                    const auto *peer = moe_node_local_route_device::peerForParticipant(rc, participant);
                                    if (peer)
                                    {
                                        ptr = peer->route_payload + slot_base;
                                        kind = (peer->mapped_route_payload == peer->route_payload) ? 2u : 1u;
                                    }
                                }
                            }
                            sh.fold.route_kind[tid] = kind;
                            sh.fold.route_ptr[tid] = ptr;
                        }
                        __syncthreads();
                        last_resolved_row = row;
                    }

                    const std::uint32_t vec_col = col_tile * kRegion2Threads + tid;
                    const std::uint32_t col4 = vec_col * 4u;
                    if (col4 < static_cast<std::uint32_t>(inv.d_model))
                    {
                        const std::size_t v_idx = (row_off >> 2u) + vec_col;
                        float4 r4 = make_float4(qnan, qnan, qnan, qnan);
                        if (validation_ok)
                        {
                            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 1
                            for (std::uint32_t route = 0u; route < inv.route_consume.top_k; ++route)
                            {
                                const std::uint8_t kind = sh.fold.route_kind[route];
                                float4 c4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                if (kind == 1u)
                                {
                                    c4 = reinterpret_cast<const float4 *>(sh.fold.route_ptr[route])[vec_col];
                                }
                                else if (kind == 2u)
                                {
                                    c4 = loadPeerPublishedFloat4(
                                        reinterpret_cast<const float4 *>(sh.fold.route_ptr[route]) + vec_col);
                                }
                                s0 = device_fp32_contract::add(s0, c4.x);
                                s1 = device_fp32_contract::add(s1, c4.y);
                                s2 = device_fp32_contract::add(s2, c4.z);
                                s3 = device_fp32_contract::add(s3, c4.w);
                            }
                            r4 = make_float4(s0, s1, s2, s3);
                        }
                        if (inv.route_consume.dense_output != nullptr)
                            reinterpret_cast<float4 *>(inv.route_consume.dense_output)[v_idx] = r4;
                        if (inv.has_shared_gate)
                        {
                            const float gate = inv.gate_factors_scratch[row];
                            float4 s4 = reinterpret_cast<const float4 *>(inv.shared_output)[v_idx];
                            if (inv.fuse_peer_shared_reduce && inv.route_consume.peer_count > 0u)
                            {
                                const auto &rc = inv.route_consume;
                                bool added_root = false;
                                bool added_any = false;
                                float4 acc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                                for (std::uint32_t p = 0u; p < rc.peer_count; ++p)
                                {
                                    const auto &peer = rc.peers[p];
                                    if (!added_root && rc.root_participant < peer.producer_participant)
                                    {
                                        acc4 = added_any
                                            ? make_float4(
                                                  device_fp32_contract::add(acc4.x, s4.x),
                                                  device_fp32_contract::add(acc4.y, s4.y),
                                                  device_fp32_contract::add(acc4.z, s4.z),
                                                  device_fp32_contract::add(acc4.w, s4.w))
                                            : s4;
                                        added_root = true;
                                        added_any = true;
                                    }
                                    const float *psh = peer.mapped_shared_payload
                                        ? peer.mapped_shared_payload
                                        : peer.shared_payload;
                                    if (psh != nullptr)
                                    {
                                        const float4 p4 = loadPeerPublishedFloat4(
                                            reinterpret_cast<const float4 *>(psh) + v_idx);
                                        acc4 = added_any
                                            ? make_float4(
                                                  device_fp32_contract::add(acc4.x, p4.x),
                                                  device_fp32_contract::add(acc4.y, p4.y),
                                                  device_fp32_contract::add(acc4.z, p4.z),
                                                  device_fp32_contract::add(acc4.w, p4.w))
                                            : p4;
                                        added_any = true;
                                    }
                                }
                                if (!added_root)
                                {
                                    acc4 = added_any
                                        ? make_float4(
                                              device_fp32_contract::add(acc4.x, s4.x),
                                              device_fp32_contract::add(acc4.y, s4.y),
                                              device_fp32_contract::add(acc4.z, s4.z),
                                              device_fp32_contract::add(acc4.w, s4.w))
                                        : s4;
                                }
                                s4 = acc4;
                            }
                            const float4 g4 = make_float4(
                                device_fp32_contract::multiply(gate, s4.x),
                                device_fp32_contract::multiply(gate, s4.y),
                                device_fp32_contract::multiply(gate, s4.z),
                                device_fp32_contract::multiply(gate, s4.w));
                            reinterpret_cast<float4 *>(inv.shared_output)[v_idx] = g4;
                            const float4 c4 = make_float4(
                                device_fp32_contract::add(r4.x, g4.x),
                                device_fp32_contract::add(r4.y, g4.y),
                                device_fp32_contract::add(r4.z, g4.z),
                                device_fp32_contract::add(r4.w, g4.w));
                            publishCombinedFloat4(
                                inv.combined_output,
                                v_idx,
                                c4,
                                p2p_active,
                                inv.direct_p2p_broadcast_fp16,
                                p2p_scratch,
                                sh_p2p_dst,
                                p2p_count,
                                cap_elems);
                        }
                    }
                    continue;
                }

                // General path: FP32 strict 0-ULP ascending-slot fold (M=1..512, Exclusive & Cohort),
                // non-vec4 FixedPoint32Adaptive16, or SharedExpertGate-only combine.
                const std::uint32_t cols_in_tile = aligned_vec4 ? 4u : 1u;
                const std::uint32_t col_start = (col_tile * kRegion2Threads + tid) * cols_in_tile;
                const float gate = inv.has_shared_gate ? inv.gate_factors_scratch[row] : 0.0f;
                const auto &rc = inv.route_consume;

                for (std::uint32_t c_sub = 0u; c_sub < cols_in_tile; ++c_sub)
                {
                    const std::uint32_t col = col_start + c_sub;
                    if (col >= static_cast<std::uint32_t>(inv.d_model))
                        break;
                    const std::size_t out_idx = row_off + col;
                    float routed_val = 0.0f;

                    if (inv.has_route_fold)
                    {
                        if (!validation_ok)
                        {
                            routed_val = qnan;
                        }
                        else if (fixed_point_fold)
                        {
                            std::int32_t acc = 0;
#pragma unroll 1
                            for (std::uint32_t route = 0u; route < rc.top_k; ++route)
                            {
                                const std::uint32_t slot = static_cast<std::uint32_t>(row) * rc.top_k + route;
                                const std::int32_t participant =
                                    moe_node_local_route_device::routeParticipantForSlot(rc.domain_assignment, slot);
                                const std::size_t slot_base = static_cast<std::size_t>(slot) * rc.d_model;
                                const std::size_t elem = slot_base + col;
                                if (participant == rc.root_participant)
                                {
                                    acc += quantizePrefillFixed32(rc.root_canonical_route_contributions[elem]);
                                }
                                else if (participant < 0 &&
                                         rc.external_route_source ==
                                             MoEExternalCanonicalRouteSource::RootCanonicalRouteBank)
                                {
                                    if (direct_remote_fold)
                                    {
                                        const std::uint8_t rtag = resolveDirectRemoteTag(
                                            static_cast<std::uint32_t>(row), route, slot);
                                        if (rtag != 0u)
                                        {
                                            const std::uint32_t rli = static_cast<std::uint32_t>(rtag & 0x7fu) - 1u;
                                            const float *rbase =
                                                inv.return_lanes[rli].packet.returned.canonical_route_contributions_fp32 +
                                                slot_base;
                                            if ((rtag & 0x80u) == 0u)
                                            {
                                                const auto *src16 = reinterpret_cast<const std::int16_t *>(rbase);
                                                acc += static_cast<std::int32_t>(loadPeerPublished(src16 + col));
                                            }
                                            else
                                            {
                                                std::int32_t q = 0;
                                                const float raw_val = loadPeerPublished(rbase + col);
                                                __builtin_memcpy(&q, &raw_val, sizeof(q));
                                                acc += q;
                                            }
                                        }
                                    }
                                    else
                                    {
                                        std::int32_t q = 0;
                                        const float raw_val = rc.root_canonical_route_contributions[elem];
                                        __builtin_memcpy(&q, &raw_val, sizeof(q));
                                        acc += q;
                                    }
                                }
                                else if (participant >= 0)
                                {
                                    const auto *peer = moe_node_local_route_device::peerForParticipant(rc, participant);
                                    if (peer)
                                    {
                                        if (peer->mapped_route_payload == peer->route_payload)
                                        {
                                            bool is_wide = false;
                                            if (small_m_direct_skip_p2)
                                            {
                                                const std::uint8_t tag2 = resolvePeerTag2(
                                                    static_cast<std::uint32_t>(row), route);
                                                if (tag2 == 0u)
                                                    continue;
                                                is_wide = (tag2 == 2u);
                                            }
                                            else
                                            {
                                                const std::uint64_t tag = loadPeerPublished(peer->slot_epochs + slot);
                                                if ((tag & kMoENodeLocalSlotEpochFoldedZeroBit) != 0u)
                                                    continue;
                                                is_wide = ((tag & kMoENodeLocalSlotEpochWideBit) != 0u);
                                            }
                                            if (!is_wide)
                                            {
                                                const auto *src16 = reinterpret_cast<const std::int16_t *>(
                                                    peer->route_payload + slot_base);
                                                acc += static_cast<std::int32_t>(loadPeerPublished(src16 + col));
                                            }
                                            else
                                            {
                                                std::int32_t q = 0;
                                                const float raw_val = loadPeerPublished(peer->route_payload + elem);
                                                __builtin_memcpy(&q, &raw_val, sizeof(q));
                                                acc += q;
                                            }
                                        }
                                        else
                                        {
                                            std::int32_t q = 0;
                                            const float raw_val = peer->route_payload[elem];
                                            __builtin_memcpy(&q, &raw_val, sizeof(q));
                                            acc += q;
                                        }
                                    }
                                }
                            }
                            routed_val = static_cast<float>(acc) * kMoEPrefillFixedPointInvScale;
                        }
                        else if (rc.peer_count && rc.ownership == MoENodeLocalRouteOwnership::ContinuationCohort)
                        {
                            routed_val = device_cohort_route_fold::fold(static_cast<std::uint32_t>(row) * rc.top_k,
                                rc.top_k, rc.domain_assignment.participant_ids, rc.cohort_route_weights,
                                [&](std::uint32_t slot, bool local) {
                                    const std::size_t elem = static_cast<std::size_t>(slot) * rc.d_model + col;
                                    return local ? reduceCohortSlot(rc, elem) : rc.root_canonical_route_contributions[elem];
                                });
                        }
                        else
                        {
                            float sum = 0.0f;
#pragma unroll 1
                            for (std::uint32_t route = 0u; route < rc.top_k; ++route)
                            {
                                const std::uint32_t slot = static_cast<std::uint32_t>(row) * rc.top_k + route;
                                const std::size_t elem = static_cast<std::size_t>(slot) * rc.d_model + col;
                                float contribution = 0.0f;
                                if (rc.peer_count == 0u)
                                {
                                    // NativeCollective: non-root continuation peers already reduced their
                                    // route contributions into `root_canonical_route_contributions`, and
                                    // Phase 1/remote returns materialized remote routes into the same bank.
                                    contribution = rc.root_canonical_route_contributions[elem];
                                }
                                else
                                {
                                    const std::int32_t participant =
                                        moe_node_local_route_device::routeParticipantForSlot(rc.domain_assignment, slot);
                                    if (participant == rc.root_participant)
                                    {
                                        contribution = rc.root_canonical_route_contributions[elem];
                                    }
                                    else if (participant < 0 &&
                                             rc.external_route_source ==
                                                 MoEExternalCanonicalRouteSource::RootCanonicalRouteBank)
                                    {
                                        if (direct_remote_fold)
                                        {
                                            const std::uint8_t rtag = inv.slot_remote_tag[slot];
                                            if (rtag != 0u)
                                            {
                                                const std::uint32_t rli = static_cast<std::uint32_t>(rtag & 0x7fu) - 1u;
                                                contribution = loadPeerPublished(
                                                    inv.return_lanes[rli].packet.returned.canonical_route_contributions_fp32 +
                                                    elem);
                                            }
                                        }
                                        else
                                        {
                                            contribution = rc.root_canonical_route_contributions[elem];
                                        }
                                    }
                                    else if (participant >= 0)
                                    {
                                        const auto *peer = moe_node_local_route_device::peerForParticipant(rc, participant);
                                        if (peer)
                                        {
                                            contribution =
                                                (peer->mapped_route_payload == peer->route_payload)
                                                    ? loadPeerPublished(peer->route_payload + elem)
                                                    : peer->route_payload[elem];
                                        }
                                    }
                                }
                                sum = device_fp32_contract::add(sum, contribution);
                            }
                            routed_val = sum;
                        }
                        if (rc.dense_output != nullptr)
                            rc.dense_output[out_idx] = routed_val;
                    }
                    else if (inv.has_shared_gate && inv.routed_residual != nullptr)
                    {
                        routed_val = inv.routed_residual[out_idx];
                    }

                    if (inv.has_shared_gate)
                    {
                        float s_val = inv.shared_output[out_idx];
                        if (inv.fuse_peer_shared_reduce && inv.has_route_fold && rc.peer_count > 0u)
                        {
                            bool added_root = false;
                            bool added_any = false;
                            float acc = 0.0f;
#pragma unroll 1
                            for (std::uint32_t p = 0u; p < rc.peer_count; ++p)
                            {
                                const auto &peer = rc.peers[p];
                                if (!added_root && rc.root_participant < peer.producer_participant)
                                {
                                    acc = added_any ? device_fp32_contract::add(acc, s_val) : s_val;
                                    added_root = true;
                                    added_any = true;
                                }
                                const float *psh = peer.mapped_shared_payload
                                    ? peer.mapped_shared_payload
                                    : peer.shared_payload;
                                if (psh != nullptr)
                                {
                                    const float pv = loadPeerPublished(psh + out_idx);
                                    acc = added_any ? device_fp32_contract::add(acc, pv) : pv;
                                    added_any = true;
                                }
                            }
                            if (!added_root)
                                acc = added_any ? device_fp32_contract::add(acc, s_val) : s_val;
                            s_val = acc;
                        }
                        const float gated = device_fp32_contract::multiply(gate, s_val);
                        inv.shared_output[out_idx] = gated;
                        publishCombinedScalar(
                            inv.combined_output,
                            out_idx,
                            device_fp32_contract::add(routed_val, gated),
                            p2p_active,
                            inv.direct_p2p_broadcast_fp16,
                            p2p_scratch,
                            sh_p2p_dst,
                            p2p_count,
                            cap_elems);
                    }
                }
            }

            if (p2p_active)
            {
                __syncthreads();
                if (tid == 0u)
                    __threadfence_system();
            }

            grid.sync();

            // =========================================================================
            // Phase 4: Wake direct-P2P broadcast peers FIRST (local-VRAM P2P write on
            //          critical path), then release node-local peer consumed_epoch + retire
            // =========================================================================
            if (cta_id == 0u)
            {
                if (inv.fuse_direct_p2p_broadcast && inv.dense_pub.hasDirectP2PMailbox())
                {
                    auto *const root_mb = inv.dense_pub.direct_p2p_root_mailbox;
                    auto *const scratch = inv.dense_pub.direct_p2p_root_scratch;
                    const bool p2p_ok = validation_ok && (scratch[0u] != 0u);
                    for (std::uint32_t p = tid; p < inv.dense_pub.peer_count; p += blockDim.x)
                    {
                        auto *const peer_mb = inv.dense_pub.direct_p2p_peer_mailboxes[p];
                        const std::uint64_t target = scratch[2u + 2u * p];
                        if (p2p_ok && target != 0u && target != kMoENodeLocalRouteExchangeAbortEpoch)
                        {
                            root_mb[p].done_shadow = target;
                            moe_node_local_route_device::storeSystemRelease64(
                                &peer_mb->done_epoch, target);
                        }
                        else
                        {
                            if (peer_mb != nullptr)
                            {
                                moe_node_local_route_device::storeSystemRelease64(
                                    &peer_mb->done_epoch, kMoENodeLocalRouteExchangeAbortEpoch);
                            }
                            auto *const peer = &inv.dense_pub.peers[p];
                            storeReleaseSysU32(
                                &peer->state,
                                raw(MoENodeLocalDensePublicationState::Aborted));
                            storeReleaseSysU32(
                                &inv.dense_pub.control->state,
                                raw(MoENodeLocalDensePublicationState::Aborted));
                        }
                    }
                }

                if (inv.has_route_fold && inv.route_consume.peer_count > 0u &&
                    inv.route_consume.validation_status != nullptr)
                {
                    const auto &rc = inv.route_consume;
                    const auto status = static_cast<MoENodeLocalRouteExchangeCode>(*rc.validation_status);
                    if (status != MoENodeLocalRouteExchangeCode::Success)
                    {
                        for (std::uint32_t p = tid; p < rc.peer_count; p += blockDim.x)
                        {
                            const auto lane = rc.peers[p];
                            moe_node_local_route_device::abortLane(
                                lane,
                                status,
                                moe_node_local_route_device::loadSystemAcquire64(&lane.control->produced_epoch));
                        }
                    }
                    else
                    {
                        if (!inv.fuse_direct_p2p_broadcast && tid == 0u)
                            __threadfence_system();
                        __syncthreads();
                        for (std::uint32_t p = tid; p < rc.peer_count; p += blockDim.x)
                        {
                            const auto lane = rc.peers[p];
                            const std::uint64_t produced =
                                moe_node_local_route_device::loadSystemAcquire64(&lane.control->produced_epoch);
                            moe_node_local_route_device::storeSystemRelease64(
                                &lane.control->consumed_epoch, produced);
                        }
                    }
                }

                // A failed collective has no defined slot image. Release blocked
                // publishers above, then fail before another grid can consume it.
                if (inv.cohort_slot_sums && !validation_ok) { __syncthreads(); __trap(); }
                if (fast_direct_tk0_fold)
                {
#pragma unroll 1
                    for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
                    {
                        acknowledgeCanonicalRouteTicket(inv.canonical_tickets[t]);
                        __syncthreads();
                    }
                }

                if (inv.retire_final_stage && inv.return_lane_count > 0u && inv.return_lanes != nullptr)
                {
                    for (std::uint32_t li = tid; li < inv.return_lane_count; li += blockDim.x)
                    {
                        const auto &pkt = inv.return_lanes[li].packet;
                        retireOriginalNativeInvocation(MoEOverlayOriginalNativeRetireLaunch{
                            .original_invocations = pkt.original_invocations,
                            .control = const_cast<MoEOverlayActivationEpochControl *>(pkt.control),
                            .grant = pkt.grant,
                            .endpoint = MoEOverlayActivationEndpoint::Continuation,
                            .physical_rows = pkt.physical_rows,
                            .stage_ordinal = pkt.stage_ordinal,
                            .retained_stage_count = pkt.retained_stage_count,
                        });
                    }
                }
            }
        }

        /**
         * @brief Lean single-CTA non-cooperative Region-2 kernel for M=1 ContinuationCohort decode.
         *
         * Eliminates `cudaLaunchCooperativeKernel` launch overhead, `grid.sync()` barriers,
         * 142 KB general-kernel L1I cache misses, and redundant Phase-4 PCIe control re-reads.
         * Preserves exact 0-ULP arithmetic order (identical 256-thread `computeSharedGateRow`
         * tree and ascending `0..top_k-1` `device_fp32_contract` fold) with 5-wide overlapped
         * route loads and single-fence parallel peer/broadcast/ticket release.
         */
        __global__ __launch_bounds__(kRegion2Threads, 2) void cudaMappedOverlayReturnFoldGateM1CohortKernel(
            MappedOverlayReturnFoldGateInvocation inv,
            std::uint32_t direct_tk_idx)
        {
            const std::uint32_t tid = threadIdx.x;
            const auto &rc = inv.route_consume;
            const auto &tk0 = inv.canonical_tickets[direct_tk_idx];
            const std::uint32_t top_k = rc.top_k;
            const std::uint32_t d_model_u = static_cast<std::uint32_t>(inv.d_model);
            const std::uint32_t d4 = d_model_u >> 2u;

            struct alignas(16) LeanM1Shared
            {
                union
                {
                    float gate_partial[kRegion2Threads];
                    ValidateReturnBlockShared validate_ret;
                } u;
                std::uint64_t peer_expected[4];
                std::uint64_t p2p_dst[4];
                std::uint64_t p2p_target[4];
                std::uint64_t tk_ack_seq[kMaxInlineCanonicalTickets];
                std::uint8_t route_kind[32];
                float route_weight[32];
                std::int32_t tk_compact_for_orig[32];
                std::uint32_t peer_status;
                std::uint32_t p2p_ok;
                std::uint32_t all_gpu_cohort;
                std::uint32_t tk0_valid;
                std::uint32_t tk0_fixed_point;
                std::uint32_t tk0_live_entries;
                std::uint32_t rem0_live_entries;
                std::int32_t rem0_orig_slot;
            };
            __shared__ LeanM1Shared sh;

            const int raw_live = (inv.live_rows != nullptr) ? *inv.live_rows : 1;
            const int active_rows = (raw_live <= 0) ? 0 : 1;

            // Step 1: Compute exact 0-ULP SharedExpertGate scalar (~0.5us from L2) and
            // pre-resolve route descriptors (already finalized on GPU:0 by M1Kernel).
            if (active_rows > 0)
            {
                computeSharedGateRow(
                    inv.normalized_input,
                    inv.shared_gate_inp,
                    inv.gate_factors_scratch,
                    0,
                    inv.d_model,
                    sh.u.gate_partial);
            }
            if (tid < top_k)
            {
                const std::int32_t participant =
                    moe_node_local_route_device::routeParticipantForSlot(rc.domain_assignment, tid);
                std::uint8_t kind = 0u;
                if (participant >= 0)
                    kind = 1u;
                else if (rc.external_route_source ==
                         MoEExternalCanonicalRouteSource::RootCanonicalRouteBank)
                    kind = 2u;
                sh.route_kind[tid] = kind;
                sh.route_weight[tid] =
                    (kind == 1u && rc.cohort_route_weights != nullptr)
                        ? rc.cohort_route_weights[tid]
                        : 1.0f;
                sh.tk_compact_for_orig[tid] = -1;
            }
            if (tid == 0u)
                sh.all_gpu_cohort = 1u;
            __syncthreads();
            if (tid < top_k && sh.route_kind[tid] != 1u)
                sh.all_gpu_cohort = 0u;
            __syncthreads();

            // Step 1b: Overlap GPU:0's local 0-ULP route fold + shared_output load in
            // registers BEFORE waiting on peer produced_epoch / ready_epoch (~3-4us hidden!).
            const bool prefold_local =
                (active_rows > 0) && (sh.all_gpu_cohort != 0u) && (d4 <= 2u * kRegion2Threads);
            float4 pref_r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 pref_r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 pref_s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 pref_s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (prefold_local)
            {
                auto foldLocalVc = [&](std::uint32_t vc) -> float4 {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    for (std::uint32_t r0 = 0u; r0 < top_k; r0 += 4u)
                    {
                        float4 bv[4];
                        float bw[4];
#pragma unroll
                        for (std::uint32_t j = 0u; j < 4u; ++j)
                        {
                            const std::uint32_t route = r0 + j;
                            if (route < top_k)
                            {
                                bw[j] = sh.route_weight[route];
                                bv[j] = reinterpret_cast<const float4 *>(
                                    rc.root_canonical_route_contributions +
                                    static_cast<std::size_t>(route) * rc.d_model)[vc];
                            }
                        }
#pragma unroll
                        for (std::uint32_t j = 0u; j < 4u; ++j)
                        {
                            if (r0 + j < top_k)
                            {
                                const float w = bw[j];
                                s0 = device_fp32_contract::add(s0, device_fp32_contract::multiply(bv[j].x, w));
                                s1 = device_fp32_contract::add(s1, device_fp32_contract::multiply(bv[j].y, w));
                                s2 = device_fp32_contract::add(s2, device_fp32_contract::multiply(bv[j].z, w));
                                s3 = device_fp32_contract::add(s3, device_fp32_contract::multiply(bv[j].w, w));
                            }
                        }
                    }
                    return make_float4(s0, s1, s2, s3);
                };
                if (tid < d4)
                {
                    pref_s0 = reinterpret_cast<const float4 *>(inv.shared_output)[tid];
                    pref_r0 = foldLocalVc(tid);
                }
                const std::uint32_t vc1 = tid + kRegion2Threads;
                if (vc1 < d4)
                {
                    pref_s1 = reinterpret_cast<const float4 *>(inv.shared_output)[vc1];
                    pref_r1 = foldLocalVc(vc1);
                }
            }

            // Step 2: Concurrent warp-specialized wait + validation.
            // Warp 0 (tid==0): poll node-local GPU peers + validate row-0 slot_epochs.
            // Warp 1 (tid==32): poll all canonical CPU tickets + snapshot & validate control headers.
            // Warp 2 (tid==64): poll remote contributor return lane 0 (e.g. Rank 1 CPU:1) timeline.
            // Warp 4 (tid==128): poll P2P mailbox ready_epoch concurrently with Warp 0!
            if (tid == 0u)
            {
                std::uint32_t status = raw(MoENodeLocalRouteExchangeCode::Success);
                if (!rc.valid())
                {
                    status = raw(MoENodeLocalRouteExchangeCode::InvalidControl);
                }
                else
                {
#pragma unroll 1
                    for (std::uint32_t p = 0u; p < rc.peer_count; ++p)
                    {
                        const auto &lane = rc.peers[p];
                        const std::uint64_t consumed =
                            moe_node_local_route_device::loadSystemAcquire64(&lane.control->consumed_epoch);
                        std::uint64_t produced =
                            moe_node_local_route_device::loadSystemAcquire64(&lane.control->produced_epoch);
                        if (lane.control->magic != kMoENodeLocalRouteExchangeMagic ||
                            lane.control->version != kMoENodeLocalRouteExchangeVersion ||
                            lane.control->producer_participant != lane.producer_participant ||
                            lane.control->route_capacity != lane.route_capacity ||
                            lane.control->d_model != lane.d_model ||
                            moe_node_local_route_device::laneAborted(lane) ||
                            produced == kMoENodeLocalRouteExchangeAbortEpoch ||
                            consumed == kMoENodeLocalRouteExchangeAbortEpoch)
                        {
                            status = raw(MoENodeLocalRouteExchangeCode::PeerAborted);
                            break;
                        }
                        const std::uint64_t expected = consumed + 1u;
                        while (produced != expected)
                        {
                            __nanosleep(32u);
                            produced = moe_node_local_route_device::loadSystemAcquire64(
                                &lane.control->produced_epoch);
                            if (produced == kMoENodeLocalRouteExchangeAbortEpoch ||
                                moe_node_local_route_device::laneAborted(lane))
                            {
                                status = raw(MoENodeLocalRouteExchangeCode::PeerAborted);
                                break;
                            }
                        }
                        if (status != raw(MoENodeLocalRouteExchangeCode::Success))
                            break;
                        sh.peer_expected[p] = expected;
                        if (active_rows > 0)
                        {
                            const std::uint64_t raw_epoch = loadPeerPublished(lane.slot_epochs);
                            const std::uint64_t observed = raw_epoch & ~kMoENodeLocalSlotEpochFlagsMask;
                            if (observed != expected)
                                status = raw(MoENodeLocalRouteExchangeCode::RouteAssignmentMismatch);
                        }
                    }
                }
                sh.peer_status = status;
            }
            else if (tid == 128u)
            {
                bool p2p_ok = true;
                if (inv.fuse_direct_p2p_broadcast)
                {
                    p2p_ok = inv.dense_pub.hasDirectP2PMailbox();
                    auto *const root_mb = inv.dense_pub.direct_p2p_root_mailbox;
                    if (p2p_ok)
                    {
#pragma unroll 1
                        for (std::uint32_t p = 0u; p < inv.dense_pub.peer_count; ++p)
                        {
                            auto *const peer = &inv.dense_pub.peers[p];
                            sh.p2p_dst[p] = 0u;
                            sh.p2p_target[p] = 0u;
                            const std::uint64_t target = root_mb[p].done_shadow + 1u;
                            std::uint64_t ready =
                                moe_node_local_route_device::loadSystemAcquire64(&root_mb[p].ready_epoch);
                            std::uint32_t spins = 0u;
                            while (ready < target)
                            {
                                __nanosleep(32u);
                                ready = moe_node_local_route_device::loadSystemAcquire64(
                                    &root_mb[p].ready_epoch);
                                if (ready == kMoENodeLocalRouteExchangeAbortEpoch)
                                {
                                    p2p_ok = false;
                                    break;
                                }
                                if ((++spins & 255u) == 0u)
                                {
                                    if (loadAcquireSysU32(&peer->state) !=
                                            raw(MoENodeLocalDensePublicationState::Ready) ||
                                        loadAcquireSysU32(&inv.dense_pub.control->state) !=
                                            raw(MoENodeLocalDensePublicationState::Ready))
                                    {
                                        p2p_ok = false;
                                        break;
                                    }
                                }
                            }
                            if (!p2p_ok || ready == kMoENodeLocalRouteExchangeAbortEpoch)
                            {
                                p2p_ok = false;
                                break;
                            }
                            const std::uint64_t dst_va =
                                moe_node_local_route_device::loadSystemAcquire64(&root_mb[p].dst_ptr);
                            const std::uint64_t dst_cap =
                                moe_node_local_route_device::loadSystemAcquire64(&root_mb[p].element_capacity);
                            if (dst_va == 0u || (dst_va & 15u) != 0u || dst_cap < static_cast<std::uint64_t>(d_model_u))
                            {
                                p2p_ok = false;
                                break;
                            }
                            sh.p2p_dst[p] = dst_va;
                            sh.p2p_target[p] = target;
                        }
                    }
                    if (!p2p_ok)
                    {
                        if (inv.dense_pub.control)
                        {
                            storeReleaseSysU32(
                                &inv.dense_pub.control->state,
                                raw(MoENodeLocalDensePublicationState::Aborted));
                        }
                    }
                }
                sh.p2p_ok = (inv.fuse_direct_p2p_broadcast && p2p_ok) ? 1u : 0u;
            }
            else if (tid == 32u)
            {
                sh.tk0_valid = 0u;
                sh.tk0_fixed_point = 0u;
                sh.tk0_live_entries = 0u;
#pragma unroll 1
                for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
                {
                    const auto &tk = inv.canonical_tickets[t];
                    const std::uint64_t consumed = loadSystemAcquire64(&tk.control->consumed_sequence);
                    std::uint64_t published = loadSystemAcquire64(&tk.control->published_sequence);
                    while (!(published > consumed && published - consumed == 1u))
                    {
                        __nanosleep(32u);
                        published = loadSystemAcquire64(&tk.control->published_sequence);
                    }
                    const auto *ctrl = tk.control;
                    const auto pub_status = static_cast<MoEOverlayCanonicalRouteTicketStatus>(
                        loadPeerPublished(&ctrl->publication_status));
                    const bool success_payload = moeOverlayCanonicalRouteTicketStatusSucceeded(pub_status);
                    const bool abort_payload =
                        (pub_status == MoEOverlayCanonicalRouteTicketStatus::Aborted);
                    const std::uint32_t magic = loadPeerPublished(&ctrl->magic);
                    const std::uint32_t abi_version = loadPeerPublished(&ctrl->abi_version);
                    const std::uint64_t wg = loadPeerPublished(&ctrl->workspace_generation);
                    const std::int32_t layer_idx = loadPeerPublished(&ctrl->layer_idx);
                    const std::int32_t cap = loadPeerPublished(&ctrl->route_capacity);
                    const std::int32_t dm = loadPeerPublished(&ctrl->d_model);
                    const std::uint64_t ep = loadPeerPublished(&ctrl->residency_epoch);
                    const std::uint64_t live = loadPeerPublished(&ctrl->live_entry_count);
                    const bool header_ok =
                        (magic == MoEOverlayCanonicalRouteTicketControl::kMagic) &&
                        (abi_version == MoEOverlayCanonicalRouteTicketControl::kABIVersion) &&
                        (wg != 0u) && (layer_idx >= 0) &&
                        (cap == static_cast<std::int32_t>(tk.route_capacity)) &&
                        (dm == tk.d_model) &&
                        (tk.metadataOnly() ? (live == 0u) : (live <= tk.route_capacity)) &&
                        (!success_payload || ep != 0u) &&
                        (!abort_payload || (ep == 0u && live == 0u)) &&
                        (success_payload || abort_payload);
                    sh.tk_ack_seq[t] = header_ok ? published : 0u;
                    if (t == direct_tk_idx && header_ok && success_payload)
                    {
                        sh.tk0_valid = 1u;
                        sh.tk0_fixed_point =
                            (pub_status == MoEOverlayCanonicalRouteTicketStatus::SuccessFixedPoint32Adaptive16)
                                ? 1u
                                : 0u;
                        sh.tk0_live_entries = static_cast<std::uint32_t>(live);
                    }
                }
            }
            else if (tid == 64u)
            {
                sh.rem0_live_entries = 0u;
                if (inv.return_lane_count == 1u && inv.return_lanes != nullptr &&
                    inv.return_lanes[0].wait.valid())
                {
                    waitSystemAcquire64(inv.return_lanes[0].wait);
                }
            }
            __syncthreads();
            if (tid == 0u)
            {
                std::uint32_t status = sh.peer_status;
                if (inv.fuse_direct_p2p_broadcast && sh.p2p_ok == 0u)
                    status = raw(MoENodeLocalRouteExchangeCode::PeerAborted);
                sh.peer_status = status;
                if (rc.validation_status != nullptr)
                    *rc.validation_status = static_cast<std::int32_t>(status);
            }
            __syncthreads();

            // Step 2b: Validate optional remote contributor lane 0 (e.g. Rank 1 CPU:1).
            // Fast empty-contributor path (`live_entries == 0`) finishes in <0.5us.
            if (inv.return_lane_count == 1u && inv.return_lanes != nullptr)
            {
                const auto &pkt = inv.return_lanes[0].packet;
                validateReturnBlock(pkt, sh.u.validate_ret);
                __syncthreads();
                if (tid == 0u)
                {
                    const bool valid = returnGrantPublished(pkt);
                    if (inv.lane_valid != nullptr)
                        inv.lane_valid[0] = valid ? 1 : 0;
                    sh.rem0_live_entries =
                        (valid && pkt.grant != nullptr &&
                         pkt.grant->live_entries <= pkt.returned.route_slot_capacity)
                            ? static_cast<std::uint32_t>(pkt.grant->live_entries)
                            : 0u;
                }
                __syncthreads();
                if (sh.rem0_live_entries > 0u)
                {
                    auto *dst_bank = const_cast<float *>(rc.root_canonical_route_contributions);
#pragma unroll 1
                    for (std::uint32_t e = 0u; e < sh.rem0_live_entries; ++e)
                    {
                        if (tid == 0u)
                            sh.rem0_orig_slot = loadPeerPublished(pkt.dispatch.original_route_slots + e);
                        __syncthreads();
                        const std::int32_t orig = sh.rem0_orig_slot;
                        if (orig >= 0 && static_cast<std::uint32_t>(orig) < top_k)
                        {
                            const std::size_t off = static_cast<std::size_t>(orig) * rc.d_model;
                            const auto *src4 = reinterpret_cast<const float4 *>(
                                pkt.returned.canonical_route_contributions_fp32 + off);
                            auto *dst4 = reinterpret_cast<float4 *>(dst_bank + off);
                            for (std::uint32_t vc = tid; vc < d4; vc += kRegion2Threads)
                                dst4[vc] = loadPeerPublishedFloat4(src4 + vc);
                        }
                        __syncthreads();
                    }
                }
            }

            if (active_rows > 0 && sh.tk0_valid != 0u && tid < sh.tk0_live_entries)
            {
                const std::int32_t orig = loadPeerPublished(tk0.original_route_slots + tid);
                const std::int32_t comp = loadPeerPublished(tk0.compact_route_slots + tid);
                if (orig >= 0 && static_cast<std::uint32_t>(orig) < top_k)
                    sh.tk_compact_for_orig[orig] = comp;
            }
            __syncthreads();

            // Step 3: 256-thread vectorized fold + 5-wide overlapped route loads + SharedGate + P2P push.
            const bool validation_ok =
                (sh.peer_status == raw(MoENodeLocalRouteExchangeCode::Success));
            const bool p2p_active = (sh.p2p_ok != 0u) && validation_ok;
            const std::uint32_t p2p_count = p2p_active ? inv.dense_pub.peer_count : 0u;
            const float gate = (active_rows > 0) ? inv.gate_factors_scratch[0] : 0.0f;
            const bool tk0_fp = (sh.tk0_fixed_point != 0u);
            const bool fast1_peer = (rc.peer_count == 1u);
            const float qnan = __int_as_float(0x7fc00000);

#pragma unroll 1
            for (std::uint32_t vc = tid; vc < d4; vc += kRegion2Threads)
            {
                if (active_rows == 0)
                {
                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (rc.dense_output != nullptr)
                        reinterpret_cast<float4 *>(rc.dense_output)[vc] = z4;
                    reinterpret_cast<float4 *>(inv.shared_output)[vc] = z4;
                    reinterpret_cast<float4 *>(inv.combined_output)[vc] = z4;
                    continue;
                }

                float4 pr0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 ps0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float *psh0 = nullptr;
                const bool is_first_vc = (vc == tid);
                const float4 root_s = prefold_local
                    ? (is_first_vc ? pref_s0 : pref_s1)
                    : reinterpret_cast<const float4 *>(inv.shared_output)[vc];
                if (validation_ok && fast1_peer)
                {
                    const auto &peer0 = rc.peers[0];
                    const float *rp0 = peer0.mapped_route_payload ? peer0.mapped_route_payload : peer0.route_payload;
                    pr0 = (peer0.mapped_route_payload != nullptr)
                              ? loadPeerPublishedFloat4(reinterpret_cast<const float4 *>(rp0) + vc)
                              : reinterpret_cast<const float4 *>(rp0)[vc];
                    psh0 = peer0.mapped_shared_payload ? peer0.mapped_shared_payload : peer0.shared_payload;
                    if (psh0 != nullptr)
                        ps0 = loadPeerPublishedFloat4(reinterpret_cast<const float4 *>(psh0) + vc);
                }

                float4 r4 = make_float4(qnan, qnan, qnan, qnan);
                if (validation_ok)
                {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    if (prefold_local)
                    {
                        const float4 pr = is_first_vc ? pref_r0 : pref_r1;
                        s0 = pr.x;
                        s1 = pr.y;
                        s2 = pr.z;
                        s3 = pr.w;
                    }
                    else
                    {
                    // 5-wide overlapped route loads (2 flights for QFN top_k=10) reducing in exact
                    // ascending 0..top_k-1 FP32 order for 0-ULP identity with general kernel.
                    for (std::uint32_t r0 = 0u; r0 < top_k; r0 += 5u)
                    {
                        float4 bv[5];
                        std::uint8_t bk[5];
                        float bw[5];
#pragma unroll
                        for (std::uint32_t j = 0u; j < 5u; ++j)
                        {
                            const std::uint32_t route = r0 + j;
                            if (route < top_k)
                            {
                                const std::uint8_t kind = sh.route_kind[route];
                                bk[j] = kind;
                                bw[j] = sh.route_weight[route];
                                if (kind == 1u)
                                {
                                    const std::size_t slot_base =
                                        static_cast<std::size_t>(route) * rc.d_model;
                                    bv[j] = reinterpret_cast<const float4 *>(
                                        rc.root_canonical_route_contributions + slot_base)[vc];
                                }
                                else if (kind == 2u)
                                {
                                    float4 cv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    const std::int32_t comp = sh.tk_compact_for_orig[route];
                                    if (tk0_fp)
                                    {
                                        if (comp >= 0 && comp != kMoEOverlayCanonicalTicketZeroSlot)
                                        {
                                            const bool is_wide =
                                                (comp & kMoEOverlayCanonicalTicketCompactWideFlag) != 0;
                                            const std::size_t src_row = static_cast<std::size_t>(
                                                comp & kMoEOverlayCanonicalTicketCompactSlotMask);
                                            if (src_row < tk0.route_capacity)
                                            {
                                                const float *src_base =
                                                    tk0.compact_preweighted_contributions_fp32 +
                                                    src_row * rc.d_model;
                                                constexpr float kInv = kMoEPrefillFixedPointInvScale;
                                                if (!is_wide)
                                                {
                                                    const auto *src16 =
                                                        reinterpret_cast<const std::int16_t *>(src_base) + (vc << 2u);
                                                    const uint2 pk = __ldcv(reinterpret_cast<const uint2 *>(src16));
                                                    cv = make_float4(
                                                        static_cast<float>(static_cast<std::int16_t>(pk.x & 0xffffu)) * kInv,
                                                        static_cast<float>(static_cast<std::int16_t>(pk.x >> 16u)) * kInv,
                                                        static_cast<float>(static_cast<std::int16_t>(pk.y & 0xffffu)) * kInv,
                                                        static_cast<float>(static_cast<std::int16_t>(pk.y >> 16u)) * kInv);
                                                }
                                                else
                                                {
                                                    const float4 raw = loadPeerPublishedFloat4(
                                                        reinterpret_cast<const float4 *>(src_base) + vc);
                                                    int4 vi{};
                                                    __builtin_memcpy(&vi, &raw, sizeof(vi));
                                                    cv = make_float4(
                                                        static_cast<float>(vi.x) * kInv,
                                                        static_cast<float>(vi.y) * kInv,
                                                        static_cast<float>(vi.z) * kInv,
                                                        static_cast<float>(vi.w) * kInv);
                                                }
                                            }
                                        }
                                    }
                                    else if (comp >= 0 && static_cast<std::size_t>(comp) < tk0.route_capacity)
                                    {
                                        const float *src_base =
                                            tk0.compact_preweighted_contributions_fp32 +
                                            static_cast<std::size_t>(comp) * rc.d_model;
                                        cv = loadPeerPublishedFloat4(
                                            reinterpret_cast<const float4 *>(src_base) + vc);
                                    }
                                    else if (sh.rem0_live_entries > 0u)
                                    {
                                        const std::size_t slot_base =
                                            static_cast<std::size_t>(route) * rc.d_model;
                                        cv = reinterpret_cast<const float4 *>(
                                            rc.root_canonical_route_contributions + slot_base)[vc];
                                    }
                                    bv[j] = cv;
                                }
                            }
                            else
                            {
                                bk[j] = 0u;
                            }
                        }
#pragma unroll
                        for (std::uint32_t j = 0u; j < 5u; ++j)
                        {
                            const std::uint8_t kind = bk[j];
                            if (kind == 1u)
                            {
                                const float w = bw[j];
                                s0 = device_fp32_contract::add(s0, device_fp32_contract::multiply(bv[j].x, w));
                                s1 = device_fp32_contract::add(s1, device_fp32_contract::multiply(bv[j].y, w));
                                s2 = device_fp32_contract::add(s2, device_fp32_contract::multiply(bv[j].z, w));
                                s3 = device_fp32_contract::add(s3, device_fp32_contract::multiply(bv[j].w, w));
                            }
                            else if (kind == 2u)
                            {
                                s0 = device_fp32_contract::add(s0, bv[j].x);
                                s1 = device_fp32_contract::add(s1, bv[j].y);
                                s2 = device_fp32_contract::add(s2, bv[j].z);
                                s3 = device_fp32_contract::add(s3, bv[j].w);
                            }
                        }
                    }
                    }

                    if (fast1_peer)
                    {
                        s0 = device_fp32_contract::add(s0, pr0.x);
                        s1 = device_fp32_contract::add(s1, pr0.y);
                        s2 = device_fp32_contract::add(s2, pr0.z);
                        s3 = device_fp32_contract::add(s3, pr0.w);
                    }
                    else
                    {
#pragma unroll 1
                        for (std::uint32_t p = 0u; p < rc.peer_count; ++p)
                        {
                            const auto &peer = rc.peers[p];
                            const float *rp = peer.mapped_route_payload ? peer.mapped_route_payload : peer.route_payload;
                            const float4 pv = (peer.mapped_route_payload != nullptr)
                                                  ? loadPeerPublishedFloat4(reinterpret_cast<const float4 *>(rp) + vc)
                                                  : reinterpret_cast<const float4 *>(rp)[vc];
                            s0 = device_fp32_contract::add(s0, pv.x);
                            s1 = device_fp32_contract::add(s1, pv.y);
                            s2 = device_fp32_contract::add(s2, pv.z);
                            s3 = device_fp32_contract::add(s3, pv.w);
                        }
                    }
                    r4 = make_float4(s0, s1, s2, s3);
                }

                if (rc.dense_output != nullptr)
                    reinterpret_cast<float4 *>(rc.dense_output)[vc] = r4;

                float4 s4 = root_s;
                if (fast1_peer)
                {
                    if (psh0 != nullptr)
                    {
                        const float4 a = (rc.root_participant < rc.peers[0].producer_participant) ? s4 : ps0;
                        const float4 b = (rc.root_participant < rc.peers[0].producer_participant) ? ps0 : s4;
                        s4 = make_float4(
                            device_fp32_contract::add(a.x, b.x),
                            device_fp32_contract::add(a.y, b.y),
                            device_fp32_contract::add(a.z, b.z),
                            device_fp32_contract::add(a.w, b.w));
                    }
                }
                else
                {
                    bool added_root = false;
                    bool added_any = false;
                    float4 acc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                    for (std::uint32_t p = 0u; p < rc.peer_count; ++p)
                    {
                        const auto &peer = rc.peers[p];
                        if (!added_root && rc.root_participant < peer.producer_participant)
                        {
                            acc4 = added_any
                                ? make_float4(
                                      device_fp32_contract::add(acc4.x, s4.x),
                                      device_fp32_contract::add(acc4.y, s4.y),
                                      device_fp32_contract::add(acc4.z, s4.z),
                                      device_fp32_contract::add(acc4.w, s4.w))
                                : s4;
                            added_root = true;
                            added_any = true;
                        }
                        const float *psh = peer.mapped_shared_payload
                            ? peer.mapped_shared_payload
                            : peer.shared_payload;
                        if (psh != nullptr)
                        {
                            const float4 p4 = loadPeerPublishedFloat4(
                                reinterpret_cast<const float4 *>(psh) + vc);
                            acc4 = added_any
                                ? make_float4(
                                      device_fp32_contract::add(acc4.x, p4.x),
                                      device_fp32_contract::add(acc4.y, p4.y),
                                      device_fp32_contract::add(acc4.z, p4.z),
                                      device_fp32_contract::add(acc4.w, p4.w))
                                : p4;
                            added_any = true;
                        }
                    }
                    if (!added_root)
                    {
                        acc4 = added_any
                            ? make_float4(
                                  device_fp32_contract::add(acc4.x, s4.x),
                                  device_fp32_contract::add(acc4.y, s4.y),
                                  device_fp32_contract::add(acc4.z, s4.z),
                                  device_fp32_contract::add(acc4.w, s4.w))
                            : s4;
                    }
                    s4 = acc4;
                }

                const float4 g4 = make_float4(
                    device_fp32_contract::multiply(gate, s4.x),
                    device_fp32_contract::multiply(gate, s4.y),
                    device_fp32_contract::multiply(gate, s4.z),
                    device_fp32_contract::multiply(gate, s4.w));
                reinterpret_cast<float4 *>(inv.shared_output)[vc] = g4;
                const float4 c4 = make_float4(
                    device_fp32_contract::add(r4.x, g4.x),
                    device_fp32_contract::add(r4.y, g4.y),
                    device_fp32_contract::add(r4.z, g4.z),
                    device_fp32_contract::add(r4.w, g4.w));
                publishCombinedFloat4(
                    inv.combined_output,
                    vc,
                    c4,
                    p2p_active,
                    inv.direct_p2p_broadcast_fp16,
                    nullptr,
                    sh.p2p_dst,
                    p2p_count,
                    d_model_u);
            }

            // Step 4: Single lane-0 system fence + parallel Warp-0 wake/ack (ZERO PCIe re-reads!).
            __syncthreads();
            if (tid == 0u)
                __threadfence_system();
            __syncthreads();

            if (inv.fuse_direct_p2p_broadcast && inv.dense_pub.hasDirectP2PMailbox() &&
                tid < inv.dense_pub.peer_count)
            {
                auto *const root_mb = inv.dense_pub.direct_p2p_root_mailbox;
                auto *const peer_mb = inv.dense_pub.direct_p2p_peer_mailboxes[tid];
                const std::uint64_t target = sh.p2p_target[tid];
                if (p2p_active && target != 0u && target != kMoENodeLocalRouteExchangeAbortEpoch)
                {
                    root_mb[tid].done_shadow = target;
                    moe_node_local_route_device::storeSystemRelease64(&peer_mb->done_epoch, target);
                }
                else
                {
                    if (peer_mb != nullptr)
                    {
                        moe_node_local_route_device::storeSystemRelease64(
                            &peer_mb->done_epoch, kMoENodeLocalRouteExchangeAbortEpoch);
                    }
                    auto *const peer = &inv.dense_pub.peers[tid];
                    storeReleaseSysU32(&peer->state, raw(MoENodeLocalDensePublicationState::Aborted));
                    storeReleaseSysU32(
                        &inv.dense_pub.control->state, raw(MoENodeLocalDensePublicationState::Aborted));
                }
            }
            else if (tid >= 8u && tid < 8u + rc.peer_count)
            {
                const std::uint32_t p = tid - 8u;
                const auto &lane = rc.peers[p];
                if (validation_ok)
                {
                    moe_node_local_route_device::storeSystemRelease64(
                        &lane.control->consumed_epoch, sh.peer_expected[p]);
                }
                else
                {
                    const auto status = static_cast<MoENodeLocalRouteExchangeCode>(sh.peer_status);
                    moe_node_local_route_device::abortLane(
                        lane,
                        status,
                        moe_node_local_route_device::loadSystemAcquire64(&lane.control->produced_epoch));
                }
            }
            else if (tid >= 16u && tid < 16u + inv.canonical_ticket_count)
            {
                const std::uint32_t t = tid - 16u;
                const std::uint64_t ack_seq = sh.tk_ack_seq[t];
                if (ack_seq != 0u)
                {
                    storeSystemRelease64(
                        MoEOverlayActivationTimelinePublishDeviceBinding{
                            .signal = &inv.canonical_tickets[t].control->consumed_sequence,
                            .value = ack_seq,
                        });
                }
            }
            else if (tid == 24u && inv.retire_final_stage &&
                     inv.return_lane_count == 1u && inv.return_lanes != nullptr)
            {
                const auto &pkt = inv.return_lanes[0].packet;
                retireOriginalNativeInvocation(MoEOverlayOriginalNativeRetireLaunch{
                    .original_invocations = pkt.original_invocations,
                    .control = const_cast<MoEOverlayActivationEpochControl *>(pkt.control),
                    .grant = pkt.grant,
                    .endpoint = MoEOverlayActivationEndpoint::Continuation,
                    .physical_rows = pkt.physical_rows,
                    .stage_ordinal = pkt.stage_ordinal,
                    .retained_stage_count = pkt.retained_stage_count,
                });
            }
        }

        /**
         * @brief Shared implementation for single-CTA non-cooperative and multi-CTA cooperative
         *        peer receivers of overlapped direct-P2P `combined_output` broadcast.
         *
         * Thread 0 of CTA 0 publishes `combined_output` VRAM VA & capacity directly into root's
         * VRAM mailbox via P2P and releases `ready_epoch`, then polls its own local-VRAM
         * `done_epoch` with zero host-RAM reads on the normal path (polling host abort state
         * only every 256 spins). After wake, all participating threads unpack RN FP16 values
         * in-place from `[cap_elems .. cap_elems + active_elems)` into `[0 .. active_elems)`
         * (or skip unpack for lossless FP32) and locally zero any inactive tail rows.
         */
        template <bool kMultiCta, typename Inv>
        __device__ __forceinline__ void peerReceiveCombinedBody(
            const Inv &inv) noexcept
        {
            const std::uint32_t cta_id = kMultiCta ? blockIdx.x : 0u;
            const std::uint32_t tid = threadIdx.x;
            const std::size_t cap_elems =
                static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(inv.d_model);

            auto syncAll = [&]() {
                if constexpr (kMultiCta)
                    cooperative_groups::this_grid().sync();
                else
                    __syncthreads();
            };

            __shared__ std::int32_t sh_ok;
            if (cta_id == 0u && tid == 0u)
            {
                auto *const peer_mb = inv.dense_pub.direct_p2p_peer_mailbox;
                auto *const root_slot = inv.dense_pub.direct_p2p_root_mailbox;
                auto *const peer = inv.dense_pub.local_peer;
                auto *const ctrl = inv.dense_pub.control;
                bool ok = inv.dense_pub.hasDirectP2PMailbox();
                if (ok)
                {
                    const std::uint64_t next_ep = peer_mb->local_ready_epoch + 1u;
                    peer_mb->local_ready_epoch = next_ep;
                    storeRelaxedSysU64(
                        &root_slot->dst_ptr,
                        static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(inv.combined_output)));
                    storeRelaxedSysU64(
                        &root_slot->element_capacity,
                        static_cast<std::uint64_t>(cap_elems));
                    moe_node_local_route_device::storeSystemRelease64(
                        &root_slot->ready_epoch, next_ep);

                    std::uint32_t spins = 0u;
                    std::uint64_t done =
                        moe_node_local_route_device::loadSystemAcquire64(&peer_mb->done_epoch);
                    while (done < next_ep)
                    {
                        __nanosleep(32u);
                        done = moe_node_local_route_device::loadSystemAcquire64(
                            &peer_mb->done_epoch);
                        if ((++spins & 255u) == 0u)
                        {
                            if (loadAcquireSysU32(&peer->state) !=
                                    raw(MoENodeLocalDensePublicationState::Ready) ||
                                loadAcquireSysU32(&ctrl->state) !=
                                    raw(MoENodeLocalDensePublicationState::Ready))
                            {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if (done == kMoENodeLocalRouteExchangeAbortEpoch)
                        ok = false;
                }
                if (!ok)
                {
                    if (root_slot != nullptr)
                    {
                        moe_node_local_route_device::storeSystemRelease64(
                            &root_slot->ready_epoch, kMoENodeLocalRouteExchangeAbortEpoch);
                    }
                    if (peer != nullptr)
                    {
                        storeReleaseSysU32(
                            &peer->state,
                            raw(MoENodeLocalDensePublicationState::Aborted));
                    }
                }
                sh_ok = ok ? 1 : 0;
                if constexpr (kMultiCta)
                {
                    if (peer_mb != nullptr)
                        peer_mb->status_scratch = ok ? 1 : 0;
                }
            }

            if constexpr (kMultiCta)
            {
                syncAll();
                if (tid == 0u)
                {
                    sh_ok = (inv.dense_pub.direct_p2p_peer_mailbox != nullptr)
                                ? inv.dense_pub.direct_p2p_peer_mailbox->status_scratch
                                : 0;
                }
                __syncthreads();
            }
            else
            {
                __syncthreads();
            }

            if (sh_ok == 0)
            {
                return;
            }

            const int active_rows = [&]() -> int {
                int r = inv.live_rows ? *inv.live_rows : inv.row_capacity;
                if (r < 0) r = 0;
                if (r > inv.row_capacity) r = inv.row_capacity;
                return r;
            }();
            const std::size_t active_elems =
                static_cast<std::size_t>(active_rows) * static_cast<std::size_t>(inv.d_model);
            float *const f_base = inv.combined_output;
            const std::size_t gtid =
                static_cast<std::size_t>(cta_id) * static_cast<std::size_t>(blockDim.x) + tid;
            const std::size_t gstride =
                (kMultiCta ? static_cast<std::size_t>(gridDim.x) : std::size_t{1u}) *
                static_cast<std::size_t>(blockDim.x);
            const bool vec4_ok =
                ((cap_elems & 3u) == 0u) && ((active_elems & 3u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(f_base) & 15u) == 0u);

            if (inv.use_fp16 && active_elems > 0u)
            {
                const auto *const h_base = reinterpret_cast<const __half *>(f_base) + cap_elems;
                auto unpackRange = [&](std::size_t start_e, std::size_t end_e) {
                    if (vec4_ok)
                    {
                        const std::size_t v_start = start_e >> 2u;
                        const std::size_t v_end = end_e >> 2u;
                        const auto *h4 = reinterpret_cast<const uint2 *>(h_base);
                        auto *f4 = reinterpret_cast<float4 *>(f_base);
#pragma unroll 1
                        for (std::size_t v = v_start + gtid; v < v_end; v += gstride)
                        {
                            const uint2 pk = __ldcg(h4 + v);
                            __half2 h0{}, h1{};
                            __builtin_memcpy(&h0, &pk.x, sizeof(h0));
                            __builtin_memcpy(&h1, &pk.y, sizeof(h1));
                            const float2 a = __half22float2(h0);
                            const float2 b = __half22float2(h1);
                            f4[v] = make_float4(a.x, a.y, b.x, b.y);
                        }
                    }
                    else
                    {
                        const auto *h_u16 = reinterpret_cast<const unsigned short *>(h_base);
#pragma unroll 1
                        for (std::size_t idx = start_e + gtid; idx < end_e; idx += gstride)
                        {
                            const unsigned short raw_h = __ldcg(h_u16 + idx);
                            __half hv{};
                            __builtin_memcpy(&hv, &raw_h, sizeof(hv));
                            f_base[idx] = __half2float(hv);
                        }
                    }
                };

                if ((active_elems << 1u) <= cap_elems)
                {
                    unpackRange(0u, active_elems);
                    if (active_elems < cap_elems)
                        syncAll();
                }
                else
                {
                    std::size_t done = 0u;
                    const std::size_t reg_cap = gstride * 16u;
#pragma unroll 1
                    while (active_elems - done > reg_cap)
                    {
                        std::size_t chunk = (cap_elems - done) >> 1u;
                        if (chunk > active_elems - done)
                            chunk = active_elems - done;
                        if (vec4_ok && chunk >= 4u)
                            chunk &= ~std::size_t{3u};
                        if (chunk == 0u)
                            chunk = 1u;
                        unpackRange(done, done + chunk);
                        syncAll();
                        done += chunk;
                    }

                    if (vec4_ok)
                    {
                        const std::size_t v_done = done >> 2u;
                        const std::size_t v_end = active_elems >> 2u;
                        const auto *h4 = reinterpret_cast<const uint2 *>(h_base);
                        auto *f4 = reinterpret_cast<float4 *>(f_base);
                        uint2 reg_u2[4];
#pragma unroll
                        for (std::size_t k = 0u; k < 4u; ++k)
                        {
                            const std::size_t v = v_done + k * gstride + gtid;
                            reg_u2[k] = (v < v_end) ? __ldcg(h4 + v) : make_uint2(0u, 0u);
                        }
                        syncAll();
#pragma unroll
                        for (std::size_t k = 0u; k < 4u; ++k)
                        {
                            const std::size_t v = v_done + k * gstride + gtid;
                            if (v < v_end)
                            {
                                __half2 h0{}, h1{};
                                __builtin_memcpy(&h0, &reg_u2[k].x, sizeof(h0));
                                __builtin_memcpy(&h1, &reg_u2[k].y, sizeof(h1));
                                const float2 a = __half22float2(h0);
                                const float2 b = __half22float2(h1);
                                f4[v] = make_float4(a.x, a.y, b.x, b.y);
                            }
                        }
                    }
                    else
                    {
                        unsigned short reg_u16[16];
                        const auto *h_u16 = reinterpret_cast<const unsigned short *>(h_base);
#pragma unroll
                        for (std::size_t k = 0u; k < 16u; ++k)
                        {
                            const std::size_t idx = done + k * gstride + gtid;
                            reg_u16[k] = (idx < active_elems) ? __ldcg(h_u16 + idx) : 0u;
                        }
                        syncAll();
#pragma unroll
                        for (std::size_t k = 0u; k < 16u; ++k)
                        {
                            const std::size_t idx = done + k * gstride + gtid;
                            if (idx < active_elems)
                            {
                                __half hv{};
                                __builtin_memcpy(&hv, &reg_u16[k], sizeof(hv));
                                f_base[idx] = __half2float(hv);
                            }
                        }
                    }
                }
            }

            if (active_elems < cap_elems)
            {
                if (vec4_ok)
                {
                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    auto *f4 = reinterpret_cast<float4 *>(f_base);
                    const std::size_t v_start = active_elems >> 2u;
                    const std::size_t v_end = cap_elems >> 2u;
#pragma unroll 1
                    for (std::size_t v = v_start + gtid; v < v_end; v += gstride)
                        f4[v] = z4;
                }
                else
                {
#pragma unroll 1
                    for (std::size_t idx = active_elems + gtid; idx < cap_elems; idx += gstride)
                        f_base[idx] = 0.0f;
                }
            }
        }

        struct PeerReceiveOnlyArgs
        {
            int row_capacity = 0;
            int d_model = 0;
            const int *live_rows = nullptr;
            float *combined_output = nullptr;
            bool use_fp16 = false;
            MoENodeLocalDensePublicationDeviceBinding dense_pub{};
        };

        __global__ __launch_bounds__(512, 1) void cudaMappedOverlayPeerReceiveCombinedSingleCtaKernel(
            PeerReceiveOnlyArgs inv)
        {
            peerReceiveCombinedBody<false>(inv);
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
        __global__ __launch_bounds__(kRegion2Threads, 4) void cudaMappedOverlayPeerReceiveCombinedKernel(
#else
        __global__ __launch_bounds__(kRegion2Threads, 2) void cudaMappedOverlayPeerReceiveCombinedKernel(
#endif
            PeerReceiveOnlyArgs inv)
        {
            peerReceiveCombinedBody<true>(inv);
        }

        __global__ __launch_bounds__(kRegion2Threads, 2) void cudaMappedOverlayPeerPublishKernel(
            MappedOverlayPeerPublishInvocation inv)
        {
            const auto grid = cooperative_groups::this_grid();
            mapped_overlay::Region1OverlayBinding ov{};
            ov.routing_weights = inv.cohort_route_weights;
            ov.peer_route_publish = &inv.publish;
            ov.peer_shared_output = inv.peer_shared_output;
            ov.live_rows_device = inv.live_rows;
            ov.epoch_slot = inv.epoch_slot;
            ov.row_capacity = inv.row_capacity;
            ov.top_k = inv.top_k;
            ov.hidden = inv.d_model;
            ov.prefolded_cohort_rows = inv.prefolded_cohort_rows ? 1u : 0u;
            mapped_overlay::phasePeerRouteBeginEarly(&ov);
            grid.sync();
            mapped_overlay::phasePeerRoutePublishPayload(&ov);
            grid.sync();
            mapped_overlay::phasePeerRoutePublishFinish(&ov);
        }

        __global__ __launch_bounds__(kRegion2Threads, 2) void cudaMappedOverlayPeerPublishAndReceiveKernel(
            MappedOverlayPeerReceiveCombinedInvocation inv)
        {
            const auto grid = cooperative_groups::this_grid();
            {
                mapped_overlay::Region1OverlayBinding ov{};
                ov.routing_weights = inv.peer_publish.cohort_route_weights;
                ov.peer_route_publish = &inv.peer_publish.publish;
                ov.peer_shared_output = inv.peer_publish.peer_shared_output;
                ov.live_rows_device = inv.peer_publish.live_rows;
                ov.epoch_slot = inv.peer_publish.epoch_slot;
                ov.row_capacity = inv.peer_publish.row_capacity;
                ov.top_k = inv.peer_publish.top_k;
                ov.hidden = inv.peer_publish.d_model;
                ov.prefolded_cohort_rows = inv.peer_publish.prefolded_cohort_rows ? 1u : 0u;
                ov.prefill_peer_fp16 = (inv.row_capacity > 16 && inv.use_fp16) ? 1u : 0u;
                mapped_overlay::phasePeerRouteBeginEarly(&ov);
                grid.sync();
                mapped_overlay::phasePeerRoutePublishPayload(&ov);
                grid.sync();
                mapped_overlay::phasePeerRoutePublishFinish(&ov);
            }
            peerReceiveCombinedBody<true>(inv);
        }

        struct DeviceCoopGeometry
        {
            bool ready = false;
            std::uint32_t max_coop_ctas = 0u;
            std::uint32_t max_peer_recv_coop_ctas = 0u;
            std::uint32_t max_peer_pub_coop_ctas = 0u;
            std::uint32_t max_peer_pub_recv_coop_ctas = 0u;
        };

        std::mutex g_coop_geom_mutex;
        std::array<DeviceCoopGeometry, 64> g_coop_geom{};

        std::uint32_t queryMaxCoopCtas(
            int ordinal, bool peer_recv = false, bool peer_pub = false, bool peer_pub_recv = false)
        {
            if (ordinal < 0 || ordinal >= static_cast<int>(g_coop_geom.size()))
                return 0u;
            std::lock_guard<std::mutex> lock(g_coop_geom_mutex);
            if (g_coop_geom[ordinal].ready)
            {
                if (peer_pub_recv) return g_coop_geom[ordinal].max_peer_pub_recv_coop_ctas;
                if (peer_pub) return g_coop_geom[ordinal].max_peer_pub_coop_ctas;
                return peer_recv ? g_coop_geom[ordinal].max_peer_recv_coop_ctas
                                 : g_coop_geom[ordinal].max_coop_ctas;
            }
            if (cudaSetDevice(ordinal) != cudaSuccess)
                return 0u;
            int sm_count = 0;
            try
            {
                sm_count = llaminar2::cudaHardwareMetadata().at(ordinal).sm_count;
            }
            catch (...)
            {
                return 0u;
            }
            int max_blocks_per_sm = 0;
            int max_peer_blocks_per_sm = 0;
            int max_peer_pub_blocks_per_sm = 0;
            int max_peer_pub_recv_blocks_per_sm = 0;
            if (sm_count <= 0)
                return 0u;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_blocks_per_sm,
                    cudaMappedOverlayReturnFoldGateKernel,
                    static_cast<int>(kRegion2Threads),
                    0u) != cudaSuccess ||
                max_blocks_per_sm <= 0)
                return 0u;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_peer_blocks_per_sm,
                    cudaMappedOverlayPeerReceiveCombinedKernel,
                    static_cast<int>(kRegion2Threads),
                    0u) != cudaSuccess ||
                max_peer_blocks_per_sm <= 0)
                return 0u;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_peer_pub_blocks_per_sm,
                    cudaMappedOverlayPeerPublishKernel,
                    static_cast<int>(kRegion2Threads),
                    0u) != cudaSuccess ||
                max_peer_pub_blocks_per_sm <= 0)
                return 0u;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_peer_pub_recv_blocks_per_sm,
                    cudaMappedOverlayPeerPublishAndReceiveKernel,
                    static_cast<int>(kRegion2Threads),
                    0u) != cudaSuccess ||
                max_peer_pub_recv_blocks_per_sm <= 0)
                return 0u;
            // Reserve 2 SMs for concurrent co-residency (Dynamic controller/telemetry streams & NCCL),
            // matching `NativeCoResidencyReservation::reserveProcessors(2u)` across all persistent
            // CUDA megakernels so full-SM cooperative launches cannot deadlock background streams.
            const int reserved_sms = (sm_count > 4) ? 2 : 0;
            const std::uint32_t usable_sms = static_cast<std::uint32_t>(sm_count - reserved_sms);
            g_coop_geom[ordinal].max_coop_ctas =
                usable_sms * static_cast<std::uint32_t>(max_blocks_per_sm);
            g_coop_geom[ordinal].max_peer_recv_coop_ctas =
                usable_sms * static_cast<std::uint32_t>(max_peer_blocks_per_sm);
            g_coop_geom[ordinal].max_peer_pub_coop_ctas =
                usable_sms * static_cast<std::uint32_t>(max_peer_pub_blocks_per_sm);
            g_coop_geom[ordinal].max_peer_pub_recv_coop_ctas =
                usable_sms * static_cast<std::uint32_t>(max_peer_pub_recv_blocks_per_sm);
            g_coop_geom[ordinal].ready = true;
            if (peer_pub_recv) return g_coop_geom[ordinal].max_peer_pub_recv_coop_ctas;
            if (peer_pub) return g_coop_geom[ordinal].max_peer_pub_coop_ctas;
            return peer_recv ? g_coop_geom[ordinal].max_peer_recv_coop_ctas
                             : g_coop_geom[ordinal].max_coop_ctas;
        }

        bool validStreamAndDevice(DeviceId device, void *stream) noexcept
        {
            if (!device.is_cuda() || !stream ||
                stream == cudaStreamLegacy || stream == cudaStreamPerThread)
                return false;
            return cudaSetDevice(device.gpu_ordinal()) == cudaSuccess;
        }

        bool validRouteConsumeAllowZeroPeers(const MoENodeLocalRouteConsumeLaunch &rc) noexcept
        {
            if (rc.peer_count > 0u)
                return rc.valid();
            if (!rc.root_canonical_route_contributions || !rc.dense_output ||
                !rc.validation_status ||
                rc.external_route_source == MoEExternalCanonicalRouteSource::Unspecified ||
                !validMoENodeLocalRouteOwnership(rc.ownership) ||
                rc.root_participant < 0 || rc.physical_rows == 0u ||
                rc.top_k == 0u || rc.d_model == 0u)
                return false;
            const std::uint64_t slots =
                static_cast<std::uint64_t>(rc.physical_rows) * static_cast<std::uint64_t>(rc.top_k);
            // NativeCollective (`peer_count == 0u`) folds directly from
            // `root_canonical_route_contributions` without consulting `domain_assignment`.
            return slots <= static_cast<std::uint64_t>(UINT32_MAX);
        }

        bool validInvocation(const MappedOverlayReturnFoldGateInvocation &inv) noexcept
        {
            if (inv.row_capacity <= 0 || inv.d_model <= 0)
                return false;
            if (inv.return_lane_count > 0u && (!inv.return_lanes || !inv.lane_valid))
                return false;
            if (inv.canonical_ticket_count > kMaxInlineCanonicalTickets)
                return false;
            for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
            {
                if (!inv.canonical_tickets[t].valid())
                    return false;
            }
            if (inv.cohort_slot_sums)
            {
                // Without a device count every captured row is live: one decode row, or one fixed verifier width.
                // Those launches have no control node to await a ticket, so their CPU ingress stays outside.
                const auto &rc = inv.route_consume;
                if (inv.canonical_ticket_count && (!inv.live_rows || inv.prefolded_cohort_rows)) return false;
                for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
                {
                    const auto &ticket = inv.canonical_tickets[t];
                    if (ticket.route_capacity != static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(inv.top_k) ||
                        ticket.d_model != inv.d_model || ticket.output_fixed_point_int32_bits ||
                        (!ticket.metadataOnly() && ticket.canonical_route_contributions_fp32 != inv.cohort_slot_sums))
                        return false;
                }
                return inv.has_route_fold && inv.top_k > 0 && !inv.has_shared_gate && !inv.fuse_peer_shared_reduce &&
                    !inv.fuse_direct_p2p_broadcast && !inv.slot_remote_tag &&
                    inv.return_lane_count < UINT32_MAX && rc.physical_rows == static_cast<unsigned>(inv.row_capacity) &&
                    rc.top_k == static_cast<unsigned>(inv.top_k) && rc.d_model == static_cast<unsigned>(inv.d_model) &&
                    rc.validCohortSum(inv.cohort_slot_sums);
            }
            if (inv.has_route_fold &&
                (inv.top_k <= 0 || !validRouteConsumeAllowZeroPeers(inv.route_consume)))
                return false;
            if (inv.has_shared_gate)
            {
                if (!inv.normalized_input || !inv.shared_gate_inp ||
                    !inv.shared_output || !inv.combined_output || !inv.gate_factors_scratch)
                    return false;
                if (!inv.has_route_fold && !inv.routed_residual)
                    return false;
            }
            if (inv.fuse_direct_p2p_broadcast)
            {
                if (!inv.has_shared_gate || !inv.dense_pub.hasDirectP2PMailbox() || !inv.dense_pub.isRoot())
                    return false;
                const std::uint64_t elems =
                    static_cast<std::uint64_t>(inv.row_capacity) * static_cast<std::uint64_t>(inv.d_model);
                if (elems > inv.dense_pub.element_capacity)
                    return false;
            }
            return inv.return_lane_count > 0u || inv.has_route_fold || inv.has_shared_gate;
        }

        bool validPeerReceiveInvocation(const MappedOverlayPeerReceiveCombinedInvocation &inv) noexcept
        {
            if (inv.row_capacity <= 0 || inv.d_model <= 0 || !inv.combined_output ||
                !inv.dense_pub.hasDirectP2PMailbox() || inv.dense_pub.isRoot())
                return false;
            if (inv.has_peer_publish &&
                (!inv.peer_publish.publish.valid() || !inv.peer_publish.epoch_slot ||
                 inv.peer_publish.row_capacity <= 0 || inv.peer_publish.top_k <= 0 ||
                 inv.peer_publish.d_model <= 0))
                return false;
            const std::uint64_t elems =
                static_cast<std::uint64_t>(inv.row_capacity) * static_cast<std::uint64_t>(inv.d_model);
            return elems <= inv.dense_pub.element_capacity;
        }
    } // namespace

    bool launchCUDAMappedOverlayStage0BeginAndAcquireBatch(
        DeviceId device,
        const MappedOverlayStage0Lane *d_lanes,
        std::uint32_t lane_count,
        void *stream)
    {
        if (lane_count == 0u || !d_lanes || !validStreamAndDevice(device, stream))
            return false;
        const auto cuda_stream = static_cast<cudaStream_t>(stream);
        beginAndAcquireOriginalOverlayBatchKernel<<<lane_count, kStage0Threads, 0u, cuda_stream>>>(
            d_lanes, lane_count);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchCUDAMappedOverlayBeginOriginalInvocationBatch(
        DeviceId device,
        const MoEOverlayOriginalNativeBeginLaunch *d_launches,
        std::uint32_t lane_count,
        void *stream)
    {
        if (lane_count == 0u || !d_launches || !validStreamAndDevice(device, stream))
            return false;
        const auto cuda_stream = static_cast<cudaStream_t>(stream);
        beginOriginalOverlayBatchKernel<<<lane_count, kStage0Threads, 0u, cuda_stream>>>(
            d_launches, lane_count);
        return cudaGetLastError() == cudaSuccess;
    }

    bool prepareCUDAMappedOverlayReturnFoldGate(
        DeviceId device,
        const MappedOverlayReturnFoldGateInvocation &inv,
        std::uint64_t /*workspace_generation*/)
    {
        if (!device.is_cuda() || !validInvocation(inv))
            return false;
        return queryMaxCoopCtas(device.gpu_ordinal()) > 0u;
    }

    bool launchCUDAMappedOverlayReturnFoldGate(
        DeviceId device,
        const MappedOverlayReturnFoldGateInvocation &inv,
        void *stream)
    {
        if (!validStreamAndDevice(device, stream) || !validInvocation(inv))
            return false;

        // Fast lean single-CTA non-cooperative path for M=1 ContinuationCohort decode:
        // eliminates cooperative launch overhead, grid.sync(), and 142KB L1I misses.
        // Covers BOTH 0-ticket (100% GPU-resident `--moe-residency-maintenance off`)
        // AND 1-payload-ticket (+ optional metadata-only ContributorCompletion) hybrids!
        if (inv.row_capacity == 1 &&
            inv.return_lane_count <= 1u &&
            inv.has_route_fold &&
            inv.route_consume.ownership == MoENodeLocalRouteOwnership::ContinuationCohort &&
            inv.prefolded_cohort_rows &&
            inv.route_consume.peer_count > 0u &&
            inv.route_consume.peer_count <= 4u &&
            inv.has_shared_gate &&
            inv.fuse_peer_shared_reduce &&
            inv.route_consume.top_k <= 32u &&
            ((inv.d_model & 3) == 0) &&
            (!inv.fuse_direct_p2p_broadcast || inv.dense_pub.peer_count <= 4u))
        {
            std::uint32_t direct_tk_idx = 0u;
            std::uint32_t payload_tk_count = 0u;
            for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
            {
                if (!inv.canonical_tickets[t].metadataOnly())
                {
                    direct_tk_idx = t;
                    ++payload_tk_count;
                }
            }
            const bool tk_ok =
                (inv.canonical_ticket_count == 0u) ||
                (payload_tk_count == 1u &&
                 inv.canonical_tickets[direct_tk_idx].output_fixed_point_int32_bits == 0u);
            if (tk_ok)
            {
                const auto cuda_stream = static_cast<cudaStream_t>(stream);
                cudaMappedOverlayReturnFoldGateM1CohortKernel<<<1u, kRegion2Threads, 0u, cuda_stream>>>(
                    inv, direct_tk_idx);
                return cudaGetLastError() == cudaSuccess;
            }
        }

        const std::uint32_t max_coop_ctas = queryMaxCoopCtas(device.gpu_ordinal());
        if (max_coop_ctas == 0u)
            return false;

        const std::uint32_t acquire_ctas =
            inv.return_lane_count +
            ((inv.has_route_fold || inv.fuse_direct_p2p_broadcast) ? 1u : 0u) +
            (inv.canonical_ticket_count > 0u ? 1u : 0u);
        const std::uint32_t overlap_gate_ctas =
            inv.has_shared_gate ? std::min<std::uint32_t>(static_cast<std::uint32_t>(inv.row_capacity), 4u) : 0u;
        const std::uint32_t tile_cols = ((inv.d_model & 3) == 0) ? (kRegion2Threads * 4u) : kRegion2Threads;
        const std::uint32_t tiles_per_row =
            (static_cast<std::uint32_t>(inv.d_model) + tile_cols - 1u) / tile_cols;
        const std::uint32_t work_ctas =
            static_cast<std::uint32_t>(inv.row_capacity) * tiles_per_row;
        const std::uint32_t ctas = std::min(
            max_coop_ctas,
            std::max({1u, acquire_ctas + overlap_gate_ctas, work_ctas}));

        MappedOverlayReturnFoldGateInvocation arg = inv;
        void *args[] = {&arg};
        // A fixed width has no selector: its mandatory ticket and peer CTAs share
        // the live fragment tiles. Even fully CPU-routed rows need those CTAs.
        const dim3 grid(inv.cohort_slot_sums ? std::min(max_coop_ctas, acquire_ctas) : ctas);
        const dim3 block(kRegion2Threads, 1u, 1u);
        const auto cuda_stream = static_cast<cudaStream_t>(stream);
        if (inv.cohort_slot_sums && inv.live_rows)
        {
#if CUDART_VERSION >= 13000
            cudaGraphDeviceNode_t handle{};
            unsigned resident = max_coop_ctas;
            void *control_args[]{&handle, &arg, &resident};
            cudaKernelNodeParams control{}, work{};
            control.func = reinterpret_cast<void *>(selectCohortReturn);
            control.gridDim = dim3(1);
            control.blockDim = dim3(kRegion2Threads);
            control.kernelParams = control_args;
            work.func = reinterpret_cast<void *>(cudaMappedOverlayReturnFoldGateKernel);
            work.gridDim = dim3(1);
            work.blockDim = block;
            work.kernelParams = args;
            return appendCUDADeferredKernelLaunch(cuda_stream, control, std::size(control_args), work,
                CUDACapturedKernelGrid::Cooperative) == cudaSuccess;
#else
            return false;
#endif
        }
        return cudaLaunchCooperativeKernel(
                   reinterpret_cast<const void *>(cudaMappedOverlayReturnFoldGateKernel),
                   grid,
                   block,
                   args,
                   0u,
                   cuda_stream) == cudaSuccess;
    }

    bool prepareCUDAMappedOverlayPeerPublish(
        DeviceId device,
        const MappedOverlayPeerPublishInvocation &inv,
        std::uint64_t /*workspace_generation*/)
    {
        if (!device.is_cuda() || !inv.publish.valid() || !inv.epoch_slot ||
            inv.row_capacity <= 0 || inv.top_k <= 0 || inv.d_model <= 0)
            return false;
        return queryMaxCoopCtas(device.gpu_ordinal(), /*peer_recv=*/false, /*peer_pub=*/true) > 0u;
    }

    bool launchCUDAMappedOverlayPeerPublish(
        DeviceId device,
        const MappedOverlayPeerPublishInvocation &inv,
        void *stream)
    {
        if (!validStreamAndDevice(device, stream) || !inv.publish.valid() || !inv.epoch_slot ||
            inv.row_capacity <= 0 || inv.top_k <= 0 || inv.d_model <= 0)
            return false;
        const std::uint32_t max_coop_ctas =
            queryMaxCoopCtas(device.gpu_ordinal(), /*peer_recv=*/false, /*peer_pub=*/true);
        if (max_coop_ctas == 0u)
            return false;
        const std::uint32_t work_ctas = std::max<std::uint32_t>(
            1u,
            std::max<std::uint32_t>(
                inv.publish.live_route_slots,
                static_cast<std::uint32_t>(inv.row_capacity)));
        const std::uint32_t ctas = std::min(max_coop_ctas, work_ctas);
        MappedOverlayPeerPublishInvocation arg = inv;
        void *args[] = {&arg};
        const dim3 grid(ctas, 1u, 1u);
        const dim3 block(kRegion2Threads, 1u, 1u);
        return cudaLaunchCooperativeKernel(
                   reinterpret_cast<const void *>(cudaMappedOverlayPeerPublishKernel),
                   grid,
                   block,
                   args,
                   0u,
                   static_cast<cudaStream_t>(stream)) == cudaSuccess;
    }

    bool prepareCUDAMappedOverlayPeerReceiveCombined(
        DeviceId device,
        const MappedOverlayPeerReceiveCombinedInvocation &inv,
        std::uint64_t /*workspace_generation*/)
    {
        if (!device.is_cuda() || !validPeerReceiveInvocation(inv))
            return false;
        return queryMaxCoopCtas(
                   device.gpu_ordinal(),
                   /*peer_recv=*/!inv.has_peer_publish,
                   /*peer_pub=*/false,
                   /*peer_pub_recv=*/inv.has_peer_publish) > 0u;
    }

    bool launchCUDAMappedOverlayPeerReceiveCombined(
        DeviceId device,
        const MappedOverlayPeerReceiveCombinedInvocation &inv,
        void *stream)
    {
        if (!validStreamAndDevice(device, stream) || !validPeerReceiveInvocation(inv))
            return false;
        const auto cuda_stream = static_cast<cudaStream_t>(stream);
        const std::size_t cap_elems =
            static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(inv.d_model);

        if (inv.has_peer_publish)
        {
            const std::uint32_t max_coop_ctas = queryMaxCoopCtas(
                device.gpu_ordinal(), /*peer_recv=*/false, /*peer_pub=*/false, /*peer_pub_recv=*/true);
            if (max_coop_ctas == 0u)
                return false;
            const std::uint32_t pub_ctas = std::max<std::uint32_t>(
                inv.peer_publish.publish.live_route_slots,
                static_cast<std::uint32_t>(inv.peer_publish.row_capacity));
            const std::size_t recv_ctas =
                (cap_elems + static_cast<std::size_t>(kRegion2Threads * 16u) - 1u) /
                static_cast<std::size_t>(kRegion2Threads * 16u);
            const std::uint32_t ctas = static_cast<std::uint32_t>(std::min<std::size_t>(
                max_coop_ctas,
                std::max<std::size_t>({std::size_t{1u}, pub_ctas, recv_ctas})));
            MappedOverlayPeerReceiveCombinedInvocation arg = inv;
            void *args[] = {&arg};
            const dim3 grid(ctas, 1u, 1u);
            const dim3 block(kRegion2Threads, 1u, 1u);
            return cudaLaunchCooperativeKernel(
                       reinterpret_cast<const void *>(cudaMappedOverlayPeerPublishAndReceiveKernel),
                       grid,
                       block,
                       args,
                       0u,
                       cuda_stream) == cudaSuccess;
        }

        const PeerReceiveOnlyArgs recv_only{
            .row_capacity = inv.row_capacity,
            .d_model = inv.d_model,
            .live_rows = inv.live_rows,
            .combined_output = inv.combined_output,
            .use_fp16 = inv.use_fp16,
            .dense_pub = inv.dense_pub,
        };

        if (!inv.use_fp16 && inv.live_rows == nullptr)
        {
            // Lossless FP32 full-capacity receive: no unpack or tail zeroing needed.
            // Launch a single non-cooperative warp (zero cooperative launch / grid.sync overhead).
            cudaMappedOverlayPeerReceiveCombinedSingleCtaKernel<<<1u, 32u, 0u, cuda_stream>>>(recv_only);
            return cudaGetLastError() == cudaSuccess;
        }

        if (cap_elems <= 24576u)
        {
            // Single-CTA non-cooperative path for M=1 (2560) and M=8 (20480):
            // eliminates cooperative launch overhead and grid.sync() completely.
            const std::uint32_t threads = (cap_elems <= 4096u) ? 256u : 512u;
            cudaMappedOverlayPeerReceiveCombinedSingleCtaKernel<<<1u, threads, 0u, cuda_stream>>>(recv_only);
            return cudaGetLastError() == cudaSuccess;
        }

        const std::uint32_t max_coop_ctas = queryMaxCoopCtas(device.gpu_ordinal(), /*peer_recv=*/true);
        if (max_coop_ctas == 0u)
            return false;
        const std::size_t work_ctas =
            (cap_elems + static_cast<std::size_t>(kRegion2Threads * 16u) - 1u) /
            static_cast<std::size_t>(kRegion2Threads * 16u);
        const std::uint32_t ctas = static_cast<std::uint32_t>(
            std::min<std::size_t>(max_coop_ctas, std::max<std::size_t>(1u, work_ctas)));

        PeerReceiveOnlyArgs arg = recv_only;
        void *args[] = {&arg};
        const dim3 grid(ctas, 1u, 1u);
        const dim3 block(kRegion2Threads, 1u, 1u);
        return cudaLaunchCooperativeKernel(
                   reinterpret_cast<const void *>(cudaMappedOverlayPeerReceiveCombinedKernel),
                   grid,
                   block,
                   args,
                   0u,
                   cuda_stream) == cudaSuccess;
    }
} // namespace llaminar2::cuda::mapped_overlay_return_fold_gate
