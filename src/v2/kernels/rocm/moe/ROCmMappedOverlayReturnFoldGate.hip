/**
 * @file ROCmMappedOverlayReturnFoldGate.hip
 * @brief Persistent cooperative ROCm Region-2 Return + Peer Sparse Fold + SharedGate kernels,
 *        plus 1-kernel Stage-0 rearm, O(1)-in-lanes dispatch pack batch, and peer sparse publish.
 *
 * Compiles with 0B memory register spills on gfx906 and gfx1100 and reuses the exact
 * protocol, validation, and FP32 numerical contracts from MoEOverlayActivationPacketDevice.inl,
 * MoEOverlayNativeInvocationDevice.inl, MoEOverlayNodeLocalRouteExchangeDevice.inl, and
 * ROCmSharedExpertGateAddBody.cuh.
 */

#include "ROCmMappedOverlayReturnFoldGate.h"
#include "ROCmMappedOverlayDeviceHelpers.cuh"
#include "ROCmSharedExpertGateAddBody.cuh"

#include "backends/rocm/ROCmHardwareMetadata.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/MoEOverlayActivationPacketDevice.inl"
#include "kernels/common/MoEOverlayNativeInvocationDevice.inl"
#include "kernels/common/MoEOverlayNodeLocalRouteExchangeDevice.inl"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace llaminar2::rocm::mapped_overlay_return_fold_gate
{
    namespace pkt = llaminar2::moe_activation_packet_device;
    namespace nl = llaminar2::moe_node_local_route_device;
    namespace dev = llaminar2::rocm::mapped_overlay_device;

    namespace
    {
        constexpr unsigned kBlockThreads = 256u;
        constexpr std::uint32_t kMaxCachedPeers = 32u;

        /** @brief One-kernel Stage-0 batch rearm across all remote mapped lanes. */
        __global__ __launch_bounds__(64) void rocmMappedOverlayBeginOriginalInvocationBatchKernel(
            const MoEOverlayOriginalNativeBeginLaunch *launches,
            std::uint32_t lane_count)
        {
            const std::uint32_t lane_idx = blockIdx.x;
            if (lane_idx >= lane_count || !launches)
                return;
            const MoEOverlayOriginalNativeBeginLaunch launch = launches[lane_idx];

            __shared__ std::uint32_t selected;
            __shared__ bool accepted;
            __shared__ alignas(MoEOverlayActivationEpochIdentity) unsigned char
                identity_storage[sizeof(MoEOverlayActivationEpochIdentity)];
            auto &identity = *reinterpret_cast<MoEOverlayActivationEpochIdentity *>(identity_storage);

            if (threadIdx.x == 0u)
            {
                selected = kMoEOverlayNativeInvocationNoSlot;
                accepted = false;
                if (launch.valid() && !pkt::nativeLaneAborted(launch.control))
                {
                    const auto previous = launch.grant->generation;
                    std::uint64_t next_generation = kMoEOverlayActivationMaxGeneration + 1u;
                    for (std::uint32_t index = 0u; index < launch.original_invocations.original_slot_count; ++index)
                    {
                        const auto &slot = launch.original_invocations.original_slots[index];
                        const auto generation = pkt::loadSystemAcquire64(&slot.published_generation);
                        if (generation == 0u || generation <= previous || generation >= next_generation)
                            continue;
                        if (pkt::loadPeerPublished(&slot.identity.channel_nonce) != launch.control->channel.channel_nonce)
                            continue;
                        const auto rows =
                            std::uint64_t(pkt::loadPeerPublished(&slot.identity.request_count)) *
                            pkt::loadPeerPublished(&slot.identity.physical_rows_per_request);
                        if (rows != std::uint64_t(launch.physical_rows))
                            continue;
                        next_generation = generation;
                        selected = index;
                    }
                    accepted = selected != kMoEOverlayNativeInvocationNoSlot;
                }
                if (!accepted && launch.control)
                    pkt::nativeAbortLane(launch.control, MoEOverlayActivationStatusCode::InvalidIdentity);
            }
            __syncthreads();
            if (!accepted)
                return;

            const auto *record = launch.original_invocations.original_slots + selected;
            const auto *source = reinterpret_cast<const std::uint64_t *>(&record->identity);
            auto *destination = reinterpret_cast<std::uint64_t *>(&identity);
            for (std::uint32_t word = threadIdx.x;
                 word < sizeof(identity) / sizeof(std::uint64_t);
                 word += blockDim.x)
            {
                destination[word] = pkt::loadPeerPublished(source + word);
            }
            __syncthreads();

            if (threadIdx.x == 0u)
            {
                const auto generation = pkt::loadSystemAcquire64(&record->published_generation);
                accepted =
                    pkt::loadPeerPublished(&record->abi_version) == kMoEOverlayNativeInvocationABIVersion &&
                    pkt::loadPeerPublished(&record->reserved) == 0u &&
                    pkt::loadPeerPublished(&record->original_slot_index) == selected &&
                    identity.original_slot_index == selected &&
                    identity.stage_count == launch.retained_stage_count &&
                    pkt::loadPeerPublished(&record->timeout_not_before_ns) != 0u &&
                    pkt::loadSystemAcquire64(&record->cancelled_generation) == 0u &&
                    moeOverlayNativeInvocationAdmissionMatches(
                        identity, generation, launch.control->channel, launch.physical_rows);
                while (accepted && !pkt::nativePreviousPayloadRetired(launch.control, launch.grant->generation))
                {
                    if (pkt::nativeLaneAborted(launch.control) ||
                        pkt::loadSystemAcquire64(&record->cancelled_generation) != 0u)
                    {
                        accepted = false;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1u);
                }
                if (accepted)
                {
                    const auto state = pkt::nativeAcquire32(&launch.control->admission.state);
                    accepted =
                        moeOverlayNativeInvocationRearmStateAllowed(state) &&
                        pkt::nativeCompare32(
                            &launch.control->admission.state,
                            state,
                            pkt::raw(MoEOverlayActivationAdmissionState::Idle));
                }
                if (accepted)
                {
                    accepted = closeMoEOverlayActivationAdmissionPublication(
                        [&]() { return pkt::loadSystemAcquire64(&launch.control->admission.ready_signal); },
                        [&](std::uint64_t expected, std::uint64_t desired) {
                            return pkt::nativeCompare64(&launch.control->admission.ready_signal, expected, desired);
                        });
                }
                if (accepted)
                {
                    for (auto &bank : launch.control->buffers)
                    {
                        bank.dispatch_descriptor = {};
                        bank.return_descriptor = {};
                        pkt::nativeRelease64(&bank.dispatch_signal.value, 0u);
                        pkt::nativeRelease64(&bank.return_signal.value, 0u);
                    }
                }
                else
                {
                    pkt::nativeAbortLane(launch.control, MoEOverlayActivationStatusCode::ExplicitAbort);
                }
            }
            __syncthreads();
            if (!accepted)
                return;

            auto *control_words = reinterpret_cast<std::uint64_t *>(&launch.control->identity);
            const auto *identity_words = reinterpret_cast<const std::uint64_t *>(&identity);
            for (std::uint32_t word = threadIdx.x;
                 word < sizeof(identity) / sizeof(std::uint64_t);
                 word += blockDim.x)
            {
                control_words[word] = identity_words[word];
            }
            __syncthreads();

            if (threadIdx.x == 0u)
            {
                pkt::nativeArmEndpoint(launch.control->continuation_status, identity);
                pkt::nativeArmEndpoint(launch.control->follower_status, identity);
                launch.control->admission.timeout_not_before_ns = record->timeout_not_before_ns;
                launch.control->admission.observed_timeout_ns = 0u;
                launch.control->admission.digest = identity.digest;
                pkt::nativeRelease64(&launch.control->admission.last_generation, identity.epoch_generation);
                const auto code = pkt::nativeAcquire32(&launch.control->admission.code);
                if ((code != pkt::raw(MoEOverlayActivationStatusCode::Idle) &&
                     code != pkt::raw(MoEOverlayActivationStatusCode::Success)) ||
                    !pkt::nativeCompare32(
                        &launch.control->admission.code, code, pkt::raw(MoEOverlayActivationStatusCode::Success)) ||
                    pkt::loadSystemAcquire64(&record->cancelled_generation) != 0u ||
                    !pkt::nativeCompare32(
                        &launch.control->admission.state,
                        pkt::raw(MoEOverlayActivationAdmissionState::Idle),
                        pkt::raw(MoEOverlayActivationAdmissionState::Armed)))
                {
                    pkt::nativeAbortLane(launch.control, MoEOverlayActivationStatusCode::ExplicitAbort);
                }
                else if (!publishMoEOverlayActivationAdmissionPublication(
                             [&](std::uint64_t expected, std::uint64_t desired) {
                                 return pkt::nativeCompare64(
                                     &launch.control->admission.ready_signal, expected, desired);
                             }))
                {
                    pkt::nativeAbortLane(launch.control, MoEOverlayActivationStatusCode::ExplicitAbort);
                }
            }
        }

        /** @brief Copy one hidden row FP32 -> mapped FP32 or Q8 wire inside cooperative dispatch batch. */
        __device__ __forceinline__ void copyDispatchHiddenRow(
            const float *__restrict__ src_row,
            float *__restrict__ dst_row,
            std::size_t width,
            bool use_q8_wire,
            pkt::Q8DispatchWireScratch &q8_scratch,
            std::size_t *out_wire_bytes) noexcept
        {
            std::size_t wire_bytes = width * sizeof(float);
            if (use_q8_wire && (width & 31u) == 0u && blockDim.x >= 96u &&
                (((reinterpret_cast<std::uintptr_t>(src_row) |
                   reinterpret_cast<std::uintptr_t>(dst_row)) & 15u) == 0u))
            {
                pkt::packRowFP32ToExactQ8Wire(src_row, dst_row, width, q8_scratch);
                wire_bytes = pkt::prefillQ8DispatchWireBytes(width);
            }
            else if ((width & 3u) == 0u &&
                     (((reinterpret_cast<std::uintptr_t>(src_row) |
                        reinterpret_cast<std::uintptr_t>(dst_row)) & (sizeof(float4) - 1u)) == 0u))
            {
                const std::size_t vecs = width >> 2u;
                const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(src_row);
                auto *__restrict__ dst4 = reinterpret_cast<float4 *>(dst_row);
                const std::size_t stride = blockDim.x;
                for (std::size_t v0 = threadIdx.x; v0 < vecs; v0 += 2u * stride)
                {
                    const std::size_t v1 = v0 + stride;
                    const float4 r0 = src4[v0];
                    float4 r1{};
                    if (v1 < vecs)
                        r1 = src4[v1];
                    dst4[v0] = r0;
                    if (v1 < vecs)
                        dst4[v1] = r1;
                }
            }
            else
            {
                for (std::size_t c = threadIdx.x; c < width; c += blockDim.x)
                    dst_row[c] = src_row[c];
            }
            if (out_wire_bytes)
                *out_wire_bytes = wire_bytes;
        }

        /** @brief One-kernel O(1)-in-lanes cooperative mapped dispatch pack + system release. */
        __global__ __launch_bounds__(kBlockThreads) void rocmMappedOverlayDispatchPackBatchKernel(
            const MappedOverlayDispatchBatchLane *lanes,
            std::uint32_t lane_count,
            std::uint32_t physical_rows,
            std::uint32_t *barrier_state)
        {
            __shared__ pkt::Q8DispatchWireScratch q8_scratch;
            __shared__ std::uint32_t s_flag;
            __shared__ std::int32_t s_src_row;
            __shared__ std::uint32_t s_use_q8;

            // Phase 0: Stage-0 admission wait (if stage 0) + per-lane route metadata compaction.
            for (std::uint32_t lane_idx = blockIdx.x; lane_idx < lane_count; lane_idx += gridDim.x)
            {
                const auto &lane = lanes[lane_idx];
                if (threadIdx.x == 0u)
                {
                    if (lane.wait_stage0_admission)
                        pkt::waitSystemAcquire64(lane.stage0_admission_wait);
                    pkt::packDispatchMetadata(lane.pack);
                }
                __syncthreads();
            }

            dev::cooperativeGridSync<0u>(barrier_state);

            // Phase 1: Cooperative hidden row copies across all lanes (CompactRows or shared union writer).
            for (std::uint32_t lane_idx = 0u; lane_idx < lane_count; ++lane_idx)
            {
                const auto &pack = lanes[lane_idx].pack;
                const std::size_t width = static_cast<std::size_t>(pack.packet.d_model);
                if (pack.hidden_payload_layout == MoEOverlayActivationHiddenPayloadLayout::CompactRows)
                {
                    const std::uint32_t max_rows = static_cast<std::uint32_t>(pack.physical_rows);
                    for (std::uint32_t cr = blockIdx.x; cr < max_rows; cr += gridDim.x)
                    {
                        if (threadIdx.x == 0u)
                        {
                            s_flag = 0u;
                            s_src_row = 0;
                            s_use_q8 = 0u;
                            if (pack.grant->state == pkt::raw(MoEOverlayActivationEndpointState::Active) &&
                                cr < pack.grant->live_rows)
                            {
                                s_src_row = pack.grant->live_rows == 1u
                                                ? pack.grant->single_row_id
                                                : pkt::loadPeerPublished(pack.packet.row_ids + cr);
                                s_use_q8 = moeOverlayUsesExactQ8DispatchWire(
                                               pack.prefill_wire_policy, pack.grant->graph_role, pack.physical_rows)
                                               ? 1u
                                               : 0u;
                                s_flag = 1u;
                            }
                        }
                        __syncthreads();
                        if (s_flag != 0u)
                        {
                            const float *src = pack.hidden_rows_fp32 + static_cast<std::size_t>(s_src_row) * width;
                            float *dst = pack.packet.hidden_rows_fp32 + static_cast<std::size_t>(cr) * width;
                            copyDispatchHiddenRow(src, dst, width, s_use_q8 != 0u, q8_scratch, nullptr);
                        }
                        __syncthreads();
                    }
                }
                else if (pack.shared_row_writer)
                {
                    for (std::uint32_t row = blockIdx.x; row < physical_rows; row += gridDim.x)
                    {
                        if (threadIdx.x == 0u)
                        {
                            s_flag = 0u;
                            s_use_q8 = 0u;
                            const std::int32_t active =
                                pack.active_row_count_device ? *pack.active_row_count_device : pack.physical_rows;
                            if (pack.grant->state == pkt::raw(MoEOverlayActivationEndpointState::Active) &&
                                static_cast<std::int32_t>(row) < active)
                            {
                                const auto bank = static_cast<std::uint32_t>(pack.placement.ticket->selector & 1u);
                                const auto *routes = pkt::selectPlacementBank(pack.placement, bank).route_participants;
                                if (selectMoEOverlaySharedRow(
                                        pack, routes, pack.grant->placement_epoch, static_cast<std::int32_t>(row)) ==
                                    MoEOverlaySharedRowDecision::Needed)
                                {
                                    s_flag = 1u;
                                    s_use_q8 = moeOverlayUsesExactQ8DispatchWire(
                                                   pack.prefill_wire_policy, pack.grant->graph_role, pack.physical_rows)
                                                   ? 1u
                                                   : 0u;
                                }
                            }
                        }
                        __syncthreads();
                        if (s_flag != 0u)
                        {
                            const std::size_t base = static_cast<std::size_t>(row) * width;
                            std::size_t wire_bytes = 0u;
                            copyDispatchHiddenRow(
                                pack.hidden_rows_fp32 + base,
                                pack.packet.hidden_rows_fp32 + base,
                                width,
                                s_use_q8 != 0u,
                                q8_scratch,
                                &wire_bytes);
                            __syncthreads();
                            if (threadIdx.x == 0u)
                            {
                                atomicAdd(
                                    reinterpret_cast<unsigned long long *>(&pack.grant->published_shared_hidden_bytes),
                                    static_cast<unsigned long long>(wire_bytes));
                            }
                        }
                        __syncthreads();
                    }
                }
            }

            __threadfence_system();
            dev::cooperativeGridSync<1u>(barrier_state);

            // Phase 2: System-release every lane's dispatch timeline once.
            if (blockIdx.x == 0u)
            {
                __threadfence_system();
                for (std::uint32_t lane_idx = threadIdx.x; lane_idx < lane_count; lane_idx += blockDim.x)
                    pkt::storeSystemRelease64(lanes[lane_idx].publish);
            }
        }

        /** @brief One-kernel cooperative NonRootParticipant peer sparse route (+ optional shared partial) publish. */
        __global__ __launch_bounds__(kBlockThreads) void rocmMappedOverlayPeerPublishKernel(
            MoENodeLocalRoutePublishLaunch launch,
            const float *shared_output,
            const std::int32_t *live_rows,
            std::uint32_t physical_rows,
            std::uint32_t *barrier_state)
        {
            __shared__ std::uint32_t s_lane_ok;
            __shared__ std::uint64_t s_next_epoch;
            __shared__ std::uint64_t s_snap_words[sizeof(MoENodeLocalRouteLaneControl) / sizeof(std::uint64_t)];

            // Phase 0 (CTA 0): Wait until previous epoch consumed, validate control.
            if (blockIdx.x == 0u)
            {
                const auto lane = launch.lane;
                if (!launch.valid())
                {
                    if (threadIdx.x == 0u)
                        nl::abortLane(lane, MoENodeLocalRouteExchangeCode::InvalidControl, 0u);
                }
                else
                {
                    const auto initial = pkt::snapshotPeerPublishedBlockWithShared(lane.control, s_snap_words);
                    if (threadIdx.x == 0u)
                    {
                        if (!nl::validControlSnapshot(initial, lane))
                        {
                            nl::abortLane(lane, MoENodeLocalRouteExchangeCode::InvalidControl, 0u);
                        }
                        else
                        {
                            const std::uint64_t produced = initial.produced_epoch;
                            std::uint64_t consumed = initial.consumed_epoch;
                            if (produced == kMoENodeLocalRouteExchangeAbortEpoch ||
                                consumed == kMoENodeLocalRouteExchangeAbortEpoch ||
                                nl::laneAbortedSnapshot(initial))
                            {
                                nl::abortLane(lane, MoENodeLocalRouteExchangeCode::PeerAborted, produced);
                            }
                            else
                            {
                                bool ok = (produced == consumed);
                                while (!ok)
                                {
                                    consumed = pkt::loadSystemAcquire64(&lane.control->consumed_epoch);
                                    if (consumed == kMoENodeLocalRouteExchangeAbortEpoch || nl::laneAborted(lane))
                                    {
                                        nl::abortLane(lane, MoENodeLocalRouteExchangeCode::PeerAborted, produced);
                                        break;
                                    }
                                    if (produced == consumed)
                                    {
                                        ok = true;
                                        break;
                                    }
                                    __builtin_amdgcn_s_sleep(1u);
                                }
                                if (ok && produced + 1u == kMoENodeLocalRouteExchangeAbortEpoch)
                                    nl::abortLane(lane, MoENodeLocalRouteExchangeCode::EpochOverflow, produced);
                            }
                        }
                    }
                }
            }

            dev::cooperativeGridSync<0u>(barrier_state);

            // Phase 1 (All CTAs): Sparse publish of owned slots.
            if (launch.valid())
            {
                bool epoch_acquired = false;
                for (std::uint32_t slot = blockIdx.x; slot < launch.live_route_slots; slot += gridDim.x)
                {
                    if (!nl::ownsRouteSlot(
                            launch.ownership,
                            nl::routeParticipantForSlot(launch.domain_assignment, slot),
                            launch.lane.producer_participant))
                    {
                        continue;
                    }
                    if (!epoch_acquired)
                    {
                        if (threadIdx.x == 0u)
                        {
                            const auto produced = pkt::loadSystemAcquire64(&launch.lane.control->produced_epoch);
                            s_lane_ok = (produced != kMoENodeLocalRouteExchangeAbortEpoch) ? 1u : 0u;
                            s_next_epoch = s_lane_ok ? (produced + 1u) : 0u;
                        }
                        __syncthreads();
                        if (s_lane_ok == 0u)
                            break;
                        epoch_acquired = true;
                    }
                    const std::size_t width = static_cast<std::size_t>(launch.lane.d_model);
                    const std::size_t base = static_cast<std::size_t>(slot) * width;
                    const float *__restrict__ src = launch.canonical_route_contributions + base;
                    std::uint64_t slot_epoch_word = s_next_epoch;
                    if (launch.payload_precision == MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16)
                    {
                        const bool wide = pkt::storeRowFP32ToAdaptiveFixed16Or32(
                            src, launch.lane.route_payload + base, width);
                        if (wide)
                            slot_epoch_word |= (std::uint64_t{1} << 63u);
                    }
                    else
                    {
                        float *__restrict__ dst = launch.lane.route_payload + base;
                        std::size_t copied = 0u;
                        if ((width & 3u) == 0u &&
                            (((reinterpret_cast<std::uintptr_t>(dst) |
                               reinterpret_cast<std::uintptr_t>(src)) & (sizeof(float4) - 1u)) == 0u))
                        {
                            const std::size_t vecs = width >> 2u;
                            auto *__restrict__ dst4 = reinterpret_cast<float4 *>(dst);
                            const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(src);
                            for (std::size_t v = threadIdx.x; v < vecs; v += blockDim.x)
                                dst4[v] = src4[v];
                            copied = vecs << 2u;
                        }
                        for (std::size_t c = copied + threadIdx.x; c < width; c += blockDim.x)
                            dst[c] = src[c];
                    }
                    if (threadIdx.x == 0u)
                        launch.lane.slot_epochs[slot] = slot_epoch_word;
                }

                // Optional fused peer shared-expert partial publish into root-coherent shared_payload.
                if (shared_output != nullptr && launch.lane.shared_payload != nullptr && physical_rows > 0u)
                {
                    std::uint32_t eff_rows = physical_rows;
                    if (live_rows != nullptr)
                    {
                        const int raw_live = *live_rows;
                        eff_rows = raw_live <= 0
                                       ? 0u
                                       : (raw_live > static_cast<int>(physical_rows)
                                              ? physical_rows
                                              : static_cast<std::uint32_t>(raw_live));
                    }
                    const std::size_t width = static_cast<std::size_t>(launch.lane.d_model);
                    for (std::uint32_t row = blockIdx.x; row < eff_rows; row += gridDim.x)
                    {
                        const std::size_t base = static_cast<std::size_t>(row) * width;
                        const float *__restrict__ src = shared_output + base;
                        float *__restrict__ dst = launch.lane.shared_payload + base;
                        std::size_t copied = 0u;
                        if ((width & 3u) == 0u &&
                            (((reinterpret_cast<std::uintptr_t>(dst) |
                               reinterpret_cast<std::uintptr_t>(src)) & (sizeof(float4) - 1u)) == 0u))
                        {
                            const std::size_t vecs = width >> 2u;
                            auto *__restrict__ dst4 = reinterpret_cast<float4 *>(dst);
                            const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(src);
                            for (std::size_t v = threadIdx.x; v < vecs; v += blockDim.x)
                                dst4[v] = src4[v];
                            copied = vecs << 2u;
                        }
                        for (std::size_t c = copied + threadIdx.x; c < width; c += blockDim.x)
                            dst[c] = src[c];
                    }
                }
            }

            __threadfence_system();
            dev::cooperativeGridSync<1u>(barrier_state);

            // Phase 2 (CTA 0): System-release next produced_epoch.
            if (blockIdx.x == 0u && launch.valid())
            {
                const auto snap = pkt::snapshotPeerPublishedBlockWithShared(launch.lane.control, s_snap_words);
                if (threadIdx.x == 0u && !nl::laneAbortedSnapshot(snap) &&
                    snap.produced_epoch != kMoENodeLocalRouteExchangeAbortEpoch)
                {
                    __threadfence_system();
                    nl::storeSystemRelease64(&launch.lane.control->produced_epoch, snap.produced_epoch + 1u);
                }
            }
        }

        /** @brief One-kernel cooperative NonRootParticipant receiver for fused mapped dense combined broadcast. */
        __global__ __launch_bounds__(kBlockThreads) void rocmMappedOverlayPeerReceiveCombinedKernel(
            MappedOverlayPeerReceiveCombinedInvocation inv)
        {
            __shared__ std::uint64_t s_produced;
            __shared__ std::uint32_t s_ok;

            if (blockIdx.x == 0u)
            {
                if (threadIdx.x == 0u)
                {
                    s_ok = 0u;
                    s_produced = 0u;
                    const auto *ctrl = inv.dense_pub.control;
                    auto *self = inv.dense_pub.local_peer;
                    if (ctrl != nullptr && self != nullptr && inv.dense_pub.payload != nullptr)
                    {
                        const std::uint64_t consumed = pkt::loadSystemAcquire64(&self->consumed_epoch);
                        const std::uint64_t target = consumed + 1u;
                        if (consumed != kMoENodeLocalRouteExchangeAbortEpoch &&
                            target != kMoENodeLocalRouteExchangeAbortEpoch)
                        {
                            for (;;)
                            {
                                const std::uint64_t prod = pkt::loadSystemAcquire64(&ctrl->produced_epoch);
                                if (prod == kMoENodeLocalRouteExchangeAbortEpoch ||
                                    pkt::loadPeerPublished(&ctrl->state) ==
                                        static_cast<std::uint32_t>(MoENodeLocalDensePublicationState::Aborted))
                                {
                                    break;
                                }
                                if (prod == target)
                                {
                                    s_produced = prod;
                                    s_ok = 1u;
                                    break;
                                }
                                __builtin_amdgcn_s_sleep(1u);
                            }
                        }
                    }
                }
            }

            dev::cooperativeGridSync<0u>(inv.barrier_state);

            const std::uint32_t ok =
                (inv.dense_pub.control != nullptr && inv.dense_pub.local_peer != nullptr &&
                 pkt::loadSystemAcquire64(&inv.dense_pub.control->produced_epoch) ==
                     pkt::loadSystemAcquire64(&inv.dense_pub.local_peer->consumed_epoch) + 1u)
                    ? 1u
                    : 0u;
            if (ok != 0u)
            {
                int eff_rows = static_cast<int>(inv.physical_rows);
                if (inv.live_rows != nullptr)
                {
                    const int raw_live = *inv.live_rows;
                    eff_rows = raw_live < 0 ? 0
                                            : (raw_live > static_cast<int>(inv.physical_rows)
                                                   ? static_cast<int>(inv.physical_rows)
                                                   : raw_live);
                }
                const std::size_t width = static_cast<std::size_t>(inv.d_model);
                for (std::uint32_t row = blockIdx.x; row < inv.physical_rows; row += gridDim.x)
                {
                    const std::size_t base = static_cast<std::size_t>(row) * width;
                    if (static_cast<int>(row) < eff_rows)
                        pkt::copyPeerPublishedRow(inv.dense_pub.payload + base, inv.combined_output + base, width);
                    else
                        pkt::zeroLocalFP32Row(inv.combined_output + base, width);
                }
            }

            dev::cooperativeGridSync<1u>(inv.barrier_state);

            if (blockIdx.x == 0u && threadIdx.x == 0u && s_ok != 0u)
            {
                __threadfence_system();
                nl::storeSystemRelease64(&inv.dense_pub.local_peer->consumed_epoch, s_produced);
            }
        }

        /** @brief Phase-exclusive LDS union for Region-2 ReturnFoldGate megakernel. */
        union alignas(16) ReturnFoldGateShared
        {
            pkt::ValidateReturnBlockShared validate_ret;
            struct
            {
                std::uint64_t snap_words[sizeof(MoEOverlayCanonicalRouteTicketControl) / sizeof(std::uint64_t)];
                std::uint64_t live_entries;
                std::uint32_t ticket_valid;
                std::uint32_t fixed_point;
                std::int32_t orig_slot;
                std::int32_t compact_slot;
            } ticket;
            struct
            {
                std::int32_t orig_slot;
                std::int32_t begin;
                std::int32_t end;
                std::int32_t row_wide;
                std::int32_t orig_slots[32];
            } rem;
            struct
            {
                std::uint64_t snap_words[sizeof(MoENodeLocalRouteLaneControl) / sizeof(std::uint64_t)];
                std::uint64_t cached_expected[kMaxCachedPeers];
                std::uint32_t flag;
            } peer;
            struct
            {
                alignas(MoENodeLocalRoutePeerDeviceBinding) unsigned char
                    peers_bytes[kMaxCachedPeers * sizeof(MoENodeLocalRoutePeerDeviceBinding)];
                std::uint8_t route_kind[32];
                const void *route_ptr[32];
                std::uint32_t wide_mask;
                float gate_warp_sums[16];
            } fold;
        };

        __device__ __forceinline__ const MoENodeLocalRoutePeerDeviceBinding *findPeerInCached(
            const MappedOverlayReturnFoldGateInvocation &inv,
            const MoENodeLocalRoutePeerDeviceBinding *cached_peers,
            std::int32_t participant) noexcept
        {
            const std::uint32_t cached_n = inv.peer_count < kMaxCachedPeers ? inv.peer_count : kMaxCachedPeers;
            for (std::uint32_t p = 0u; p < cached_n; ++p)
            {
                if (cached_peers[p].producer_participant == participant)
                    return &cached_peers[p];
            }
            for (std::uint32_t p = cached_n; p < inv.peer_count; ++p)
            {
                if (inv.peers[p].producer_participant == participant)
                    return &inv.peers[p];
            }
            return nullptr;
        }

        /** @brief Persistent cooperative Region-2 Return + Peer Sparse Fold + Optional SharedGate. */
        __global__ __launch_bounds__(kBlockThreads) void rocmMappedOverlayReturnFoldGateKernel(
            MappedOverlayReturnFoldGateInvocation inv)
        {
            __shared__ ReturnFoldGateShared smem;

            const std::size_t width = static_cast<std::size_t>(inv.d_model);
            const std::uint32_t live_slots = inv.physical_rows * inv.top_k;

            // =================================================================
            // Phase 0a: Remote Mapped GPU Return Lanes (0..L)
            // =================================================================
            if (inv.remote_lane_count > 0u)
            {
                for (std::uint32_t lane = blockIdx.x; lane < inv.remote_lane_count; lane += gridDim.x)
                {
                    const auto lane_launch = inv.remote_lanes[lane];
                    if (threadIdx.x == 0u)
                        pkt::waitSystemAcquire64(lane_launch.acquire);
                    __syncthreads();
                    pkt::validateReturnBlock(lane_launch.packet, smem.validate_ret);
                    if (threadIdx.x == 0u)
                        inv.remote_lane_valid[lane] = pkt::returnGrantPublished(lane_launch.packet) ? 1 : 0;
                    __syncthreads();
                }

                dev::cooperativeGridSync<0u>(inv.barrier_state);

                for (std::uint32_t lane = 0u; lane < inv.remote_lane_count; ++lane)
                {
                    if (inv.remote_lane_valid[lane] == 0)
                        continue;
                    const auto packet = inv.remote_lanes[lane].packet;
                    const bool fp_wire = moeOverlayUsesFixedPointReturnWire(
                        packet.prefill_wire_policy, packet.grant->graph_role, packet.physical_rows);
                    const std::uint64_t live_rows = packet.grant->live_rows;
                    const std::uint64_t live_entries = packet.grant->live_entries;

                    if (fp_wire)
                    {
                        for (std::size_t row = blockIdx.x; row < live_rows; row += gridDim.x)
                        {
                            if (threadIdx.x == 0u)
                            {
                                smem.rem.begin = pkt::loadPeerPublished(packet.dispatch.entry_offsets + row);
                                smem.rem.end = pkt::loadPeerPublished(packet.dispatch.entry_offsets + row + 1u);
                                smem.rem.row_wide = packet.returned.row_wide_flags
                                                        ? pkt::loadPeerPublished(packet.returned.row_wide_flags + row)
                                                        : 1;
                            }
                            __syncthreads();
                            const std::int32_t begin = smem.rem.begin;
                            const std::int32_t end = smem.rem.end;
                            const std::int32_t row_wide = smem.rem.row_wide;
                            const std::int32_t count = end - begin;
                            if (count > 0 && begin >= 0 &&
                                static_cast<std::uint64_t>(end) <= live_entries)
                            {
                                const std::int32_t orig0 =
                                    pkt::loadPeerPublished(packet.dispatch.original_route_slots + begin);
                                if (orig0 >= 0 && static_cast<std::size_t>(orig0) < packet.returned.route_slot_capacity)
                                {
                                    const std::size_t dest = static_cast<std::size_t>(orig0) * width;
                                    const float *slot_base = packet.returned.canonical_route_contributions_fp32 + dest;
                                    if (row_wide == 0)
                                    {
                                        pkt::copyPeerPublishedFixed16ToInt32Bits(
                                            reinterpret_cast<const std::int16_t *>(slot_base),
                                            inv.canonical_route_contributions + dest,
                                            width);
                                    }
                                    else if (row_wide == kMoEOverlayRowWideFlagFoldedIntoPeer)
                                    {
                                        pkt::zeroLocalFP32Row(
                                            inv.canonical_route_contributions + dest,
                                            width);
                                    }
                                    else
                                    {
                                        pkt::copyPeerPublishedRow(
                                            slot_base,
                                            inv.canonical_route_contributions + dest,
                                            width);
                                    }
                                }
                                for (std::int32_t k = 1; k < count; ++k)
                                {
                                    if (threadIdx.x == 0u)
                                    {
                                        smem.rem.orig_slot =
                                            pkt::loadPeerPublished(packet.dispatch.original_route_slots + begin + k);
                                    }
                                    __syncthreads();
                                    const std::int32_t orig_k = smem.rem.orig_slot;
                                    if (orig_k >= 0 &&
                                        static_cast<std::size_t>(orig_k) < packet.returned.route_slot_capacity)
                                    {
                                        pkt::zeroLocalFP32Row(
                                            inv.canonical_route_contributions + static_cast<std::size_t>(orig_k) * width,
                                            width);
                                    }
                                    __syncthreads();
                                }
                            }
                            __syncthreads();
                        }
                    }
                    else
                    {
                        for (std::size_t entry = blockIdx.x; entry < live_entries; entry += gridDim.x)
                        {
                            if (threadIdx.x == 0u)
                                smem.rem.orig_slot = pkt::loadPeerPublished(packet.dispatch.original_route_slots + entry);
                            __syncthreads();
                            const std::int32_t orig = smem.rem.orig_slot;
                            if (orig >= 0 && static_cast<std::size_t>(orig) < packet.returned.route_slot_capacity)
                            {
                                const std::size_t dest = static_cast<std::size_t>(orig) * width;
                                pkt::copyPeerPublishedRow(
                                    packet.returned.canonical_route_contributions_fp32 + dest,
                                    inv.canonical_route_contributions + dest,
                                    width);
                            }
                            __syncthreads();
                        }
                    }
                }

                if (inv.retire_remote_lanes_on_final_stage)
                {
                    dev::cooperativeGridSync<1u>(inv.barrier_state);
                    for (std::uint32_t lane = blockIdx.x; lane < inv.remote_lane_count; lane += gridDim.x)
                    {
                        if (threadIdx.x == 0u)
                        {
                            const auto &packet = inv.remote_lanes[lane].packet;
                            pkt::retireOriginalNativeInvocation(MoEOverlayOriginalNativeRetireLaunch{
                                .original_invocations = packet.original_invocations,
                                .control = const_cast<MoEOverlayActivationEpochControl *>(packet.control),
                                .grant = packet.grant,
                                .endpoint = MoEOverlayActivationEndpoint::Continuation,
                                .physical_rows = packet.physical_rows,
                                .stage_ordinal = packet.stage_ordinal,
                                .retained_stage_count = packet.retained_stage_count,
                            });
                        }
                    }
                }
            }

            // =================================================================
            // Phase 0b: Colocated CPU Canonical-Route Return Tickets (0..T)
            // =================================================================
            if (inv.canonical_ticket_count > 0u)
            {
                if (blockIdx.x == 0u && threadIdx.x == 0u)
                {
                    for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
                    {
                        const auto &tk = inv.canonical_tickets[t];
                        for (;;)
                        {
                            const auto consumed = pkt::loadSystemAcquire64(&tk.control->consumed_sequence);
                            const auto published = pkt::loadSystemAcquire64(&tk.control->published_sequence);
                            if (published > consumed && published - consumed == 1u)
                                break;
                            __builtin_amdgcn_s_sleep(1u);
                        }
                    }
                }

                dev::cooperativeGridSync<2u>(inv.barrier_state);

                for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
                {
                    const auto &tk = inv.canonical_tickets[t];
                    if (tk.metadataOnly())
                        continue;
                    const auto control =
                        pkt::snapshotPeerPublishedBlockWithShared(tk.control, smem.ticket.snap_words);
                    if (threadIdx.x == 0u)
                    {
                        const auto st = static_cast<MoEOverlayCanonicalRouteTicketStatus>(control.publication_status);
                        const bool ok = moeOverlayCanonicalRouteTicketStatusSucceeded(st);
                        const bool ab = (st == MoEOverlayCanonicalRouteTicketStatus::Aborted);
                        smem.ticket.fixed_point =
                            (st == MoEOverlayCanonicalRouteTicketStatus::SuccessFixedPoint32Adaptive16) ? 1u : 0u;
                        smem.ticket.ticket_valid =
                            (ok && control.valid() && control.publicationPending() &&
                             control.residency_epoch != 0u &&
                             control.route_capacity == static_cast<std::int32_t>(tk.route_capacity) &&
                             control.d_model == tk.d_model &&
                             control.live_entry_count <= tk.route_capacity)
                                ? 1u
                                : 0u;
                        smem.ticket.live_entries =
                            (ab && control.valid() && control.publicationPending() &&
                             control.live_entry_count == 0u)
                                ? 0u
                                : control.live_entry_count;
                    }
                    __syncthreads();
                    if (smem.ticket.ticket_valid == 0u)
                    {
                        __syncthreads();
                        continue;
                    }

                    for (std::size_t entry = blockIdx.x; entry < smem.ticket.live_entries; entry += gridDim.x)
                    {
                        if (threadIdx.x == 0u)
                        {
                            smem.ticket.orig_slot = pkt::loadPeerPublished(tk.original_route_slots + entry);
                            smem.ticket.compact_slot = pkt::loadPeerPublished(tk.compact_route_slots + entry);
                        }
                        __syncthreads();
                        const std::int32_t orig_slot = smem.ticket.orig_slot;
                        const std::int32_t compact_slot = smem.ticket.compact_slot;
                        if (orig_slot < 0 || static_cast<std::size_t>(orig_slot) >= tk.route_capacity)
                        {
                            __syncthreads();
                            continue;
                        }
                        const std::size_t dest = static_cast<std::size_t>(orig_slot) * width;
                        if (smem.ticket.fixed_point != 0u)
                        {
                            if (compact_slot == kMoEOverlayCanonicalTicketZeroSlot)
                            {
                                pkt::zeroLocalFP32Row(inv.canonical_route_contributions + dest, width);
                            }
                            else if (compact_slot >= 0)
                            {
                                const bool is_wide =
                                    (compact_slot & kMoEOverlayCanonicalTicketCompactWideFlag) != 0;
                                const std::size_t src_row = static_cast<std::size_t>(
                                    compact_slot & kMoEOverlayCanonicalTicketCompactSlotMask);
                                if (src_row < tk.route_capacity)
                                {
                                    const std::size_t src_off = src_row * width;
                                    if (tk.output_fixed_point_int32_bits != 0u)
                                    {
                                        if (!is_wide)
                                        {
                                            pkt::copyPeerPublishedFixed16ToInt32Bits(
                                                reinterpret_cast<const std::int16_t *>(
                                                    tk.compact_preweighted_contributions_fp32 + src_off),
                                                inv.canonical_route_contributions + dest,
                                                width);
                                        }
                                        else
                                        {
                                            pkt::copyPeerPublishedRow(
                                                tk.compact_preweighted_contributions_fp32 + src_off,
                                                inv.canonical_route_contributions + dest,
                                                width);
                                        }
                                    }
                                    else
                                    {
                                        if (!is_wide)
                                        {
                                            pkt::copyPeerPublishedFixed16ToFP32(
                                                reinterpret_cast<const std::int16_t *>(
                                                    tk.compact_preweighted_contributions_fp32 + src_off),
                                                inv.canonical_route_contributions + dest,
                                                width);
                                        }
                                        else
                                        {
                                            pkt::copyPeerPublishedFixed32ToFP32(
                                                reinterpret_cast<const std::int32_t *>(
                                                    tk.compact_preweighted_contributions_fp32 + src_off),
                                                inv.canonical_route_contributions + dest,
                                                width);
                                        }
                                    }
                                }
                            }
                        }
                        else if (compact_slot >= 0 && static_cast<std::size_t>(compact_slot) < tk.route_capacity)
                        {
                            pkt::copyPeerPublishedRow(
                                tk.compact_preweighted_contributions_fp32 +
                                    static_cast<std::size_t>(compact_slot) * width,
                                inv.canonical_route_contributions + dest,
                                width);
                        }
                        __syncthreads();
                    }
                }

                dev::cooperativeGridSync<3u>(inv.barrier_state);

                if (blockIdx.x == 0u)
                {
                    for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
                    {
                        const auto &tk = inv.canonical_tickets[t];
                        const auto control =
                            pkt::snapshotPeerPublishedBlockWithShared(tk.control, smem.ticket.snap_words);
                        if (threadIdx.x == 0u)
                        {
                            const auto st = static_cast<MoEOverlayCanonicalRouteTicketStatus>(control.publication_status);
                            const bool ok = moeOverlayCanonicalRouteTicketStatusSucceeded(st);
                            const bool ab = (st == MoEOverlayCanonicalRouteTicketStatus::Aborted);
                            if (control.valid() && control.publicationPending() &&
                                control.route_capacity == static_cast<std::int32_t>(tk.route_capacity) &&
                                control.d_model == tk.d_model &&
                                (tk.metadataOnly() ? control.live_entry_count == 0u
                                                   : control.live_entry_count <= tk.route_capacity) &&
                                (!ok || control.residency_epoch != 0u) &&
                                (!ab || (control.residency_epoch == 0u && control.live_entry_count == 0u)) &&
                                (ok || ab))
                            {
                                pkt::storeSystemRelease64(MoEOverlayActivationTimelinePublishDeviceBinding{
                                    .signal = &tk.control->consumed_sequence,
                                    .value = control.published_sequence,
                                });
                            }
                        }
                        __syncthreads();
                    }
                }
            }

            // =================================================================
            // Phase 0c: Node-Local Continuation Peer Sparse Acquire + Stage + Validate
            // =================================================================
            if (inv.peer_count > 0u)
            {
                if (blockIdx.x == 0u)
                {
                    if (threadIdx.x == 0u)
                    {
                        *inv.validation_status = nl::raw(MoENodeLocalRouteExchangeCode::Success);
                        smem.peer.flag = 0u;
                    }
                    __syncthreads();
                    for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                    {
                        const auto lane = inv.peers[p];
                        const auto snap =
                            pkt::snapshotPeerPublishedBlockWithShared(lane.control, smem.peer.snap_words);
                        if (threadIdx.x == 0u && smem.peer.flag == 0u)
                        {
                            if (!nl::validControlSnapshot(snap, lane) || nl::laneAbortedSnapshot(snap) ||
                                snap.produced_epoch == kMoENodeLocalRouteExchangeAbortEpoch ||
                                snap.consumed_epoch == kMoENodeLocalRouteExchangeAbortEpoch)
                            {
                                *inv.validation_status = nl::raw(MoENodeLocalRouteExchangeCode::PeerAborted);
                                smem.peer.flag = 1u;
                            }
                            else
                            {
                                const std::uint64_t consumed = snap.consumed_epoch;
                                std::uint64_t produced = snap.produced_epoch;
                                while (produced != consumed + 1u)
                                {
                                    __builtin_amdgcn_s_sleep(1u);
                                    produced = pkt::loadSystemAcquire64(&lane.control->produced_epoch);
                                    if (produced == kMoENodeLocalRouteExchangeAbortEpoch || nl::laneAborted(lane))
                                    {
                                        *inv.validation_status = nl::raw(MoENodeLocalRouteExchangeCode::PeerAborted);
                                        smem.peer.flag = 1u;
                                        break;
                                    }
                                }
                            }
                        }
                        __syncthreads();
                        if (smem.peer.flag != 0u)
                            break;
                    }
                }

                dev::cooperativeGridSync<4u>(inv.barrier_state);

                // Stage non-P2P peer payloads into root VRAM + validate peer slot epochs.
                if (threadIdx.x == 0u)
                {
                    smem.peer.flag =
                        (*inv.validation_status == static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::Success)))
                            ? 1u
                            : 0u;
                }
                if (threadIdx.x < inv.peer_count && threadIdx.x < kMaxCachedPeers)
                {
                    smem.peer.cached_expected[threadIdx.x] =
                        pkt::loadSystemAcquire64(&inv.peers[threadIdx.x].control->consumed_epoch) + 1u;
                }
                __syncthreads();

                if (smem.peer.flag != 0u)
                {
                    // Stage non-P2P peers (grid-stride over owned slots per peer)
                    for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                    {
                        const auto lane = inv.peers[p];
                        if (lane.mapped_route_payload == lane.route_payload)
                            continue;
                        for (std::uint32_t slot = blockIdx.x; slot < live_slots; slot += gridDim.x)
                        {
                            if (!nl::ownsRouteSlot(
                                    inv.ownership,
                                    nl::routeParticipantForSlot(inv.domain_assignment, slot),
                                    lane.producer_participant))
                            {
                                continue;
                            }
                            const std::size_t base = static_cast<std::size_t>(slot) * width;
                            if (inv.payload_precision == MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16)
                            {
                                if (threadIdx.x == 0u)
                                {
                                    const std::uint64_t tag = pkt::loadPeerPublished(lane.slot_epochs + slot);
                                    smem.peer.snap_words[0] = ((tag & kMoENodeLocalSlotEpochFoldedZeroBit) != 0u)
                                        ? 2u
                                        : (((tag & kMoENodeLocalSlotEpochWideBit) != 0u) ? 1u : 0u);
                                }
                                __syncthreads();
                                if (smem.peer.snap_words[0] == 2u)
                                {
                                    pkt::zeroLocalFP32Row(lane.route_payload + base, width);
                                }
                                else if (smem.peer.snap_words[0] == 0u)
                                {
                                    pkt::copyPeerPublishedFixed16ToInt32Bits(
                                        reinterpret_cast<const std::int16_t *>(lane.mapped_route_payload + base),
                                        lane.route_payload + base,
                                        width);
                                }
                                else
                                {
                                    pkt::copyPeerPublishedRow(
                                        lane.mapped_route_payload + base, lane.route_payload + base, width);
                                }
                                __syncthreads();
                            }
                            else
                            {
                                pkt::copyPeerPublishedRow(
                                    lane.mapped_route_payload + base, lane.route_payload + base, width);
                            }
                        }
                    }

                    // Validate every route slot's peer epoch tag across all CTAs.
                    const std::uint32_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
                    const std::uint32_t global_stride = gridDim.x * blockDim.x;
                    const bool joint = (inv.ownership == MoENodeLocalRouteOwnership::ContinuationCohort);
                    for (std::uint32_t slot = global_tid; slot < live_slots; slot += global_stride)
                    {
                        const std::int32_t participant =
                            nl::routeParticipantForSlot(inv.domain_assignment, slot);
                        std::uint32_t first_p = 0u;
                        std::uint32_t end_p = inv.peer_count;
                        if (!joint)
                        {
                            if (participant < 0 || participant == inv.root_participant)
                                continue;
                            bool found = false;
                            for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                            {
                                if (inv.peers[p].producer_participant == participant)
                                {
                                    first_p = p;
                                    end_p = p + 1u;
                                    found = true;
                                    break;
                                }
                            }
                            if (!found)
                                continue;
                        }
                        for (std::uint32_t p = first_p; p < end_p; ++p)
                        {
                            const auto &peer = inv.peers[p];
                            const std::uint64_t expected =
                                p < kMaxCachedPeers
                                    ? smem.peer.cached_expected[p]
                                    : (pkt::loadSystemAcquire64(&peer.control->consumed_epoch) + 1u);
                            const std::uint64_t observed =
                                pkt::loadPeerPublished(peer.slot_epochs + slot) & ~kMoENodeLocalSlotEpochFlagsMask;
                            if ((observed == expected) == (participant >= 0))
                                continue;
                            atomicCAS(
                                reinterpret_cast<unsigned int *>(inv.validation_status),
                                nl::raw(MoENodeLocalRouteExchangeCode::Success),
                                nl::raw(MoENodeLocalRouteExchangeCode::RouteAssignmentMismatch));
                        }
                    }
                }
            }

            // Phase 0d: If fusing mapped dense broadcast, wait for every peer to ack previous dense epoch.
            if (inv.fuse_mapped_dense_broadcast && blockIdx.x == 0u && threadIdx.x == 0u)
            {
                const auto *ctrl = inv.dense_pub.control;
                const auto *dpeers = inv.dense_pub.peers;
                if (ctrl != nullptr && dpeers != nullptr)
                {
                    const std::uint64_t produced = pkt::loadSystemAcquire64(&ctrl->produced_epoch);
                    if (produced != kMoENodeLocalRouteExchangeAbortEpoch)
                    {
                        for (std::uint32_t p = 0u; p < inv.dense_pub.peer_count; ++p)
                        {
                            for (;;)
                            {
                                const std::uint64_t ack = pkt::loadSystemAcquire64(&dpeers[p].consumed_epoch);
                                if (ack == produced || ack == kMoENodeLocalRouteExchangeAbortEpoch)
                                    break;
                                __builtin_amdgcn_s_sleep(1u);
                            }
                        }
                    }
                }
            }

            // Synchronize ALL Phase-0 materializations & peer staging before Phase-1 fold!
            dev::cooperativeGridSync<5u>(inv.barrier_state);

            // =================================================================
            // Phase 1: Deterministic Ascending 0..top_k-1 Fold + Optional SharedGate
            // =================================================================
            const bool validation_ok =
                (inv.peer_count == 0u) ||
                (*inv.validation_status ==
                 static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::Success)));
            const bool fixed_point_fold =
                (inv.peer_count > 0u) &&
                (inv.payload_precision == MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16) &&
                (inv.ownership != MoENodeLocalRouteOwnership::ContinuationCohort);

            auto *cached_peers =
                reinterpret_cast<MoENodeLocalRoutePeerDeviceBinding *>(smem.fold.peers_bytes);
            if (inv.peer_count > 0u && threadIdx.x < inv.peer_count && threadIdx.x < kMaxCachedPeers)
                cached_peers[threadIdx.x] = inv.peers[threadIdx.x];
            __syncthreads();

            int effective_rows = static_cast<int>(inv.physical_rows);
            if (inv.live_rows)
            {
                const int raw_live = *inv.live_rows;
                effective_rows = raw_live < 0 ? 0
                                              : (raw_live > static_cast<int>(inv.physical_rows)
                                                     ? static_cast<int>(inv.physical_rows)
                                                     : raw_live);
            }

            for (std::uint32_t row = blockIdx.x; row < inv.physical_rows; row += gridDim.x)
            {
                const std::size_t row_out_base = static_cast<std::size_t>(row) * width;
                if (!validation_ok)
                {
                    const float qnan = __int_as_float(0x7fc00000);
                    for (std::size_t col = threadIdx.x; col < width; col += blockDim.x)
                        inv.routed_output[row_out_base + col] = qnan;
                }
                else if (inv.peer_count == 0u)
                {
                    // Root-only or NativeCollective-reduced canonical_route_contributions:
                    // exact ascending 0..top_k-1 FP32 sum.
                    for (std::size_t col = threadIdx.x; col < width; col += blockDim.x)
                    {
                        float sum = 0.0f;
#pragma unroll 1
                        for (std::uint32_t r = 0u; r < inv.top_k; ++r)
                        {
                            const std::size_t elem =
                                static_cast<std::size_t>(row * inv.top_k + r) * width + col;
                            sum = __fadd_rn(sum, inv.canonical_route_contributions[elem]);
                        }
                        inv.routed_output[row_out_base + col] = sum;
                    }
                }
                else if (fixed_point_fold && inv.top_k <= 32u)
                {
                    if (threadIdx.x < inv.top_k)
                    {
                        const std::uint32_t slot = row * inv.top_k + threadIdx.x;
                        const std::int32_t participant =
                            nl::routeParticipantForSlot(inv.domain_assignment, slot);
                        const std::size_t slot_base = static_cast<std::size_t>(slot) * width;
                        std::uint8_t kind = 0u;
                        const void *ptr = nullptr;
                        if (participant == inv.root_participant)
                        {
                            kind = 1u;
                            ptr = inv.canonical_route_contributions + slot_base;
                        }
                        else if (participant < 0 &&
                                 inv.external_route_source ==
                                     MoEExternalCanonicalRouteSource::RootCanonicalRouteBank)
                        {
                            kind = 2u;
                            ptr = inv.canonical_route_contributions + slot_base;
                        }
                        else if (participant >= 0)
                        {
                            const auto *peer = findPeerInCached(inv, cached_peers, participant);
                            if (peer)
                            {
                                ptr = peer->route_payload + slot_base;
                                if (peer->mapped_route_payload == peer->route_payload)
                                {
                                    const std::uint64_t tag = pkt::loadPeerPublished(peer->slot_epochs + slot);
                                    if ((tag & kMoENodeLocalSlotEpochFoldedZeroBit) != 0u)
                                        kind = 0u;
                                    else
                                        kind = ((tag & kMoENodeLocalSlotEpochWideBit) != 0u) ? 4u : 3u;
                                }
                                else
                                {
                                    kind = 5u;
                                }
                            }
                        }
                        smem.fold.route_kind[threadIdx.x] = kind;
                        smem.fold.route_ptr[threadIdx.x] = ptr;
                    }
                    __syncthreads();

                    if ((width & 3u) == 0u)
                    {
                        const std::size_t vecs = width >> 2u;
                        auto *out4 = reinterpret_cast<float4 *>(inv.routed_output + row_out_base);
                        for (std::size_t vc = threadIdx.x; vc < vecs; vc += blockDim.x)
                        {
                            const std::size_t col4 = vc << 2u;
                            std::int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
#pragma unroll 1
                            for (std::uint32_t r = 0u; r < inv.top_k; ++r)
                            {
                                const std::uint8_t kind = smem.fold.route_kind[r];
                                const void *ptr = smem.fold.route_ptr[r];
                                if (kind == 1u)
                                {
                                    const float4 v = reinterpret_cast<const float4 *>(ptr)[vc];
                                    a0 += pkt::quantizePrefillFixed32(v.x);
                                    a1 += pkt::quantizePrefillFixed32(v.y);
                                    a2 += pkt::quantizePrefillFixed32(v.z);
                                    a3 += pkt::quantizePrefillFixed32(v.w);
                                }
                                else if (kind == 2u || kind == 5u)
                                {
                                    const int4 v = reinterpret_cast<const int4 *>(ptr)[vc];
                                    a0 += v.x;
                                    a1 += v.y;
                                    a2 += v.z;
                                    a3 += v.w;
                                }
                                else if (kind == 3u)
                                {
                                    const auto *s16 = static_cast<const std::int16_t *>(ptr) + col4;
                                    a0 += static_cast<std::int32_t>(pkt::loadPeerPublished(s16 + 0u));
                                    a1 += static_cast<std::int32_t>(pkt::loadPeerPublished(s16 + 1u));
                                    a2 += static_cast<std::int32_t>(pkt::loadPeerPublished(s16 + 2u));
                                    a3 += static_cast<std::int32_t>(pkt::loadPeerPublished(s16 + 3u));
                                }
                                else if (kind == 4u)
                                {
                                    const float4 vf = pkt::loadPeerPublishedFloat4(
                                        reinterpret_cast<const float4 *>(ptr) + vc);
                                    int4 vi{};
                                    __builtin_memcpy(&vi, &vf, sizeof(vi));
                                    a0 += vi.x;
                                    a1 += vi.y;
                                    a2 += vi.z;
                                    a3 += vi.w;
                                }
                            }
                            constexpr float kInv = pkt::kMoEPrefillFixedPointInvScale;
                            out4[vc] = make_float4(
                                static_cast<float>(a0) * kInv,
                                static_cast<float>(a1) * kInv,
                                static_cast<float>(a2) * kInv,
                                static_cast<float>(a3) * kInv);
                        }
                    }
                    else
                    {
                        for (std::size_t col = threadIdx.x; col < width; col += blockDim.x)
                        {
                            std::int32_t acc = 0;
#pragma unroll 1
                            for (std::uint32_t r = 0u; r < inv.top_k; ++r)
                            {
                                const std::uint8_t kind = smem.fold.route_kind[r];
                                const void *ptr = smem.fold.route_ptr[r];
                                if (kind == 1u)
                                {
                                    acc += pkt::quantizePrefillFixed32(static_cast<const float *>(ptr)[col]);
                                }
                                else if (kind == 2u || kind == 5u)
                                {
                                    std::int32_t q = 0;
                                    const float raw_v = static_cast<const float *>(ptr)[col];
                                    __builtin_memcpy(&q, &raw_v, sizeof(q));
                                    acc += q;
                                }
                                else if (kind == 3u)
                                {
                                    acc += static_cast<std::int32_t>(
                                        pkt::loadPeerPublished(static_cast<const std::int16_t *>(ptr) + col));
                                }
                                else if (kind == 4u)
                                {
                                    std::int32_t q = 0;
                                    const float raw_v =
                                        pkt::loadPeerPublished(static_cast<const float *>(ptr) + col);
                                    __builtin_memcpy(&q, &raw_v, sizeof(q));
                                    acc += q;
                                }
                            }
                            inv.routed_output[row_out_base + col] =
                                static_cast<float>(acc) * pkt::kMoEPrefillFixedPointInvScale;
                        }
                    }
                }
                else
                {
                    // Exact FP32 fold (ContinuationCohort or ExclusiveParticipant).
                    for (std::size_t col = threadIdx.x; col < width; col += blockDim.x)
                    {
                        float sum = 0.0f;
#pragma unroll 1
                        for (std::uint32_t r = 0u; r < inv.top_k; ++r)
                        {
                            const std::uint32_t slot = row * inv.top_k + r;
                            const std::int32_t participant =
                                nl::routeParticipantForSlot(inv.domain_assignment, slot);
                            const std::size_t elem = static_cast<std::size_t>(slot) * width + col;
                            float contribution = 0.0f;
                            if (inv.ownership == MoENodeLocalRouteOwnership::ContinuationCohort &&
                                participant >= 0)
                            {
                                const float local = inv.canonical_route_contributions[elem];
                                bool added_root = false;
                                bool added_operand = false;
                                for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                                {
                                    const auto &peer =
                                        (p < kMaxCachedPeers) ? cached_peers[p] : inv.peers[p];
                                    if (!added_root && inv.root_participant < peer.producer_participant)
                                    {
                                        contribution = added_operand
                                                           ? device_fp32_contract::add(contribution, local)
                                                           : local;
                                        added_root = true;
                                        added_operand = true;
                                    }
                                    const float partial =
                                        (peer.mapped_route_payload == peer.route_payload)
                                            ? pkt::loadPeerPublished(peer.route_payload + elem)
                                            : peer.route_payload[elem];
                                    contribution = added_operand
                                                       ? device_fp32_contract::add(contribution, partial)
                                                       : partial;
                                    added_operand = true;
                                }
                                if (!added_root)
                                    contribution = device_fp32_contract::add(contribution, local);
                                contribution =
                                    device_fp32_contract::multiply(contribution, inv.cohort_route_weights[slot]);
                            }
                            else if (participant == inv.root_participant ||
                                     (participant < 0 &&
                                      inv.external_route_source ==
                                          MoEExternalCanonicalRouteSource::RootCanonicalRouteBank))
                            {
                                contribution = inv.canonical_route_contributions[elem];
                            }
                            else if (participant >= 0)
                            {
                                const auto *peer = findPeerInCached(inv, cached_peers, participant);
                                if (peer)
                                {
                                    contribution =
                                        (peer->mapped_route_payload == peer->route_payload)
                                            ? pkt::loadPeerPublished(peer->route_payload + elem)
                                            : peer->route_payload[elem];
                                }
                            }
                            sum = __fadd_rn(sum, contribution);
                        }
                        inv.routed_output[row_out_base + col] = sum;
                    }
                }

                // Optional fused SharedExpertGate on this exact row (0-ULP identical to SharedExpertGateStage!).
                if (inv.fuse_shared_expert_gate)
                {
                    __syncthreads();
                    if (static_cast<int>(row) >= effective_rows)
                    {
                        for (std::size_t col = threadIdx.x; col < width; col += blockDim.x)
                        {
                            inv.shared_output[row_out_base + col] = 0.0f;
                            inv.combined_output[row_out_base + col] = 0.0f;
                        }
                    }
                    else
                    {
                        const float *x = inv.shared_gate_input + row_out_base;
                        const float gate = rocm::moe_shared_gate::gateValue256(
                            x, inv.shared_gate_weights, static_cast<int>(inv.d_model), smem.fold.gate_warp_sums);
                        float *dense_dst = inv.fuse_mapped_dense_broadcast
                                               ? (inv.dense_pub.payload + row_out_base)
                                               : nullptr;
                        if (inv.fuse_peer_shared_reduce && inv.peer_count > 0u)
                        {
                            for (std::size_t col = threadIdx.x; col < width; col += blockDim.x)
                            {
                                const std::size_t elem = row_out_base + col;
                                const float root_s = inv.shared_output[elem];
                                float reduced_s = 0.0f;
                                bool added_root = false;
                                bool added_any = false;
                                for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                                {
                                    const auto &peer =
                                        (p < kMaxCachedPeers) ? cached_peers[p] : inv.peers[p];
                                    if (!added_root && inv.root_participant < peer.producer_participant)
                                    {
                                        reduced_s = added_any ? device_fp32_contract::add(reduced_s, root_s) : root_s;
                                        added_root = true;
                                        added_any = true;
                                    }
                                    const float *p_src =
                                        (peer.mapped_shared_payload == peer.shared_payload)
                                            ? peer.shared_payload
                                            : peer.mapped_shared_payload;
                                    const float ps = pkt::loadPeerPublished(p_src + elem);
                                    reduced_s = added_any ? device_fp32_contract::add(reduced_s, ps) : ps;
                                    added_any = true;
                                }
                                if (!added_root)
                                    reduced_s = added_any ? device_fp32_contract::add(reduced_s, root_s) : root_s;
                                const float gated = device_fp32_contract::multiply(gate, reduced_s);
                                const float comb =
                                    device_fp32_contract::add(inv.routed_output[elem], gated);
                                inv.shared_output[elem] = gated;
                                inv.combined_output[elem] = comb;
                                if (dense_dst != nullptr)
                                    dense_dst[col] = comb;
                            }
                        }
                        else if ((width & 3u) == 0u)
                        {
                            const std::size_t d4 = width >> 2u;
                            auto *sh4 = reinterpret_cast<float4 *>(inv.shared_output + row_out_base);
                            const auto *rt4 = reinterpret_cast<const float4 *>(inv.routed_output + row_out_base);
                            auto *cb4 = reinterpret_cast<float4 *>(inv.combined_output + row_out_base);
                            auto *dn4 = dense_dst != nullptr ? reinterpret_cast<float4 *>(dense_dst) : nullptr;
                            for (std::size_t i = threadIdx.x; i < d4; i += blockDim.x)
                            {
                                const float4 s = sh4[i];
                                const float4 r = rt4[i];
                                const float4 gated = make_float4(
                                    device_fp32_contract::multiply(gate, s.x),
                                    device_fp32_contract::multiply(gate, s.y),
                                    device_fp32_contract::multiply(gate, s.z),
                                    device_fp32_contract::multiply(gate, s.w));
                                const float4 comb = make_float4(
                                    device_fp32_contract::add(r.x, gated.x),
                                    device_fp32_contract::add(r.y, gated.y),
                                    device_fp32_contract::add(r.z, gated.z),
                                    device_fp32_contract::add(r.w, gated.w));
                                sh4[i] = gated;
                                cb4[i] = comb;
                                if (dn4 != nullptr)
                                    dn4[i] = comb;
                            }
                        }
                        else
                        {
                            for (std::size_t col = threadIdx.x; col < width; col += blockDim.x)
                            {
                                const float gated = device_fp32_contract::multiply(
                                    gate, inv.shared_output[row_out_base + col]);
                                const float comb =
                                    device_fp32_contract::add(inv.routed_output[row_out_base + col], gated);
                                inv.shared_output[row_out_base + col] = gated;
                                inv.combined_output[row_out_base + col] = comb;
                                if (dense_dst != nullptr)
                                    dense_dst[col] = comb;
                            }
                        }
                    }
                }
                __syncthreads();
            }

            // =================================================================
            // Phase 2: Peer Release-Acknowledge + Fused Dense Broadcast Release
            // =================================================================
            if (inv.peer_count > 0u || inv.fuse_mapped_dense_broadcast)
            {
                if (inv.fuse_mapped_dense_broadcast)
                    __threadfence_system();
                dev::cooperativeGridSync<6u>(inv.barrier_state);
                if (blockIdx.x == 0u)
                {
                    if (inv.peer_count > 0u)
                    {
                        const auto status = static_cast<MoENodeLocalRouteExchangeCode>(*inv.validation_status);
                        for (std::uint32_t p = threadIdx.x; p < inv.peer_count; p += blockDim.x)
                        {
                            auto lane = inv.peers[p];
                            const std::uint64_t produced = pkt::loadSystemAcquire64(&lane.control->produced_epoch);
                            if (status != MoENodeLocalRouteExchangeCode::Success)
                            {
                                nl::abortLane(lane, status, produced);
                            }
                            else
                            {
                                __threadfence_system();
                                nl::storeSystemRelease64(&lane.control->consumed_epoch, produced);
                            }
                        }
                    }
                    if (inv.fuse_mapped_dense_broadcast && threadIdx.x == 0u &&
                        inv.dense_pub.control != nullptr)
                    {
                        const std::uint64_t produced =
                            pkt::loadSystemAcquire64(&inv.dense_pub.control->produced_epoch);
                        if (produced != kMoENodeLocalRouteExchangeAbortEpoch &&
                            produced + 1u != kMoENodeLocalRouteExchangeAbortEpoch)
                        {
                            __threadfence_system();
                            nl::storeSystemRelease64(&inv.dense_pub.control->produced_epoch, produced + 1u);
                        }
                    }
                }
            }
        }

        unsigned resolveCooperativeGrid(int device_ordinal, const void *kernel_fn, unsigned desired_blocks)
        {
            if (hipSetDevice(device_ordinal) != hipSuccess)
                throw std::runtime_error("ROCmMappedOverlayReturnFoldGate failed hipSetDevice");
            const auto &hw = rocmHardwareMetadata().at(device_ordinal);
            int max_active_per_cu = 0;
            if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_active_per_cu, kernel_fn, static_cast<int>(kBlockThreads), 0u) != hipSuccess ||
                max_active_per_cu <= 0)
            {
                throw std::runtime_error("ROCmMappedOverlayReturnFoldGate occupancy query failed");
            }
            // Reserve CUs for concurrent co-residency (Dynamic controller/telemetry streams & RCCL),
            // matching `NativeCoResidencyReservation::reserveProcessors(6u)` across all persistent
            // ROCm TieredOverlay megakernels so full-CU cooperative launches cannot deadlock background streams.
            // Also enforce the Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation
            // deadlock guard (`rocmSafe1WGPerCUPersistentCUs`, 56 = 4 x 14) on 1-WG/CU cooperative launches.
            const unsigned cus = static_cast<unsigned>(hw.compute_units);
            const unsigned safe_cus = (max_active_per_cu == 1)
                ? static_cast<unsigned>(rocmSafe1WGPerCUPersistentCUs(hw))
                : cus;
            const unsigned reserved_cus = (cus > 8u) ? 6u : ((cus > 4u) ? 4u : 0u);
            const unsigned usable_cus = std::min(safe_cus, std::max(1u, cus - reserved_cus));
            const unsigned max_resident = usable_cus * static_cast<unsigned>(max_active_per_cu);
            if (max_resident == 0u)
                throw std::runtime_error("ROCmMappedOverlayReturnFoldGate zero resident grid");
            return std::max(1u, std::min(max_resident, std::max(1u, desired_blocks)));
        }

        void checkKernelZeroSpills(int device_ordinal, const void *kernel_fn, const char *label)
        {
            if (hipSetDevice(device_ordinal) != hipSuccess)
                throw std::runtime_error(std::string(label) + ": hipSetDevice failed");
            hipFuncAttributes attr{};
            if (hipFuncGetAttributes(&attr, kernel_fn) != hipSuccess)
                throw std::runtime_error(std::string(label) + ": hipFuncGetAttributes failed");
            if (attr.localSizeBytes != 0u)
            {
                throw std::runtime_error(
                    std::string(label) + ": non-zero private/local memory (" +
                    std::to_string(attr.localSizeBytes) + " B)");
            }
        }
    } // namespace

    MappedOverlayReturnFoldGateAdmission prepareROCmMappedOverlayReturnFoldGate(
        DeviceId device,
        const MappedOverlayReturnFoldGateInvocation &invocation,
        std::uint64_t workspace_generation)
    {
        if (!device.is_rocm() || workspace_generation == 0u || isGraphCaptureActive() ||
            invocation.physical_rows == 0u || invocation.top_k == 0u || invocation.d_model == 0u ||
            !invocation.canonical_route_contributions || !invocation.routed_output ||
            !invocation.barrier_state ||
            invocation.canonical_ticket_count > kMaxInlineCanonicalTickets ||
            (invocation.remote_lane_count > 0u &&
             (!invocation.remote_lanes || !invocation.remote_lane_valid)) ||
            (invocation.peer_count > 0u &&
             (!invocation.peers || !invocation.validation_status ||
              !invocation.domain_assignment.validFor(invocation.physical_rows * invocation.top_k))) ||
            (invocation.peer_count > 0u &&
             invocation.ownership == MoENodeLocalRouteOwnership::ContinuationCohort &&
             (!invocation.cohort_route_weights ||
              invocation.cohort_route_capacity < invocation.physical_rows * invocation.top_k)) ||
            (invocation.fuse_shared_expert_gate &&
             (!invocation.shared_gate_input || !invocation.shared_gate_weights ||
              !invocation.shared_output || !invocation.combined_output)) ||
            (invocation.fuse_peer_shared_reduce &&
             (!invocation.fuse_shared_expert_gate || invocation.peer_count == 0u)) ||
            (invocation.fuse_mapped_dense_broadcast &&
             (!invocation.fuse_shared_expert_gate || !invocation.dense_pub.control ||
              !invocation.dense_pub.peers || !invocation.dense_pub.payload ||
              invocation.dense_pub.peer_count == 0u ||
              invocation.dense_pub.element_capacity <
                  static_cast<std::uint64_t>(invocation.physical_rows) *
                      static_cast<std::uint64_t>(invocation.d_model))))
        {
            throw std::invalid_argument("ROCmMappedOverlayReturnFoldGate invalid invocation contract");
        }

        const void *fn = reinterpret_cast<const void *>(rocmMappedOverlayReturnFoldGateKernel);
        checkKernelZeroSpills(device.ordinal, fn, "ROCmMappedOverlayReturnFoldGate");
        const unsigned desired = std::max({
            invocation.physical_rows,
            invocation.remote_lane_count,
            invocation.peer_count > 0u ? std::min(256u, invocation.physical_rows * invocation.top_k) : 1u,
        });
        const unsigned grid = resolveCooperativeGrid(device.ordinal, fn, desired);
        return MappedOverlayReturnFoldGateAdmission{
            .device = device,
            .generation = workspace_generation,
            .invocation = invocation,
            .grid_blocks = grid,
            .block_threads = kBlockThreads,
        };
    }

    void launchROCmMappedOverlayReturnFoldGate(
        const MappedOverlayReturnFoldGateAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation)
    {
        if (!admission.device.is_rocm() || admission.grid_blocks == 0u ||
            admission.generation != workspace_generation ||
            reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        {
            throw std::invalid_argument("ROCmMappedOverlayReturnFoldGate invalid launch context");
        }
        if (hipSetDevice(admission.device.ordinal) != hipSuccess)
            throw std::runtime_error("ROCmMappedOverlayReturnFoldGate hipSetDevice failed");
        MappedOverlayReturnFoldGateInvocation inv = admission.invocation;
        void *args[] = {&inv};
        const hipError_t st = hipLaunchCooperativeKernel(
            reinterpret_cast<const void *>(rocmMappedOverlayReturnFoldGateKernel),
            dim3(admission.grid_blocks),
            dim3(admission.block_threads),
            args,
            0u,
            reinterpret_cast<hipStream_t>(stream));
        if (st != hipSuccess)
        {
            throw std::runtime_error(
                "ROCmMappedOverlayReturnFoldGate launch failed: " + std::string(hipGetErrorString(st)));
        }
    }

    MappedOverlayPeerPublishAdmission prepareROCmMappedOverlayPeerPublish(
        DeviceId device,
        const MoENodeLocalRoutePublishLaunch &launch,
        std::uint32_t *barrier_state,
        std::uint64_t workspace_generation,
        const float *shared_output,
        const std::int32_t *live_rows,
        std::uint32_t physical_rows)
    {
        if (!device.is_rocm() || workspace_generation == 0u || isGraphCaptureActive() ||
            !launch.valid() || !barrier_state ||
            (shared_output != nullptr && (physical_rows == 0u || !launch.lane.shared_payload)))
        {
            throw std::invalid_argument("ROCmMappedOverlayPeerPublish invalid contract");
        }
        const void *fn = reinterpret_cast<const void *>(rocmMappedOverlayPeerPublishKernel);
        checkKernelZeroSpills(device.ordinal, fn, "ROCmMappedOverlayPeerPublish");
        const unsigned desired = std::max({
            1u,
            std::min(256u, launch.live_route_slots),
            shared_output != nullptr ? std::min(256u, physical_rows) : 1u,
        });
        const unsigned grid = resolveCooperativeGrid(device.ordinal, fn, desired);
        return MappedOverlayPeerPublishAdmission{
            .device = device,
            .generation = workspace_generation,
            .launch = launch,
            .shared_output = shared_output,
            .live_rows = live_rows,
            .physical_rows = physical_rows,
            .barrier_state = barrier_state,
            .grid_blocks = grid,
            .block_threads = kBlockThreads,
        };
    }

    void launchROCmMappedOverlayPeerPublish(
        const MappedOverlayPeerPublishAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation)
    {
        if (!admission.device.is_rocm() || admission.grid_blocks == 0u ||
            admission.generation != workspace_generation ||
            reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        {
            throw std::invalid_argument("ROCmMappedOverlayPeerPublish invalid launch context");
        }
        if (hipSetDevice(admission.device.ordinal) != hipSuccess)
            throw std::runtime_error("ROCmMappedOverlayPeerPublish hipSetDevice failed");
        MoENodeLocalRoutePublishLaunch l = admission.launch;
        const float *sh = admission.shared_output;
        const std::int32_t *lr = admission.live_rows;
        std::uint32_t pr = admission.physical_rows;
        std::uint32_t *b = admission.barrier_state;
        void *args[] = {&l, &sh, &lr, &pr, &b};
        const hipError_t st = hipLaunchCooperativeKernel(
            reinterpret_cast<const void *>(rocmMappedOverlayPeerPublishKernel),
            dim3(admission.grid_blocks),
            dim3(admission.block_threads),
            args,
            0u,
            reinterpret_cast<hipStream_t>(stream));
        if (st != hipSuccess)
        {
            throw std::runtime_error(
                "ROCmMappedOverlayPeerPublish launch failed: " + std::string(hipGetErrorString(st)));
        }
    }

    MappedOverlayPeerReceiveCombinedAdmission prepareROCmMappedOverlayPeerReceiveCombined(
        DeviceId device,
        const MappedOverlayPeerReceiveCombinedInvocation &invocation,
        std::uint64_t workspace_generation)
    {
        if (!device.is_rocm() || workspace_generation == 0u || isGraphCaptureActive() ||
            invocation.physical_rows == 0u || invocation.d_model == 0u ||
            !invocation.combined_output || !invocation.barrier_state ||
            !invocation.dense_pub.control || !invocation.dense_pub.local_peer ||
            !invocation.dense_pub.payload ||
            invocation.dense_pub.element_capacity <
                static_cast<std::uint64_t>(invocation.physical_rows) *
                    static_cast<std::uint64_t>(invocation.d_model))
        {
            throw std::invalid_argument("ROCmMappedOverlayPeerReceiveCombined invalid contract");
        }
        const void *fn = reinterpret_cast<const void *>(rocmMappedOverlayPeerReceiveCombinedKernel);
        checkKernelZeroSpills(device.ordinal, fn, "ROCmMappedOverlayPeerReceiveCombined");
        const unsigned desired = std::max(1u, std::min(256u, invocation.physical_rows));
        const unsigned grid = resolveCooperativeGrid(device.ordinal, fn, desired);
        return MappedOverlayPeerReceiveCombinedAdmission{
            .device = device,
            .generation = workspace_generation,
            .invocation = invocation,
            .grid_blocks = grid,
            .block_threads = kBlockThreads,
        };
    }

    void launchROCmMappedOverlayPeerReceiveCombined(
        const MappedOverlayPeerReceiveCombinedAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation)
    {
        if (!admission.device.is_rocm() || admission.grid_blocks == 0u ||
            admission.generation != workspace_generation ||
            reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        {
            throw std::invalid_argument("ROCmMappedOverlayPeerReceiveCombined invalid launch context");
        }
        if (hipSetDevice(admission.device.ordinal) != hipSuccess)
            throw std::runtime_error("ROCmMappedOverlayPeerReceiveCombined hipSetDevice failed");
        MappedOverlayPeerReceiveCombinedInvocation inv = admission.invocation;
        void *args[] = {&inv};
        const hipError_t st = hipLaunchCooperativeKernel(
            reinterpret_cast<const void *>(rocmMappedOverlayPeerReceiveCombinedKernel),
            dim3(admission.grid_blocks),
            dim3(admission.block_threads),
            args,
            0u,
            reinterpret_cast<hipStream_t>(stream));
        if (st != hipSuccess)
        {
            throw std::runtime_error(
                "ROCmMappedOverlayPeerReceiveCombined launch failed: " + std::string(hipGetErrorString(st)));
        }
    }

    MappedOverlayDispatchBatchAdmission prepareROCmMappedOverlayDispatchPackBatch(
        DeviceId device,
        const MappedOverlayDispatchBatchLane *lanes,
        std::uint32_t lane_count,
        std::uint32_t physical_rows,
        std::uint32_t *barrier_state,
        std::uint64_t workspace_generation)
    {
        if (!device.is_rocm() || workspace_generation == 0u || isGraphCaptureActive() ||
            !lanes || lane_count == 0u || physical_rows == 0u || !barrier_state)
        {
            throw std::invalid_argument("ROCmMappedOverlayDispatchPackBatch invalid contract");
        }
        const void *fn = reinterpret_cast<const void *>(rocmMappedOverlayDispatchPackBatchKernel);
        checkKernelZeroSpills(device.ordinal, fn, "ROCmMappedOverlayDispatchPackBatch");
        const unsigned desired = std::max(lane_count, physical_rows);
        const unsigned grid = resolveCooperativeGrid(device.ordinal, fn, desired);
        return MappedOverlayDispatchBatchAdmission{
            .device = device,
            .generation = workspace_generation,
            .lanes = lanes,
            .lane_count = lane_count,
            .physical_rows = physical_rows,
            .barrier_state = barrier_state,
            .grid_blocks = grid,
            .block_threads = kBlockThreads,
        };
    }

    void launchROCmMappedOverlayDispatchPackBatch(
        const MappedOverlayDispatchBatchAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation)
    {
        if (!admission.device.is_rocm() || admission.grid_blocks == 0u ||
            admission.generation != workspace_generation ||
            reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        {
            throw std::invalid_argument("ROCmMappedOverlayDispatchPackBatch invalid launch context");
        }
        if (hipSetDevice(admission.device.ordinal) != hipSuccess)
            throw std::runtime_error("ROCmMappedOverlayDispatchPackBatch hipSetDevice failed");
        const MappedOverlayDispatchBatchLane *lanes = admission.lanes;
        std::uint32_t lane_count = admission.lane_count;
        std::uint32_t physical_rows = admission.physical_rows;
        std::uint32_t *barrier = admission.barrier_state;
        void *args[] = {&lanes, &lane_count, &physical_rows, &barrier};
        const hipError_t st = hipLaunchCooperativeKernel(
            reinterpret_cast<const void *>(rocmMappedOverlayDispatchPackBatchKernel),
            dim3(admission.grid_blocks),
            dim3(admission.block_threads),
            args,
            0u,
            reinterpret_cast<hipStream_t>(stream));
        if (st != hipSuccess)
        {
            throw std::runtime_error(
                "ROCmMappedOverlayDispatchPackBatch launch failed: " + std::string(hipGetErrorString(st)));
        }
    }

    bool launchROCmMappedOverlayBeginOriginalInvocationBatch(
        const MoEOverlayOriginalNativeBeginLaunch *device_launches,
        std::uint32_t lane_count,
        int device_ordinal,
        void *stream)
    {
        if (!device_launches || lane_count == 0u || device_ordinal < 0 ||
            reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
            hipSetDevice(device_ordinal) != hipSuccess)
        {
            return false;
        }
        hipLaunchKernelGGL(
            rocmMappedOverlayBeginOriginalInvocationBatchKernel,
            dim3(lane_count),
            dim3(64u),
            0u,
            reinterpret_cast<hipStream_t>(stream),
            device_launches,
            lane_count);
        return hipGetLastError() == hipSuccess;
    }

} // namespace llaminar2::rocm::mapped_overlay_return_fold_gate
