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

#include <hip/hip_fp16.h>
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

        /**
         * @brief Publish FP16x8 dense combined vector either via ROCm direct-P2P PeerPush
         *        (posted writes into each peer's own local PeerCoherent VRAM) or mapped host payload.
         */
        __device__ __forceinline__ void storeDensePubFP16x8(
            const MappedOverlayReturnFoldGateInvocation &inv,
            std::size_t row_half2_offset,
            std::size_t v8,
            uint4 packed) noexcept
        {
            if (inv.dense_pub_peer_push_payloads != nullptr)
            {
#pragma unroll 1
                for (std::uint32_t p = 0u; p < inv.dense_pub.peer_count; ++p)
                {
                    reinterpret_cast<uint4 *>(
                        reinterpret_cast<__half2 *>(inv.dense_pub_peer_push_payloads[p]) +
                        row_half2_offset)[v8] = packed;
                }
            }
            else
            {
                reinterpret_cast<uint4 *>(
                    reinterpret_cast<__half2 *>(inv.dense_pub.payload) + row_half2_offset)[v8] = packed;
            }
        }

        __device__ __forceinline__ void storeDensePubFP16x4(
            const MappedOverlayReturnFoldGateInvocation &inv,
            std::size_t row_half2_offset,
            std::size_t vc,
            uint2 packed) noexcept
        {
            if (inv.dense_pub_peer_push_payloads != nullptr)
            {
#pragma unroll 1
                for (std::uint32_t p = 0u; p < inv.dense_pub.peer_count; ++p)
                {
                    reinterpret_cast<uint2 *>(
                        reinterpret_cast<__half2 *>(inv.dense_pub_peer_push_payloads[p]) +
                        row_half2_offset)[vc] = packed;
                }
            }
            else
            {
                reinterpret_cast<uint2 *>(
                    reinterpret_cast<__half2 *>(inv.dense_pub.payload) + row_half2_offset)[vc] = packed;
            }
        }

        __device__ __forceinline__ void storeDensePubFP32x4(
            const MappedOverlayReturnFoldGateInvocation &inv,
            std::size_t row_out_base,
            std::size_t vc,
            float4 val) noexcept
        {
            if (inv.dense_pub_peer_push_payloads != nullptr)
            {
#pragma unroll 1
                for (std::uint32_t p = 0u; p < inv.dense_pub.peer_count; ++p)
                {
                    reinterpret_cast<float4 *>(
                        inv.dense_pub_peer_push_payloads[p] + row_out_base)[vc] = val;
                }
            }
            else
            {
                reinterpret_cast<float4 *>(inv.dense_pub.payload + row_out_base)[vc] = val;
            }
        }

        __device__ __forceinline__ void storeDensePubFP32Scalar(
            const MappedOverlayReturnFoldGateInvocation &inv,
            std::size_t row_out_base,
            std::size_t col,
            float val) noexcept
        {
            if (inv.dense_pub_peer_push_payloads != nullptr)
            {
#pragma unroll 1
                for (std::uint32_t p = 0u; p < inv.dense_pub.peer_count; ++p)
                    inv.dense_pub_peer_push_payloads[p][row_out_base + col] = val;
            }
            else
            {
                inv.dense_pub.payload[row_out_base + col] = val;
            }
        }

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
            std::uint32_t width,
            bool use_q8_wire,
            pkt::Q8DispatchWireScratch &q8_scratch) noexcept
        {
            if (use_q8_wire && (width & 31u) == 0u && blockDim.x >= 96u &&
                (((reinterpret_cast<std::uintptr_t>(src_row) |
                   reinterpret_cast<std::uintptr_t>(dst_row)) & 15u) == 0u))
            {
                pkt::packRowFP32ToExactQ8Wire(src_row, dst_row, static_cast<std::size_t>(width), q8_scratch);
                return;
            }
            if ((width & 3u) == 0u &&
                (((reinterpret_cast<std::uintptr_t>(src_row) |
                   reinterpret_cast<std::uintptr_t>(dst_row)) & (sizeof(float4) - 1u)) == 0u))
            {
                const std::uint32_t vecs = width >> 2u;
                const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(src_row);
                auto *__restrict__ dst4 = reinterpret_cast<float4 *>(dst_row);
#pragma unroll 1
                for (std::uint32_t v = threadIdx.x; v < vecs; v += blockDim.x)
                    dst4[v] = src4[v];
            }
            else
            {
#pragma unroll 1
                for (std::uint32_t c = threadIdx.x; c < width; c += blockDim.x)
                    dst_row[c] = src_row[c];
            }
        }

        /** @brief Phase-exclusive LDS union for DispatchPackBatch (256-thread metadata scan vs Q8 row wire). */
        union alignas(16) DispatchPackBatchShared
        {
            pkt::DispatchMetadataBlockShared meta;
            struct
            {
                pkt::Q8DispatchWireScratch q8_scratch;
                std::uint32_t flag;
                std::int32_t src_row;
                std::uint32_t dst_row;
                std::uint32_t use_q8;
                std::uint32_t add_shared_bytes;
            } row;
        };

        /** @brief One-kernel O(1)-in-lanes cooperative mapped dispatch pack + system release. */
        __global__ __launch_bounds__(kBlockThreads) void rocmMappedOverlayDispatchPackBatchKernel(
            const MappedOverlayDispatchBatchLane *lanes,
            std::uint32_t lane_count,
            std::uint32_t physical_rows,
            std::uint32_t *barrier_state,
            std::uint32_t *routes_ready_flag)
        {
            __shared__ DispatchPackBatchShared smem;

            // Optional co-resident handoff: wait for Region-1 PrefillHCFFN Phase 4b Top-K
            // routes before packing so DispatchPackBatch + CPU/remote followers overlap
            // 100% with GPU Shared Down + GPU Routed MoE on the remaining CUs.
            if (routes_ready_flag != nullptr)
            {
                if (blockIdx.x == 0u && threadIdx.x == 0u)
                {
                    while (__hip_atomic_load(routes_ready_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u)
                    {
#if defined(__GFX9__)
                        __builtin_amdgcn_s_sleep(2);
#endif
                    }
                    __hip_atomic_store(routes_ready_flag, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                dev::cooperativeGridSync<2u>(barrier_state);
            }

            // Phase 0: Stage-0 admission wait (if stage 0) + 256-thread block-parallel CSR metadata compaction.
            for (std::uint32_t lane_idx = blockIdx.x; lane_idx < lane_count; lane_idx += gridDim.x)
            {
                const auto &lane = lanes[lane_idx];
                if (threadIdx.x == 0u && lane.wait_stage0_admission)
                    pkt::waitSystemAcquire64(lane.stage0_admission_wait);
                __syncthreads();
                pkt::packDispatchMetadataBlock(lane.pack, smem.meta);
                __syncthreads();
            }

            dev::cooperativeGridSync<0u>(barrier_state);

            // Phase 1: Cooperative hidden row copies across all lanes (CompactRows or shared union writer).
            for (std::uint32_t lane_idx = 0u; lane_idx < lane_count; ++lane_idx)
            {
                const auto &pack = lanes[lane_idx].pack;
                const bool compact = (pack.hidden_payload_layout == MoEOverlayActivationHiddenPayloadLayout::CompactRows);
                if (!compact && !pack.shared_row_writer)
                    continue;
                // Hoist lane-invariant grant/policy fields once per lane (avoids 1,000+ non-posted
                // PCIe reads of mapped grant memory inside the per-row loop).
                std::uint32_t lane_active = 0u;
                std::uint32_t lane_live_rows = 0u;
                std::int32_t lane_single_row_id = 0;
                std::int32_t lane_active_rows = 0;
                std::uint64_t lane_placement_epoch = 0u;
                const std::int32_t *lane_routes = nullptr;
                std::uint32_t lane_use_q8 = 0u;
                if (threadIdx.x == 0u)
                {
                    if (pack.grant->state == pkt::raw(MoEOverlayActivationEndpointState::Active))
                    {
                        smem.row.flag = 1u;
                        smem.row.use_q8 =
                            moeOverlayUsesExactQ8DispatchWire(
                                pack.prefill_wire_policy, pack.grant->graph_role, pack.physical_rows)
                                ? 1u
                                : 0u;
                        smem.row.dst_row = static_cast<std::uint32_t>(pack.grant->live_rows);
                        smem.row.src_row = pack.grant->single_row_id;
                    }
                    else
                    {
                        smem.row.flag = 0u;
                        smem.row.use_q8 = 0u;
                        smem.row.dst_row = 0u;
                        smem.row.src_row = 0;
                    }
                }
                __syncthreads();
                lane_active = smem.row.flag;
                lane_use_q8 = smem.row.use_q8;
                lane_live_rows = smem.row.dst_row;
                lane_single_row_id = smem.row.src_row;
                __syncthreads();
                if (lane_active == 0u)
                    continue;
                if (!compact)
                {
                    if (threadIdx.x == 0u)
                    {
                        lane_active_rows =
                            pack.active_row_count_device ? *pack.active_row_count_device : pack.physical_rows;
                        lane_placement_epoch = pack.grant->placement_epoch;
                        const auto bank = static_cast<std::uint32_t>(pack.placement.ticket->selector & 1u);
                        lane_routes = pkt::selectPlacementBank(pack.placement, bank).route_participants;
                    }
                }
                const std::uint32_t row_limit = compact ? lane_live_rows : physical_rows;
                for (std::uint32_t r = blockIdx.x; r < row_limit; r += gridDim.x)
                {
                    if (threadIdx.x == 0u)
                    {
                        smem.row.flag = 0u;
                        smem.row.src_row = 0;
                        smem.row.dst_row = r;
                        smem.row.add_shared_bytes = 0u;
                        if (compact)
                        {
                            smem.row.src_row = (lane_live_rows == 1u)
                                                   ? lane_single_row_id
                                                   : pkt::loadPeerPublished(pack.packet.row_ids + r);
                            smem.row.flag = 1u;
                        }
                        else if (static_cast<std::int32_t>(r) < lane_active_rows)
                        {
                            if (selectMoEOverlaySharedRow(
                                    pack, lane_routes, lane_placement_epoch, static_cast<std::int32_t>(r)) ==
                                MoEOverlaySharedRowDecision::Needed)
                            {
                                smem.row.src_row = static_cast<std::int32_t>(r);
                                smem.row.flag = 1u;
                                smem.row.add_shared_bytes = 1u;
                            }
                        }
                    }
                    __syncthreads();
                    if (smem.row.flag != 0u)
                    {
                        const std::uint32_t width = static_cast<std::uint32_t>(pack.packet.d_model);
                        const bool use_q8 = (lane_use_q8 != 0u);
                        copyDispatchHiddenRow(
                            pack.hidden_rows_fp32 + static_cast<std::size_t>(smem.row.src_row) * width,
                            pack.packet.hidden_rows_fp32 + static_cast<std::size_t>(smem.row.dst_row) * width,
                            width,
                            use_q8,
                            smem.row.q8_scratch);
                        __syncthreads();
                        if (threadIdx.x == 0u && smem.row.add_shared_bytes != 0u)
                        {
                            const std::size_t wire_bytes =
                                use_q8 ? pkt::prefillQ8DispatchWireBytes(width)
                                       : static_cast<std::size_t>(width) * sizeof(float);
                            atomicAdd(
                                reinterpret_cast<unsigned long long *>(&pack.grant->published_shared_hidden_bytes),
                                static_cast<unsigned long long>(wire_bytes));
                        }
                    }
                    __syncthreads();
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
        /** @brief Shared device body for cooperative NonRootParticipant peer sparse/prefolded publish. */
        template <bool kAllowPrefillFP16>
        __device__ __forceinline__ void peerPublishBody(
            MoENodeLocalRoutePublishLaunch launch,
            const float *shared_output,
            const std::int32_t *live_rows,
            std::uint32_t physical_rows,
            const float *cohort_route_weights,
            std::uint32_t top_k,
            bool prefolded_cohort_rows,
            bool prefill_peer_fp16,
            const float *shared_gate_input,
            const float *shared_gate_weights,
            std::uint32_t *barrier_state)
        {
            __shared__ std::uint32_t s_lane_ok;
            __shared__ std::uint64_t s_next_epoch;
            __shared__ std::uint64_t s_snap_words[sizeof(MoENodeLocalRouteLaneControl) / sizeof(std::uint64_t)];
            __shared__ std::uint8_t s_row_owned[32];
            __shared__ float s_row_weights[32];
            __shared__ float s_gate_warp_sums[16];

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

            // Phase 1 (All CTAs): Sparse publish of owned slots (or 10x smaller pre-weighted [M, H] row sums for prefill ContinuationCohort!).
            if (launch.valid())
            {
                bool epoch_acquired = false;
                bool peer_sent_combined_fp16 = false;
                if (prefolded_cohort_rows &&
                    launch.ownership == MoENodeLocalRouteOwnership::ContinuationCohort &&
                    cohort_route_weights != nullptr && top_k > 0u && top_k <= 32u && physical_rows > 0u)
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
                    if (eff_rows > 0u)
                    {
                        if (threadIdx.x == 0u)
                        {
                            const auto produced = pkt::loadSystemAcquire64(&launch.lane.control->produced_epoch);
                            s_lane_ok = (produced != kMoENodeLocalRouteExchangeAbortEpoch) ? 1u : 0u;
                            s_next_epoch = s_lane_ok ? (produced + 1u) : 0u;
                        }
                        __syncthreads();
                        if (s_lane_ok != 0u)
                        {
                            const std::size_t width = static_cast<std::size_t>(launch.lane.d_model);
                            const bool vec4_ok = ((width & 3u) == 0u) &&
                                (((reinterpret_cast<std::uintptr_t>(launch.lane.route_payload) |
                                   reinterpret_cast<std::uintptr_t>(launch.canonical_route_contributions)) &
                                  (sizeof(float4) - 1u)) == 0u);
                            const std::size_t vecs = width >> 2u;
                            if (eff_rows <= 16u && vec4_ok && gridDim.x >= eff_rows)
                            {
                                // Multi-CTA vectorized small-M prefolded row publish: splits `width >> 2`
                                // across all `gridDim.x / eff_rows` CTAs per row (10x less P2P traffic!).
                                const std::uint32_t ctas_per_row = gridDim.x / eff_rows;
                                const std::uint32_t row = blockIdx.x / ctas_per_row;
                                const std::uint32_t sub = blockIdx.x - row * ctas_per_row;
                                if (row < eff_rows)
                                {
                                    const std::size_t vecs_per_sub = (vecs + ctas_per_row - 1u) / ctas_per_row;
                                    const std::size_t vc_begin = static_cast<std::size_t>(sub) * vecs_per_sub;
                                    const std::size_t vc_end =
                                        (vc_begin + vecs_per_sub < vecs) ? (vc_begin + vecs_per_sub) : vecs;
                                    if (threadIdx.x < top_k)
                                    {
                                        const std::uint32_t slot = row * top_k + threadIdx.x;
                                        s_row_owned[threadIdx.x] =
                                            (nl::routeParticipantForSlot(launch.domain_assignment, slot) >= 0) ? 1u : 0u;
                                        s_row_weights[threadIdx.x] = cohort_route_weights[slot];
                                    }
                                    __syncthreads();
                                    auto *__restrict__ dst4 = reinterpret_cast<float4 *>(
                                        launch.lane.route_payload + static_cast<std::size_t>(row) * width);
                                    for (std::size_t vc = vc_begin + threadIdx.x; vc < vc_end; vc += blockDim.x)
                                    {
                                        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                                        for (std::uint32_t r = 0u; r < top_k; ++r)
                                        {
                                            if (s_row_owned[r] == 0u)
                                                continue;
                                            const float w = s_row_weights[r];
                                            const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(
                                                launch.canonical_route_contributions +
                                                static_cast<std::size_t>(row * top_k + r) * width);
                                            const float4 v = src4[vc];
                                            acc.x = device_fp32_contract::add(acc.x, device_fp32_contract::multiply(v.x, w));
                                            acc.y = device_fp32_contract::add(acc.y, device_fp32_contract::multiply(v.y, w));
                                            acc.z = device_fp32_contract::add(acc.z, device_fp32_contract::multiply(v.z, w));
                                            acc.w = device_fp32_contract::add(acc.w, device_fp32_contract::multiply(v.w, w));
                                        }
                                        dst4[vc] = acc;
                                    }
                                    if (sub == 0u && threadIdx.x == 0u)
                                        launch.lane.slot_epochs[row] = s_next_epoch;
                                    __syncthreads();
                                }
                            }
                            else
                            {
                            const bool use_peer_fp16 = kAllowPrefillFP16 && prefill_peer_fp16 && (eff_rows > 16u) && vec4_ok;
                            const bool use_combined_fp16 =
                                kAllowPrefillFP16 && use_peer_fp16 && ((width & 7u) == 0u) &&
                                (shared_output != nullptr) &&
                                (shared_gate_input != nullptr) &&
                                (shared_gate_weights != nullptr) &&
                                (((reinterpret_cast<std::uintptr_t>(shared_output) |
                                   reinterpret_cast<std::uintptr_t>(launch.lane.route_payload)) &
                                  (sizeof(float4) - 1u)) == 0u);
                            peer_sent_combined_fp16 = use_combined_fp16;
                            for (std::uint32_t row = blockIdx.x; row < eff_rows; row += gridDim.x)
                            {
                                if (threadIdx.x < top_k)
                                {
                                    const std::uint32_t slot = row * top_k + threadIdx.x;
                                    s_row_owned[threadIdx.x] =
                                        (nl::routeParticipantForSlot(launch.domain_assignment, slot) >= 0) ? 1u : 0u;
                                    s_row_weights[threadIdx.x] = cohort_route_weights[slot];
                                }
                                __syncthreads();
                                float *__restrict__ dst_row =
                                    launch.lane.route_payload + static_cast<std::size_t>(row) * width;
                                if constexpr (kAllowPrefillFP16)
                                {
                                if (use_combined_fp16)
                                {
                                    const std::size_t row_base = static_cast<std::size_t>(row) * width;
                                    const float gate = rocm::moe_shared_gate::gateValue256(
                                        shared_gate_input + row_base,
                                        shared_gate_weights,
                                        static_cast<int>(width),
                                        s_gate_warp_sums);
                                    const auto *__restrict__ sh4 =
                                        reinterpret_cast<const float4 *>(shared_output + row_base);
                                    auto *__restrict__ dst_u4 = reinterpret_cast<uint4 *>(
                                        reinterpret_cast<__half2 *>(launch.lane.route_payload) +
                                        static_cast<std::size_t>(row) * (width >> 1u));
                                    const std::size_t vecs8 = width >> 3u;
                                    for (std::size_t v8 = threadIdx.x; v8 < vecs8; v8 += blockDim.x)
                                    {
                                        const std::size_t vc0 = v8 << 1u;
                                        const std::size_t vc1 = vc0 + 1u;
                                        const float4 s0 = sh4[vc0];
                                        const float4 s1 = sh4[vc1];
                                        float4 acc0 = make_float4(
                                            device_fp32_contract::multiply(gate, s0.x),
                                            device_fp32_contract::multiply(gate, s0.y),
                                            device_fp32_contract::multiply(gate, s0.z),
                                            device_fp32_contract::multiply(gate, s0.w));
                                        float4 acc1 = make_float4(
                                            device_fp32_contract::multiply(gate, s1.x),
                                            device_fp32_contract::multiply(gate, s1.y),
                                            device_fp32_contract::multiply(gate, s1.z),
                                            device_fp32_contract::multiply(gate, s1.w));
#pragma unroll 1
                                        for (std::uint32_t r = 0u; r < top_k; ++r)
                                        {
                                            if (s_row_owned[r] == 0u)
                                                continue;
                                            const float w = s_row_weights[r];
                                            const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(
                                                launch.canonical_route_contributions +
                                                static_cast<std::size_t>(row * top_k + r) * width);
                                            const float4 v0 = src4[vc0];
                                            const float4 v1 = src4[vc1];
                                            acc0.x = device_fp32_contract::add(acc0.x, device_fp32_contract::multiply(v0.x, w));
                                            acc0.y = device_fp32_contract::add(acc0.y, device_fp32_contract::multiply(v0.y, w));
                                            acc0.z = device_fp32_contract::add(acc0.z, device_fp32_contract::multiply(v0.z, w));
                                            acc0.w = device_fp32_contract::add(acc0.w, device_fp32_contract::multiply(v0.w, w));
                                            acc1.x = device_fp32_contract::add(acc1.x, device_fp32_contract::multiply(v1.x, w));
                                            acc1.y = device_fp32_contract::add(acc1.y, device_fp32_contract::multiply(v1.y, w));
                                            acc1.z = device_fp32_contract::add(acc1.z, device_fp32_contract::multiply(v1.z, w));
                                            acc1.w = device_fp32_contract::add(acc1.w, device_fp32_contract::multiply(v1.w, w));
                                        }
                                        __half2 h[4] = {
                                            __float22half2_rn(make_float2(acc0.x, acc0.y)),
                                            __float22half2_rn(make_float2(acc0.z, acc0.w)),
                                            __float22half2_rn(make_float2(acc1.x, acc1.y)),
                                            __float22half2_rn(make_float2(acc1.z, acc1.w)),
                                        };
                                        uint4 packed{};
                                        __builtin_memcpy(&packed, h, sizeof(packed));
                                        dst_u4[v8] = packed;
                                    }
                                    if (threadIdx.x == 0u)
                                    {
                                        launch.lane.slot_epochs[row] =
                                            s_next_epoch | kMoENodeLocalSlotEpochFP16Bit |
                                            kMoENodeLocalSlotEpochCombinedFP16Bit;
                                    }
                                }
                                else if (use_peer_fp16)
                                {
                                    auto *__restrict__ dst_u2 = reinterpret_cast<uint2 *>(
                                        reinterpret_cast<__half2 *>(launch.lane.route_payload) +
                                        static_cast<std::size_t>(row) * (width >> 1u));
                                    for (std::size_t vc = threadIdx.x; vc < vecs; vc += blockDim.x)
                                    {
                                        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                                        for (std::uint32_t r = 0u; r < top_k; ++r)
                                        {
                                            if (s_row_owned[r] == 0u)
                                                continue;
                                            const float w = s_row_weights[r];
                                            const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(
                                                launch.canonical_route_contributions +
                                                static_cast<std::size_t>(row * top_k + r) * width);
                                            const float4 v = src4[vc];
                                            acc.x = device_fp32_contract::add(acc.x, device_fp32_contract::multiply(v.x, w));
                                            acc.y = device_fp32_contract::add(acc.y, device_fp32_contract::multiply(v.y, w));
                                            acc.z = device_fp32_contract::add(acc.z, device_fp32_contract::multiply(v.z, w));
                                            acc.w = device_fp32_contract::add(acc.w, device_fp32_contract::multiply(v.w, w));
                                        }
                                        const __half2 h0 = __float22half2_rn(make_float2(acc.x, acc.y));
                                        const __half2 h1 = __float22half2_rn(make_float2(acc.z, acc.w));
                                        __half2 pair[2] = {h0, h1};
                                        uint2 packed{};
                                        __builtin_memcpy(&packed, pair, sizeof(packed));
                                        dst_u2[vc] = packed;
                                    }
                                    if (threadIdx.x == 0u)
                                        launch.lane.slot_epochs[row] = s_next_epoch | kMoENodeLocalSlotEpochFP16Bit;
                                }
                                else if (vec4_ok)
                                {
                                    auto *__restrict__ dst4 = reinterpret_cast<float4 *>(dst_row);
                                    for (std::size_t vc = threadIdx.x; vc < vecs; vc += blockDim.x)
                                    {
                                        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                                        for (std::uint32_t r = 0u; r < top_k; ++r)
                                        {
                                            if (s_row_owned[r] == 0u)
                                                continue;
                                            const float w = s_row_weights[r];
                                            const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(
                                                launch.canonical_route_contributions +
                                                static_cast<std::size_t>(row * top_k + r) * width);
                                            const float4 v = src4[vc];
                                            acc.x = device_fp32_contract::add(acc.x, device_fp32_contract::multiply(v.x, w));
                                            acc.y = device_fp32_contract::add(acc.y, device_fp32_contract::multiply(v.y, w));
                                            acc.z = device_fp32_contract::add(acc.z, device_fp32_contract::multiply(v.z, w));
                                            acc.w = device_fp32_contract::add(acc.w, device_fp32_contract::multiply(v.w, w));
                                        }
                                        dst4[vc] = acc;
                                    }
                                    if (threadIdx.x == 0u)
                                        launch.lane.slot_epochs[row] = s_next_epoch;
                                }
                                else
                                {
                                    for (std::size_t c = threadIdx.x; c < width; c += blockDim.x)
                                    {
                                        float acc = 0.0f;
#pragma unroll 1
                                        for (std::uint32_t r = 0u; r < top_k; ++r)
                                        {
                                            if (s_row_owned[r] == 0u)
                                                continue;
                                            const float v = launch.canonical_route_contributions[
                                                static_cast<std::size_t>(row * top_k + r) * width + c];
                                            acc = device_fp32_contract::add(
                                                acc, device_fp32_contract::multiply(v, s_row_weights[r]));
                                        }
                                        dst_row[c] = acc;
                                    }
                                    if (threadIdx.x == 0u)
                                        launch.lane.slot_epochs[row] = s_next_epoch;
                                }
                                }
                                else if (vec4_ok)
                                {
                                    auto *__restrict__ dst4 = reinterpret_cast<float4 *>(dst_row);
                                    for (std::size_t vc = threadIdx.x; vc < vecs; vc += blockDim.x)
                                    {
                                        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                                        for (std::uint32_t r = 0u; r < top_k; ++r)
                                        {
                                            if (s_row_owned[r] == 0u)
                                                continue;
                                            const float w = s_row_weights[r];
                                            const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(
                                                launch.canonical_route_contributions +
                                                static_cast<std::size_t>(row * top_k + r) * width);
                                            const float4 v = src4[vc];
                                            acc.x = device_fp32_contract::add(acc.x, device_fp32_contract::multiply(v.x, w));
                                            acc.y = device_fp32_contract::add(acc.y, device_fp32_contract::multiply(v.y, w));
                                            acc.z = device_fp32_contract::add(acc.z, device_fp32_contract::multiply(v.z, w));
                                            acc.w = device_fp32_contract::add(acc.w, device_fp32_contract::multiply(v.w, w));
                                        }
                                        dst4[vc] = acc;
                                    }
                                    if (threadIdx.x == 0u)
                                        launch.lane.slot_epochs[row] = s_next_epoch;
                                }
                                else
                                {
                                    for (std::size_t c = threadIdx.x; c < width; c += blockDim.x)
                                    {
                                        float acc = 0.0f;
#pragma unroll 1
                                        for (std::uint32_t r = 0u; r < top_k; ++r)
                                        {
                                            if (s_row_owned[r] == 0u)
                                                continue;
                                            const float v = launch.canonical_route_contributions[
                                                static_cast<std::size_t>(row * top_k + r) * width + c];
                                            acc = device_fp32_contract::add(
                                                acc, device_fp32_contract::multiply(v, s_row_weights[r]));
                                        }
                                        dst_row[c] = acc;
                                    }
                                    if (threadIdx.x == 0u)
                                        launch.lane.slot_epochs[row] = s_next_epoch;
                                }
                                __syncthreads();
                            }
                            }
                        }
                    }
                }
                else
                {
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
                }

                // Optional fused peer shared-expert partial publish into root-coherent shared_payload.
                // Skipped ONLY when `use_combined_fp16` actually ran on `eff_rows > 16` above and
                // fused `routed_p + gate * shared_p` into `route_payload`!
                if (!peer_sent_combined_fp16 &&
                    shared_output != nullptr && launch.lane.shared_payload != nullptr && physical_rows > 0u)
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
                    const bool sh_aligned16 =
                        ((width & 3u) == 0u) &&
                        (((reinterpret_cast<std::uintptr_t>(launch.lane.shared_payload) |
                           reinterpret_cast<std::uintptr_t>(shared_output)) &
                          (sizeof(float4) - 1u)) == 0u);
                    const bool use_sh_fp16 =
                        kAllowPrefillFP16 && prefill_peer_fp16 && prefolded_cohort_rows && (eff_rows > 16u) &&
                        (launch.ownership == MoENodeLocalRouteOwnership::ContinuationCohort) &&
                        (cohort_route_weights != nullptr) && (top_k > 0u) && (top_k <= 32u) &&
                        sh_aligned16;
                    for (std::uint32_t row = blockIdx.x; row < eff_rows; row += gridDim.x)
                    {
                        const std::size_t base = static_cast<std::size_t>(row) * width;
                        const float *__restrict__ src = shared_output + base;
                        if (use_sh_fp16)
                        {
                            const std::size_t vecs = width >> 2u;
                            const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(src);
                            auto *__restrict__ dst_u2 = reinterpret_cast<uint2 *>(
                                reinterpret_cast<__half2 *>(launch.lane.shared_payload) +
                                static_cast<std::size_t>(row) * (width >> 1u));
                            for (std::size_t v = threadIdx.x; v < vecs; v += blockDim.x)
                            {
                                const float4 fv = src4[v];
                                const __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
                                const __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
                                __half2 pair[2] = {h0, h1};
                                uint2 packed{};
                                __builtin_memcpy(&packed, pair, sizeof(packed));
                                dst_u2[v] = packed;
                            }
                            continue;
                        }
                        float *__restrict__ dst = launch.lane.shared_payload + base;
                        std::size_t copied = 0u;
                        if (sh_aligned16)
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

        __global__ __launch_bounds__(kBlockThreads) void rocmMappedOverlayPeerPublishKernel(
            MoENodeLocalRoutePublishLaunch launch,
            const float *shared_output,
            const std::int32_t *live_rows,
            std::uint32_t physical_rows,
            const float *cohort_route_weights,
            std::uint32_t top_k,
            bool prefolded_cohort_rows,
            bool prefill_peer_fp16,
            const float *shared_gate_input,
            const float *shared_gate_weights,
            std::uint32_t *barrier_state)
        {
            peerPublishBody<true>(
                launch, shared_output, live_rows, physical_rows, cohort_route_weights, top_k,
                prefolded_cohort_rows, prefill_peer_fp16, shared_gate_input, shared_gate_weights,
                barrier_state);
        }

        /** @brief Shared device body for cooperative NonRootParticipant mapped dense combined broadcast receiver. */
        template <std::uint32_t kBar0, std::uint32_t kBar1>
        __device__ __forceinline__ void peerReceiveCombinedBody(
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

            if (gridDim.x > 1u)
                dev::cooperativeGridSync<kBar0>(inv.barrier_state);
            else
                __syncthreads();

            if (blockIdx.x != 0u && threadIdx.x == 0u)
            {
                s_ok = (inv.dense_pub.control != nullptr && inv.dense_pub.local_peer != nullptr &&
                        pkt::loadSystemAcquire64(&inv.dense_pub.control->produced_epoch) ==
                            pkt::loadSystemAcquire64(&inv.dense_pub.local_peer->consumed_epoch) + 1u)
                           ? 1u
                           : 0u;
            }
            __syncthreads();
            if (s_ok != 0u)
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
                const bool use_fp16 = inv.dense_pub_fp16 && ((width & 7u) == 0u);
                for (std::uint32_t row = blockIdx.x; row < inv.physical_rows; row += gridDim.x)
                {
                    const std::size_t base = static_cast<std::size_t>(row) * width;
                    if (static_cast<int>(row) < eff_rows)
                    {
                        const float *dense_src = inv.dense_pub.payload;
                        if (use_fp16)
                        {
                            // 2-way pipelined 16B PCIe loads (8 RN FP16 values = 4 __half2 per load -> 2 float4 stores).
                            const auto *src_v = reinterpret_cast<const float4 *>(
                                reinterpret_cast<const __half2 *>(dense_src) +
                                static_cast<std::size_t>(row) * (width >> 1u));
                            auto *dst_v = reinterpret_cast<float4 *>(inv.combined_output + base);
                            const std::size_t vecs = width >> 3u;
                            for (std::size_t v0 = threadIdx.x; v0 < vecs; v0 += 2u * blockDim.x)
                            {
                                const std::size_t v1 = v0 + blockDim.x;
                                const float4 r0 = pkt::loadPeerPublishedFloat4(src_v + v0);
                                float4 r1{};
                                if (v1 < vecs)
                                    r1 = pkt::loadPeerPublishedFloat4(src_v + v1);
                                auto storeUnpacked = [&](std::size_t idx, float4 packed) {
                                    __half2 h[4];
                                    __builtin_memcpy(h, &packed, sizeof(h));
                                    const float2 f0 = __half22float2(h[0]);
                                    const float2 f1 = __half22float2(h[1]);
                                    const float2 f2 = __half22float2(h[2]);
                                    const float2 f3 = __half22float2(h[3]);
                                    dst_v[idx * 2u] = make_float4(f0.x, f0.y, f1.x, f1.y);
                                    dst_v[idx * 2u + 1u] = make_float4(f2.x, f2.y, f3.x, f3.y);
                                };
                                storeUnpacked(v0, r0);
                                if (v1 < vecs)
                                    storeUnpacked(v1, r1);
                            }
                        }
                        else
                        {
                            pkt::copyPeerPublishedRow(dense_src + base, inv.combined_output + base, width);
                        }
                    }
                    else
                    {
                        pkt::zeroLocalFP32Row(inv.combined_output + base, width);
                    }
                }
            }

            if (gridDim.x > 1u)
                dev::cooperativeGridSync<kBar1>(inv.barrier_state);
            else
                __syncthreads();

            if (blockIdx.x == 0u && threadIdx.x == 0u && s_ok != 0u)
            {
                __threadfence_system();
                nl::storeSystemRelease64(&inv.dense_pub.local_peer->consumed_epoch, s_produced);
            }
        }

        /** @brief One-kernel cooperative NonRootParticipant receiver for fused mapped dense combined broadcast. */
        __global__ __launch_bounds__(kBlockThreads) void rocmMappedOverlayPeerReceiveCombinedKernel(
            MappedOverlayPeerReceiveCombinedInvocation inv)
        {
            peerReceiveCombinedBody<0u, 1u>(inv);
        }

        /**
         * @brief Fused 1-kernel cooperative NonRootParticipant peer publish + dense combined receive (M <= 16).
         *
         * Collapses `{PeerPublish, SharedExpertGate(NonRootObserver), PeerReceiveCombined}` into ONE
         * cooperative launch per layer on decode/verifier graphs, eliminating 40 graph nodes and 40
         * cooperative gwsInit dispatches per forward pass on ROCm:1..3.
         */
        __global__ __launch_bounds__(kBlockThreads) void rocmMappedOverlayPeerExchangeKernel(
            MoENodeLocalRoutePublishLaunch launch,
            const float *shared_output,
            const std::int32_t *live_rows,
            std::uint32_t physical_rows,
            const float *cohort_route_weights,
            std::uint32_t top_k,
            bool prefolded_cohort_rows,
            MappedOverlayPeerReceiveCombinedInvocation receive,
            std::uint32_t *barrier_state)
        {
            peerPublishBody<false>(
                launch, shared_output, live_rows, physical_rows, cohort_route_weights, top_k,
                prefolded_cohort_rows, false, nullptr, nullptr, barrier_state);
            receive.barrier_state = barrier_state;
            peerReceiveCombinedBody<2u, 3u>(receive);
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
                std::int32_t tk_compact_for_orig[32];
                std::uint32_t wide_mask;
                std::uint32_t peer_fp16_mask;
                std::uint32_t peer_combined_fp16_mask;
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
            // Phase 0 (Combined Parallel Wait): Poll remote lanes (CPU:1/CUDA),
            // colocated CPU tickets (CPU:0), node-local peers (ROCm:1..3), and
            // previous dense broadcast acks IN PARALLEL across distinct CTAs,
            // collapsing 4 serial polls + 3 redundant grid barriers into 1!
            // =================================================================
            const bool has_any_phase0 =
                (inv.remote_lane_count > 0u) ||
                (inv.canonical_ticket_count > 0u) ||
                (inv.peer_count > 0u) ||
                inv.fuse_mapped_dense_broadcast;
            const bool parallel_peers =
                has_any_phase0 &&
                (inv.peer_count > 0u) &&
                (inv.peer_count <= 32u) &&
                (inv.remote_lane_count + 1u + inv.peer_count < gridDim.x);
            const bool parallel_peers_prefolded_staged =
                parallel_peers &&
                inv.prefolded_cohort_rows &&
                (inv.ownership == MoENodeLocalRouteOwnership::ContinuationCohort);
            const std::uint32_t tk_cta =
                (inv.remote_lane_count < gridDim.x) ? inv.remote_lane_count : 0u;
            const std::uint32_t peer_base_cta =
                (inv.remote_lane_count + 1u < gridDim.x) ? (inv.remote_lane_count + 1u) : 0u;
            const std::uint32_t after_peers_cta =
                parallel_peers ? (inv.remote_lane_count + 1u + inv.peer_count) : (inv.remote_lane_count + 2u);
            const std::uint32_t dense_cta =
                (after_peers_cta < gridDim.x) ? after_peers_cta : 0u;
            const std::uint32_t gate_cta = after_peers_cta + 1u;
            const bool precompute_gate =
                has_any_phase0 &&
                inv.fuse_shared_expert_gate &&
                (inv.physical_rows <= 16u) &&
                (gate_cta < gridDim.x);
            const bool phase0_prefold_local =
                has_any_phase0 &&
                inv.prefolded_cohort_rows &&
                (inv.ownership == MoENodeLocalRouteOwnership::ContinuationCohort) &&
                (inv.physical_rows > 16u) &&
                (inv.top_k <= 32u) &&
                ((width & 3u) == 0u) &&
                (gate_cta < gridDim.x) &&
                inv.fuse_shared_expert_gate;
            auto *precomputed_gates = reinterpret_cast<float *>(inv.barrier_state + 64u);
            auto *peer_phase0_status = inv.barrier_state + 80u;
            // Disjoint Phase-0 metadata scratch (words 112..127 inside kBarrierStateBytes=512B):
            //   [112..117] phase0_meta[0..5]: remote0_empty, ticket0_empty, ticket0_valid,
            //                                 ticket0_fp, ticket0_live_entries, ticket0_acked
            //   [118..119] tk0_pub_seq (uint64_t, 8B-aligned at +472B)
            //   [120..121] dense_pub_prod (uint64_t, 8B-aligned at +480B)
            //   [122..127] peer_prod_cached[0..2] (3 x uint64_t, 8B-aligned at +488B..+511B)
            auto *phase0_meta = inv.barrier_state + 112u;
            auto *tk0_pub_seq_slot = reinterpret_cast<std::uint64_t *>(inv.barrier_state + 118u);
            auto *dense_pub_prod_slot = reinterpret_cast<std::uint64_t *>(inv.barrier_state + 120u);
            auto *peer_prod_cached = reinterpret_cast<std::uint64_t *>(inv.barrier_state + 122u);
            const bool track_single_remote = (inv.remote_lane_count == 1u);
            const bool track_single_ticket = (inv.canonical_ticket_count == 1u);
            if (has_any_phase0)
            {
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
                        {
                            const int valid = pkt::returnGrantPublished(lane_launch.packet) ? 1 : 0;
                            inv.remote_lane_valid[lane] = valid;
                            if (track_single_remote && lane == 0u)
                            {
                                const bool empty = (valid == 0) || (lane_launch.packet.grant->live_entries == 0u);
                                phase0_meta[0] = empty ? 1u : 0u;
                                if (empty && inv.retire_remote_lanes_on_final_stage)
                                {
                                    const auto &packet = lane_launch.packet;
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
                        __syncthreads();
                    }
                }

                if (inv.canonical_ticket_count > 0u && blockIdx.x == tk_cta)
                {
                    if (threadIdx.x == 0u)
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
                    __syncthreads();
                    if (track_single_ticket)
                    {
                        // Snapshot tk.control ONCE in tk_cta so Phase 0b never re-reads it over PCIe
                        // across all CTAs, and ack immediately when live_entry_count == 0!
                        const auto &tk = inv.canonical_tickets[0];
                        const auto control =
                            pkt::snapshotPeerPublishedBlockWithShared(tk.control, smem.ticket.snap_words);
                        if (threadIdx.x == 0u)
                        {
                            const auto st = static_cast<MoEOverlayCanonicalRouteTicketStatus>(control.publication_status);
                            const bool ok = moeOverlayCanonicalRouteTicketStatusSucceeded(st);
                            const bool ab = (st == MoEOverlayCanonicalRouteTicketStatus::Aborted);
                            const bool fixed_pt =
                                (st == MoEOverlayCanonicalRouteTicketStatus::SuccessFixedPoint32Adaptive16);
                            const bool ctrl_valid =
                                control.valid() && control.publicationPending() &&
                                control.route_capacity == static_cast<std::int32_t>(tk.route_capacity) &&
                                control.d_model == tk.d_model;
                            const bool data_valid =
                                !tk.metadataOnly() && ok && ctrl_valid &&
                                control.residency_epoch != 0u &&
                                control.live_entry_count <= tk.route_capacity;
                            const std::uint32_t live_entries =
                                (ab && ctrl_valid && control.live_entry_count == 0u)
                                    ? 0u
                                    : static_cast<std::uint32_t>(control.live_entry_count);
                            const bool empty = !data_valid || (live_entries == 0u);
                            std::uint32_t acked = 0u;
                            if (empty && ctrl_valid &&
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
                                acked = 1u;
                            }
                            phase0_meta[1] = empty ? 1u : 0u;
                            phase0_meta[2] = data_valid ? 1u : 0u;
                            phase0_meta[3] = fixed_pt ? 1u : 0u;
                            phase0_meta[4] = live_entries;
                            phase0_meta[5] = acked;
                            *tk0_pub_seq_slot = control.published_sequence;
                        }
                        __syncthreads();
                    }
                }

                if (parallel_peers &&
                    blockIdx.x >= peer_base_cta &&
                    blockIdx.x < peer_base_cta + inv.peer_count)
                {
                    const std::uint32_t p = blockIdx.x - peer_base_cta;
                    const auto lane = inv.peers[p];
                    const auto snap =
                        pkt::snapshotPeerPublishedBlockWithShared(lane.control, smem.peer.snap_words);
                    if (threadIdx.x == 0u)
                    {
                        std::uint32_t p_status = 0u; // 0=Success, 1=PeerAborted, 2=RouteAssignmentMismatch
                        if (!nl::validControlSnapshot(snap, lane) || nl::laneAbortedSnapshot(snap) ||
                            snap.produced_epoch == kMoENodeLocalRouteExchangeAbortEpoch ||
                            snap.consumed_epoch == kMoENodeLocalRouteExchangeAbortEpoch)
                        {
                            p_status = 1u;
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
                                    p_status = 1u;
                                    break;
                                }
                            }
                            smem.peer.cached_expected[0] = consumed + 1u;
                            if (p < 3u)
                                peer_prod_cached[p] = consumed + 1u;
                        }
                        smem.peer.flag = p_status;
                    }
                    __syncthreads();
                    if (parallel_peers_prefolded_staged && smem.peer.flag == 0u)
                    {
                        std::uint32_t eff_rows = inv.physical_rows;
                        if (inv.live_rows != nullptr)
                        {
                            const int raw_live = *inv.live_rows;
                            eff_rows = raw_live <= 0
                                           ? 0u
                                           : (raw_live > static_cast<int>(inv.physical_rows)
                                                  ? inv.physical_rows
                                                  : static_cast<std::uint32_t>(raw_live));
                        }
                        if (lane.mapped_route_payload != lane.route_payload)
                        {
                            for (std::uint32_t row = 0u; row < eff_rows; ++row)
                            {
                                const std::size_t base = static_cast<std::size_t>(row) * width;
                                pkt::copyPeerPublishedRow(
                                    lane.mapped_route_payload + base, lane.route_payload + base, width);
                            }
                        }
                        const std::uint64_t expected = smem.peer.cached_expected[0];
                        if (threadIdx.x == 0u)
                        {
                            smem.peer.snap_words[0] = (eff_rows > 0u) ? 1u : 0u; // all_fp16
                            smem.peer.snap_words[1] = (eff_rows > 0u) ? 1u : 0u; // all_comb_fp16
                        }
                        __syncthreads();
                        for (std::uint32_t row = threadIdx.x; row < eff_rows; row += blockDim.x)
                        {
                            const std::uint64_t raw_ep = pkt::loadPeerPublished(lane.slot_epochs + row);
                            const std::uint64_t observed = raw_ep & ~kMoENodeLocalSlotEpochFlagsMask;
                            if (observed != expected)
                                atomicCAS(&smem.peer.flag, 0u, 2u);
                            if ((raw_ep & kMoENodeLocalSlotEpochFP16Bit) == 0u)
                                smem.peer.snap_words[0] = 0u;
                            if ((raw_ep & kMoENodeLocalSlotEpochCombinedFP16Bit) == 0u)
                                smem.peer.snap_words[1] = 0u;
                        }
                        __syncthreads();
                        if (threadIdx.x == 0u && smem.peer.flag == 0u)
                        {
                            std::uint32_t flags = 0u;
                            if (smem.peer.snap_words[0] != 0u) flags |= 0x100u;
                            if (smem.peer.snap_words[1] != 0u) flags |= 0x200u;
                            smem.peer.flag |= flags;
                        }
                        __syncthreads();
                    }
                    if (threadIdx.x == 0u)
                        peer_phase0_status[p] = smem.peer.flag;
                }
                else if (!parallel_peers && inv.peer_count > 0u && blockIdx.x == peer_base_cta)
                {
                    __syncthreads();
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

                if (inv.fuse_mapped_dense_broadcast && blockIdx.x == dense_cta && threadIdx.x == 0u)
                {
                    const auto *ctrl = inv.dense_pub.control;
                    const auto *dpeers = inv.dense_pub.peers;
                    if (ctrl != nullptr && dpeers != nullptr)
                    {
                        const std::uint64_t produced = pkt::loadSystemAcquire64(&ctrl->produced_epoch);
                        *dense_pub_prod_slot = produced;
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

                if (precompute_gate && blockIdx.x == gate_cta)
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
                    for (int row = 0; row < eff_rows; ++row)
                    {
                        const float *x = inv.shared_gate_input + static_cast<std::size_t>(row) * width;
                        const float g = rocm::moe_shared_gate::gateValue256(
                            x, inv.shared_gate_weights, static_cast<int>(inv.d_model), smem.fold.gate_warp_sums);
                        if (threadIdx.x == 0u)
                            precomputed_gates[row] = g;
                        __syncthreads();
                    }
                }
                else if (phase0_prefold_local && blockIdx.x >= gate_cta)
                {
                    // Overlap Root's entire local kind==1 route fold (33.5 MB HBM2) on the
                    // idle CTAs [gate_cta..gridDim.x-1] concurrently with peer PCIe waits!
                    int eff_pf = static_cast<int>(inv.physical_rows);
                    if (inv.live_rows != nullptr)
                    {
                        const int raw_live = *inv.live_rows;
                        eff_pf = raw_live < 0 ? 0
                                              : (raw_live > static_cast<int>(inv.physical_rows)
                                                     ? static_cast<int>(inv.physical_rows)
                                                     : raw_live);
                    }
                    const std::uint32_t pf_ctas = gridDim.x - gate_cta;
                    const std::size_t vecs = width >> 2u;
                    for (std::uint32_t row = blockIdx.x - gate_cta;
                         static_cast<int>(row) < eff_pf;
                         row += pf_ctas)
                    {
                        if (threadIdx.x < inv.top_k)
                        {
                            const std::uint32_t slot = row * inv.top_k + threadIdx.x;
                            const bool is_loc = (nl::routeParticipantForSlot(inv.domain_assignment, slot) >= 0);
                            smem.fold.route_kind[threadIdx.x] = is_loc ? 1u : 0u;
                            std::uint32_t wbits = 0u;
                            const float rw = is_loc ? inv.cohort_route_weights[slot] : 0.0f;
                            __builtin_memcpy(&wbits, &rw, sizeof(wbits));
                            smem.fold.route_ptr[threadIdx.x] =
                                reinterpret_cast<const void *>(static_cast<std::uintptr_t>(wbits));
                        }
                        __syncthreads();
                        auto *__restrict__ out4 = reinterpret_cast<float4 *>(
                            inv.routed_output + static_cast<std::size_t>(row) * width);
                        for (std::size_t vc = threadIdx.x; vc < vecs; vc += blockDim.x)
                        {
                            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                            for (std::uint32_t r = 0u; r < inv.top_k; ++r)
                            {
                                if (smem.fold.route_kind[r] == 0u)
                                    continue;
                                const std::uint32_t wbits = static_cast<std::uint32_t>(
                                    reinterpret_cast<std::uintptr_t>(smem.fold.route_ptr[r]));
                                float w = 0.0f;
                                __builtin_memcpy(&w, &wbits, sizeof(w));
                                const auto *__restrict__ slot4 = reinterpret_cast<const float4 *>(
                                    inv.canonical_route_contributions +
                                    static_cast<std::size_t>(row * inv.top_k + r) * width);
                                const float4 v = slot4[vc];
                                sum.x = device_fp32_contract::add(sum.x, device_fp32_contract::multiply(v.x, w));
                                sum.y = device_fp32_contract::add(sum.y, device_fp32_contract::multiply(v.y, w));
                                sum.z = device_fp32_contract::add(sum.z, device_fp32_contract::multiply(v.z, w));
                                sum.w = device_fp32_contract::add(sum.w, device_fp32_contract::multiply(v.w, w));
                            }
                            out4[vc] = sum;
                        }
                        __syncthreads();
                    }
                }

                dev::cooperativeGridSync<0u>(inv.barrier_state);
            }

            // Fast zero-copy check: when all external CPU lanes/tickets returned 0 entries AND
            // peers were already staged/validated in Phase 0, skip Phase 0a/0b/0c and
            // cooperativeGridSync<5u> completely!
            // Also support direct M=1 non-empty CPU:0 ticket folding inside Phase 1 (bypassing
            // Phase 0b copy + cooperativeGridSync<5u> + redundant tk.control PCIe re-read while
            // still writing bit-identical canonical_route_contributions and acking in Phase 2!).
            const bool fast_zero_copy_phase0 =
                parallel_peers_prefolded_staged &&
                (inv.remote_lane_count <= 1u) &&
                (inv.canonical_ticket_count <= 1u) &&
                (inv.remote_lane_count == 0u || phase0_meta[0] == 1u) &&
                (inv.canonical_ticket_count == 0u || (phase0_meta[1] == 1u && phase0_meta[5] == 1u));
            const bool fast_direct_tk0_fold =
                !fast_zero_copy_phase0 &&
                parallel_peers_prefolded_staged &&
                inv.fuse_shared_expert_gate &&
                (inv.physical_rows == 1u || inv.physical_rows > 16u) &&
                (inv.top_k <= 32u) &&
                ((width & 3u) == 0u) &&
                (inv.remote_lane_count <= 1u) &&
                (inv.remote_lane_count == 0u || phase0_meta[0] == 1u) &&
                (inv.canonical_ticket_count == 1u) &&
                (phase0_meta[1] == 0u) &&
                (phase0_meta[2] == 1u) &&
                (phase0_meta[3] == 0u) &&
                (phase0_meta[5] == 0u) &&
                (inv.canonical_tickets[0].compact_preweighted_contributions_fp32 != nullptr);
            const bool skip_phase0_materialization = fast_zero_copy_phase0 || fast_direct_tk0_fold;

            bool validation_ok_fast = true;
            if (skip_phase0_materialization)
            {
                std::int32_t st = static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::Success));
                for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                {
                    const std::uint32_t ps = peer_phase0_status[p] & 0xFFu;
                    if (ps == 1u)
                    {
                        st = static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::PeerAborted));
                        break;
                    }
                    if (ps == 2u)
                        st = static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::RouteAssignmentMismatch));
                }
                validation_ok_fast =
                    (st == static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::Success)));
                if (blockIdx.x == 0u && threadIdx.x == 0u)
                    *inv.validation_status = st;
            }
            else
            {
            // =================================================================
            // Phase 0a/0b/0c Disjoint Copies + Peer Validation (ZERO inter-phase
            // grid barriers: remote lanes, CPU tickets, and peers own disjoint
            // route slots / payload buffers!).
            // =================================================================
            if (inv.remote_lane_count > 0u)
            {
                for (std::uint32_t lane = 0u; lane < inv.remote_lane_count; ++lane)
                {
                    if (inv.remote_lane_valid[lane] == 0)
                        continue;
                    if (track_single_remote && lane == 0u && phase0_meta[0] == 1u)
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
                    else if (live_entries > 0u && live_entries <= 4u && (width & 3u) == 0u && gridDim.x > 1u)
                    {
                        const std::size_t d4 = width >> 2u;
                        const std::size_t vecs_per_cta = (d4 + gridDim.x - 1u) / gridDim.x;
                        const std::size_t vc0 = static_cast<std::size_t>(blockIdx.x) * vecs_per_cta;
                        const std::size_t vc1 = (vc0 + vecs_per_cta < d4) ? (vc0 + vecs_per_cta) : d4;
                        for (std::size_t entry = 0u; entry < live_entries; ++entry)
                        {
                            if (threadIdx.x == 0u)
                                smem.rem.orig_slot = pkt::loadPeerPublished(packet.dispatch.original_route_slots + entry);
                            __syncthreads();
                            const std::int32_t orig = smem.rem.orig_slot;
                            if (orig >= 0 && static_cast<std::size_t>(orig) < packet.returned.route_slot_capacity)
                            {
                                const std::size_t dest = static_cast<std::size_t>(orig) * width;
                                const auto *src4 = reinterpret_cast<const float4 *>(
                                    packet.returned.canonical_route_contributions_fp32 + dest);
                                auto *dst4 = reinterpret_cast<float4 *>(inv.canonical_route_contributions + dest);
                                for (std::size_t vc = vc0 + threadIdx.x; vc < vc1; vc += blockDim.x)
                                    dst4[vc] = pkt::loadPeerPublishedFloat4(src4 + vc);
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
            }

            if (inv.canonical_ticket_count > 0u)
            {
                __syncthreads();
                for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
                {
                    const auto &tk = inv.canonical_tickets[t];
                    if (tk.metadataOnly())
                        continue;
                    if (track_single_ticket && t == 0u)
                    {
                        if (phase0_meta[1] == 1u)
                            continue;
                        if (threadIdx.x == 0u)
                        {
                            smem.ticket.ticket_valid = phase0_meta[2];
                            smem.ticket.fixed_point = phase0_meta[3];
                            smem.ticket.live_entries = phase0_meta[4];
                        }
                        __syncthreads();
                    }
                    else
                    {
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
                    }
                    if (smem.ticket.ticket_valid == 0u)
                    {
                        __syncthreads();
                        continue;
                    }

                    if (smem.ticket.fixed_point == 0u && smem.ticket.live_entries > 0u &&
                        smem.ticket.live_entries <= 4u && (width & 3u) == 0u && gridDim.x > 1u)
                    {
                        const std::size_t d4 = width >> 2u;
                        const std::size_t vecs_per_cta = (d4 + gridDim.x - 1u) / gridDim.x;
                        const std::size_t vc0 = static_cast<std::size_t>(blockIdx.x) * vecs_per_cta;
                        const std::size_t vc1 = (vc0 + vecs_per_cta < d4) ? (vc0 + vecs_per_cta) : d4;
                        for (std::size_t entry = 0u; entry < smem.ticket.live_entries; ++entry)
                        {
                            if (threadIdx.x == 0u)
                            {
                                smem.ticket.orig_slot = pkt::loadPeerPublished(tk.original_route_slots + entry);
                                smem.ticket.compact_slot = pkt::loadPeerPublished(tk.compact_route_slots + entry);
                            }
                            __syncthreads();
                            const std::int32_t orig_slot = smem.ticket.orig_slot;
                            const std::int32_t compact_slot = smem.ticket.compact_slot;
                            if (orig_slot >= 0 && static_cast<std::size_t>(orig_slot) < tk.route_capacity &&
                                compact_slot >= 0 && static_cast<std::size_t>(compact_slot) < tk.route_capacity)
                            {
                                const auto *src4 = reinterpret_cast<const float4 *>(
                                    tk.compact_preweighted_contributions_fp32 +
                                    static_cast<std::size_t>(compact_slot) * width);
                                auto *dst4 = reinterpret_cast<float4 *>(
                                    inv.canonical_route_contributions +
                                    static_cast<std::size_t>(orig_slot) * width);
                                for (std::size_t vc = vc0 + threadIdx.x; vc < vc1; vc += blockDim.x)
                                    dst4[vc] = pkt::loadPeerPublishedFloat4(src4 + vc);
                            }
                            __syncthreads();
                        }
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
            }

            if (inv.peer_count > 0u)
            {
                if (parallel_peers_prefolded_staged)
                {
                    if (blockIdx.x == 0u && threadIdx.x == 0u)
                    {
                        std::int32_t st = static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::Success));
                        for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                        {
                            const std::uint32_t ps = peer_phase0_status[p] & 0xFFu;
                            if (ps == 1u)
                            {
                                st = static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::PeerAborted));
                                break;
                            }
                            if (ps == 2u)
                                st = static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::RouteAssignmentMismatch));
                        }
                        *inv.validation_status = st;
                    }
                }
                else
                {
                __syncthreads();
                // Stage non-P2P peer payloads into root VRAM + validate peer slot epochs.
                if (threadIdx.x == 0u)
                {
                    if (parallel_peers)
                    {
                        std::uint32_t ok = 1u;
                        for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                        {
                            if ((peer_phase0_status[p] & 0xFFu) != 0u)
                            {
                                ok = 0u;
                                break;
                            }
                        }
                        if (blockIdx.x == 0u)
                        {
                            *inv.validation_status = ok
                                ? static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::Success))
                                : static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::PeerAborted));
                        }
                        smem.peer.flag = ok;
                    }
                    else
                    {
                        smem.peer.flag =
                            (*inv.validation_status == static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::Success)))
                                ? 1u
                                : 0u;
                    }
                }
                if (threadIdx.x < inv.peer_count && threadIdx.x < kMaxCachedPeers)
                {
                    smem.peer.cached_expected[threadIdx.x] =
                        pkt::loadSystemAcquire64(&inv.peers[threadIdx.x].control->consumed_epoch) + 1u;
                }
                __syncthreads();

                if (smem.peer.flag != 0u)
                {
                    if (inv.prefolded_cohort_rows &&
                        inv.ownership == MoENodeLocalRouteOwnership::ContinuationCohort)
                    {
                        std::uint32_t eff_rows = inv.physical_rows;
                        if (inv.live_rows != nullptr)
                        {
                            const int raw_live = *inv.live_rows;
                            eff_rows = raw_live <= 0
                                           ? 0u
                                           : (raw_live > static_cast<int>(inv.physical_rows)
                                                  ? inv.physical_rows
                                                  : static_cast<std::uint32_t>(raw_live));
                        }
                        for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                        {
                            const auto lane = inv.peers[p];
                            if (lane.mapped_route_payload == lane.route_payload)
                                continue;
                            for (std::uint32_t row = blockIdx.x; row < eff_rows; row += gridDim.x)
                            {
                                const std::size_t base = static_cast<std::size_t>(row) * width;
                                pkt::copyPeerPublishedRow(
                                    lane.mapped_route_payload + base, lane.route_payload + base, width);
                            }
                        }
                        const std::uint32_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
                        const std::uint32_t global_stride = gridDim.x * blockDim.x;
                        for (std::uint32_t row = global_tid; row < eff_rows; row += global_stride)
                        {
                            for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                            {
                                const auto &peer = inv.peers[p];
                                const std::uint64_t expected =
                                    p < kMaxCachedPeers
                                        ? smem.peer.cached_expected[p]
                                        : (pkt::loadSystemAcquire64(&peer.control->consumed_epoch) + 1u);
                                const std::uint64_t observed =
                                    pkt::loadPeerPublished(peer.slot_epochs + row) & ~kMoENodeLocalSlotEpochFlagsMask;
                                if (observed != expected)
                                {
                                    atomicCAS(
                                        reinterpret_cast<unsigned int *>(inv.validation_status),
                                        nl::raw(MoENodeLocalRouteExchangeCode::Success),
                                        nl::raw(MoENodeLocalRouteExchangeCode::RouteAssignmentMismatch));
                                }
                            }
                        }
                    }
                    else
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
                }
            }

            // Synchronize ALL Phase-0 materializations & peer staging before Phase-1 fold
            // and before retiring remote lanes / releasing CPU ticket consumed_sequence!
            dev::cooperativeGridSync<5u>(inv.barrier_state);

            if (inv.remote_lane_count > 0u && inv.retire_remote_lanes_on_final_stage)
            {
                for (std::uint32_t lane = blockIdx.x; lane < inv.remote_lane_count; lane += gridDim.x)
                {
                    if (track_single_remote && lane == 0u && phase0_meta[0] == 1u)
                        continue;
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
            if (inv.canonical_ticket_count > 0u && blockIdx.x == 0u)
            {
                for (std::uint32_t t = 0u; t < inv.canonical_ticket_count; ++t)
                {
                    if (track_single_ticket && t == 0u && phase0_meta[5] == 1u)
                        continue;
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
            } // end if (!fast_zero_copy_phase0)

            // =================================================================
            // Phase 1: Deterministic Ascending 0..top_k-1 Fold + Optional SharedGate
            // =================================================================
            const bool validation_ok =
                skip_phase0_materialization
                    ? validation_ok_fast
                    : ((inv.peer_count == 0u) ||
                       (*inv.validation_status ==
                        static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::Success))));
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

            const bool fast_cohort_small_m =
                validation_ok &&
                inv.peer_count > 0u &&
                inv.ownership == MoENodeLocalRouteOwnership::ContinuationCohort &&
                !fixed_point_fold &&
                inv.physical_rows <= 16u &&
                inv.top_k <= 32u &&
                (width & 3u) == 0u &&
                gridDim.x >= inv.physical_rows;

            if (fast_cohort_small_m)
            {
                // Multi-CTA 128-bit vectorized ContinuationCohort fold + optional SharedExpertGate
                // across all gridDim.x CTAs (e.g. 10 CTAs on M=1 -> 64 float4s/CTA). Supports both
                // prefolded_cohort_rows (1 row/peer = 10x less P2P traffic, 0-ULP serial-vs-grouped!)
                // and exact per-slot cohort fold.
                const std::uint32_t ctas_per_row = gridDim.x / inv.physical_rows;
                const std::uint32_t row = blockIdx.x / ctas_per_row;
                const std::uint32_t sub = blockIdx.x - row * ctas_per_row;
                if (row < inv.physical_rows)
                {
                    const std::size_t row_out_base = static_cast<std::size_t>(row) * width;
                    const std::size_t d4 = width >> 2u;
                    const std::size_t vecs_per_sub = (d4 + ctas_per_row - 1u) / ctas_per_row;
                    const std::size_t vc_begin = static_cast<std::size_t>(sub) * vecs_per_sub;
                    const std::size_t vc_end =
                        (vc_begin + vecs_per_sub < d4) ? (vc_begin + vecs_per_sub) : d4;

                    if (threadIdx.x < inv.top_k)
                    {
                        const std::uint32_t slot = row * inv.top_k + threadIdx.x;
                        const std::int32_t participant =
                            nl::routeParticipantForSlot(inv.domain_assignment, slot);
                        std::uint8_t kind = 0u;
                        if (participant >= 0)
                            kind = 1u;
                        else if (inv.external_route_source ==
                                 MoEExternalCanonicalRouteSource::RootCanonicalRouteBank)
                            kind = 2u;
                        smem.fold.route_kind[threadIdx.x] = kind;
                        std::uint32_t wbits = 0u;
                        const float rw = (kind == 1u) ? inv.cohort_route_weights[slot] : 1.0f;
                        __builtin_memcpy(&wbits, &rw, sizeof(wbits));
                        smem.fold.route_ptr[threadIdx.x] =
                            reinterpret_cast<const void *>(static_cast<std::uintptr_t>(wbits));
                        smem.fold.tk_compact_for_orig[threadIdx.x] = -1;
                    }
                    __syncthreads();
                    if (fast_direct_tk0_fold && row == 0u)
                    {
                        const auto &tk0 = inv.canonical_tickets[0];
                        const std::uint32_t n_ent = phase0_meta[4];
                        if (threadIdx.x < n_ent)
                        {
                            const std::int32_t orig = pkt::loadPeerPublished(tk0.original_route_slots + threadIdx.x);
                            const std::int32_t comp = pkt::loadPeerPublished(tk0.compact_route_slots + threadIdx.x);
                            if (orig >= 0 && static_cast<std::uint32_t>(orig) < inv.top_k)
                                smem.fold.tk_compact_for_orig[orig] = comp;
                        }
                        __syncthreads();
                    }

                    auto *out4 = reinterpret_cast<float4 *>(inv.routed_output + row_out_base);
                    if (inv.prefolded_cohort_rows && inv.fuse_shared_expert_gate)
                    {
                        // Fused 1-pass prefolded ContinuationCohort fold + peer shared reduce +
                        // SharedExpertGate + FP16/FP32 dense broadcast:
                        //   - ZERO intermediate HBM2 write-then-read of `routed_output`
                        //   - ZERO `__syncthreads()` between routed fold and shared gate
                        //   - Issues ALL 6 peer P2P loads (3 route + 3 shared) UPFRONT before the
                        //     local r=0..top_k-1 loop so all PCIe/P2P RTTs overlap in ONE flight!
                        auto *sh4 = reinterpret_cast<float4 *>(inv.shared_output + row_out_base);
                        auto *cb4 = reinterpret_cast<float4 *>(inv.combined_output + row_out_base);
                        if (static_cast<int>(row) >= effective_rows)
                        {
                            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            for (std::size_t vc = vc_begin + threadIdx.x; vc < vc_end; vc += blockDim.x)
                            {
                                out4[vc] = z4;
                                sh4[vc] = z4;
                                cb4[vc] = z4;
                            }
                        }
                        else
                        {
                            const float *x = inv.shared_gate_input + row_out_base;
                            const float gate = precompute_gate
                                                   ? precomputed_gates[row]
                                                   : rocm::moe_shared_gate::gateValue256(
                                                         x, inv.shared_gate_weights, static_cast<int>(inv.d_model),
                                                         smem.fold.gate_warp_sums);
                            float *dense_base = inv.dense_pub.payload;
                            float *dense_dst = inv.fuse_mapped_dense_broadcast
                                                   ? (dense_base + row_out_base)
                                                   : nullptr;
                            auto *dn4 = dense_dst != nullptr ? reinterpret_cast<float4 *>(dense_dst) : nullptr;
                            const bool fast3_peers = (inv.peer_count == 3u) && inv.fuse_peer_shared_reduce;
                            for (std::size_t vc = vc_begin + threadIdx.x; vc < vc_end; vc += blockDim.x)
                            {
                                const float4 root_s = sh4[vc];
                                float4 pr0{}, pr1{}, pr2{};
                                float4 ps0{}, ps1{}, ps2{};
                                if (fast3_peers)
                                {
                                    auto loadPeerPair = [&](std::uint32_t pi, float4 &pr, float4 &ps) __attribute__((always_inline)) {
                                        const auto &peer = cached_peers[pi];
                                        const auto *rp4 = reinterpret_cast<const float4 *>(peer.route_payload + row_out_base);
                                        pr = (peer.mapped_route_payload == peer.route_payload)
                                                 ? pkt::loadPeerPublishedFloat4(rp4 + vc)
                                                 : rp4[vc];
                                        const float *sp_src =
                                            (peer.mapped_shared_payload == peer.shared_payload)
                                                ? peer.shared_payload
                                                : peer.mapped_shared_payload;
                                        ps = pkt::loadPeerPublishedFloat4(
                                            reinterpret_cast<const float4 *>(sp_src + row_out_base) + vc);
                                    };
                                    loadPeerPair(0u, pr0, ps0);
                                    loadPeerPair(1u, pr1, ps1);
                                    loadPeerPair(2u, pr2, ps2);
                                }
                                float4 sum = phase0_prefold_local ? out4[vc] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                                for (std::uint32_t r = 0u; r < inv.top_k; ++r)
                                {
                                    const std::uint8_t kind = smem.fold.route_kind[r];
                                    if (kind == 0u || (phase0_prefold_local && kind == 1u))
                                        continue;
                                    auto *slot4 = reinterpret_cast<float4 *>(
                                        inv.canonical_route_contributions +
                                        static_cast<std::size_t>(row * inv.top_k + r) * width);
                                    float4 v{};
                                    if (kind == 2u && fast_direct_tk0_fold)
                                    {
                                        const std::int32_t comp = smem.fold.tk_compact_for_orig[r];
                                        if (comp == kMoEOverlayCanonicalTicketZeroSlot)
                                        {
                                            v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                            slot4[vc] = v;
                                        }
                                        else if (comp >= 0 &&
                                                 static_cast<std::size_t>(comp) < inv.canonical_tickets[0].route_capacity)
                                        {
                                            const auto *tk_src4 = reinterpret_cast<const float4 *>(
                                                inv.canonical_tickets[0].compact_preweighted_contributions_fp32 +
                                                static_cast<std::size_t>(comp) * width);
                                            v = pkt::loadPeerPublishedFloat4(tk_src4 + vc);
                                            slot4[vc] = v;
                                        }
                                        else
                                        {
                                            v = slot4[vc];
                                        }
                                    }
                                    else
                                    {
                                        v = slot4[vc];
                                    }
                                    if (kind == 1u)
                                    {
                                        const std::uint32_t wbits = static_cast<std::uint32_t>(
                                            reinterpret_cast<std::uintptr_t>(smem.fold.route_ptr[r]));
                                        float w = 0.0f;
                                        __builtin_memcpy(&w, &wbits, sizeof(w));
                                        sum.x = device_fp32_contract::add(sum.x, device_fp32_contract::multiply(v.x, w));
                                        sum.y = device_fp32_contract::add(sum.y, device_fp32_contract::multiply(v.y, w));
                                        sum.z = device_fp32_contract::add(sum.z, device_fp32_contract::multiply(v.z, w));
                                        sum.w = device_fp32_contract::add(sum.w, device_fp32_contract::multiply(v.w, w));
                                    }
                                    else
                                    {
                                        sum.x = device_fp32_contract::add(sum.x, v.x);
                                        sum.y = device_fp32_contract::add(sum.y, v.y);
                                        sum.z = device_fp32_contract::add(sum.z, v.z);
                                        sum.w = device_fp32_contract::add(sum.w, v.w);
                                    }
                                }
                                float4 reduced_s = root_s;
                                if (fast3_peers)
                                {
                                    auto add4 = [](float4 a, float4 b) __attribute__((always_inline)) {
                                        return make_float4(
                                            device_fp32_contract::add(a.x, b.x),
                                            device_fp32_contract::add(a.y, b.y),
                                            device_fp32_contract::add(a.z, b.z),
                                            device_fp32_contract::add(a.w, b.w));
                                    };
                                    sum = add4(sum, pr0);
                                    sum = add4(sum, pr1);
                                    sum = add4(sum, pr2);
                                    const float4 ps_arr[3] = {ps0, ps1, ps2};
                                    reduced_s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    bool added_root = false;
                                    bool added_any = false;
#pragma unroll
                                    for (std::uint32_t p = 0u; p < 3u; ++p)
                                    {
                                        if (!added_root && inv.root_participant < cached_peers[p].producer_participant)
                                        {
                                            reduced_s = added_any ? add4(reduced_s, root_s) : root_s;
                                            added_root = true;
                                            added_any = true;
                                        }
                                        reduced_s = added_any ? add4(reduced_s, ps_arr[p]) : ps_arr[p];
                                        added_any = true;
                                    }
                                    if (!added_root)
                                        reduced_s = added_any ? add4(reduced_s, root_s) : root_s;
                                }
                                else
                                {
#pragma unroll 1
                                    for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                                    {
                                        const auto &peer =
                                            (p < kMaxCachedPeers) ? cached_peers[p] : inv.peers[p];
                                        const auto *p4 = reinterpret_cast<const float4 *>(
                                            peer.route_payload + row_out_base);
                                        const float4 pv = (peer.mapped_route_payload == peer.route_payload)
                                                              ? pkt::loadPeerPublishedFloat4(p4 + vc)
                                                              : p4[vc];
                                        sum.x = device_fp32_contract::add(sum.x, pv.x);
                                        sum.y = device_fp32_contract::add(sum.y, pv.y);
                                        sum.z = device_fp32_contract::add(sum.z, pv.z);
                                        sum.w = device_fp32_contract::add(sum.w, pv.w);
                                    }
                                    if (inv.fuse_peer_shared_reduce)
                                    {
                                        reduced_s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                        bool added_root = false;
                                        bool added_any = false;
#pragma unroll 1
                                        for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                                        {
                                            const auto &peer =
                                                (p < kMaxCachedPeers) ? cached_peers[p] : inv.peers[p];
                                            if (!added_root && inv.root_participant < peer.producer_participant)
                                            {
                                                reduced_s = added_any
                                                                ? make_float4(
                                                                      device_fp32_contract::add(reduced_s.x, root_s.x),
                                                                      device_fp32_contract::add(reduced_s.y, root_s.y),
                                                                      device_fp32_contract::add(reduced_s.z, root_s.z),
                                                                      device_fp32_contract::add(reduced_s.w, root_s.w))
                                                                : root_s;
                                                added_root = true;
                                                added_any = true;
                                            }
                                            const float *p_src =
                                                (peer.mapped_shared_payload == peer.shared_payload)
                                                    ? peer.shared_payload
                                                    : peer.mapped_shared_payload;
                                            const float4 ps = pkt::loadPeerPublishedFloat4(
                                                reinterpret_cast<const float4 *>(p_src + row_out_base) + vc);
                                            reduced_s = added_any
                                                            ? make_float4(
                                                                  device_fp32_contract::add(reduced_s.x, ps.x),
                                                                  device_fp32_contract::add(reduced_s.y, ps.y),
                                                                  device_fp32_contract::add(reduced_s.z, ps.z),
                                                                  device_fp32_contract::add(reduced_s.w, ps.w))
                                                            : ps;
                                            added_any = true;
                                        }
                                        if (!added_root)
                                        {
                                            reduced_s = added_any
                                                            ? make_float4(
                                                                  device_fp32_contract::add(reduced_s.x, root_s.x),
                                                                  device_fp32_contract::add(reduced_s.y, root_s.y),
                                                                  device_fp32_contract::add(reduced_s.z, root_s.z),
                                                                  device_fp32_contract::add(reduced_s.w, root_s.w))
                                                            : root_s;
                                        }
                                    }
                                }
                                out4[vc] = sum;
                                const float4 gated = make_float4(
                                    device_fp32_contract::multiply(gate, reduced_s.x),
                                    device_fp32_contract::multiply(gate, reduced_s.y),
                                    device_fp32_contract::multiply(gate, reduced_s.z),
                                    device_fp32_contract::multiply(gate, reduced_s.w));
                                const float4 comb = make_float4(
                                    device_fp32_contract::add(sum.x, gated.x),
                                    device_fp32_contract::add(sum.y, gated.y),
                                    device_fp32_contract::add(sum.z, gated.z),
                                    device_fp32_contract::add(sum.w, gated.w));
                                sh4[vc] = gated;
                                if (dn4 != nullptr && inv.dense_pub_fp16)
                                {
                                    const __half2 h0 = __float22half2_rn(make_float2(comb.x, comb.y));
                                    const __half2 h1 = __float22half2_rn(make_float2(comb.z, comb.w));
                                    __half2 pair[2] = {h0, h1};
                                    uint2 packed{};
                                    __builtin_memcpy(&packed, pair, sizeof(packed));
                                    storeDensePubFP16x4(
                                        inv, static_cast<std::size_t>(row) * (width >> 1u), vc, packed);
                                    const float2 u0 = __half22float2(h0);
                                    const float2 u1 = __half22float2(h1);
                                    cb4[vc] = make_float4(u0.x, u0.y, u1.x, u1.y);
                                }
                                else
                                {
                                    cb4[vc] = comb;
                                    if (dn4 != nullptr)
                                        storeDensePubFP32x4(inv, row_out_base, vc, comb);
                                }
                            }
                        }
                    }
                    else
                    {
                    if (inv.prefolded_cohort_rows)
                    {
                        if (static_cast<int>(row) >= effective_rows)
                        {
                            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            for (std::size_t vc = vc_begin + threadIdx.x; vc < vc_end; vc += blockDim.x)
                                out4[vc] = z4;
                        }
                        else
                        {
                            for (std::size_t vc = vc_begin + threadIdx.x; vc < vc_end; vc += blockDim.x)
                            {
                                float4 sum = phase0_prefold_local ? out4[vc] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                                for (std::uint32_t r = 0u; r < inv.top_k; ++r)
                                {
                                    const std::uint8_t kind = smem.fold.route_kind[r];
                                    if (kind == 0u || (phase0_prefold_local && kind == 1u))
                                        continue;
                                    auto *slot4 = reinterpret_cast<float4 *>(
                                        inv.canonical_route_contributions +
                                        static_cast<std::size_t>(row * inv.top_k + r) * width);
                                    float4 v{};
                                    if (kind == 2u && fast_direct_tk0_fold)
                                    {
                                        const std::int32_t comp = smem.fold.tk_compact_for_orig[r];
                                        if (comp == kMoEOverlayCanonicalTicketZeroSlot)
                                        {
                                            v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                            slot4[vc] = v;
                                        }
                                        else if (comp >= 0 &&
                                                 static_cast<std::size_t>(comp) < inv.canonical_tickets[0].route_capacity)
                                        {
                                            const auto *tk_src4 = reinterpret_cast<const float4 *>(
                                                inv.canonical_tickets[0].compact_preweighted_contributions_fp32 +
                                                static_cast<std::size_t>(comp) * width);
                                            v = pkt::loadPeerPublishedFloat4(tk_src4 + vc);
                                            slot4[vc] = v;
                                        }
                                        else
                                        {
                                            v = slot4[vc];
                                        }
                                    }
                                    else
                                    {
                                        v = slot4[vc];
                                    }
                                    if (kind == 1u)
                                    {
                                        const std::uint32_t wbits = static_cast<std::uint32_t>(
                                            reinterpret_cast<std::uintptr_t>(smem.fold.route_ptr[r]));
                                        float w = 0.0f;
                                        __builtin_memcpy(&w, &wbits, sizeof(w));
                                        sum.x = device_fp32_contract::add(sum.x, device_fp32_contract::multiply(v.x, w));
                                        sum.y = device_fp32_contract::add(sum.y, device_fp32_contract::multiply(v.y, w));
                                        sum.z = device_fp32_contract::add(sum.z, device_fp32_contract::multiply(v.z, w));
                                        sum.w = device_fp32_contract::add(sum.w, device_fp32_contract::multiply(v.w, w));
                                    }
                                    else
                                    {
                                        sum.x = device_fp32_contract::add(sum.x, v.x);
                                        sum.y = device_fp32_contract::add(sum.y, v.y);
                                        sum.z = device_fp32_contract::add(sum.z, v.z);
                                        sum.w = device_fp32_contract::add(sum.w, v.w);
                                    }
                                }
#pragma unroll 1
                                for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                                {
                                    const auto &peer =
                                        (p < kMaxCachedPeers) ? cached_peers[p] : inv.peers[p];
                                    float4 pv{};
                                    if (p < 32u && ((smem.fold.peer_fp16_mask >> p) & 1u) != 0u)
                                    {
                                        const auto *src_u64 = reinterpret_cast<const std::uint64_t *>(
                                            reinterpret_cast<const __half2 *>(peer.route_payload) +
                                            static_cast<std::size_t>(row) * (width >> 1u));
                                        const std::uint64_t raw64 = pkt::loadPeerPublished(src_u64 + vc);
                                        __half2 h0{}, h1{};
                                        const std::uint32_t lo32 = static_cast<std::uint32_t>(raw64 & 0xFFFFFFFFull);
                                        const std::uint32_t hi32 = static_cast<std::uint32_t>(raw64 >> 32u);
                                        __builtin_memcpy(&h0, &lo32, sizeof(h0));
                                        __builtin_memcpy(&h1, &hi32, sizeof(h1));
                                        const float2 a = __half22float2(h0);
                                        const float2 b = __half22float2(h1);
                                        pv = make_float4(a.x, a.y, b.x, b.y);
                                    }
                                    else
                                    {
                                        const auto *p4 = reinterpret_cast<const float4 *>(
                                            peer.route_payload + row_out_base);
                                        pv = (peer.mapped_route_payload == peer.route_payload)
                                                 ? pkt::loadPeerPublishedFloat4(p4 + vc)
                                                 : p4[vc];
                                    }
                                    sum.x = device_fp32_contract::add(sum.x, pv.x);
                                    sum.y = device_fp32_contract::add(sum.y, pv.y);
                                    sum.z = device_fp32_contract::add(sum.z, pv.z);
                                    sum.w = device_fp32_contract::add(sum.w, pv.w);
                                }
                                out4[vc] = sum;
                            }
                        }
                    }
                    else
                    for (std::size_t vc = vc_begin + threadIdx.x; vc < vc_end; vc += blockDim.x)
                    {
                        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                        for (std::uint32_t r = 0u; r < inv.top_k; ++r)
                        {
                            const std::uint8_t kind = smem.fold.route_kind[r];
                            if (kind == 0u)
                                continue;
                            const std::size_t slot_base =
                                static_cast<std::size_t>(row * inv.top_k + r) * width;
                            float4 contrib = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (kind == 1u)
                            {
                                const float4 local4 = reinterpret_cast<const float4 *>(
                                    inv.canonical_route_contributions + slot_base)[vc];
                                bool added_root = false;
                                bool added_operand = false;
#pragma unroll 1
                                for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                                {
                                    const auto &peer =
                                        (p < kMaxCachedPeers) ? cached_peers[p] : inv.peers[p];
                                    if (!added_root && inv.root_participant < peer.producer_participant)
                                    {
                                        contrib = added_operand
                                                      ? make_float4(
                                                            device_fp32_contract::add(contrib.x, local4.x),
                                                            device_fp32_contract::add(contrib.y, local4.y),
                                                            device_fp32_contract::add(contrib.z, local4.z),
                                                            device_fp32_contract::add(contrib.w, local4.w))
                                                      : local4;
                                        added_root = true;
                                        added_operand = true;
                                    }
                                    const auto *p4 = reinterpret_cast<const float4 *>(
                                        peer.route_payload + slot_base);
                                    const float4 pv = (peer.mapped_route_payload == peer.route_payload)
                                                          ? pkt::loadPeerPublishedFloat4(p4 + vc)
                                                          : p4[vc];
                                    contrib = added_operand
                                                  ? make_float4(
                                                        device_fp32_contract::add(contrib.x, pv.x),
                                                        device_fp32_contract::add(contrib.y, pv.y),
                                                        device_fp32_contract::add(contrib.z, pv.z),
                                                        device_fp32_contract::add(contrib.w, pv.w))
                                                  : pv;
                                    added_operand = true;
                                }
                                if (!added_root)
                                {
                                    contrib = added_operand
                                                  ? make_float4(
                                                        device_fp32_contract::add(contrib.x, local4.x),
                                                        device_fp32_contract::add(contrib.y, local4.y),
                                                        device_fp32_contract::add(contrib.z, local4.z),
                                                        device_fp32_contract::add(contrib.w, local4.w))
                                                  : local4;
                                }
                                const std::uint32_t wbits = static_cast<std::uint32_t>(
                                    reinterpret_cast<std::uintptr_t>(smem.fold.route_ptr[r]));
                                float w = 0.0f;
                                __builtin_memcpy(&w, &wbits, sizeof(w));
                                contrib.x = device_fp32_contract::multiply(contrib.x, w);
                                contrib.y = device_fp32_contract::multiply(contrib.y, w);
                                contrib.z = device_fp32_contract::multiply(contrib.z, w);
                                contrib.w = device_fp32_contract::multiply(contrib.w, w);
                            }
                            else
                            {
                                contrib = reinterpret_cast<const float4 *>(
                                    inv.canonical_route_contributions + slot_base)[vc];
                            }
                            sum.x = __fadd_rn(sum.x, contrib.x);
                            sum.y = __fadd_rn(sum.y, contrib.y);
                            sum.z = __fadd_rn(sum.z, contrib.z);
                            sum.w = __fadd_rn(sum.w, contrib.w);
                        }
                        out4[vc] = sum;
                    }

                    if (inv.fuse_shared_expert_gate)
                    {
                        __syncthreads();
                        auto *sh4 = reinterpret_cast<float4 *>(inv.shared_output + row_out_base);
                        auto *cb4 = reinterpret_cast<float4 *>(inv.combined_output + row_out_base);
                        if (static_cast<int>(row) >= effective_rows)
                        {
                            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            for (std::size_t vc = vc_begin + threadIdx.x; vc < vc_end; vc += blockDim.x)
                            {
                                sh4[vc] = z4;
                                cb4[vc] = z4;
                            }
                        }
                        else
                        {
                            const float *x = inv.shared_gate_input + row_out_base;
                            const float gate = precompute_gate
                                                   ? precomputed_gates[row]
                                                   : rocm::moe_shared_gate::gateValue256(
                                                         x, inv.shared_gate_weights, static_cast<int>(inv.d_model),
                                                         smem.fold.gate_warp_sums);
                            float *dense_base = inv.dense_pub.payload;
                            float *dense_dst = inv.fuse_mapped_dense_broadcast
                                                   ? (dense_base + row_out_base)
                                                   : nullptr;
                            auto *dn4 = dense_dst != nullptr ? reinterpret_cast<float4 *>(dense_dst) : nullptr;
                            for (std::size_t vc = vc_begin + threadIdx.x; vc < vc_end; vc += blockDim.x)
                            {
                                float4 reduced_s = sh4[vc];
                                if (inv.fuse_peer_shared_reduce)
                                {
                                    const float4 root_s = reduced_s;
                                    reduced_s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    bool added_root = false;
                                    bool added_any = false;
#pragma unroll 1
                                    for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                                    {
                                        const auto &peer =
                                            (p < kMaxCachedPeers) ? cached_peers[p] : inv.peers[p];
                                        if (!added_root && inv.root_participant < peer.producer_participant)
                                        {
                                            reduced_s = added_any
                                                            ? make_float4(
                                                                  device_fp32_contract::add(reduced_s.x, root_s.x),
                                                                  device_fp32_contract::add(reduced_s.y, root_s.y),
                                                                  device_fp32_contract::add(reduced_s.z, root_s.z),
                                                                  device_fp32_contract::add(reduced_s.w, root_s.w))
                                                            : root_s;
                                            added_root = true;
                                            added_any = true;
                                        }
                                        const float *p_src =
                                            (peer.mapped_shared_payload == peer.shared_payload)
                                                ? peer.shared_payload
                                                : peer.mapped_shared_payload;
                                        const float4 ps = pkt::loadPeerPublishedFloat4(
                                            reinterpret_cast<const float4 *>(p_src + row_out_base) + vc);
                                        reduced_s = added_any
                                                        ? make_float4(
                                                              device_fp32_contract::add(reduced_s.x, ps.x),
                                                              device_fp32_contract::add(reduced_s.y, ps.y),
                                                              device_fp32_contract::add(reduced_s.z, ps.z),
                                                              device_fp32_contract::add(reduced_s.w, ps.w))
                                                        : ps;
                                        added_any = true;
                                    }
                                    if (!added_root)
                                    {
                                        reduced_s = added_any
                                                        ? make_float4(
                                                              device_fp32_contract::add(reduced_s.x, root_s.x),
                                                              device_fp32_contract::add(reduced_s.y, root_s.y),
                                                              device_fp32_contract::add(reduced_s.z, root_s.z),
                                                              device_fp32_contract::add(reduced_s.w, root_s.w))
                                                        : root_s;
                                    }
                                }
                                const float4 r = out4[vc];
                                const float4 gated = make_float4(
                                    device_fp32_contract::multiply(gate, reduced_s.x),
                                    device_fp32_contract::multiply(gate, reduced_s.y),
                                    device_fp32_contract::multiply(gate, reduced_s.z),
                                    device_fp32_contract::multiply(gate, reduced_s.w));
                                const float4 comb = make_float4(
                                    device_fp32_contract::add(r.x, gated.x),
                                    device_fp32_contract::add(r.y, gated.y),
                                    device_fp32_contract::add(r.z, gated.z),
                                    device_fp32_contract::add(r.w, gated.w));
                                sh4[vc] = gated;
                                if (dn4 != nullptr && inv.dense_pub_fp16)
                                {
                                    const __half2 h0 = __float22half2_rn(make_float2(comb.x, comb.y));
                                    const __half2 h1 = __float22half2_rn(make_float2(comb.z, comb.w));
                                    __half2 pair[2] = {h0, h1};
                                    uint2 packed{};
                                    __builtin_memcpy(&packed, pair, sizeof(packed));
                                    storeDensePubFP16x4(
                                        inv, static_cast<std::size_t>(row) * (width >> 1u), vc, packed);
                                    const float2 u0 = __half22float2(h0);
                                    const float2 u1 = __half22float2(h1);
                                    cb4[vc] = make_float4(u0.x, u0.y, u1.x, u1.y);
                                }
                                else
                                {
                                    cb4[vc] = comb;
                                    if (dn4 != nullptr)
                                        storeDensePubFP32x4(inv, row_out_base, vc, comb);
                                }
                            }
                        }
                    }
                    } // end else (!(prefolded_cohort_rows && fuse_shared_expert_gate))
                    __syncthreads();
                }
            }
            else
            for (std::uint32_t row = blockIdx.x; row < inv.physical_rows; row += gridDim.x)
            {
                const std::size_t row_out_base = static_cast<std::size_t>(row) * width;
                bool fused_gate_done = false;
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
                else if (inv.prefolded_cohort_rows &&
                         inv.ownership == MoENodeLocalRouteOwnership::ContinuationCohort &&
                         inv.top_k <= 32u)
                {
                    if (static_cast<int>(row) >= effective_rows)
                    {
                        pkt::zeroLocalFP32Row(inv.routed_output + row_out_base, width);
                    }
                    else
                    {
                        if (threadIdx.x < inv.top_k)
                        {
                            const std::uint32_t slot = row * inv.top_k + threadIdx.x;
                            const std::int32_t participant =
                                nl::routeParticipantForSlot(inv.domain_assignment, slot);
                            std::uint8_t kind = 0u;
                            if (participant >= 0)
                                kind = 1u;
                            else if (inv.external_route_source ==
                                     MoEExternalCanonicalRouteSource::RootCanonicalRouteBank)
                                kind = 2u;
                            smem.fold.route_kind[threadIdx.x] = kind;
                            // Reuse route_ptr[r] low 32 bits as bit-cast FP32 weight (aligned, zero extra LDS).
                            std::uint32_t wbits = 0u;
                            const float rw = (kind == 1u) ? inv.cohort_route_weights[slot] : 1.0f;
                            __builtin_memcpy(&wbits, &rw, sizeof(wbits));
                            smem.fold.route_ptr[threadIdx.x] =
                                reinterpret_cast<const void *>(static_cast<std::uintptr_t>(wbits));
                            smem.fold.tk_compact_for_orig[threadIdx.x] = -1;
                        }
                        if (threadIdx.x == 0u)
                        {
                            std::uint32_t fp16_m = 0u;
                            std::uint32_t comb_m = 0u;
                            if (parallel_peers_prefolded_staged)
                            {
                                // Read Phase-0-cached peer format bits from local HBM2 instead of
                                // re-reading peer.slot_epochs[row] over PCIe on every row!
                                for (std::uint32_t p = 0u; p < inv.peer_count && p < 32u; ++p)
                                {
                                    const std::uint32_t flags = peer_phase0_status[p];
                                    if ((flags & 0x100u) != 0u)
                                        fp16_m |= (std::uint32_t{1} << p);
                                    if ((flags & 0x200u) != 0u)
                                        comb_m |= (std::uint32_t{1} << p);
                                }
                            }
                            else
                            {
                                for (std::uint32_t p = 0u; p < inv.peer_count && p < 32u; ++p)
                                {
                                    const auto &peer = (p < kMaxCachedPeers) ? cached_peers[p] : inv.peers[p];
                                    const std::uint64_t ep = pkt::loadPeerPublished(peer.slot_epochs + row);
                                    if ((ep & kMoENodeLocalSlotEpochFP16Bit) != 0u)
                                        fp16_m |= (std::uint32_t{1} << p);
                                    if ((ep & kMoENodeLocalSlotEpochCombinedFP16Bit) != 0u)
                                        comb_m |= (std::uint32_t{1} << p);
                                }
                            }
                            smem.fold.peer_fp16_mask = fp16_m;
                            smem.fold.peer_combined_fp16_mask = comb_m;
                        }
                        __syncthreads();
                        if (fast_direct_tk0_fold && threadIdx.x == 0u)
                        {
                            // original_route_slots is strictly ascending: O(log N) lower_bound
                            // locates this row's [row*top_k, (row+1)*top_k) CPU ticket entries
                            // directly in Phase 1, bypassing Phase 0b PCIe copy + grid sync!
                            const auto &tk0 = inv.canonical_tickets[0];
                            const std::uint32_t n_ent = phase0_meta[4];
                            const std::int32_t slot_lo = static_cast<std::int32_t>(row * inv.top_k);
                            const std::int32_t slot_hi = slot_lo + static_cast<std::int32_t>(inv.top_k);
                            std::uint32_t lo = 0u, hi = n_ent;
                            while (lo < hi)
                            {
                                const std::uint32_t mid = (lo + hi) >> 1u;
                                if (pkt::loadPeerPublished(tk0.original_route_slots + mid) < slot_lo)
                                    lo = mid + 1u;
                                else
                                    hi = mid;
                            }
                            for (std::uint32_t e = lo; e < n_ent; ++e)
                            {
                                const std::int32_t orig = pkt::loadPeerPublished(tk0.original_route_slots + e);
                                if (orig >= slot_hi)
                                    break;
                                if (orig >= slot_lo)
                                {
                                    smem.fold.tk_compact_for_orig[orig - slot_lo] =
                                        pkt::loadPeerPublished(tk0.compact_route_slots + e);
                                }
                            }
                        }
                        if (fast_direct_tk0_fold)
                            __syncthreads();
                        if ((width & 3u) == 0u && inv.fuse_shared_expert_gate)
                        {
                            // Fused 1-pass prefill/large-M ContinuationCohort fold + peer shared reduce +
                            // SharedExpertGate + FP16/FP32 dense broadcast:
                            //   - ZERO intermediate HBM2 write-then-read of `routed_output`
                            //   - ZERO `__syncthreads()` between routed fold and shared gate
                            //   - Issues ALL 6 peer P2P loads (3 route + 3 shared) UPFRONT before the
                            //     local r=0..top_k-1 loop so all PCIe/P2P RTTs overlap in ONE flight!
                            fused_gate_done = true;
                            const std::size_t vecs = width >> 2u;
                            auto *out4 = reinterpret_cast<float4 *>(inv.routed_output + row_out_base);
                            auto *sh4 = reinterpret_cast<float4 *>(inv.shared_output + row_out_base);
                            auto *cb4 = reinterpret_cast<float4 *>(inv.combined_output + row_out_base);
                            const float *x = inv.shared_gate_input + row_out_base;
                            const float gate = rocm::moe_shared_gate::gateValue256(
                                x, inv.shared_gate_weights, static_cast<int>(inv.d_model), smem.fold.gate_warp_sums);
                            float *dense_base = inv.dense_pub.payload;
                            float *dense_dst = inv.fuse_mapped_dense_broadcast
                                                   ? (dense_base + row_out_base)
                                                   : nullptr;
                            auto *dn4 = dense_dst != nullptr ? reinterpret_cast<float4 *>(dense_dst) : nullptr;
                            const bool fast3_peers = (inv.peer_count == 3u) && inv.fuse_peer_shared_reduce;
                            const std::uint32_t peer_fp16_mask = smem.fold.peer_fp16_mask;
                            const std::uint32_t peer_combined_fp16_mask = smem.fold.peer_combined_fp16_mask;
                            auto add4 = [](float4 a, float4 b) __attribute__((always_inline)) {
                                return make_float4(
                                    device_fp32_contract::add(a.x, b.x),
                                    device_fp32_contract::add(a.y, b.y),
                                    device_fp32_contract::add(a.z, b.z),
                                    device_fp32_contract::add(a.w, b.w));
                            };
                            if (fast3_peers && (peer_combined_fp16_mask == 7u) && ((width & 7u) == 0u))
                            {
                                // Ultra-fast 16B-burst CombinedFP16 path:
                                //   - Peers already fused `routed_p + gate * shared_p` into `route_payload`!
                                //   - Root already prefolded local `kind==1` routes into `out4` in Phase 0!
                                //   - Issues ONLY 3 x 16B PCIe loads (8 FP16s/thread -> 1 pass for H=2048!)
                                //     and ZERO `shared_payload` reads!
                                const std::size_t vecs8 = width >> 3u;
                                const auto *p0_f4 = reinterpret_cast<const float4 *>(
                                    reinterpret_cast<const __half2 *>(cached_peers[0].route_payload) +
                                    static_cast<std::size_t>(row) * (width >> 1u));
                                const auto *p1_f4 = reinterpret_cast<const float4 *>(
                                    reinterpret_cast<const __half2 *>(cached_peers[1].route_payload) +
                                    static_cast<std::size_t>(row) * (width >> 1u));
                                const auto *p2_f4 = reinterpret_cast<const float4 *>(
                                    reinterpret_cast<const __half2 *>(cached_peers[2].route_payload) +
                                    static_cast<std::size_t>(row) * (width >> 1u));
                                auto *dn_u4 = (dn4 != nullptr && inv.dense_pub_fp16)
                                                  ? reinterpret_cast<uint4 *>(
                                                        reinterpret_cast<__half2 *>(dense_base) +
                                                        static_cast<std::size_t>(row) * (width >> 1u))
                                                  : nullptr;
                                auto unpackFP16x8 = [](float4 raw, float4 &lo, float4 &hi) __attribute__((always_inline)) {
                                    __half2 h[4];
                                    __builtin_memcpy(h, &raw, sizeof(h));
                                    const float2 f0 = __half22float2(h[0]);
                                    const float2 f1 = __half22float2(h[1]);
                                    const float2 f2 = __half22float2(h[2]);
                                    const float2 f3 = __half22float2(h[3]);
                                    lo = make_float4(f0.x, f0.y, f1.x, f1.y);
                                    hi = make_float4(f2.x, f2.y, f3.x, f3.y);
                                };
                                for (std::size_t v8 = threadIdx.x; v8 < vecs8; v8 += blockDim.x)
                                {
                                    const std::size_t vc0 = v8 << 1u;
                                    const std::size_t vc1 = vc0 + 1u;
                                    const float4 raw0 = pkt::loadPeerPublishedFloat4(p0_f4 + v8);
                                    const float4 raw1 = pkt::loadPeerPublishedFloat4(p1_f4 + v8);
                                    const float4 raw2 = pkt::loadPeerPublishedFloat4(p2_f4 + v8);
                                    const float4 rs0 = sh4[vc0];
                                    const float4 rs1 = sh4[vc1];
                                    float4 sum0 = phase0_prefold_local ? out4[vc0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    float4 sum1 = phase0_prefold_local ? out4[vc1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                                    for (std::uint32_t r = 0u; r < inv.top_k; ++r)
                                    {
                                        const std::uint8_t kind = smem.fold.route_kind[r];
                                        if (kind == 0u || (phase0_prefold_local && kind == 1u))
                                            continue;
                                        auto *slot4 = reinterpret_cast<float4 *>(
                                            inv.canonical_route_contributions +
                                            static_cast<std::size_t>(row * inv.top_k + r) * width);
                                        float4 v0{}, v1{};
                                        if (kind == 2u && fast_direct_tk0_fold)
                                        {
                                            const std::int32_t comp = smem.fold.tk_compact_for_orig[r];
                                            if (comp == kMoEOverlayCanonicalTicketZeroSlot)
                                            {
                                                v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                                v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                                slot4[vc0] = v0;
                                                slot4[vc1] = v1;
                                            }
                                            else if (comp >= 0 &&
                                                     static_cast<std::size_t>(comp) < inv.canonical_tickets[0].route_capacity)
                                            {
                                                const auto *tk_src4 = reinterpret_cast<const float4 *>(
                                                    inv.canonical_tickets[0].compact_preweighted_contributions_fp32 +
                                                    static_cast<std::size_t>(comp) * width);
                                                v0 = pkt::loadPeerPublishedFloat4(tk_src4 + vc0);
                                                v1 = pkt::loadPeerPublishedFloat4(tk_src4 + vc1);
                                                slot4[vc0] = v0;
                                                slot4[vc1] = v1;
                                            }
                                            else
                                            {
                                                v0 = slot4[vc0];
                                                v1 = slot4[vc1];
                                            }
                                        }
                                        else
                                        {
                                            v0 = slot4[vc0];
                                            v1 = slot4[vc1];
                                        }
                                        if (kind == 1u)
                                        {
                                            const std::uint32_t wbits = static_cast<std::uint32_t>(
                                                reinterpret_cast<std::uintptr_t>(smem.fold.route_ptr[r]));
                                            float w = 0.0f;
                                            __builtin_memcpy(&w, &wbits, sizeof(w));
                                            sum0.x = device_fp32_contract::add(sum0.x, device_fp32_contract::multiply(v0.x, w));
                                            sum0.y = device_fp32_contract::add(sum0.y, device_fp32_contract::multiply(v0.y, w));
                                            sum0.z = device_fp32_contract::add(sum0.z, device_fp32_contract::multiply(v0.z, w));
                                            sum0.w = device_fp32_contract::add(sum0.w, device_fp32_contract::multiply(v0.w, w));
                                            sum1.x = device_fp32_contract::add(sum1.x, device_fp32_contract::multiply(v1.x, w));
                                            sum1.y = device_fp32_contract::add(sum1.y, device_fp32_contract::multiply(v1.y, w));
                                            sum1.z = device_fp32_contract::add(sum1.z, device_fp32_contract::multiply(v1.z, w));
                                            sum1.w = device_fp32_contract::add(sum1.w, device_fp32_contract::multiply(v1.w, w));
                                        }
                                        else
                                        {
                                            sum0 = add4(sum0, v0);
                                            sum1 = add4(sum1, v1);
                                        }
                                    }
                                    float4 p0a{}, p0b{}, p1a{}, p1b{}, p2a{}, p2b{};
                                    unpackFP16x8(raw0, p0a, p0b);
                                    unpackFP16x8(raw1, p1a, p1b);
                                    unpackFP16x8(raw2, p2a, p2b);
                                    const float4 g0 = make_float4(
                                        device_fp32_contract::multiply(gate, rs0.x),
                                        device_fp32_contract::multiply(gate, rs0.y),
                                        device_fp32_contract::multiply(gate, rs0.z),
                                        device_fp32_contract::multiply(gate, rs0.w));
                                    const float4 g1 = make_float4(
                                        device_fp32_contract::multiply(gate, rs1.x),
                                        device_fp32_contract::multiply(gate, rs1.y),
                                        device_fp32_contract::multiply(gate, rs1.z),
                                        device_fp32_contract::multiply(gate, rs1.w));
                                    float4 comb0 = add4(add4(sum0, g0), add4(add4(p0a, p1a), p2a));
                                    float4 comb1 = add4(add4(sum1, g1), add4(add4(p0b, p1b), p2b));
                                    if (dn_u4 != nullptr)
                                    {
                                        __half2 h[4] = {
                                            __float22half2_rn(make_float2(comb0.x, comb0.y)),
                                            __float22half2_rn(make_float2(comb0.z, comb0.w)),
                                            __float22half2_rn(make_float2(comb1.x, comb1.y)),
                                            __float22half2_rn(make_float2(comb1.z, comb1.w)),
                                        };
                                        uint4 packed{};
                                        __builtin_memcpy(&packed, h, sizeof(packed));
                                        storeDensePubFP16x8(
                                            inv, static_cast<std::size_t>(row) * (width >> 1u), v8, packed);
                                        const float2 u0 = __half22float2(h[0]);
                                        const float2 u1 = __half22float2(h[1]);
                                        const float2 u2 = __half22float2(h[2]);
                                        const float2 u3 = __half22float2(h[3]);
                                        cb4[vc0] = make_float4(u0.x, u0.y, u1.x, u1.y);
                                        cb4[vc1] = make_float4(u2.x, u2.y, u3.x, u3.y);
                                    }
                                    else
                                    {
                                        cb4[vc0] = comb0;
                                        cb4[vc1] = comb1;
                                        if (dn4 != nullptr)
                                        {
                                            storeDensePubFP32x4(inv, row_out_base, vc0, comb0);
                                            storeDensePubFP32x4(inv, row_out_base, vc1, comb1);
                                        }
                                    }
                                }
                            }
                            else
                            {
                            auto loadPeerFP16Float4 = [row, width](const float *base, std::size_t vc_idx) __attribute__((always_inline)) -> float4 {
                                const auto *src_u64 = reinterpret_cast<const std::uint64_t *>(
                                    reinterpret_cast<const __half2 *>(base) +
                                    static_cast<std::size_t>(row) * (width >> 1u));
                                const std::uint64_t raw64 = pkt::loadPeerPublished(src_u64 + vc_idx);
                                __half2 h0{}, h1{};
                                const std::uint32_t lo32 = static_cast<std::uint32_t>(raw64 & 0xFFFFFFFFull);
                                const std::uint32_t hi32 = static_cast<std::uint32_t>(raw64 >> 32u);
                                __builtin_memcpy(&h0, &lo32, sizeof(h0));
                                __builtin_memcpy(&h1, &hi32, sizeof(h1));
                                const float2 a = __half22float2(h0);
                                const float2 b = __half22float2(h1);
                                return make_float4(a.x, a.y, b.x, b.y);
                            };
                            for (std::size_t vc = threadIdx.x; vc < vecs; vc += blockDim.x)
                            {
                                const float4 root_s = sh4[vc];
                                float4 pr0{}, pr1{}, pr2{};
                                float4 ps0{}, ps1{}, ps2{};
                                if (fast3_peers)
                                {
                                    auto loadPeerPair = [&](std::uint32_t pi, float4 &pr, float4 &ps) __attribute__((always_inline)) {
                                        const auto &peer = cached_peers[pi];
                                        const float *sp_src =
                                            (peer.mapped_shared_payload == peer.shared_payload)
                                                ? peer.shared_payload
                                                : peer.mapped_shared_payload;
                                        if (((peer_fp16_mask >> pi) & 1u) != 0u)
                                        {
                                            pr = loadPeerFP16Float4(peer.route_payload, vc);
                                            ps = loadPeerFP16Float4(sp_src, vc);
                                        }
                                        else
                                        {
                                            const auto *rp4 = reinterpret_cast<const float4 *>(peer.route_payload + row_out_base);
                                            pr = (peer.mapped_route_payload == peer.route_payload)
                                                     ? pkt::loadPeerPublishedFloat4(rp4 + vc)
                                                     : rp4[vc];
                                            ps = pkt::loadPeerPublishedFloat4(
                                                reinterpret_cast<const float4 *>(sp_src + row_out_base) + vc);
                                        }
                                    };
                                    loadPeerPair(0u, pr0, ps0);
                                    loadPeerPair(1u, pr1, ps1);
                                    loadPeerPair(2u, pr2, ps2);
                                }
                                float4 sum = phase0_prefold_local ? out4[vc] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                                for (std::uint32_t r = 0u; r < inv.top_k; ++r)
                                {
                                    const std::uint8_t kind = smem.fold.route_kind[r];
                                    if (kind == 0u || (phase0_prefold_local && kind == 1u))
                                        continue;
                                    auto *slot4 = reinterpret_cast<float4 *>(
                                        inv.canonical_route_contributions +
                                        static_cast<std::size_t>(row * inv.top_k + r) * width);
                                    float4 v{};
                                    if (kind == 2u && fast_direct_tk0_fold)
                                    {
                                        const std::int32_t comp = smem.fold.tk_compact_for_orig[r];
                                        if (comp == kMoEOverlayCanonicalTicketZeroSlot)
                                        {
                                            v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                            slot4[vc] = v;
                                        }
                                        else if (comp >= 0 &&
                                                 static_cast<std::size_t>(comp) < inv.canonical_tickets[0].route_capacity)
                                        {
                                            const auto *tk_src4 = reinterpret_cast<const float4 *>(
                                                inv.canonical_tickets[0].compact_preweighted_contributions_fp32 +
                                                static_cast<std::size_t>(comp) * width);
                                            v = pkt::loadPeerPublishedFloat4(tk_src4 + vc);
                                            slot4[vc] = v;
                                        }
                                        else
                                        {
                                            v = slot4[vc];
                                        }
                                    }
                                    else
                                    {
                                        v = slot4[vc];
                                    }
                                    if (kind == 1u)
                                    {
                                        const std::uint32_t wbits = static_cast<std::uint32_t>(
                                            reinterpret_cast<std::uintptr_t>(smem.fold.route_ptr[r]));
                                        float w = 0.0f;
                                        __builtin_memcpy(&w, &wbits, sizeof(w));
                                        sum.x = device_fp32_contract::add(sum.x, device_fp32_contract::multiply(v.x, w));
                                        sum.y = device_fp32_contract::add(sum.y, device_fp32_contract::multiply(v.y, w));
                                        sum.z = device_fp32_contract::add(sum.z, device_fp32_contract::multiply(v.z, w));
                                        sum.w = device_fp32_contract::add(sum.w, device_fp32_contract::multiply(v.w, w));
                                    }
                                    else
                                    {
                                        sum.x = device_fp32_contract::add(sum.x, v.x);
                                        sum.y = device_fp32_contract::add(sum.y, v.y);
                                        sum.z = device_fp32_contract::add(sum.z, v.z);
                                        sum.w = device_fp32_contract::add(sum.w, v.w);
                                    }
                                }
                                auto add4 = [](float4 a, float4 b) __attribute__((always_inline)) {
                                    return make_float4(
                                        device_fp32_contract::add(a.x, b.x),
                                        device_fp32_contract::add(a.y, b.y),
                                        device_fp32_contract::add(a.z, b.z),
                                        device_fp32_contract::add(a.w, b.w));
                                };
                                float4 reduced_s = root_s;
                                if (fast3_peers)
                                {
                                    sum = add4(sum, pr0);
                                    sum = add4(sum, pr1);
                                    sum = add4(sum, pr2);
                                    reduced_s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    bool added_root = false;
                                    bool added_any = false;
                                    auto accumPeerShared = [&](std::uint32_t p, float4 ps) __attribute__((always_inline)) {
                                        if (!added_root && inv.root_participant < cached_peers[p].producer_participant)
                                        {
                                            reduced_s = added_any ? add4(reduced_s, root_s) : root_s;
                                            added_root = true;
                                            added_any = true;
                                        }
                                        reduced_s = added_any ? add4(reduced_s, ps) : ps;
                                        added_any = true;
                                    };
                                    accumPeerShared(0u, ps0);
                                    accumPeerShared(1u, ps1);
                                    accumPeerShared(2u, ps2);
                                    if (!added_root)
                                        reduced_s = added_any ? add4(reduced_s, root_s) : root_s;
                                }
                                else
                                {
#pragma unroll 1
                                    for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                                    {
                                        const auto &peer =
                                            (p < kMaxCachedPeers) ? cached_peers[p] : inv.peers[p];
                                        float4 pv{};
                                        if (p < 32u && ((peer_fp16_mask >> p) & 1u) != 0u)
                                        {
                                            pv = loadPeerFP16Float4(peer.route_payload, vc);
                                        }
                                        else
                                        {
                                            const auto *p4 = reinterpret_cast<const float4 *>(
                                                peer.route_payload + row_out_base);
                                            pv = (peer.mapped_route_payload == peer.route_payload)
                                                     ? pkt::loadPeerPublishedFloat4(p4 + vc)
                                                     : p4[vc];
                                        }
                                        sum = add4(sum, pv);
                                    }
                                    if (inv.fuse_peer_shared_reduce)
                                    {
                                        reduced_s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                        bool added_root = false;
                                        bool added_any = false;
#pragma unroll 1
                                        for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                                        {
                                            const auto &peer =
                                                (p < kMaxCachedPeers) ? cached_peers[p] : inv.peers[p];
                                            if (!added_root && inv.root_participant < peer.producer_participant)
                                            {
                                                reduced_s = added_any ? add4(reduced_s, root_s) : root_s;
                                                added_root = true;
                                                added_any = true;
                                            }
                                            const float *p_src =
                                                (peer.mapped_shared_payload == peer.shared_payload)
                                                    ? peer.shared_payload
                                                    : peer.mapped_shared_payload;
                                            const float4 ps =
                                                (p < 32u && ((peer_fp16_mask >> p) & 1u) != 0u)
                                                    ? loadPeerFP16Float4(p_src, vc)
                                                    : pkt::loadPeerPublishedFloat4(
                                                          reinterpret_cast<const float4 *>(p_src + row_out_base) + vc);
                                            reduced_s = added_any ? add4(reduced_s, ps) : ps;
                                            added_any = true;
                                        }
                                        if (!added_root)
                                            reduced_s = added_any ? add4(reduced_s, root_s) : root_s;
                                    }
                                }
                                out4[vc] = sum;
                                const float4 gated = make_float4(
                                    device_fp32_contract::multiply(gate, reduced_s.x),
                                    device_fp32_contract::multiply(gate, reduced_s.y),
                                    device_fp32_contract::multiply(gate, reduced_s.z),
                                    device_fp32_contract::multiply(gate, reduced_s.w));
                                const float4 comb = add4(sum, gated);
                                sh4[vc] = gated;
                                if (dn4 != nullptr && inv.dense_pub_fp16)
                                {
                                    const __half2 h0 = __float22half2_rn(make_float2(comb.x, comb.y));
                                    const __half2 h1 = __float22half2_rn(make_float2(comb.z, comb.w));
                                    __half2 pair[2] = {h0, h1};
                                    uint2 packed{};
                                    __builtin_memcpy(&packed, pair, sizeof(packed));
                                    storeDensePubFP16x4(
                                        inv, static_cast<std::size_t>(row) * (width >> 1u), vc, packed);
                                    const float2 u0 = __half22float2(h0);
                                    const float2 u1 = __half22float2(h1);
                                    cb4[vc] = make_float4(u0.x, u0.y, u1.x, u1.y);
                                }
                                else
                                {
                                    cb4[vc] = comb;
                                    if (dn4 != nullptr)
                                        storeDensePubFP32x4(inv, row_out_base, vc, comb);
                                }
                            }
                            }
                        }
                        else if ((width & 3u) == 0u)
                        {
                            const std::size_t vecs = width >> 2u;
                            auto *out4 = reinterpret_cast<float4 *>(inv.routed_output + row_out_base);
                            for (std::size_t vc = threadIdx.x; vc < vecs; vc += blockDim.x)
                            {
                                float4 sum = phase0_prefold_local ? out4[vc] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                                for (std::uint32_t r = 0u; r < inv.top_k; ++r)
                                {
                                    const std::uint8_t kind = smem.fold.route_kind[r];
                                    if (kind == 0u || (phase0_prefold_local && kind == 1u))
                                        continue;
                                    auto *slot4 = reinterpret_cast<float4 *>(
                                        inv.canonical_route_contributions +
                                        static_cast<std::size_t>(row * inv.top_k + r) * width);
                                    float4 v{};
                                    if (kind == 2u && fast_direct_tk0_fold)
                                    {
                                        const std::int32_t comp = smem.fold.tk_compact_for_orig[r];
                                        if (comp == kMoEOverlayCanonicalTicketZeroSlot)
                                        {
                                            v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                            slot4[vc] = v;
                                        }
                                        else if (comp >= 0 &&
                                                 static_cast<std::size_t>(comp) < inv.canonical_tickets[0].route_capacity)
                                        {
                                            const auto *tk_src4 = reinterpret_cast<const float4 *>(
                                                inv.canonical_tickets[0].compact_preweighted_contributions_fp32 +
                                                static_cast<std::size_t>(comp) * width);
                                            v = pkt::loadPeerPublishedFloat4(tk_src4 + vc);
                                            slot4[vc] = v;
                                        }
                                        else
                                        {
                                            v = slot4[vc];
                                        }
                                    }
                                    else
                                    {
                                        v = slot4[vc];
                                    }
                                    if (kind == 1u)
                                    {
                                        const std::uint32_t wbits = static_cast<std::uint32_t>(
                                            reinterpret_cast<std::uintptr_t>(smem.fold.route_ptr[r]));
                                        float w = 0.0f;
                                        __builtin_memcpy(&w, &wbits, sizeof(w));
                                        sum.x = device_fp32_contract::add(sum.x, device_fp32_contract::multiply(v.x, w));
                                        sum.y = device_fp32_contract::add(sum.y, device_fp32_contract::multiply(v.y, w));
                                        sum.z = device_fp32_contract::add(sum.z, device_fp32_contract::multiply(v.z, w));
                                        sum.w = device_fp32_contract::add(sum.w, device_fp32_contract::multiply(v.w, w));
                                    }
                                    else
                                    {
                                        sum.x = device_fp32_contract::add(sum.x, v.x);
                                        sum.y = device_fp32_contract::add(sum.y, v.y);
                                        sum.z = device_fp32_contract::add(sum.z, v.z);
                                        sum.w = device_fp32_contract::add(sum.w, v.w);
                                    }
                                }
#pragma unroll 1
                                for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                                {
                                    const auto &peer =
                                        (p < kMaxCachedPeers) ? cached_peers[p] : inv.peers[p];
                                    float4 pv{};
                                    if (p < 32u && ((smem.fold.peer_fp16_mask >> p) & 1u) != 0u)
                                    {
                                        const auto *src_u64 = reinterpret_cast<const std::uint64_t *>(
                                            reinterpret_cast<const __half2 *>(peer.route_payload) +
                                            static_cast<std::size_t>(row) * (width >> 1u));
                                        const std::uint64_t raw64 = pkt::loadPeerPublished(src_u64 + vc);
                                        __half2 h0{}, h1{};
                                        const std::uint32_t lo32 = static_cast<std::uint32_t>(raw64 & 0xFFFFFFFFull);
                                        const std::uint32_t hi32 = static_cast<std::uint32_t>(raw64 >> 32u);
                                        __builtin_memcpy(&h0, &lo32, sizeof(h0));
                                        __builtin_memcpy(&h1, &hi32, sizeof(h1));
                                        const float2 a = __half22float2(h0);
                                        const float2 b = __half22float2(h1);
                                        pv = make_float4(a.x, a.y, b.x, b.y);
                                    }
                                    else
                                    {
                                        const auto *p4 = reinterpret_cast<const float4 *>(
                                            peer.route_payload + row_out_base);
                                        pv = (peer.mapped_route_payload == peer.route_payload)
                                                 ? pkt::loadPeerPublishedFloat4(p4 + vc)
                                                 : p4[vc];
                                    }
                                    sum.x = device_fp32_contract::add(sum.x, pv.x);
                                    sum.y = device_fp32_contract::add(sum.y, pv.y);
                                    sum.z = device_fp32_contract::add(sum.z, pv.z);
                                    sum.w = device_fp32_contract::add(sum.w, pv.w);
                                }
                                out4[vc] = sum;
                            }
                        }
                        else
                        {
                            for (std::size_t col = threadIdx.x; col < width; col += blockDim.x)
                            {
                                float sum = 0.0f;
#pragma unroll 1
                                for (std::uint32_t r = 0u; r < inv.top_k; ++r)
                                {
                                    const std::uint8_t kind = smem.fold.route_kind[r];
                                    if (kind == 0u)
                                        continue;
                                    const float v = inv.canonical_route_contributions[
                                        static_cast<std::size_t>(row * inv.top_k + r) * width + col];
                                    if (kind == 1u)
                                    {
                                        const std::uint32_t wbits = static_cast<std::uint32_t>(
                                            reinterpret_cast<std::uintptr_t>(smem.fold.route_ptr[r]));
                                        float w = 0.0f;
                                        __builtin_memcpy(&w, &wbits, sizeof(w));
                                        sum = device_fp32_contract::add(sum, device_fp32_contract::multiply(v, w));
                                    }
                                    else
                                    {
                                        sum = device_fp32_contract::add(sum, v);
                                    }
                                }
#pragma unroll 1
                                for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                                {
                                    const auto &peer =
                                        (p < kMaxCachedPeers) ? cached_peers[p] : inv.peers[p];
                                    const float pv = (peer.mapped_route_payload == peer.route_payload)
                                                         ? pkt::loadPeerPublished(peer.route_payload + row_out_base + col)
                                                         : peer.route_payload[row_out_base + col];
                                    sum = device_fp32_contract::add(sum, pv);
                                }
                                inv.routed_output[row_out_base + col] = sum;
                            }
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
                if (inv.fuse_shared_expert_gate && !fused_gate_done)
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
                        float *dense_base = inv.dense_pub.payload;
                        float *dense_dst = inv.fuse_mapped_dense_broadcast
                                               ? (dense_base + row_out_base)
                                               : nullptr;
                        if (inv.fuse_peer_shared_reduce && inv.peer_count > 0u)
                        {
                            if ((width & 3u) == 0u)
                            {
                                const std::size_t d4 = width >> 2u;
                                auto *sh4 = reinterpret_cast<float4 *>(inv.shared_output + row_out_base);
                                const auto *rt4 = reinterpret_cast<const float4 *>(inv.routed_output + row_out_base);
                                auto *cb4 = reinterpret_cast<float4 *>(inv.combined_output + row_out_base);
                                auto *dn4 = dense_dst != nullptr ? reinterpret_cast<float4 *>(dense_dst) : nullptr;
                                for (std::size_t i = threadIdx.x; i < d4; i += blockDim.x)
                                {
                                    const float4 root_s = sh4[i];
                                    float4 reduced_s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    bool added_root = false;
                                    bool added_any = false;
                                    for (std::uint32_t p = 0u; p < inv.peer_count; ++p)
                                    {
                                        const auto &peer =
                                            (p < kMaxCachedPeers) ? cached_peers[p] : inv.peers[p];
                                        if (!added_root && inv.root_participant < peer.producer_participant)
                                        {
                                            reduced_s = added_any
                                                            ? make_float4(
                                                                  device_fp32_contract::add(reduced_s.x, root_s.x),
                                                                  device_fp32_contract::add(reduced_s.y, root_s.y),
                                                                  device_fp32_contract::add(reduced_s.z, root_s.z),
                                                                  device_fp32_contract::add(reduced_s.w, root_s.w))
                                                            : root_s;
                                            added_root = true;
                                            added_any = true;
                                        }
                                        const float *p_src =
                                            (peer.mapped_shared_payload == peer.shared_payload)
                                                ? peer.shared_payload
                                                : peer.mapped_shared_payload;
                                        const float4 ps = pkt::loadPeerPublishedFloat4(
                                            reinterpret_cast<const float4 *>(p_src + row_out_base) + i);
                                        reduced_s = added_any
                                                        ? make_float4(
                                                              device_fp32_contract::add(reduced_s.x, ps.x),
                                                              device_fp32_contract::add(reduced_s.y, ps.y),
                                                              device_fp32_contract::add(reduced_s.z, ps.z),
                                                              device_fp32_contract::add(reduced_s.w, ps.w))
                                                        : ps;
                                        added_any = true;
                                    }
                                    if (!added_root)
                                    {
                                        reduced_s = added_any
                                                        ? make_float4(
                                                              device_fp32_contract::add(reduced_s.x, root_s.x),
                                                              device_fp32_contract::add(reduced_s.y, root_s.y),
                                                              device_fp32_contract::add(reduced_s.z, root_s.z),
                                                              device_fp32_contract::add(reduced_s.w, root_s.w))
                                                        : root_s;
                                    }
                                    const float4 r = rt4[i];
                                    const float4 gated = make_float4(
                                        device_fp32_contract::multiply(gate, reduced_s.x),
                                        device_fp32_contract::multiply(gate, reduced_s.y),
                                        device_fp32_contract::multiply(gate, reduced_s.z),
                                        device_fp32_contract::multiply(gate, reduced_s.w));
                                    const float4 comb = make_float4(
                                        device_fp32_contract::add(r.x, gated.x),
                                        device_fp32_contract::add(r.y, gated.y),
                                        device_fp32_contract::add(r.z, gated.z),
                                        device_fp32_contract::add(r.w, gated.w));
                                    sh4[i] = gated;
                                    if (dn4 != nullptr && inv.dense_pub_fp16)
                                    {
                                        const __half2 h0 = __float22half2_rn(make_float2(comb.x, comb.y));
                                        const __half2 h1 = __float22half2_rn(make_float2(comb.z, comb.w));
                                        __half2 pair[2] = {h0, h1};
                                        uint2 packed{};
                                        __builtin_memcpy(&packed, pair, sizeof(packed));
                                        storeDensePubFP16x4(
                                            inv, static_cast<std::size_t>(row) * (width >> 1u), i, packed);
                                        const float2 u0 = __half22float2(h0);
                                        const float2 u1 = __half22float2(h1);
                                        cb4[i] = make_float4(u0.x, u0.y, u1.x, u1.y);
                                    }
                                    else
                                    {
                                        cb4[i] = comb;
                                        if (dn4 != nullptr)
                                            storeDensePubFP32x4(inv, row_out_base, i, comb);
                                    }
                                }
                            }
                            else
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
                                        storeDensePubFP32Scalar(inv, row_out_base, col, comb);
                                }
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
                                if (dn4 != nullptr && inv.dense_pub_fp16)
                                {
                                    const __half2 h0 = __float22half2_rn(make_float2(comb.x, comb.y));
                                    const __half2 h1 = __float22half2_rn(make_float2(comb.z, comb.w));
                                    __half2 pair[2] = {h0, h1};
                                    uint2 packed{};
                                    __builtin_memcpy(&packed, pair, sizeof(packed));
                                    storeDensePubFP16x4(
                                        inv, static_cast<std::size_t>(row) * (width >> 1u), i, packed);
                                    const float2 u0 = __half22float2(h0);
                                    const float2 u1 = __half22float2(h1);
                                    cb4[i] = make_float4(u0.x, u0.y, u1.x, u1.y);
                                }
                                else
                                {
                                    cb4[i] = comb;
                                    if (dn4 != nullptr)
                                        storeDensePubFP32x4(inv, row_out_base, i, comb);
                                }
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
                                    storeDensePubFP32Scalar(inv, row_out_base, col, comb);
                            }
                        }
                    }
                }
                __syncthreads();
            }

            // =================================================================
            // Phase 2: Single-Fence Parallel Peer Ack + Dense Release + Direct Ticket Ack
            // =================================================================
            if (inv.peer_count > 0u || inv.fuse_mapped_dense_broadcast || fast_direct_tk0_fold)
            {
                // One system fence flushes all CTAs' Phase-1 writes (dense broadcast payload &
                // canonical route contributions) before cooperativeGridSync<6u>, eliminating
                // redundant per-peer/dense serial __threadfence_system() calls in CTA 0.
                if (inv.fuse_mapped_dense_broadcast)
                    __threadfence_system();
                dev::cooperativeGridSync<6u>(inv.barrier_state);
                if (blockIdx.x == 0u)
                {
                    if (inv.peer_count > 0u && threadIdx.x < inv.peer_count)
                    {
                        const std::uint32_t p = threadIdx.x;
                        const auto status = static_cast<MoENodeLocalRouteExchangeCode>(*inv.validation_status);
                        auto lane = inv.peers[p];
                        const std::uint64_t produced =
                            (parallel_peers && p < 3u && status == MoENodeLocalRouteExchangeCode::Success)
                                ? peer_prod_cached[p]
                                : pkt::loadSystemAcquire64(&lane.control->produced_epoch);
                        if (status != MoENodeLocalRouteExchangeCode::Success)
                            nl::abortLane(lane, status, produced);
                        else
                            nl::storeSystemRelease64(&lane.control->consumed_epoch, produced);
                    }
                    else if (inv.peer_count > blockDim.x)
                    {
                        const auto status = static_cast<MoENodeLocalRouteExchangeCode>(*inv.validation_status);
                        for (std::uint32_t p = blockDim.x + threadIdx.x; p < inv.peer_count; p += blockDim.x)
                        {
                            auto lane = inv.peers[p];
                            const std::uint64_t produced = pkt::loadSystemAcquire64(&lane.control->produced_epoch);
                            if (status != MoENodeLocalRouteExchangeCode::Success)
                                nl::abortLane(lane, status, produced);
                            else
                                nl::storeSystemRelease64(&lane.control->consumed_epoch, produced);
                        }
                    }
                    const std::uint32_t dense_lane = (inv.peer_count < 60u) ? inv.peer_count : 0u;
                    if (inv.fuse_mapped_dense_broadcast && threadIdx.x == dense_lane &&
                        inv.dense_pub.control != nullptr)
                    {
                        const std::uint64_t produced =
                            (inv.dense_pub.peers != nullptr && has_any_phase0)
                                ? *dense_pub_prod_slot
                                : pkt::loadSystemAcquire64(&inv.dense_pub.control->produced_epoch);
                        if (produced != kMoENodeLocalRouteExchangeAbortEpoch &&
                            produced + 1u != kMoENodeLocalRouteExchangeAbortEpoch)
                        {
                            nl::storeSystemRelease64(&inv.dense_pub.control->produced_epoch, produced + 1u);
                        }
                    }
                    const std::uint32_t tk_lane = (inv.peer_count < 60u) ? (inv.peer_count + 1u) : 0u;
                    if (fast_direct_tk0_fold && threadIdx.x == tk_lane)
                    {
                        nl::storeSystemRelease64(
                            &inv.canonical_tickets[0].control->consumed_sequence,
                            *tk0_pub_seq_slot);
                    }
                }
            }
        }

        /**
         * @brief Lean M=1 TP4 ContinuationCohort ReturnFoldGate cooperative kernel (64 threads/CTA).
         * @details Specializes the hot M=1 TP4 decode path (`physical_rows == 1`, `peer_count == 3`,
         *          `ContinuationCohort`, `prefolded_cohort_rows`, `fuse_shared_expert_gate`,
         *          `fuse_peer_shared_reduce`, `remote_lane_count <= 1`, `canonical_ticket_count <= 1`):
         *          - Shrinks kernel ISA from ~53.7 KiB to ~10 KiB (100% resident in gfx906 32 KiB L1I).
         *          - Launches `<<<10, 64>>>` for `d_model = 2560` (1 wave64/CTA, 100% active threads,
         *            1 `float4`/thread with zero idle waves).
         *          - Issues peer loads + 5-wide route-slot batches upfront so VRAM RTTs overlap in flight
         *            while preserving exact 0-ULP ascending `r = 0..top_k-1` FP32 contract addition and
         *            exact 4-warp `gateValue256` reduction order.
         */
        __global__ __launch_bounds__(64) void rocmMappedOverlayReturnFoldGateM1TP4Kernel(
            MappedOverlayReturnFoldGateInvocation inv)
        {
            union alignas(16) M1TP4Shared
            {
                pkt::ValidateReturnBlockShared validate_ret;
                struct
                {
                    std::uint64_t snap_words[sizeof(MoEOverlayCanonicalRouteTicketControl) / sizeof(std::uint64_t)];
                } ticket;
                struct
                {
                    std::uint64_t snap_words[sizeof(MoENodeLocalRouteLaneControl) / sizeof(std::uint64_t)];
                    std::uint64_t expected;
                    std::uint32_t flag;
                } peer;
                struct
                {
                    alignas(MoENodeLocalRoutePeerDeviceBinding) unsigned char
                        peers_bytes[3u * sizeof(MoENodeLocalRoutePeerDeviceBinding)];
                    std::uint8_t route_kind[32];
                    float route_weight[32];
                    std::int32_t tk_compact_for_orig[32];
                    float gate_warp_sums[8];
                } fold;
            };
            __shared__ M1TP4Shared smem;

            const std::size_t width = static_cast<std::size_t>(inv.d_model);
            const std::size_t d4 = width >> 2u;
            const std::uint32_t bid = blockIdx.x;
            const std::uint32_t tid = threadIdx.x;

            // Phase-0 scratch layout inside kBarrierStateBytes=512B (matches general kernel):
            //   [64]       precomputed_gate (float)
            //   [80..82]   peer_phase0_status[0..2]
            //   [112..117] phase0_meta[0..5]: remote0_empty, ticket0_empty, ticket0_valid,
            //                                 ticket0_fp, ticket0_live_entries, ticket0_acked
            //   [118..119] tk0_pub_seq (uint64_t)
            //   [120..121] dense_pub_prod (uint64_t)
            //   [122..127] peer_prod_cached[0..2] (3 x uint64_t)
            auto *precomputed_gate = reinterpret_cast<float *>(inv.barrier_state + 64u);
            auto *peer_phase0_status = inv.barrier_state + 80u;
            auto *phase0_meta = inv.barrier_state + 112u;
            auto *tk0_pub_seq_slot = reinterpret_cast<std::uint64_t *>(inv.barrier_state + 118u);
            auto *dense_pub_prod_slot = reinterpret_cast<std::uint64_t *>(inv.barrier_state + 120u);
            auto *peer_prod_cached = reinterpret_cast<std::uint64_t *>(inv.barrier_state + 122u);

            const std::uint32_t tk_cta = inv.remote_lane_count;            // 0 or 1
            const std::uint32_t peer_base_cta = inv.remote_lane_count + 1u; // 1 or 2
            const std::uint32_t dense_cta = peer_base_cta + 3u;            // 4 or 5
            const std::uint32_t gate_cta = dense_cta + 1u;                 // 5 or 6

            // =================================================================
            // Phase 0: Parallel polls (CPU:1, CPU:0, ROCm:1..3, dense ACK, gate)
            // =================================================================
            if (inv.remote_lane_count == 1u && bid == 0u)
            {
                const auto lane_launch = inv.remote_lanes[0];
                if (tid == 0u)
                    pkt::waitSystemAcquire64(lane_launch.acquire);
                __syncthreads();
                pkt::validateReturnBlock(lane_launch.packet, smem.validate_ret);
                if (tid == 0u)
                {
                    const int valid = pkt::returnGrantPublished(lane_launch.packet) ? 1 : 0;
                    inv.remote_lane_valid[0] = valid;
                    const bool empty = (valid == 0) || (lane_launch.packet.grant->live_entries == 0u);
                    phase0_meta[0] = empty ? 1u : 0u;
                    if (empty && inv.retire_remote_lanes_on_final_stage)
                    {
                        const auto &packet = lane_launch.packet;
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
            else if (inv.canonical_ticket_count == 1u && bid == tk_cta)
            {
                const auto &tk = inv.canonical_tickets[0];
                if (tid == 0u)
                {
                    for (;;)
                    {
                        const auto consumed = pkt::loadSystemAcquire64(&tk.control->consumed_sequence);
                        const auto published = pkt::loadSystemAcquire64(&tk.control->published_sequence);
                        if (published > consumed && published - consumed == 1u)
                            break;
                        __builtin_amdgcn_s_sleep(1u);
                    }
                }
                __syncthreads();
                const auto control = pkt::snapshotPeerPublishedBlockWithShared(tk.control, smem.ticket.snap_words);
                if (tid == 0u)
                {
                    const auto st = static_cast<MoEOverlayCanonicalRouteTicketStatus>(control.publication_status);
                    const bool ok = moeOverlayCanonicalRouteTicketStatusSucceeded(st);
                    const bool ab = (st == MoEOverlayCanonicalRouteTicketStatus::Aborted);
                    const bool fixed_pt =
                        (st == MoEOverlayCanonicalRouteTicketStatus::SuccessFixedPoint32Adaptive16);
                    const bool ctrl_valid =
                        control.valid() && control.publicationPending() &&
                        control.route_capacity == static_cast<std::int32_t>(tk.route_capacity) &&
                        control.d_model == tk.d_model;
                    const bool data_valid =
                        !tk.metadataOnly() && ok && ctrl_valid &&
                        control.residency_epoch != 0u &&
                        control.live_entry_count <= tk.route_capacity;
                    const std::uint32_t live_entries =
                        (ab && ctrl_valid && control.live_entry_count == 0u)
                            ? 0u
                            : static_cast<std::uint32_t>(control.live_entry_count);
                    const bool empty = !data_valid || (live_entries == 0u);
                    std::uint32_t acked = 0u;
                    if (empty && ctrl_valid &&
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
                        acked = 1u;
                    }
                    phase0_meta[1] = empty ? 1u : 0u;
                    phase0_meta[2] = data_valid ? 1u : 0u;
                    phase0_meta[3] = fixed_pt ? 1u : 0u;
                    phase0_meta[4] = live_entries;
                    phase0_meta[5] = acked;
                    *tk0_pub_seq_slot = control.published_sequence;
                }
            }
            else if (bid >= peer_base_cta && bid < peer_base_cta + 3u)
            {
                const std::uint32_t p = bid - peer_base_cta;
                const auto lane = inv.peers[p];
                const auto snap = pkt::snapshotPeerPublishedBlockWithShared(lane.control, smem.peer.snap_words);
                if (tid == 0u)
                {
                    std::uint32_t p_status = 0u;
                    if (!nl::validControlSnapshot(snap, lane) || nl::laneAbortedSnapshot(snap) ||
                        snap.produced_epoch == kMoENodeLocalRouteExchangeAbortEpoch ||
                        snap.consumed_epoch == kMoENodeLocalRouteExchangeAbortEpoch)
                    {
                        p_status = 1u;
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
                                p_status = 1u;
                                break;
                            }
                        }
                        smem.peer.expected = consumed + 1u;
                        peer_prod_cached[p] = consumed + 1u;
                    }
                    smem.peer.flag = p_status;
                }
                __syncthreads();
                if (smem.peer.flag == 0u)
                {
                    const int raw_live = inv.live_rows ? *inv.live_rows : 1;
                    const bool has_row = (raw_live > 0);
                    if (has_row)
                    {
                        if (lane.mapped_route_payload != lane.route_payload)
                            pkt::copyPeerPublishedRow(lane.mapped_route_payload, lane.route_payload, width);
                        if (tid == 0u)
                        {
                            const std::uint64_t observed =
                                pkt::loadPeerPublished(lane.slot_epochs) & ~kMoENodeLocalSlotEpochFlagsMask;
                            if (observed != smem.peer.expected)
                                smem.peer.flag = 2u;
                        }
                    }
                }
                if (tid == 0u)
                    peer_phase0_status[p] = smem.peer.flag;
            }
            else if (inv.fuse_mapped_dense_broadcast && bid == dense_cta && tid == 0u)
            {
                const auto *ctrl = inv.dense_pub.control;
                const auto *dpeers = inv.dense_pub.peers;
                if (ctrl != nullptr && dpeers != nullptr)
                {
                    const std::uint64_t produced = pkt::loadSystemAcquire64(&ctrl->produced_epoch);
                    *dense_pub_prod_slot = produced;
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
            else if (bid == gate_cta)
            {
                // Exact 0-ULP bit-identical emulation of gateValue256 (4 warps of 64 or 8 warps of 32).
                const int raw_live = inv.live_rows ? *inv.live_rows : 1;
                if (raw_live > 0)
                {
                    const float4 *__restrict__ x4 = reinterpret_cast<const float4 *>(inv.shared_gate_input);
                    const float4 *__restrict__ g4 = reinterpret_cast<const float4 *>(inv.shared_gate_weights);
                    const int d4_i = static_cast<int>(d4);
                    const int kNumWarps256 = 256 / warpSize;
                    const int lane = static_cast<int>(tid % warpSize);
                    const int sub_warp = static_cast<int>(tid / warpSize);
                    const int kBlockWarps = 64 / warpSize;
                    for (int wg = 0; wg < kNumWarps256; wg += kBlockWarps)
                    {
                        const int w = wg + sub_warp;
                        float s = 0.0f;
                        for (int i = w * warpSize + lane; i < d4_i; i += 256)
                        {
                            const float4 xv = x4[i];
                            const float4 gv = g4[i];
                            s += xv.x * gv.x + xv.y * gv.y + xv.z * gv.z + xv.w * gv.w;
                        }
                        s = rocm::moe_wave_contract::rocm_moe_wave_reduce_sum_f32(s);
                        if (lane == 0)
                            smem.fold.gate_warp_sums[w] = s;
                    }
                    __syncthreads();
                    if (sub_warp == 0)
                    {
                        float block_sum = (lane < kNumWarps256) ? smem.fold.gate_warp_sums[lane] : 0.0f;
                        block_sum = rocm::moe_wave_contract::rocm_moe_wave_reduce_sum_f32(block_sum);
                        if (lane == 0)
                            *precomputed_gate = 1.0f / (1.0f + expf(-block_sum));
                    }
                }
            }

            dev::cooperativeGridSync<0u>(inv.barrier_state);

            const bool fast_zero_copy =
                (inv.remote_lane_count == 0u || phase0_meta[0] == 1u) &&
                (inv.canonical_ticket_count == 0u || (phase0_meta[1] == 1u && phase0_meta[5] == 1u));
            const bool fast_direct_tk0 =
                !fast_zero_copy &&
                (inv.remote_lane_count == 0u || phase0_meta[0] == 1u) &&
                (inv.canonical_ticket_count == 1u) &&
                (phase0_meta[1] == 0u) &&
                (phase0_meta[2] == 1u) &&
                (phase0_meta[3] == 0u) &&
                (phase0_meta[5] == 0u);

            std::int32_t st = static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::Success));
            for (std::uint32_t p = 0u; p < 3u; ++p)
            {
                const std::uint32_t ps = peer_phase0_status[p];
                if (ps == 1u) { st = static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::PeerAborted)); break; }
                if (ps == 2u) { st = static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::RouteAssignmentMismatch)); }
            }
            if (bid == 0u && tid == 0u)
                *inv.validation_status = st;
            const bool validation_ok =
                (st == static_cast<std::int32_t>(nl::raw(MoENodeLocalRouteExchangeCode::Success)));

            // Complete M=1 fallback if a remote lane returned non-empty data or fixed-point ticket arrived.
            if (!(fast_zero_copy || fast_direct_tk0))
            {
                if (inv.remote_lane_count == 1u && inv.remote_lane_valid[0] != 0 && phase0_meta[0] == 0u)
                {
                    const auto packet = inv.remote_lanes[0].packet;
                    const std::uint64_t live_entries = packet.grant->live_entries;
                    for (std::size_t e = bid; e < live_entries; e += gridDim.x)
                    {
                        const std::int32_t orig = pkt::loadPeerPublished(packet.dispatch.original_route_slots + e);
                        if (orig >= 0 && static_cast<std::size_t>(orig) < packet.returned.route_slot_capacity)
                        {
                            const std::size_t dest = static_cast<std::size_t>(orig) * width;
                            pkt::copyPeerPublishedRow(
                                packet.returned.canonical_route_contributions_fp32 + dest,
                                inv.canonical_route_contributions + dest,
                                width);
                        }
                    }
                    if (inv.retire_remote_lanes_on_final_stage && bid == 0u && tid == 0u)
                    {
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
                if (inv.canonical_ticket_count == 1u && phase0_meta[5] == 0u)
                {
                    const auto &tk = inv.canonical_tickets[0];
                    if (phase0_meta[2] == 1u)
                    {
                        const std::uint32_t live_entries = phase0_meta[4];
                        const bool fp_mode = (phase0_meta[3] == 1u);
                        for (std::uint32_t e = bid; e < live_entries; e += gridDim.x)
                        {
                            const std::int32_t orig = pkt::loadPeerPublished(tk.original_route_slots + e);
                            const std::int32_t comp = pkt::loadPeerPublished(tk.compact_route_slots + e);
                            if (orig < 0 || static_cast<std::size_t>(orig) >= inv.top_k)
                                continue;
                            float *dst = inv.canonical_route_contributions + static_cast<std::size_t>(orig) * width;
                            if (comp == kMoEOverlayCanonicalTicketZeroSlot)
                            {
                                for (std::size_t c = tid; c < width; c += 64u)
                                    dst[c] = 0.0f;
                            }
                            else if (comp >= 0 && static_cast<std::size_t>(comp) < tk.route_capacity)
                            {
                                if (fp_mode)
                                {
                                    const auto *src_fp = reinterpret_cast<const std::int16_t *>(
                                        tk.compact_preweighted_contributions_fp32 +
                                        static_cast<std::size_t>(comp) * width);
                                    pkt::copyPeerPublishedFixed16ToFP32(src_fp, dst, width);
                                }
                                else
                                {
                                    pkt::copyPeerPublishedRow(
                                        tk.compact_preweighted_contributions_fp32 +
                                            static_cast<std::size_t>(comp) * width,
                                        dst,
                                        width);
                                }
                            }
                        }
                    }
                    dev::cooperativeGridSync<5u>(inv.barrier_state);
                    if (bid == 0u && tid == 0u)
                    {
                        pkt::storeSystemRelease64(MoEOverlayActivationTimelinePublishDeviceBinding{
                            .signal = &tk.control->consumed_sequence,
                            .value = *tk0_pub_seq_slot,
                        });
                    }
                }
                else
                {
                    dev::cooperativeGridSync<5u>(inv.barrier_state);
                }
            }

            // =================================================================
            // Phase 1: 100%-Active 64-Thread/CTA Overlapped Fold + SharedGate
            // =================================================================
            auto *cached_peers =
                reinterpret_cast<MoENodeLocalRoutePeerDeviceBinding *>(smem.fold.peers_bytes);
            if (tid < 3u)
                cached_peers[tid] = inv.peers[tid];
            if (tid < inv.top_k)
            {
                const std::int32_t participant = nl::routeParticipantForSlot(inv.domain_assignment, tid);
                std::uint8_t kind = 0u;
                if (participant >= 0)
                    kind = 1u;
                else if (inv.external_route_source == MoEExternalCanonicalRouteSource::RootCanonicalRouteBank)
                    kind = 2u;
                smem.fold.route_kind[tid] = kind;
                smem.fold.route_weight[tid] = (kind == 1u) ? inv.cohort_route_weights[tid] : 1.0f;
                smem.fold.tk_compact_for_orig[tid] = -1;
            }
            __syncthreads();
            if (fast_direct_tk0)
            {
                const auto &tk0 = inv.canonical_tickets[0];
                const std::uint32_t n_ent = phase0_meta[4];
                if (tid < n_ent)
                {
                    const std::int32_t orig = pkt::loadPeerPublished(tk0.original_route_slots + tid);
                    const std::int32_t comp = pkt::loadPeerPublished(tk0.compact_route_slots + tid);
                    if (orig >= 0 && static_cast<std::uint32_t>(orig) < inv.top_k)
                        smem.fold.tk_compact_for_orig[orig] = comp;
                }
                __syncthreads();
            }

            const int raw_live = inv.live_rows ? *inv.live_rows : 1;
            const bool active_row = validation_ok && (raw_live > 0);
            auto *out4 = reinterpret_cast<float4 *>(inv.routed_output);
            auto *sh4 = reinterpret_cast<float4 *>(inv.shared_output);
            auto *cb4 = reinterpret_cast<float4 *>(inv.combined_output);
            const float gate = active_row ? *precomputed_gate : 0.0f;
            float *dense_base = inv.dense_pub.payload;
            auto *dn4 = inv.fuse_mapped_dense_broadcast ? reinterpret_cast<float4 *>(dense_base) : nullptr;
            const std::size_t stride_vc = static_cast<std::size_t>(gridDim.x) * 64u;

            for (std::size_t vc = static_cast<std::size_t>(bid) * 64u + tid; vc < d4; vc += stride_vc)
            {
                if (!active_row)
                {
                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    out4[vc] = z4;
                    sh4[vc] = z4;
                    cb4[vc] = z4;
                    continue;
                }

                // Issue root_s + all 6 peer P2P loads UPFRONT so they overlap with route-slot loads.
                const float4 root_s = sh4[vc];
                float4 pr0{}, pr1{}, pr2{};
                float4 ps0{}, ps1{}, ps2{};
                auto loadPeerPair = [&](std::uint32_t pi, float4 &pr, float4 &ps) __attribute__((always_inline)) {
                    const auto &peer = cached_peers[pi];
                    const auto *rp4 = reinterpret_cast<const float4 *>(peer.route_payload);
                    pr = (peer.mapped_route_payload == peer.route_payload)
                             ? pkt::loadPeerPublishedFloat4(rp4 + vc)
                             : rp4[vc];
                    const float *sp_src =
                        (peer.mapped_shared_payload == peer.shared_payload)
                            ? peer.shared_payload
                            : peer.mapped_shared_payload;
                    ps = pkt::loadPeerPublishedFloat4(reinterpret_cast<const float4 *>(sp_src) + vc);
                };
                loadPeerPair(0u, pr0, ps0);
                loadPeerPair(1u, pr1, ps1);
                loadPeerPair(2u, pr2, ps2);

                // Overlap route-slot VRAM loads in 5-wide batches (2 flights for QFN top_k=10 instead
                // of 10 serialized dependent stalls), reducing in exact ascending 0..top_k-1 FP32 order.
                float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const auto *tk0_base = fast_direct_tk0
                    ? inv.canonical_tickets[0].compact_preweighted_contributions_fp32
                    : nullptr;
                const std::size_t tk0_cap = fast_direct_tk0 ? inv.canonical_tickets[0].route_capacity : 0u;
                for (std::uint32_t r0 = 0u; r0 < inv.top_k; r0 += 5u)
                {
                    float4 bv[5];
                    std::uint8_t bk[5];
                    float bw[5];
#pragma unroll
                    for (std::uint32_t j = 0u; j < 5u; ++j)
                    {
                        const std::uint32_t r = r0 + j;
                        if (r < inv.top_k)
                        {
                            const std::uint8_t kind = smem.fold.route_kind[r];
                            bk[j] = kind;
                            bw[j] = smem.fold.route_weight[r];
                            if (kind != 0u)
                            {
                                auto *slot4 = reinterpret_cast<float4 *>(
                                    inv.canonical_route_contributions + static_cast<std::size_t>(r) * width);
                                if (kind == 2u && fast_direct_tk0)
                                {
                                    const std::int32_t comp = smem.fold.tk_compact_for_orig[r];
                                    if (comp == kMoEOverlayCanonicalTicketZeroSlot)
                                    {
                                        bv[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                        slot4[vc] = bv[j];
                                    }
                                    else if (comp >= 0 && static_cast<std::size_t>(comp) < tk0_cap)
                                    {
                                        const auto *tk_src4 = reinterpret_cast<const float4 *>(
                                            tk0_base + static_cast<std::size_t>(comp) * width);
                                        bv[j] = pkt::loadPeerPublishedFloat4(tk_src4 + vc);
                                        slot4[vc] = bv[j];
                                    }
                                    else
                                    {
                                        bv[j] = slot4[vc];
                                    }
                                }
                                else
                                {
                                    bv[j] = slot4[vc];
                                }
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
                            sum.x = device_fp32_contract::add(sum.x, device_fp32_contract::multiply(bv[j].x, w));
                            sum.y = device_fp32_contract::add(sum.y, device_fp32_contract::multiply(bv[j].y, w));
                            sum.z = device_fp32_contract::add(sum.z, device_fp32_contract::multiply(bv[j].z, w));
                            sum.w = device_fp32_contract::add(sum.w, device_fp32_contract::multiply(bv[j].w, w));
                        }
                        else if (kind != 0u)
                        {
                            sum.x = device_fp32_contract::add(sum.x, bv[j].x);
                            sum.y = device_fp32_contract::add(sum.y, bv[j].y);
                            sum.z = device_fp32_contract::add(sum.z, bv[j].z);
                            sum.w = device_fp32_contract::add(sum.w, bv[j].w);
                        }
                    }
                }

                auto add4 = [](float4 a, float4 b) __attribute__((always_inline)) {
                    return make_float4(
                        device_fp32_contract::add(a.x, b.x),
                        device_fp32_contract::add(a.y, b.y),
                        device_fp32_contract::add(a.z, b.z),
                        device_fp32_contract::add(a.w, b.w));
                };
                sum = add4(sum, pr0);
                sum = add4(sum, pr1);
                sum = add4(sum, pr2);
                const float4 ps_arr[3] = {ps0, ps1, ps2};
                float4 reduced_s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                bool added_root = false;
                bool added_any = false;
#pragma unroll
                for (std::uint32_t p = 0u; p < 3u; ++p)
                {
                    if (!added_root && inv.root_participant < cached_peers[p].producer_participant)
                    {
                        reduced_s = added_any ? add4(reduced_s, root_s) : root_s;
                        added_root = true;
                        added_any = true;
                    }
                    reduced_s = added_any ? add4(reduced_s, ps_arr[p]) : ps_arr[p];
                    added_any = true;
                }
                if (!added_root)
                    reduced_s = added_any ? add4(reduced_s, root_s) : root_s;

                out4[vc] = sum;
                const float4 gated = make_float4(
                    device_fp32_contract::multiply(gate, reduced_s.x),
                    device_fp32_contract::multiply(gate, reduced_s.y),
                    device_fp32_contract::multiply(gate, reduced_s.z),
                    device_fp32_contract::multiply(gate, reduced_s.w));
                const float4 comb = add4(sum, gated);
                sh4[vc] = gated;
                if (dn4 != nullptr && inv.dense_pub_fp16)
                {
                    const __half2 h0 = __float22half2_rn(make_float2(comb.x, comb.y));
                    const __half2 h1 = __float22half2_rn(make_float2(comb.z, comb.w));
                    __half2 pair[2] = {h0, h1};
                    uint2 packed{};
                    __builtin_memcpy(&packed, pair, sizeof(packed));
                    storeDensePubFP16x4(inv, 0u, vc, packed);
                    const float2 u0 = __half22float2(h0);
                    const float2 u1 = __half22float2(h1);
                    cb4[vc] = make_float4(u0.x, u0.y, u1.x, u1.y);
                }
                else
                {
                    cb4[vc] = comb;
                    if (dn4 != nullptr)
                        storeDensePubFP32x4(inv, 0u, vc, comb);
                }
            }

            // =================================================================
            // Phase 2: Single-Fence Parallel Peer Ack + Dense Release + Ticket Ack
            // =================================================================
            if (inv.fuse_mapped_dense_broadcast)
                __threadfence_system();
            dev::cooperativeGridSync<6u>(inv.barrier_state);
            if (bid == 0u)
            {
                if (tid < 3u)
                {
                    const auto status = static_cast<MoENodeLocalRouteExchangeCode>(*inv.validation_status);
                    auto lane = inv.peers[tid];
                    const std::uint64_t produced =
                        (status == MoENodeLocalRouteExchangeCode::Success)
                            ? peer_prod_cached[tid]
                            : pkt::loadSystemAcquire64(&lane.control->produced_epoch);
                    if (status != MoENodeLocalRouteExchangeCode::Success)
                        nl::abortLane(lane, status, produced);
                    else
                        nl::storeSystemRelease64(&lane.control->consumed_epoch, produced);
                }
                else if (tid == 3u && inv.fuse_mapped_dense_broadcast && inv.dense_pub.control != nullptr)
                {
                    const std::uint64_t produced =
                        (inv.dense_pub.peers != nullptr)
                            ? *dense_pub_prod_slot
                            : pkt::loadSystemAcquire64(&inv.dense_pub.control->produced_epoch);
                    if (produced != kMoENodeLocalRouteExchangeAbortEpoch &&
                        produced + 1u != kMoENodeLocalRouteExchangeAbortEpoch)
                    {
                        nl::storeSystemRelease64(&inv.dense_pub.control->produced_epoch, produced + 1u);
                    }
                }
                else if (tid == 4u && fast_direct_tk0)
                {
                    nl::storeSystemRelease64(
                        &inv.canonical_tickets[0].control->consumed_sequence,
                        *tk0_pub_seq_slot);
                }
            }
        }

        unsigned resolveCooperativeGrid(
            int device_ordinal,
            const void *kernel_fn,
            unsigned desired_blocks,
            unsigned block_threads = kBlockThreads)
        {
            if (hipSetDevice(device_ordinal) != hipSuccess)
                throw std::runtime_error("ROCmMappedOverlayReturnFoldGate failed hipSetDevice");
            const auto &hw = rocmHardwareMetadata().at(device_ordinal);
            int max_active_per_cu = 0;
            if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_active_per_cu, kernel_fn, static_cast<int>(block_threads), 0u) != hipSuccess ||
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

        const bool use_lean_m1_tp4 =
            (invocation.physical_rows == 1u) &&
            ((invocation.d_model & 3u) == 0u) &&
            (invocation.top_k <= 32u) &&
            (invocation.ownership == MoENodeLocalRouteOwnership::ContinuationCohort) &&
            invocation.prefolded_cohort_rows &&
            invocation.fuse_shared_expert_gate &&
            (invocation.peer_count == 3u) &&
            invocation.fuse_peer_shared_reduce &&
            (invocation.remote_lane_count <= 1u) &&
            (invocation.canonical_ticket_count <= 1u) &&
            (invocation.canonical_ticket_count == 0u ||
             invocation.canonical_tickets[0].compact_preweighted_contributions_fp32 != nullptr);

        const void *fn = use_lean_m1_tp4
            ? reinterpret_cast<const void *>(rocmMappedOverlayReturnFoldGateM1TP4Kernel)
            : reinterpret_cast<const void *>(rocmMappedOverlayReturnFoldGateKernel);
        const unsigned block_threads = use_lean_m1_tp4 ? 64u : kBlockThreads;
        checkKernelZeroSpills(
            device.ordinal, fn,
            use_lean_m1_tp4 ? "ROCmMappedOverlayReturnFoldGateM1TP4" : "ROCmMappedOverlayReturnFoldGate");
        const unsigned desired = use_lean_m1_tp4
            ? std::max(7u, ((invocation.d_model >> 2u) + 63u) / 64u)
            : std::max({
                  invocation.physical_rows,
                  invocation.remote_lane_count,
                  invocation.peer_count > 0u ? std::min(256u, invocation.physical_rows * invocation.top_k) : 1u,
              });
        const unsigned grid = resolveCooperativeGrid(device.ordinal, fn, desired, block_threads);
        if (use_lean_m1_tp4 && grid < 7u)
        {
            fn = reinterpret_cast<const void *>(rocmMappedOverlayReturnFoldGateKernel);
            checkKernelZeroSpills(device.ordinal, fn, "ROCmMappedOverlayReturnFoldGate");
            const unsigned fallback_desired = std::max({
                invocation.physical_rows,
                invocation.remote_lane_count,
                std::min(256u, invocation.physical_rows * invocation.top_k),
            });
            return MappedOverlayReturnFoldGateAdmission{
                .device = device,
                .generation = workspace_generation,
                .invocation = invocation,
                .kernel_fn = fn,
                .grid_blocks = resolveCooperativeGrid(device.ordinal, fn, fallback_desired, kBlockThreads),
                .block_threads = kBlockThreads,
            };
        }
        return MappedOverlayReturnFoldGateAdmission{
            .device = device,
            .generation = workspace_generation,
            .invocation = invocation,
            .kernel_fn = fn,
            .grid_blocks = grid,
            .block_threads = block_threads,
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
        const void *fn = admission.kernel_fn
            ? admission.kernel_fn
            : reinterpret_cast<const void *>(rocmMappedOverlayReturnFoldGateKernel);
        const hipError_t st = hipLaunchCooperativeKernel(
            fn,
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
        std::uint32_t physical_rows,
        const float *cohort_route_weights,
        std::uint32_t top_k,
        bool prefolded_cohort_rows,
        bool prefill_peer_fp16,
        const float *shared_gate_input,
        const float *shared_gate_weights)
    {
        if (!device.is_rocm() || workspace_generation == 0u || isGraphCaptureActive() ||
            !launch.valid() || !barrier_state ||
            (shared_output != nullptr && (physical_rows == 0u || !launch.lane.shared_payload)) ||
            (prefolded_cohort_rows &&
             (launch.ownership != MoENodeLocalRouteOwnership::ContinuationCohort ||
              !cohort_route_weights || top_k == 0u || top_k > 32u || physical_rows == 0u)))
        {
            throw std::invalid_argument("ROCmMappedOverlayPeerPublish invalid contract");
        }
        const void *fn = reinterpret_cast<const void *>(rocmMappedOverlayPeerPublishKernel);
        checkKernelZeroSpills(device.ordinal, fn, "ROCmMappedOverlayPeerPublish");
        const unsigned desired = std::max({
            1u,
            prefolded_cohort_rows
                ? (physical_rows <= 16u ? std::max(physical_rows, 16u) : std::min(256u, physical_rows))
                : std::min(256u, launch.live_route_slots),
            shared_output != nullptr ? std::min(256u, physical_rows) : 1u,
        });
        const unsigned grid = resolveCooperativeGrid(device.ordinal, fn, desired);
        return MappedOverlayPeerPublishAdmission{
            .device = device,
            .generation = workspace_generation,
            .launch = launch,
            .shared_output = shared_output,
            .shared_gate_input = shared_gate_input,
            .shared_gate_weights = shared_gate_weights,
            .live_rows = live_rows,
            .physical_rows = physical_rows,
            .cohort_route_weights = cohort_route_weights,
            .top_k = top_k,
            .prefolded_cohort_rows = prefolded_cohort_rows,
            .prefill_peer_fp16 = prefill_peer_fp16,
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
        const float *cw = admission.cohort_route_weights;
        std::uint32_t tk = admission.top_k;
        bool pf = admission.prefolded_cohort_rows;
        bool pfp16 = admission.prefill_peer_fp16;
        const float *sgi = admission.shared_gate_input;
        const float *sgw = admission.shared_gate_weights;
        std::uint32_t *b = admission.barrier_state;
        void *args[] = {&l, &sh, &lr, &pr, &cw, &tk, &pf, &pfp16, &sgi, &sgw, &b};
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
        const hipError_t st = (admission.grid_blocks == 1u)
            ? hipLaunchKernel(
                  reinterpret_cast<const void *>(rocmMappedOverlayPeerReceiveCombinedKernel),
                  dim3(1u),
                  dim3(admission.block_threads),
                  args,
                  0u,
                  reinterpret_cast<hipStream_t>(stream))
            : hipLaunchCooperativeKernel(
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

    MappedOverlayPeerExchangeAdmission prepareROCmMappedOverlayPeerExchange(
        DeviceId device,
        const MoENodeLocalRoutePublishLaunch &launch,
        const MappedOverlayPeerReceiveCombinedInvocation &receive,
        std::uint32_t *barrier_state,
        std::uint64_t workspace_generation,
        const float *shared_output,
        const std::int32_t *live_rows,
        std::uint32_t physical_rows,
        const float *cohort_route_weights,
        std::uint32_t top_k,
        bool prefolded_cohort_rows)
    {
        if (!device.is_rocm() || workspace_generation == 0u || isGraphCaptureActive() ||
            !launch.valid() || !barrier_state ||
            receive.physical_rows == 0u || receive.d_model == 0u ||
            !receive.combined_output || !receive.dense_pub.control ||
            !receive.dense_pub.local_peer || !receive.dense_pub.payload ||
            receive.dense_pub.element_capacity <
                static_cast<std::uint64_t>(receive.physical_rows) *
                    static_cast<std::uint64_t>(receive.d_model) ||
            (shared_output != nullptr && (physical_rows == 0u || !launch.lane.shared_payload)) ||
            (prefolded_cohort_rows &&
             (launch.ownership != MoENodeLocalRouteOwnership::ContinuationCohort ||
              !cohort_route_weights || top_k == 0u || top_k > 32u || physical_rows == 0u)))
        {
            throw std::invalid_argument("ROCmMappedOverlayPeerExchange invalid contract");
        }
        const void *fn = reinterpret_cast<const void *>(rocmMappedOverlayPeerExchangeKernel);
        checkKernelZeroSpills(device.ordinal, fn, "ROCmMappedOverlayPeerExchange");
        const unsigned desired = std::max({
            1u,
            prefolded_cohort_rows
                ? (physical_rows <= 16u ? std::max(physical_rows, 16u) : std::min(256u, physical_rows))
                : std::min(256u, launch.live_route_slots),
            shared_output != nullptr ? std::min(256u, physical_rows) : 1u,
            std::min(256u, receive.physical_rows),
        });
        const unsigned grid = resolveCooperativeGrid(device.ordinal, fn, desired);
        return MappedOverlayPeerExchangeAdmission{
            .device = device,
            .generation = workspace_generation,
            .launch = launch,
            .shared_output = shared_output,
            .live_rows = live_rows,
            .physical_rows = physical_rows,
            .cohort_route_weights = cohort_route_weights,
            .top_k = top_k,
            .prefolded_cohort_rows = prefolded_cohort_rows,
            .receive = receive,
            .barrier_state = barrier_state,
            .grid_blocks = grid,
            .block_threads = kBlockThreads,
        };
    }

    void launchROCmMappedOverlayPeerExchange(
        const MappedOverlayPeerExchangeAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation)
    {
        if (!admission.device.is_rocm() || admission.grid_blocks == 0u ||
            admission.generation != workspace_generation ||
            reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        {
            throw std::invalid_argument("ROCmMappedOverlayPeerExchange invalid launch context");
        }
        if (hipSetDevice(admission.device.ordinal) != hipSuccess)
            throw std::runtime_error("ROCmMappedOverlayPeerExchange hipSetDevice failed");
        MoENodeLocalRoutePublishLaunch l = admission.launch;
        const float *sh = admission.shared_output;
        const std::int32_t *lr = admission.live_rows;
        std::uint32_t pr = admission.physical_rows;
        const float *cw = admission.cohort_route_weights;
        std::uint32_t tk = admission.top_k;
        bool pf = admission.prefolded_cohort_rows;
        MappedOverlayPeerReceiveCombinedInvocation rcv = admission.receive;
        std::uint32_t *b = admission.barrier_state;
        void *args[] = {&l, &sh, &lr, &pr, &cw, &tk, &pf, &rcv, &b};
        const hipError_t st = hipLaunchCooperativeKernel(
            reinterpret_cast<const void *>(rocmMappedOverlayPeerExchangeKernel),
            dim3(admission.grid_blocks),
            dim3(admission.block_threads),
            args,
            0u,
            reinterpret_cast<hipStream_t>(stream));
        if (st != hipSuccess)
        {
            throw std::runtime_error(
                "ROCmMappedOverlayPeerExchange launch failed: " + std::string(hipGetErrorString(st)));
        }
    }

    MappedOverlayDispatchBatchAdmission prepareROCmMappedOverlayDispatchPackBatch(
        DeviceId device,
        const MappedOverlayDispatchBatchLane *lanes,
        std::uint32_t lane_count,
        std::uint32_t physical_rows,
        std::uint32_t *barrier_state,
        std::uint64_t workspace_generation,
        std::uint32_t *routes_ready_flag,
        bool co_resident_launch)
    {
        if (!device.is_rocm() || workspace_generation == 0u || isGraphCaptureActive() ||
            !lanes || lane_count == 0u || physical_rows == 0u || !barrier_state)
        {
            throw std::invalid_argument("ROCmMappedOverlayDispatchPackBatch invalid contract");
        }
        const void *fn = reinterpret_cast<const void *>(rocmMappedOverlayDispatchPackBatchKernel);
        checkKernelZeroSpills(device.ordinal, fn, "ROCmMappedOverlayDispatchPackBatch");
        const unsigned desired = std::max(lane_count, physical_rows);
        unsigned grid = resolveCooperativeGrid(device.ordinal, fn, desired);
        if (co_resident_launch)
        {
            // Cap to <= 10 CUs so PrefillHCFFN (46 CUs) + DispatchPackBatch (10 CUs) execute
            // concurrently strictly within the 56-CU Vega20 CWSR ceiling.
            int max_active_per_cu = 1;
            (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &max_active_per_cu, fn, static_cast<int>(kBlockThreads), 0u);
            const unsigned cu_cap_blocks =
                10u * static_cast<unsigned>(std::max(1, max_active_per_cu));
            grid = std::min(grid, std::min(20u, cu_cap_blocks));
        }
        return MappedOverlayDispatchBatchAdmission{
            .device = device,
            .generation = workspace_generation,
            .lanes = lanes,
            .lane_count = lane_count,
            .physical_rows = physical_rows,
            .barrier_state = barrier_state,
            .routes_ready_flag = routes_ready_flag,
            .co_resident_launch = co_resident_launch,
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
        std::uint32_t *routes_ready = admission.routes_ready_flag;
        void *args[] = {&lanes, &lane_count, &physical_rows, &barrier, &routes_ready};
        const hipError_t st = admission.co_resident_launch
            ? hipLaunchKernel(
                  reinterpret_cast<const void *>(rocmMappedOverlayDispatchPackBatchKernel),
                  dim3(admission.grid_blocks),
                  dim3(admission.block_threads),
                  args,
                  0u,
                  reinterpret_cast<hipStream_t>(stream))
            : hipLaunchCooperativeKernel(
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

    MappedOverlayCoResidentOverlapHandles createROCmMappedOverlayCoResidentOverlap(int device_ordinal)
    {
        if (device_ordinal < 0 || isGraphCaptureActive() || hipSetDevice(device_ordinal) != hipSuccess)
            throw std::runtime_error("ROCmMappedOverlayCoResidentOverlap requires valid device outside capture");
        hipStream_t overlap_stream = nullptr;
        hipEvent_t fork_event = nullptr;
        hipEvent_t join_event = nullptr;
        if (hipStreamCreateWithFlags(&overlap_stream, hipStreamNonBlocking) != hipSuccess ||
            hipEventCreateWithFlags(&fork_event, hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&join_event, hipEventDisableTiming) != hipSuccess)
        {
            if (join_event) (void)hipEventDestroy(join_event);
            if (fork_event) (void)hipEventDestroy(fork_event);
            if (overlap_stream) (void)hipStreamDestroy(overlap_stream);
            throw std::runtime_error("ROCmMappedOverlayCoResidentOverlap failed creating stream/events");
        }
        return MappedOverlayCoResidentOverlapHandles{
            .device_ordinal = device_ordinal,
            .overlap_stream = reinterpret_cast<void *>(overlap_stream),
            .fork_event = reinterpret_cast<void *>(fork_event),
            .join_event = reinterpret_cast<void *>(join_event),
        };
    }

    void destroyROCmMappedOverlayCoResidentOverlap(MappedOverlayCoResidentOverlapHandles &handles) noexcept
    {
        if (handles.device_ordinal >= 0)
            (void)hipSetDevice(handles.device_ordinal);
        if (handles.join_event)
            (void)hipEventDestroy(reinterpret_cast<hipEvent_t>(handles.join_event));
        if (handles.fork_event)
            (void)hipEventDestroy(reinterpret_cast<hipEvent_t>(handles.fork_event));
        if (handles.overlap_stream)
            (void)hipStreamDestroy(reinterpret_cast<hipStream_t>(handles.overlap_stream));
        handles = {};
    }

    void forkROCmMappedOverlayCoResidentOverlap(
        const MappedOverlayCoResidentOverlapHandles &handles,
        void *primary_stream)
    {
        if (!handles.valid() || reinterpret_cast<std::uintptr_t>(primary_stream) <= 2u ||
            hipSetDevice(handles.device_ordinal) != hipSuccess ||
            hipEventRecord(reinterpret_cast<hipEvent_t>(handles.fork_event),
                           reinterpret_cast<hipStream_t>(primary_stream)) != hipSuccess ||
            hipStreamWaitEvent(reinterpret_cast<hipStream_t>(handles.overlap_stream),
                               reinterpret_cast<hipEvent_t>(handles.fork_event), 0u) != hipSuccess)
        {
            throw std::runtime_error("ROCmMappedOverlayCoResidentOverlap fork failed");
        }
    }

    void joinROCmMappedOverlayCoResidentOverlap(
        const MappedOverlayCoResidentOverlapHandles &handles,
        void *primary_stream)
    {
        if (!handles.valid() || reinterpret_cast<std::uintptr_t>(primary_stream) <= 2u ||
            hipSetDevice(handles.device_ordinal) != hipSuccess ||
            hipEventRecord(reinterpret_cast<hipEvent_t>(handles.join_event),
                           reinterpret_cast<hipStream_t>(handles.overlap_stream)) != hipSuccess ||
            hipStreamWaitEvent(reinterpret_cast<hipStream_t>(primary_stream),
                               reinterpret_cast<hipEvent_t>(handles.join_event), 0u) != hipSuccess)
        {
            throw std::runtime_error("ROCmMappedOverlayCoResidentOverlap join failed");
        }
    }

} // namespace llaminar2::rocm::mapped_overlay_return_fold_gate
