/**
 * @file CUDAMappedGroupedVerifierHCFFNM1.cuh
 * @brief Dedicated <=80-reg (3 CTAs/SM = 240 CTAs) M=1 persistent cooperative CUDA TieredOverlay
 *        Continuation HC+MoE FFN megakernel (strict 0-ULP bit-identical to GeneralCompat!).
 *
 * Dispatched by `prepareCUDAMappedGroupedVerifierHCFFN` whenever `inv.row_capacity == 1` across
 * all specialized codebook shards (`ShardQ45a/b`, `ShardQ6`, `ShardIQa/b/c/d`, `ShardIQ2`,
 * `ShardIQ1`, `ShardHom*`), including whole-expert `Fr = 640` (`routed_down_k_partitions = 16`,
 * `bps = 2`) where homogeneous M=1 was previously ineligible!
 *
 * Key sm_86 roofline wins over the 128-reg 160-CTA multi-M kernel:
 * - <= 80 regs/thread & <= 11.3 KB SMEM -> 3 CTAs/SM (240 resident CTAs).
 * - Fused 1-sync HC Down + atomic Reduce/SiLU/TwoTerm and 1-sync 80-CTA HC Up + Read + Q8.
 * - Overlapped `Router || Shared GU` in Phase 2a, and 1-wave super-overlapped
 *   `DispatchMeta || DispatchHidden || RuntimeLedger || SharedDown || NonLocalZero` in Phase 2c
 *   (and Phase-1a-overlapped `NodeLocalBegin` on peer CUDA GPUs).
 * - 40-tile/expert (`64`-col, 4 lanes/col, 100%-coalesced `ld.global.cs`) `PartitionedBps` +
 *   fused `Preweighted` (`__fmul_rn`) Routed Down eliminating `Phase 3c` RMW and `grid.sync()`s
 *   (6 `grid.sync()`s on CUDA:0 vs 12 previously!).
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNM1.cuh"
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.cuh"

namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn
{
    namespace m1_mapped_detail
    {
        namespace gm1 = llaminar2::cuda::grouped_verifier_hc_ffn::m1_detail;
        namespace gv = llaminar2::cuda::grouped_verifier_hc_ffn::detail;

        /** @brief Stage SMEM args and invoke 1-CTA runtime route-ledger + M=1 histogram publisher. */
        __device__ __forceinline__ void invokePublishRuntimeLedgerSingleCta(
            void *args_smem,
            const MappedGroupedVerifierHCFFNInvocation &inv,
            const detail::MappedBankCache &bc,
            int live_rows) noexcept
        {
            if (inv.runtime_layer == nullptr || !inv.publish_runtime_route_ledger)
                return;
            if (threadIdx.x == 0u)
            {
                auto &a = *reinterpret_cast<protocol::RuntimeLedgerArgs *>(args_smem);
                a.rt = inv.runtime_layer;
                a.bank = bc.bank;
                a.local_mask = bc.local_mask;
                a.routing_indices_out = inv.routing_indices_out;
                a.routing_weights_out = inv.routing_weights_out;
                a.live_rows = live_rows;
                a.row_capacity = inv.row_capacity;
                a.top_k = inv.top_k;
                a.num_experts = inv.num_experts;
                a.flags =
                    (inv.filter_to_local_runtime_experts ? 1u : 0u) |
                    (inv.retain_routes_for_deferred_commit ? 2u : 0u) |
                    (inv.runtime_projection == MappedRuntimeProjectionKind::IntermediateShard ? 4u : 0u) |
                    (inv.collect_decode_histogram ? 8u : 0u);
            }
            __syncthreads();
            protocol::phaseMappedPublishRuntimeLedgerSingleCta(args_smem);
            __syncthreads();
        }

        /** @brief 4x-unrolled M=1 FP16 HC injection (identical sequential fmaf order -> strict 0-ULP!). */
        __device__ __forceinline__ void m1MappedFloatingInjFP16(
            const float *__restrict__ x_fp32,
            const void *__restrict__ w_ptr,
            float *__restrict__ out,
            int K,
            gm1::VerifierHCFFNM1Shared &sh,
            int col)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const auto *wh = static_cast<const std::uint16_t *>(w_ptr) + static_cast<std::size_t>(col) * K;
            float a0 = 0.0f;
            int k = static_cast<int>(tid);
#pragma unroll 1
            for (; k + 768 < K; k += 1024)
            {
                const float v0 = __ldg(x_fp32 + k);
                const float w0 = __half2float(__ushort_as_half(__ldg(wh + k)));
                const float v1 = __ldg(x_fp32 + k + 256);
                const float w1 = __half2float(__ushort_as_half(__ldg(wh + k + 256)));
                const float v2 = __ldg(x_fp32 + k + 512);
                const float w2 = __half2float(__ushort_as_half(__ldg(wh + k + 512)));
                const float v3 = __ldg(x_fp32 + k + 768);
                const float w3 = __half2float(__ushort_as_half(__ldg(wh + k + 768)));
                a0 = fmaf(v0, w0, a0);
                a0 = fmaf(v1, w1, a0);
                a0 = fmaf(v2, w2, a0);
                a0 = fmaf(v3, w3, a0);
            }
            for (; k < K; k += 256)
                a0 = fmaf(__ldg(x_fp32 + k), __half2float(__ushort_as_half(__ldg(wh + k))), a0);
            sh.inj_reduce[tid] = a0;
            __syncthreads();
            if (warp == 0u)
                grouped_verifier::verifierReduceRow256ByWarp(sh.inj_reduce, out + col, lane);
            __syncthreads();
        }

        /**
         * @brief M=1 4-warp-per-task 160-CTA Q8_0 HC Down (16 warps/SM = 4x DRAM MLP over 1-warp/task,
         *        exact sequential `__fadd_rn` block reduction via SMEM -> strict 0-ULP!).
         */
        __device__ __forceinline__ void m1MappedHCDownQ8Super(
            const VerifierProjection &proj,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            unsigned slots0,
            float *__restrict__ tmp0,
            float *__restrict__ tmp1,
            unsigned slots1,
            int cta_id,
            int hd_ctas,
            std::uint32_t *__restrict__ hc_down_done,
            float *__restrict__ activated_down,
            int8_t *__restrict__ prim_codes,
            float *__restrict__ prim_scales,
            int8_t *__restrict__ res_codes,
            float *__restrict__ res_scales,
            gm1::VerifierHCFFNM1Shared &sh)
        {
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const unsigned half = warp >> 2;        // 0..1 (2 tasks/CTA)
            const unsigned sub  = warp & 3u;        // 0..3 (4 warps cooperating per task)
            const unsigned half_lane = lane >> 1;   // 0..15 col within tile16
            const unsigned half_part = lane & 1u;   // 0..1 (2 threads x 16B = 32B/block)
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned kb = static_cast<unsigned>(proj.k_partitions);
            const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const auto *w_u4 = reinterpret_cast<const uint4 *>(w.payload);
            const auto *a_i4 = reinterpret_cast<const int4 *>(act_codes);
            const unsigned tiles16 = n >> 4;
            const unsigned total_tasks = tiles16 * kb;
            const unsigned task_groups = (total_tasks + 1u) >> 1;
            const unsigned n0 = min(kb, slots0);
            const unsigned n1 = (kb > slots0) ? min(kb - slots0, slots1) : 0u;
            const std::size_t lr = static_cast<std::size_t>(n);

            // Overlay SMEM [2][24][16] = 768 floats (3 KB inside 11.2 KB sh.hc_norm).
            float *sh_terms = sh.hc_norm.post;

            struct TwoTermOut
            {
                float *activated;
                signed char *primary;
                float *primaryScales;
                signed char *residual;
                float *residualScales;
            };

            if (static_cast<unsigned>(cta_id) >= task_groups)
                return;
            {
                const unsigned task = static_cast<unsigned>(cta_id) * 2u + half;
                const bool valid_task = (task < total_tasks);
                unsigned p = 0u, tile16 = 0u, col = 0u, b_begin = 0u, count = 0u;
                if (valid_task)
                {
                    p = task / tiles16;
                    tile16 = task - p * tiles16;
                    col = tile16 * 16u + half_lane;
                    b_begin = p * bps;
                    const unsigned b_end = min(blocks, b_begin + bps);
                    count = (b_end > b_begin) ? (b_end - b_begin) : 0u;
                    if (sub < count)
                    {
                        unsigned elem = (b_begin + sub) * n + col;
#pragma unroll 1
                        for (unsigned lb = sub; lb < count; lb += 4u)
                        {
                            const uint4 w_cur = grouped_verifier::ldGlobalCsU4(
                                w_u4 + static_cast<std::size_t>(elem) * 2u + half_part);
                            const uint16_t sc_cur = (half_part == 0u)
                                ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
                            const unsigned b = b_begin + lb;
                            const int4 av = __ldg(a_i4 + b * 2u + half_part);
                            int32_t d = __dp4a(static_cast<int32_t>(w_cur.w), av.w,
                                               __dp4a(static_cast<int32_t>(w_cur.z), av.z,
                                                      __dp4a(static_cast<int32_t>(w_cur.y), av.y,
                                                             __dp4a(static_cast<int32_t>(w_cur.x), av.x, 0))));
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            if (half_part == 0u)
                            {
                                const float ws = __half2float(__ushort_as_half(sc_cur));
                                sh_terms[(half * 24u + lb) * 16u + half_lane] =
                                    device_native_quantised_contract::singleScaleBlock(d, ws, __ldg(act_scales + b));
                            }
                            elem += 4u * n;
                        }
                    }
                }
                __syncthreads();

                if (valid_task && sub == 0u)
                {
                    if (half_part == 0u)
                    {
                        float s0 = 0.0f;
                        const float *tbase = sh_terms + (half * 24u) * 16u + half_lane;
#pragma unroll 1
                        for (unsigned lb = 0u; lb < count; ++lb)
                            s0 = __fadd_rn(s0, tbase[lb * 16u]);
                        float *dst_buf = (p >= slots0) ? tmp1 : tmp0;
                        const unsigned dst_slot = (p >= slots0) ? (p - slots0) : p;
                        dst_buf[static_cast<std::size_t>(dst_slot) * n + col] = s0;
                        __threadfence();
                    }
                    __syncwarp();
                    const unsigned blk32 = tile16 >> 1;
                    unsigned finished = (lane == 0u) ? (atomicAdd(hc_down_done + blk32, 1u) + 1u) : 0u;
                    finished = __shfl_sync(0xffffffffu, finished, 0);
                    if (finished == 2u * kb)
                    {
                        const unsigned col32 = blk32 * 32u + lane;
                        const float *p0 = tmp0 + col32;
                        float raw = __ldcg(p0);
                        unsigned s = 1u;
#pragma unroll 1
                        for (; s + 3u < n0; s += 4u)
                        {
                            const float v0 = __ldcg(p0 + (s + 0u) * lr);
                            const float v1 = __ldcg(p0 + (s + 1u) * lr);
                            const float v2 = __ldcg(p0 + (s + 2u) * lr);
                            const float v3 = __ldcg(p0 + (s + 3u) * lr);
                            raw = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(raw, v0), v1), v2), v3);
                        }
                        for (; s < n0; ++s)
                            raw = __fadd_rn(raw, __ldcg(p0 + s * lr));
                        if (n1 > 0u)
                        {
                            const float *p1 = tmp1 + col32;
                            unsigned s1 = 0u;
#pragma unroll 1
                            for (; s1 + 3u < n1; s1 += 4u)
                            {
                                const float v0 = __ldcg(p1 + (s1 + 0u) * lr);
                                const float v1 = __ldcg(p1 + (s1 + 1u) * lr);
                                const float v2 = __ldcg(p1 + (s1 + 2u) * lr);
                                const float v3 = __ldcg(p1 + (s1 + 3u) * lr);
                                raw = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(raw, v0), v1), v2), v3);
                            }
                            for (; s1 < n1; ++s1)
                                raw = __fadd_rn(raw, __ldcg(p1 + s1 * lr));
                        }
                        if (activated_down != proj.output)
                            proj.output[col32] = raw;
                        TwoTermOut out_view{
                            activated_down,
                            reinterpret_cast<signed char *>(prim_codes),
                            prim_scales,
                            reinterpret_cast<signed char *>(res_codes),
                            res_scales
                        };
                        if (activated_down != nullptr)
                            hc_down_publication::publish<hc_down_publication::OriginalScalePublication, true>(raw, out_view, col32);
                        else
                            hc_down_publication::publish<hc_down_publication::OriginalScalePublication, false>(raw, out_view, col32);
                    }
                }
            }
        }

        struct SuperDispLaneSmem
        {
            MoEOverlayActivationPayloadDescriptor desc_buf; ///< 64 B dispatch descriptor (zero local stack!)
            std::int32_t eids[16];
            float rws[16];
            std::int32_t oslots[16];
            std::uint8_t slot_match[16];
            const std::int32_t *route_parts;
            std::uint32_t meta_flags; ///< bit0=hdr_ok, bits8..15=centries, bits24..31=active_rows
            std::uint32_t slot_invalid;
            std::uint32_t bank;
            std::uint32_t valid;
        };

        struct SuperDispSmem
        {
            SuperDispLaneSmem lane[8];
            MoEOverlayCachedSharedMember members[16];
            alignas(16) uint4 q8_stage[256]; ///< 4,096 B coalesced uint4 PCIe staging (128 Q8 blocks/chunk)
            const float *src_row;
            float *dst_row;
            unsigned long long *shared_bytes_out;
            std::uint32_t width;
            std::uint32_t hid_mode; ///< 0=none, 1=fast_exact_q8_done, 2=need_fallback_single_row
        };
        static_assert(sizeof(SuperDispSmem) <= 11264u, "SuperDispSmem must fit inside M=1 CTA SMEM");

        /** @brief Pure-leaf warp-level header check (0B stack/spills under -rdc=true). */
        static __device__ __noinline__ void m1SuperDispWarpCheckHeader(
            const MappedDispatchLaneDescriptor *ld,
            SuperDispLaneSmem &ls) noexcept
        {
            if ((threadIdx.x & 31u) != 0u)
                return;
            const auto &launch = ld->packet;
            ls.meta_flags = 0u;
            ls.route_parts = nullptr;

            bool grant_ok = false;
            if (launch.control && launch.grant && launch.physical_rows > 0)
            {
                grant_ok =
                    launch.grant->digest.valid() && launch.grant->generation != 0u &&
                    launch.grant->placement_epoch != 0u &&
                    launch.grant->stage_count > launch.stage_ordinal &&
                    launch.grant->physical_rows == launch.physical_rows &&
                    launch.grant->endpoint == protocol::rawU32(MoEOverlayActivationEndpoint::Continuation) &&
                    launch.grant->graph_role != MoEOverlayInferenceGraphRole::None &&
                    launch.grant->state == protocol::rawU32(MoEOverlayActivationEndpointState::Active) &&
                    launch.grant->code == protocol::rawU32(MoEOverlayActivationStatusCode::Success);
            }
            const std::uint64_t pt_epoch = launch.placement.ticket ? launch.placement.ticket->epoch : 0u;
            const std::uint64_t pt_sel = launch.placement.ticket ? launch.placement.ticket->selector : 0u;
            const std::uint32_t pbank = static_cast<std::uint32_t>(pt_sel & 1u);
            const std::uint64_t pgen = pt_sel >> 1u;
            const auto sbank = pbank < kDeviceMoEOverlayEpochBankCount
                ? protocol::selectBank(launch.placement, pbank) : MoEOverlayRoutePlacementBankDeviceView{};
            if (!grant_ok || pt_epoch == 0u || pgen == 0u ||
                pt_epoch != launch.grant->placement_epoch ||
                launch.joint_route_target.cohortTarget() != launch.grant->channel_cohort_target ||
                launch.joint_route_target.enabled() !=
                    (launch.grant->channel_return_role !=
                     static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary)) ||
                pbank >= kDeviceMoEOverlayEpochBankCount || !sbank.valid() ||
                static_cast<std::uint64_t>(*sbank.epoch) != pt_epoch)
            {
                protocol::publishDispatchFailure(
                    launch.control, launch.grant,
                    MoEOverlayActivationStatusCode::InvalidControl,
                    launch.stage_ordinal, launch.model_layer_index);
                return;
            }
            const std::int32_t expected_prev =
                launch.stage_ordinal == 0u ? -1 : static_cast<std::int32_t>(launch.stage_ordinal - 1u);
            const int active_rows = launch.active_row_count_device
                ? *launch.active_row_count_device : launch.physical_rows;
            if (launch.grant->last_published_stage != expected_prev ||
                (launch.stage_ordinal >= kMoEOverlayActivationBufferCount &&
                 launch.grant->last_consumed_stage <
                     static_cast<std::int32_t>(launch.stage_ordinal - kMoEOverlayActivationBufferCount)))
            {
                protocol::publishDispatchFailure(
                    launch.control, launch.grant,
                    MoEOverlayActivationStatusCode::OutOfOrder,
                    launch.stage_ordinal, launch.model_layer_index);
                return;
            }
            if (active_rows < 0 || active_rows > launch.physical_rows ||
                active_rows > 1 || launch.packet.top_k > 16)
            {
                protocol::publishDispatchFailure(
                    launch.control, launch.grant,
                    MoEOverlayActivationStatusCode::PayloadMismatch,
                    launch.stage_ordinal, launch.model_layer_index);
                return;
            }
            ls.route_parts = sbank.route_participants;
            ls.slot_invalid = 0u;
            ls.meta_flags = 1u | (static_cast<std::uint32_t>(active_rows) << 24u);
        }

        /** @brief Pure-leaf warp-parallel slot check (0B stack/spills under -rdc=true). */
        static __device__ __noinline__ void m1SuperDispWarpCheckSlots(
            const MappedDispatchLaneDescriptor *ld,
            SuperDispLaneSmem &ls) noexcept
        {
            const std::uint32_t mf = ls.meta_flags;
            if ((mf & 1u) == 0u)
                return;
            const unsigned lane = threadIdx.x & 31u;
            const auto &launch = ld->packet;
            const std::uint32_t total_slots = (mf >> 24u) * static_cast<std::uint32_t>(launch.packet.top_k);
            if (lane < total_slots)
            {
                const float ef = launch.route_expert_ids_fp32[lane];
                const float rw = launch.route_weights[lane];
                std::uint8_t matched = 0u;
                std::int32_t eid = -1;
                if (!isfinite(ef) || ef < 0.0f ||
                    ef >= static_cast<float>(launch.placement.expert_count) ||
                    truncf(ef) != ef || !isfinite(rw))
                {
                    atomicExch(&ls.slot_invalid, 1u);
                }
                else
                {
                    eid = static_cast<std::int32_t>(ef);
                    const std::int32_t rp = ls.route_parts[eid];
                    std::int32_t resolved_part = -1;
                    if (MoEOverlayRouteTarget::fromWord(rp).isCohort() &&
                        moeOverlayJointRouteWeightIsZero(rw))
                    {
                        resolved_part = -1;
                    }
                    else if (!launch.joint_route_target.resolve(eid, rp, &resolved_part))
                    {
                        atomicExch(&ls.slot_invalid, 1u);
                    }
                    else if (resolved_part == launch.target_participant_id)
                    {
                        matched = 1u;
                    }
                }
                ls.eids[lane] = eid;
                ls.rws[lane] = rw;
                ls.slot_match[lane] = matched;
            }
        }

        /** @brief Pure-leaf lane-0 compaction + grant/descriptor publish (0B stack/spills under -rdc=true). */
        static __device__ __noinline__ void m1SuperDispWarpCommit(
            const MappedDispatchLaneDescriptor *ld,
            SuperDispLaneSmem &ls) noexcept
        {
            if ((threadIdx.x & 31u) != 0u)
                return;
            const std::uint32_t mf = ls.meta_flags;
            ls.valid = 0u;
            if ((mf & 1u) == 0u)
                return;
            const auto &launch = ld->packet;
            const std::uint32_t total_slots = (mf >> 24u) * static_cast<std::uint32_t>(launch.packet.top_k);
            bool ok = (ls.slot_invalid == 0u);
            std::uint32_t centries = 0u;
            if (ok)
            {
#pragma unroll 1
                for (std::uint32_t s = 0u; s < total_slots; ++s)
                {
                    if (ls.slot_match[s] != 0u)
                    {
                        ls.eids[centries] = ls.eids[s];
                        ls.rws[centries] = ls.rws[s];
                        ls.oslots[centries] = static_cast<std::int32_t>(s);
                        ++centries;
                    }
                }
                const std::uint32_t crows_chk = (centries > 0u) ? 1u : 0u;
                ok = (centries <= launch.packet.entry_capacity) &&
                     (crows_chk <= launch.packet.row_capacity);
            }
            if (!ok)
            {
                protocol::publishDispatchFailure(
                    launch.control, launch.grant,
                    MoEOverlayActivationStatusCode::PayloadMismatch,
                    launch.stage_ordinal, launch.model_layer_index);
                return;
            }
            const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
                moeOverlayActivationBufferVisit(launch.stage_ordinal));
            if (timeline == 0u)
            {
                protocol::publishDispatchFailure(
                    launch.control, launch.grant,
                    MoEOverlayActivationStatusCode::StaleGeneration,
                    launch.stage_ordinal, launch.model_layer_index);
                return;
            }
            const std::uint32_t crows = (centries > 0u) ? 1u : 0u;
            launch.grant->live_rows = crows;
            launch.grant->live_entries = centries;
            launch.grant->single_row_id = (crows == 1u) ? 0 : -1;
            const std::uint64_t payload_bytes = moeOverlayDispatchPayloadBytes(
                crows, centries, static_cast<std::uint32_t>(launch.packet.d_model));
            ls.desc_buf = MoEOverlayActivationPayloadDescriptor{
                .digest = launch.grant->digest,
                .timeline = timeline,
                .placement_epoch = launch.grant->placement_epoch,
                .live_rows = crows,
                .live_entries = centries,
                .payload_bytes = payload_bytes,
                .stage_ordinal = launch.stage_ordinal,
                .model_layer_index = launch.model_layer_index,
            };
            ls.meta_flags = 1u | (centries << 8u);
            ls.bank = moeOverlayActivationBufferIndex(launch.stage_ordinal);
            protocol::publishDispatchSuccess(
                launch.control, launch.grant,
                launch.stage_ordinal, launch.model_layer_index,
                timeline, payload_bytes, crows, centries);
            ls.valid = 1u;
        }

        /** @brief Pure-leaf warp coalesced PCIe flush of descriptor + compact route arrays (0B stack/spills). */
        static __device__ __noinline__ void m1SuperDispWarpFlushPcie(
            const MappedDispatchLaneDescriptor *ld,
            const SuperDispLaneSmem &ls) noexcept
        {
            if (ls.valid == 0u)
                return;
            const unsigned lane = threadIdx.x & 31u;
            const auto &launch = ld->packet;
            const std::uint32_t centries = (ls.meta_flags >> 8u) & 0xFFu;
            constexpr unsigned kDescU64s =
                sizeof(MoEOverlayActivationPayloadDescriptor) / sizeof(std::uint64_t);
            static_assert(sizeof(MoEOverlayActivationPayloadDescriptor) == kDescU64s * sizeof(std::uint64_t));
            if (lane < kDescU64s)
            {
                auto *dst64 = reinterpret_cast<std::uint64_t *>(
                    &launch.control->buffers[ls.bank].dispatch_descriptor);
                const auto *src64 = reinterpret_cast<const std::uint64_t *>(&ls.desc_buf);
                dst64[lane] = src64[lane];
            }
            if (lane == 0u)
            {
                launch.packet.entry_offsets[0] = 0;
                if (centries > 0u)
                {
                    launch.packet.row_ids[0] = 0;
                    launch.packet.entry_offsets[1] = static_cast<std::int32_t>(centries);
                }
            }
            if (lane < centries)
            {
                launch.packet.expert_ids[lane] = ls.eids[lane];
                launch.packet.route_weights[lane] = ls.rws[lane];
                launch.packet.original_route_slots[lane] = ls.oslots[lane];
                launch.packet.compact_route_slots[lane] = static_cast<std::int32_t>(lane);
            }
        }

        /** @brief Pure-leaf shared-row membership decision for Super-Dispatcher (0B stack/spills under -rdc=true). */
        static __device__ __noinline__ void m1SuperDispSelectSharedRow(
            const MappedDispatchLaneDescriptor *lanes,
            std::uint32_t lane_count,
            SuperDispSmem &sm) noexcept
        {
            const auto &launch = lanes[0].packet;
            if (launch.grant->state == protocol::rawU32(MoEOverlayActivationEndpointState::Active))
            {
                const auto pbank = static_cast<std::uint32_t>(launch.placement.ticket->selector & 1u);
                const auto *routes = protocol::selectBank(launch.placement, pbank).route_participants;
                if (selectMoEOverlaySharedRowWithCachedMembers(
                        launch, routes, launch.grant->placement_epoch, 0,
                        sm.members, lane_count) == MoEOverlaySharedRowDecision::Needed)
                {
                    const std::uint32_t width = static_cast<std::uint32_t>(launch.packet.d_model);
                    const float *src_row = launch.hidden_rows_fp32;
                    float *dst_row = launch.packet.hidden_rows_fp32;
                    const bool use_q8 = moeOverlayUsesExactQ8DispatchWire(
                        launch.prefill_wire_policy, launch.grant->graph_role, launch.physical_rows);
                    const bool can_fast =
                        use_q8 && ((width & 31u) == 0u) &&
                        (((reinterpret_cast<std::uintptr_t>(src_row) |
                           reinterpret_cast<std::uintptr_t>(dst_row)) & 15u) == 0u);
                    sm.src_row = src_row;
                    sm.dst_row = dst_row;
                    sm.shared_bytes_out = (lanes[0].uses_shared_physical_hidden != 0u)
                        ? reinterpret_cast<unsigned long long *>(&launch.grant->published_shared_hidden_bytes)
                        : nullptr;
                    sm.width = width;
                    sm.hid_mode = can_fast ? 1u : 2u;
                }
            }
        }

        /**
         * @brief Pure-leaf, zero-shuffle ExactQ8 hidden packer (strict 0-ULP device_q8_activation_contract,
         *        0B stack / 0B spills under -rdc=true, 100% coalesced uint4 PCIe write burst!).
         *
         * Processes up to 128 Q8 blocks (4,096 floats — entire H=2560 row in 1 single chunk!) per iteration:
         * 1 thread per Q8 block reads 8x float4 from L1/L2, computes exact scale + reciprocal + int8 bytes
         * into sm.q8_stage (zero shuffles!), then all hstride threads blast coalesced uint4 writes over PCIe.
         */
        static __device__ __noinline__ void m1SuperDispPackExactQ8NoShfl(
            SuperDispSmem &sm,
            unsigned htid,
            unsigned hstride) noexcept
        {
            const std::uint32_t num_blocks = sm.width >> 5u;

            auto pack4q = [](float4 t, float inv_s) __attribute__((always_inline)) -> std::uint32_t {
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
            for (std::uint32_t b0 = 0u; b0 < num_blocks; b0 += 128u)
            {
                const std::uint32_t chunk_blocks = ((num_blocks - b0) < 128u) ? (num_blocks - b0) : 128u;
                if (htid < chunk_blocks)
                {
                    const float4 *bsrc = reinterpret_cast<const float4 *>(sm.src_row) + ((b0 + htid) << 3u);
                    float abs_v = 0.0f;
#pragma unroll 1
                    for (std::uint32_t v = 0u; v < 8u; ++v)
                    {
                        const float4 t = __ldg(bsrc + v);
                        abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.x);
                        abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.y);
                        abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.z);
                        abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.w);
                    }
                    const float s = device_q8_activation_contract::scale(abs_v);
                    const float inv_s = device_fp32_contract::reciprocalPositive(s);
                    reinterpret_cast<float *>(
                        reinterpret_cast<std::uint8_t *>(sm.dst_row) + sm.width)[b0 + htid] = s;
                    auto *dst_u32 = reinterpret_cast<std::uint32_t *>(sm.q8_stage) + (htid << 3u);
#pragma unroll 1
                    for (std::uint32_t v = 0u; v < 8u; ++v)
                        dst_u32[v] = pack4q(__ldg(bsrc + v), inv_s);
                }
                if (hstride == 128u)
                    asm volatile("bar.sync 1, 128;" ::: "memory");
                else
                    __syncthreads();

                const std::uint32_t q_vecs = chunk_blocks << 1u;
                auto *__restrict__ dst_qs_u4 = reinterpret_cast<uint4 *>(sm.dst_row);
#pragma unroll 1
                for (std::uint32_t i = htid; i < q_vecs; i += hstride)
                    dst_qs_u4[(b0 << 1u) + i] = sm.q8_stage[i];

                if (b0 + 128u < num_blocks)
                {
                    if (hstride == 128u)
                        asm volatile("bar.sync 1, 128;" ::: "memory");
                    else
                        __syncthreads();
                }
            }
            if (htid == 0u && sm.shared_bytes_out != nullptr)
            {
                atomicAdd(sm.shared_bytes_out,
                          static_cast<unsigned long long>(protocol::exactQ8DispatchWireBytes(sm.width)));
            }
        }

        /** @brief Pure-leaf system fence + timeline release across all remote lanes (0B stack/spills). */
        static __device__ __noinline__ void m1SuperDispFenceAndRelease(
            const MappedDispatchLaneDescriptor *lanes,
            std::uint32_t lane_count) noexcept
        {
            // Caller has already executed __syncthreads() after every warp's descriptor,
            // route, and ExactQ8 hidden PCIe stores. One __threadfence_system() on lane 0
            // cumulatively orders ALL prior CTA stores before publishing every lane's
            // timeline signal (PTX Memory Consistency Model Section 8.8.4).
            if (threadIdx.x == 0u)
            {
                __threadfence_system();
                for (std::uint32_t i = 0u; i < lane_count; ++i)
                {
                    const auto &pub = lanes[i].publication;
                    if (pub.signal != nullptr)
                        protocol::stSysRelx64(pub.signal, pub.value);
                }
            }
        }

        /**
         * @brief Single-CTA M=1 zero-grid-sync Super-Dispatcher (`1..8` remote lanes, strict 0-ULP, 0B stack/spills!).
         */
        __device__ __forceinline__ void m1SingleCtaSuperDispatch(
            const MappedDispatchLaneDescriptor *lanes,
            std::uint32_t lane_count,
            void *cta_smem,
            const std::uint32_t *prepacked_hid_done = nullptr) noexcept
        {
            auto &sm = *reinterpret_cast<SuperDispSmem *>(cta_smem);
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const bool hid_prepacked = (prepacked_hid_done != nullptr);
            const bool parallel_hid = (!hid_prepacked) && (lane_count <= 4u);

            if (!hid_prepacked && tid < lane_count)
            {
                const auto &ml = lanes[tid].packet;
                const bool is_joint = ml.joint_route_target.enabled();
                sm.members[tid] = {
                    .target_participant_id = ml.target_participant_id,
                    .cohort_target = is_joint ? ml.joint_route_target.cohortTarget() : -1,
                    .is_joint = is_joint ? std::uint8_t{1u} : std::uint8_t{0u},
                };
            }
            if (tid == 0u)
                sm.hid_mode = 0u;
            __syncthreads();

            if (warp < lane_count)
            {
                const MappedDispatchLaneDescriptor *ld = lanes + warp;
                SuperDispLaneSmem &ls = sm.lane[warp];
                m1SuperDispWarpCheckHeader(ld, ls);
                __syncwarp();
                m1SuperDispWarpCheckSlots(ld, ls);
                __syncwarp();
                m1SuperDispWarpCommit(ld, ls);
                __syncwarp();
                m1SuperDispWarpFlushPcie(ld, ls);
            }
            else if (parallel_hid && warp >= 4u)
            {
                if (tid == 128u)
                    m1SuperDispSelectSharedRow(lanes, lane_count, sm);
                asm volatile("bar.sync 1, 128;" ::: "memory");
                if (sm.hid_mode == 1u)
                    m1SuperDispPackExactQ8NoShfl(sm, tid - 128u, 128u);
            }
            __syncthreads();

            if (hid_prepacked)
            {
                protocol::waitDeviceCountAtLeastU32(prepacked_hid_done, 1u);
            }
            else
            {
                if (!parallel_hid)
                {
                    if (tid == 0u)
                        m1SuperDispSelectSharedRow(lanes, lane_count, sm);
                    __syncthreads();
                    if (sm.hid_mode == 1u)
                        m1SuperDispPackExactQ8NoShfl(sm, tid, 256u);
                    __syncthreads();
                }

                if (sm.hid_mode == 2u)
                {
                    protocol::phaseMappedDispatchHiddenSingleRow(lanes, lane_count, 0u, cta_smem);
                    __syncthreads();
                }
            }

            m1SuperDispFenceAndRelease(lanes, lane_count);
            __syncthreads();
        }

        /**
         * @brief M=1 adaptive 32-col (`use_32=true`, 80 tiles/expert, 8 lanes/col = 2 blocks in parallel)
         *        OR 64-col (`use_32=false`, 40 tiles/expert, 4 lanes/col) pipelined `PartitionedBps` +
         *        fused `Preweighted` (`__fmul_rn`) Routed Down (strict 0-ULP across ALL 6 fast codebooks!).
         */
        template <uint8_t CB, bool PrimaryOnly = true>
        __device__ __forceinline__ void m1MappedDirectDown(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base,
            const float *__restrict__ g_f32,
            const float *__restrict__ u_f32,
            unsigned row_base,
            int inter_dim,
            unsigned kb,
            unsigned bps,
            const float *__restrict__ rw_ptr,
            gm1::VerifierHCFFNM1Shared &sh,
            float *__restrict__ dst_row_out,
            bool use_32)
        {
            static_assert(CB == 26u || CB == 19u || CB == 7u || CB == 6u || CB == 4u || CB == 8u);
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::native_quantised_scale;
            using Traits = CodebookTraits<CB>;
            constexpr bool kNeedsSums = Traits::is_asymmetric;

            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const std::size_t r_off = static_cast<std::size_t>(row_base) * static_cast<unsigned>(inter_dim);

            for (unsigned b = warp; b < blocks; b += 8u)
            {
                const float g = __ldg(g_f32 + r_off + b * 32u + lane);
                const float u = __ldg(u_f32 + r_off + b * 32u + lane);
                const float y = (g / (1.0f + expf(-g))) * u;
                int8_t *dst_c = sh.dn1.codes + b * 32u;
                grouped_verifier::verifierQuantizeBlock32(y, dst_c, &sh.dn1.scales[b], lane);
                if constexpr (kNeedsSums)
                {
                    __syncwarp();
                    if (lane == 0u)
                    {
                        const int4 *a4 = reinterpret_cast<const int4 *>(dst_c);
                        const int4 lo = a4[0], hi = a4[1];
                        sh.dn1.s0[b] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                        sh.dn1.s1[b] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                        sh.dn1.s2[b] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                        sh.dn1.s3[b] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                    }
                }
            }
            __syncthreads();

            const unsigned k_step = use_32 ? 2u : 1u;
            const unsigned col_l = use_32 ? (lane >> 3) : (lane >> 2);
            const unsigned pair  = use_32 ? ((lane >> 2) & 1u) : 0u;
            const unsigned q4    = lane & 3u;
            const unsigned col   = col_base + (use_32 ? (warp * 4u + col_l) : (warp * 8u + col_l));
            const bool valid_col = (col < n);
            const unsigned bps_eff = max(1u, bps);

            auto fold_term = [&](float &acc, float &part, unsigned &rem, unsigned b_idx, float term) __attribute__((always_inline)) {
                part = __fadd_rn(part, term);
                if (--rem == 0u || b_idx + 1u == blocks)
                {
                    acc = __fadd_rn(acc, part);
                    part = 0.0f;
                    rem = bps_eff;
                }
            };

            auto emit_term = [&](float &acc, float &part, unsigned &rem, unsigned b0, float my_term) __attribute__((always_inline)) {
                if (use_32)
                {
                    const float hi_term = __shfl_xor_sync(0xffffffffu, my_term, 4);
                    if (pair == 0u && q4 == 0u && valid_col)
                    {
                        fold_term(acc, part, rem, b0, my_term);
                        if (b0 + 1u < blocks)
                            fold_term(acc, part, rem, b0 + 1u, hi_term);
                    }
                }
                else
                {
                    if (q4 == 0u && valid_col)
                        fold_term(acc, part, rem, b0, my_term);
                }
            };

            grouped_verifier::withVerifierMetadataForm<CB, PrimaryOnly>(metadataPlanes(w), [&](auto form_tag) __attribute__((always_inline)) {
                constexpr auto kForm = form_tag.value;
                float acc = 0.0f;
                float part = 0.0f;
                unsigned rem = bps_eff;
                const unsigned step_n = k_step * n;

                if constexpr (CB == 19u)
                {
                    const auto *w_u2 = reinterpret_cast<const uint2 *>(w.payload);
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    const auto *a_u2 = reinterpret_cast<const uint2 *>(sh.dn1.codes);
                    if (blocks > 0u)
                    {
                        unsigned elem = pair * n + col;
                        const bool has0 = valid_col && (pair < blocks);
                        uint2 w_cur = has0 ? grouped_verifier::ldGlobalCsU2(w_u2 + static_cast<std::size_t>(elem) * 4u + q4) : make_uint2(0u, 0u);
                        uint16_t sc_cur = (has0 && q4 == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                        for (unsigned b0 = 0u; b0 < blocks; b0 += k_step)
                        {
                            const unsigned b = b0 + pair;
                            const bool active_b = valid_col && (b < blocks);
                            uint2 w_nxt{};
                            uint16_t sc_nxt = 0u;
                            if (valid_col && (b + k_step < blocks))
                            {
                                const unsigned e_nxt = elem + step_n;
                                w_nxt = grouped_verifier::ldGlobalCsU2(w_u2 + static_cast<std::size_t>(e_nxt) * 4u + q4);
                                if (q4 == 0u)
                                    sc_nxt = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                            }
                            float my_term = 0.0f;
                            if (active_b)
                            {
                                const uint2 av = a_u2[b * 4u + q4];
                                int32_t d = __dp4a(static_cast<int32_t>(w_cur.y), static_cast<int32_t>(av.y),
                                                   __dp4a(static_cast<int32_t>(w_cur.x), static_cast<int32_t>(av.x), 0));
                                d += __shfl_xor_sync(0xffffffffu, d, 1);
                                d += __shfl_xor_sync(0xffffffffu, d, 2);
                                if (q4 == 0u)
                                {
                                    const float ws = __half2float(__ushort_as_half(sc_cur));
                                    my_term = device_native_quantised_contract::singleScaleBlock(d, ws, sh.dn1.scales[b]);
                                }
                            }
                            emit_term(acc, part, rem, b0, my_term);
                            elem += step_n;
                            w_cur = w_nxt;
                            sc_cur = sc_nxt;
                        }
                    }
                }
                else if constexpr (CB == 26u)
                {
                    const auto *w_u16 = reinterpret_cast<const uint16_t *>(w.payload);
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    const auto *a_u2 = reinterpret_cast<const uint2 *>(sh.dn1.codes);
                    auto expand_q2_0 = [](uint32_t byte) __attribute__((always_inline)) {
                        const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                        const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                        return static_cast<int32_t>(__byte_perm(0x020100ffu, 0u, sel));
                    };
                    if (blocks > 0u)
                    {
                        unsigned elem = pair * n + col;
                        const bool has0 = valid_col && (pair < blocks);
                        uint16_t w_cur = has0 ? grouped_verifier::ldGlobalCsU16(w_u16 + static_cast<std::size_t>(elem) * 4u + q4) : 0u;
                        uint16_t sc_cur = (has0 && q4 == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                        for (unsigned b0 = 0u; b0 < blocks; b0 += k_step)
                        {
                            const unsigned b = b0 + pair;
                            const bool active_b = valid_col && (b < blocks);
                            uint16_t w_nxt = 0u, sc_nxt = 0u;
                            if (valid_col && (b + k_step < blocks))
                            {
                                const unsigned e_nxt = elem + step_n;
                                w_nxt = grouped_verifier::ldGlobalCsU16(w_u16 + static_cast<std::size_t>(e_nxt) * 4u + q4);
                                if (q4 == 0u)
                                    sc_nxt = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                            }
                            float my_term = 0.0f;
                            if (active_b)
                            {
                                const uint2 av = a_u2[b * 4u + q4];
                                int32_t d = __dp4a(expand_q2_0(w_cur & 0xffu), static_cast<int32_t>(av.x), 0);
                                d = __dp4a(expand_q2_0((w_cur >> 8) & 0xffu), static_cast<int32_t>(av.y), d);
                                d += __shfl_xor_sync(0xffffffffu, d, 1);
                                d += __shfl_xor_sync(0xffffffffu, d, 2);
                                if (q4 == 0u)
                                {
                                    const float ws = __half2float(__ushort_as_half(sc_cur));
                                    my_term = device_native_quantised_contract::singleScaleBlock(d, ws, sh.dn1.scales[b]);
                                }
                            }
                            emit_term(acc, part, rem, b0, my_term);
                            elem += step_n;
                            w_cur = w_nxt;
                            sc_cur = sc_nxt;
                        }
                    }
                }
                else if constexpr (CB == 6u)
                {
                    const auto *a_i32 = reinterpret_cast<const int32_t *>(sh.dn1.codes);
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    if (blocks > 0u)
                    {
                        unsigned elem = pair * n + col;
                        const bool has0 = valid_col && (pair < blocks);
                        const uint32_t *p32_0 = reinterpret_cast<const uint32_t *>(w.payload + static_cast<std::size_t>(elem) * 20u);
                        uint32_t ql_cur = has0 ? grouped_verifier::ldGlobalCsU32(p32_0 + q4) : 0u;
                        uint32_t qh_cur = (has0 && q4 == 0u) ? grouped_verifier::ldGlobalCsU32(p32_0 + 4) : 0u;
                        uint16_t sc_cur = (has0 && q4 == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                        for (unsigned b0 = 0u; b0 < blocks; b0 += k_step)
                        {
                            const unsigned b = b0 + pair;
                            const bool active_b = valid_col && (b < blocks);
                            uint32_t ql_nxt = 0u, qh_nxt = 0u;
                            uint16_t sc_nxt = 0u;
                            if (valid_col && (b + k_step < blocks))
                            {
                                const unsigned e_nxt = elem + step_n;
                                const uint32_t *p32_n = reinterpret_cast<const uint32_t *>(w.payload + static_cast<std::size_t>(e_nxt) * 20u);
                                ql_nxt = grouped_verifier::ldGlobalCsU32(p32_n + q4);
                                if (q4 == 0u)
                                {
                                    qh_nxt = grouped_verifier::ldGlobalCsU32(p32_n + 4);
                                    sc_nxt = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                                }
                            }
                            const uint32_t qh = __shfl_sync(0xffffffffu, qh_cur, lane & ~3u);
                            float my_term = 0.0f;
                            if (active_b)
                            {
                                uint32_t l0 = __vsub4((ql_cur & 0x0F0F0F0Fu) |
                                              ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (q4 * 4u)) & 0xFu),
                                              0x10101010u);
                                uint32_t h0 = __vsub4(((ql_cur >> 4) & 0x0F0F0F0Fu) |
                                              ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (q4 * 4u + 16u)) & 0xFu),
                                              0x10101010u);
                                int32_t dl = __dp4a(static_cast<int32_t>(h0), a_i32[b * 8u + 4u + q4],
                                                    __dp4a(static_cast<int32_t>(l0), a_i32[b * 8u + q4], 0));
                                dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                                dl += __shfl_xor_sync(0xffffffffu, dl, 2);
                                if (q4 == 0u)
                                {
                                    const auto ws = grouped_verifier::decodeBlockScaleOnce<6>(sc_cur, 0u, 0u, uint16_t{0});
                                    my_term = grouped_verifier::evalReducedTermsPreDecoded<6>(dl, 0, sh.dn1.scales[b], ws, 0, 0, 0, 0);
                                }
                            }
                            emit_term(acc, part, rem, b0, my_term);
                            elem += step_n;
                            ql_cur = ql_nxt;
                            qh_cur = qh_nxt;
                            sc_cur = sc_nxt;
                        }
                    }
                }
                else if constexpr (CB == 7u)
                {
                    // Full 1-step-ahead pipelined Q5_K (CodedByteAligned/Coded), Q5_1 (PerBlock), and Q5_0 (PerBlock)!
                    const auto *a_i32 = reinterpret_cast<const int32_t *>(sh.dn1.codes);
                    uint32_t cached_sb_idx = ~0u;
                    uint32_t cached_sb_raw = 0u;
                    (void)cached_sb_idx;
                    (void)cached_sb_raw;

                    auto load_meta_pre = [&](unsigned b_idx, unsigned e_idx, uint32_t &p0, uint32_t &p1) __attribute__((always_inline)) {
                        if constexpr (kForm == NativeQuantisedMetadataReadForm::PerBlock)
                        {
                            p0 = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + e_idx);
                            if constexpr (CB == 7u)
                                p1 = (w.mins != nullptr) ? grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.mins) + e_idx) : 0u;
                        }
                        else if constexpr (kForm == NativeQuantisedMetadataReadForm::CodedByteAligned)
                        {
                            using ElemT = std::conditional_t<
                                ::llaminar2::native_quantised_superblock::superblockCodePlaneBits(CB) == 16u,
                                std::uint16_t, std::uint8_t>;
                            p0 = static_cast<const ElemT *>(w.scales)[e_idx];
                        }
                    };

                    if (blocks > 0u)
                    {
                        unsigned elem = pair * n + col;
                        const bool has0 = valid_col && (pair < blocks);
                        const uint32_t *p32_0 = reinterpret_cast<const uint32_t *>(w.payload + static_cast<std::size_t>(elem) * 20u);
                        uint32_t ql_cur = has0 ? grouped_verifier::ldGlobalCsU32(p32_0 + q4) : 0u;
                        uint32_t qh_cur = (has0 && q4 == 0u) ? grouped_verifier::ldGlobalCsU32(p32_0 + 4) : 0u;
                        uint32_t mp0_cur = 0u, mp1_cur = 0u;
                        if (has0 && q4 == 0u)
                            load_meta_pre(pair, elem, mp0_cur, mp1_cur);

#pragma unroll 1
                        for (unsigned b0 = 0u; b0 < blocks; b0 += k_step)
                        {
                            const unsigned b = b0 + pair;
                            const bool active_b = valid_col && (b < blocks);
                            uint32_t ql_nxt = 0u, qh_nxt = 0u, mp0_nxt = 0u, mp1_nxt = 0u;
                            if (valid_col && (b + k_step < blocks))
                            {
                                const unsigned e_nxt = elem + step_n;
                                const uint32_t *p32_n = reinterpret_cast<const uint32_t *>(w.payload + static_cast<std::size_t>(e_nxt) * 20u);
                                ql_nxt = grouped_verifier::ldGlobalCsU32(p32_n + q4);
                                if (q4 == 0u)
                                {
                                    qh_nxt = grouped_verifier::ldGlobalCsU32(p32_n + 4);
                                    load_meta_pre(b + k_step, e_nxt, mp0_nxt, mp1_nxt);
                                }
                            }
                            const uint32_t qh = __shfl_sync(0xffffffffu, qh_cur, lane & ~3u);
                            float my_term = 0.0f;
                            if (active_b)
                            {
                                uint32_t l0 = (ql_cur & 0x0F0F0F0Fu) |
                                              ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (q4 * 4u)) & 0xFu);
                                uint32_t h0 = ((ql_cur >> 4) & 0x0F0F0F0Fu) |
                                              ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (q4 * 4u + 16u)) & 0xFu);
                                if constexpr (CB == 6u)
                                {
                                    l0 = __vsub4(l0, 0x10101010u);
                                    h0 = __vsub4(h0, 0x10101010u);
                                }
                                int32_t dl = __dp4a(static_cast<int32_t>(h0), a_i32[b * 8u + 4u + q4],
                                                    __dp4a(static_cast<int32_t>(l0), a_i32[b * 8u + q4], 0));
                                dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                                dl += __shfl_xor_sync(0xffffffffu, dl, 2);
                                if (q4 == 0u)
                                {
                                    grouped_verifier::DecodedVerifierBlockScale ws{};
                                    if constexpr (kForm == NativeQuantisedMetadataReadForm::PerBlock)
                                    {
                                        ws = grouped_verifier::decodeBlockScaleOnce<CB>(
                                            static_cast<uint16_t>(mp0_cur), static_cast<uint16_t>(mp1_cur), 0u, uint16_t{0});
                                    }
                                    else if constexpr (kForm == NativeQuantisedMetadataReadForm::CodedByteAligned)
                                    {
                                        const auto mp_loc = metadataPlanes(w);
                                        const uint32_t sb_idx = static_cast<uint32_t>(blockMajorAddress(mp_loc, b, col, n).superblock);
                                        if (sb_idx != cached_sb_idx)
                                        {
                                            cached_sb_idx = sb_idx;
                                            cached_sb_raw = ::llaminar2::native_quantised_superblock::loadSuperblock<CB>(
                                                mp_loc.secondary, sb_idx);
                                        }
                                        const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<CB>(
                                            mp0_cur, cached_sb_raw);
                                        ws = grouped_verifier::decodeBlockScaleOnce<CB>(
                                            meta.primary, meta.secondary, meta.emin, uint16_t{0});
                                    }
                                    else
                                    {
                                        const auto mp_loc = metadataPlanes(w);
                                        const auto addr = blockMajorAddress(mp_loc, b, col, n);
                                        std::size_t sb64 = (cached_sb_idx == ~0u) ? ~std::size_t{0} : static_cast<std::size_t>(cached_sb_idx);
                                        const auto meta = grouped_verifier::loadVerifierBlockMetadataCached<CB, kForm>(
                                            mp_loc, addr, 0u, sb64, cached_sb_raw);
                                        cached_sb_idx = static_cast<uint32_t>(sb64);
                                        ws = grouped_verifier::decodeBlockScaleOnce<CB>(
                                            meta.primary, meta.secondary, meta.emin, uint16_t{0});
                                    }
                                    my_term = grouped_verifier::evalReducedTermsPreDecoded<CB>(
                                        dl, 0, sh.dn1.scales[b], ws,
                                        kNeedsSums ? static_cast<int32_t>(sh.dn1.s0[b]) : 0,
                                        kNeedsSums ? static_cast<int32_t>(sh.dn1.s1[b]) : 0,
                                        kNeedsSums ? static_cast<int32_t>(sh.dn1.s2[b]) : 0,
                                        kNeedsSums ? static_cast<int32_t>(sh.dn1.s3[b]) : 0);
                                }
                            }
                            emit_term(acc, part, rem, b0, my_term);
                            elem += step_n;
                            ql_cur = ql_nxt;
                            qh_cur = qh_nxt;
                            mp0_cur = mp0_nxt;
                            if constexpr (kForm == NativeQuantisedMetadataReadForm::PerBlock && CB == 7u)
                                mp1_cur = mp1_nxt;
                        }
                    }
                }
                else if constexpr (CB == 4u)
                {
                    const auto *a_i32 = reinterpret_cast<const int32_t *>(sh.dn1.codes);
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    if (blocks > 0u)
                    {
                        unsigned elem = pair * n + col;
                        const bool has0 = valid_col && (pair < blocks);
                        uint32_t wv_cur = has0
                            ? grouped_verifier::ldGlobalCsU32(reinterpret_cast<const uint32_t *>(w.payload + static_cast<std::size_t>(elem) * 16u) + q4) : 0u;
                        uint16_t sc_cur = (has0 && q4 == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                        for (unsigned b0 = 0u; b0 < blocks; b0 += k_step)
                        {
                            const unsigned b = b0 + pair;
                            const bool active_b = valid_col && (b < blocks);
                            uint32_t wv_nxt = 0u;
                            uint16_t sc_nxt = 0u;
                            if (valid_col && (b + k_step < blocks))
                            {
                                const unsigned e_nxt = elem + step_n;
                                wv_nxt = grouped_verifier::ldGlobalCsU32(reinterpret_cast<const uint32_t *>(w.payload + static_cast<std::size_t>(e_nxt) * 16u) + q4);
                                if (q4 == 0u)
                                    sc_nxt = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                            }
                            float my_term = 0.0f;
                            if (active_b)
                            {
                                uint32_t l0, h0;
                                nibble_lut_decode_word<4>(wv_cur, l0, h0);
                                int32_t dl = __dp4a(static_cast<int32_t>(h0), a_i32[b * 8u + 4u + q4],
                                                    __dp4a(static_cast<int32_t>(l0), a_i32[b * 8u + q4], 0));
                                dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                                dl += __shfl_xor_sync(0xffffffffu, dl, 2);
                                if (q4 == 0u)
                                {
                                    const auto ws = grouped_verifier::decodeBlockScaleOnce<4>(sc_cur, 0u, 0u, uint16_t{0});
                                    my_term = grouped_verifier::evalReducedTermsPreDecoded<4>(dl, 0, sh.dn1.scales[b], ws, 0, 0, 0, 0);
                                }
                            }
                            emit_term(acc, part, rem, b0, my_term);
                            elem += step_n;
                            wv_cur = wv_nxt;
                            sc_cur = sc_nxt;
                        }
                    }
                }
                else // CB == 8u (Q6_K, pipelined!)
                {
                    const auto *a_i32 = reinterpret_cast<const int32_t *>(sh.dn1.codes);
                    uint32_t cached_sb_idx = ~0u;
                    uint32_t cached_sb_raw = 0u;
                    (void)cached_sb_idx;
                    (void)cached_sb_raw;
                    if (blocks > 0u)
                    {
                        unsigned elem = pair * n + col;
                        const bool has0 = valid_col && (pair < blocks);
                        const uint32_t *p32_0 = reinterpret_cast<const uint32_t *>(w.payload + static_cast<std::size_t>(elem) * 24u);
                        uint32_t ql_cur = has0 ? grouped_verifier::ldGlobalCsU32(p32_0 + q4) : 0u;
                        uint32_t qhl_cur = (has0 && q4 == 0u) ? grouped_verifier::ldGlobalCsU32(p32_0 + 4) : 0u;
                        uint32_t qhh_cur = (has0 && q4 == 0u) ? grouped_verifier::ldGlobalCsU32(p32_0 + 5) : 0u;
#pragma unroll 1
                        for (unsigned b0 = 0u; b0 < blocks; b0 += k_step)
                        {
                            const unsigned b = b0 + pair;
                            const bool active_b = valid_col && (b < blocks);
                            uint32_t ql_nxt = 0u, qhl_nxt = 0u, qhh_nxt = 0u;
                            if (valid_col && (b + k_step < blocks))
                            {
                                const uint32_t *p32_n = reinterpret_cast<const uint32_t *>(w.payload + static_cast<std::size_t>(elem + step_n) * 24u);
                                ql_nxt = grouped_verifier::ldGlobalCsU32(p32_n + q4);
                                if (q4 == 0u)
                                {
                                    qhl_nxt = grouped_verifier::ldGlobalCsU32(p32_n + 4);
                                    qhh_nxt = grouped_verifier::ldGlobalCsU32(p32_n + 5);
                                }
                            }
                            const uint32_t qh_lo = __shfl_sync(0xffffffffu, qhl_cur, lane & ~3u);
                            const uint32_t qh_hi = __shfl_sync(0xffffffffu, qhh_cur, lane & ~3u);
                            float my_term = 0.0f;
                            if (active_b)
                            {
                                const unsigned sh8 = q4 * 8u;
                                const uint32_t l0 = q6k_decode_4_signed(ql_cur & 0x0F0F0F0Fu, (qh_lo >> sh8) & 0xFFu);
                                const uint32_t h0 = q6k_decode_4_signed((ql_cur >> 4) & 0x0F0F0F0Fu, (qh_hi >> sh8) & 0xFFu);
                                int32_t dl = __dp4a(static_cast<int32_t>(l0), a_i32[b * 8u + q4], 0);
                                int32_t dh = __dp4a(static_cast<int32_t>(h0), a_i32[b * 8u + 4u + q4], 0);
                                dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                                dl += __shfl_xor_sync(0xffffffffu, dl, 2);
                                dh += __shfl_xor_sync(0xffffffffu, dh, 1);
                                dh += __shfl_xor_sync(0xffffffffu, dh, 2);
                                if (q4 == 0u)
                                {
                                    const auto mp_loc = metadataPlanes(w);
                                    const auto addr = blockMajorAddress(mp_loc, b, col, n);
                                    std::size_t sb64 = (cached_sb_idx == ~0u) ? ~std::size_t{0} : static_cast<std::size_t>(cached_sb_idx);
                                    const auto meta = grouped_verifier::loadVerifierBlockMetadataCached<8, kForm>(
                                        mp_loc, addr, 0u, sb64, cached_sb_raw);
                                    cached_sb_idx = static_cast<uint32_t>(sb64);
                                    const auto ws = grouped_verifier::decodeBlockScaleOnce<8>(
                                        meta.primary, meta.secondary, meta.emin, uint16_t{0});
                                    my_term = grouped_verifier::evalReducedTermsPreDecoded<8>(
                                        dl, dh, sh.dn1.scales[b], ws, 0, 0, 0, 0);
                                }
                            }
                            emit_term(acc, part, rem, b0, my_term);
                            elem += step_n;
                            ql_cur = ql_nxt;
                            qhl_cur = qhl_nxt;
                            qhh_cur = qhh_nxt;
                        }
                    }
                }

                if (pair == 0u && q4 == 0u && valid_col)
                {
                    if ((blocks + bps_eff - 1u) / bps_eff < kb)
                        acc = __fadd_rn(acc, 0.0f);
                    dst_row_out[col] = (rw_ptr != nullptr) ? __fmul_rn(__ldg(rw_ptr), acc) : acc;
                }
                __syncthreads();
            });
        }

        /** @brief M=1 256-col general `PartitionedBps` + fused `Preweighted` Down fallback for remaining codebooks. */
        template <PrefillHCFFNCodebookShard Shard>
        __device__ __forceinline__ float m1MappedDirectDown256Fallback(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base256,
            const float *__restrict__ g_f32,
            const float *__restrict__ u_f32,
            unsigned row_base,
            int inter_dim,
            unsigned kb,
            unsigned bps,
            gm1::VerifierHCFFNM1Shared &sh)
        {
            constexpr bool kAllowSums = gv::shardNeedsActSums<Shard>();
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned bps_eff = max(1u, bps);
            const unsigned r_off = row_base * static_cast<unsigned>(inter_dim);

#pragma unroll 1
            for (unsigned b = warp; b < blocks; b += 8u)
            {
                const float g = __ldg(g_f32 + r_off + b * 32u + lane);
                const float u = __ldg(u_f32 + r_off + b * 32u + lane);
                const float y = (g / (1.0f + expf(-g))) * u;
                int8_t *dst_c = sh.dn1.codes + b * 32u;
                grouped_verifier::verifierQuantizeBlock32(y, dst_c, &sh.dn1.scales[b], lane);
                if constexpr (kAllowSums)
                {
                    __syncwarp();
                    if (lane == 0u)
                    {
                        const int4 *a4 = reinterpret_cast<const int4 *>(dst_c);
                        const int4 lo = a4[0], hi = a4[1];
                        sh.dn1.s0[b] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                        sh.dn1.s1[b] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                        sh.dn1.s2[b] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                        sh.dn1.s3[b] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                    }
                }
            }
            __syncthreads();

            const unsigned col = col_base256 + tid;
            float acc = 0.0f;
            if (col < n)
            {
                float part = 0.0f;
                unsigned rem = bps_eff;
#pragma unroll 1
                for (unsigned b = 0u; b < blocks; ++b)
                {
                    int32_t ww[8];
                    grouped_verifier::DecodedVerifierBlockScale ws;
                    const uint8_t mode = gv::dispatchDecodeSingleCol<Shard, true>(w, b, col, ww, ws);
                    const int4 *a4 = reinterpret_cast<const int4 *>(sh.dn1.codes + b * 32u);
                    const int32_t dl = __dp4a(ww[3], a4[0].w, __dp4a(ww[2], a4[0].z, __dp4a(ww[1], a4[0].y, __dp4a(ww[0], a4[0].x, 0))));
                    const int32_t dh = __dp4a(ww[7], a4[1].w, __dp4a(ww[6], a4[1].z, __dp4a(ww[5], a4[1].y, __dp4a(ww[4], a4[1].x, 0))));
                    const float term = grouped_verifier::evalReducedTermsByMode<kAllowSums>(
                        mode, dl, dh, sh.dn1.scales[b], ws,
                        (kAllowSums && mode >= 2u) ? static_cast<int32_t>(sh.dn1.s0[b]) : 0,
                        (kAllowSums && mode >= 2u) ? static_cast<int32_t>(sh.dn1.s1[b]) : 0,
                        (kAllowSums && mode >= 2u) ? static_cast<int32_t>(sh.dn1.s2[b]) : 0,
                        (kAllowSums && mode >= 2u) ? static_cast<int32_t>(sh.dn1.s3[b]) : 0);
                    part = __fadd_rn(part, term);
                    if (--rem == 0u || b + 1u == blocks)
                    {
                        acc = __fadd_rn(acc, part);
                        part = 0.0f;
                        rem = bps_eff;
                    }
                }
                if ((blocks + bps_eff - 1u) / bps_eff < kb)
                    acc = __fadd_rn(acc, 0.0f);
            }
            __syncthreads();
            return acc;
        }
        /** @brief Dispatch shard-specialized `m1MappedDirectDown<CB, PrimaryOnly>` for one tile. */
        template <PrefillHCFFNCodebookShard Shard>
        __device__ __forceinline__ void m1DispatchMappedDirectDown(
            const DeviceNativeQuantisedMatrixDesc &w_dn,
            unsigned col_b,
            const float *__restrict__ g_v,
            const float *__restrict__ u_v,
            unsigned ae,
            int routed_intermediate,
            unsigned kb_dn,
            unsigned bps_dn,
            const float *__restrict__ rw_ptr,
            gm1::VerifierHCFFNM1Shared &sh,
            float *__restrict__ dst_row_out,
            bool use_32)
        {
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                          Shard == PrefillHCFFNCodebookShard::ShardQ45b)
            {
                if (w_dn.codebook_id == 19u)
                    m1MappedDirectDown<19, true>(w_dn, col_b, g_v, u_v, ae, routed_intermediate, kb_dn, bps_dn, rw_ptr, sh, dst_row_out, use_32);
                else
                    m1MappedDirectDown<7, false>(w_dn, col_b, g_v, u_v, ae, routed_intermediate, kb_dn, bps_dn, rw_ptr, sh, dst_row_out, use_32);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
            {
                if (w_dn.codebook_id == 19u)
                    m1MappedDirectDown<19, true>(w_dn, col_b, g_v, u_v, ae, routed_intermediate, kb_dn, bps_dn, rw_ptr, sh, dst_row_out, use_32);
                else
                    m1MappedDirectDown<8, false>(w_dn, col_b, g_v, u_v, ae, routed_intermediate, kb_dn, bps_dn, rw_ptr, sh, dst_row_out, use_32);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQb)
            {
                if (w_dn.codebook_id == 4u)
                    m1MappedDirectDown<4, true>(w_dn, col_b, g_v, u_v, ae, routed_intermediate, kb_dn, bps_dn, rw_ptr, sh, dst_row_out, use_32);
                else
                    m1MappedDirectDown<6, true>(w_dn, col_b, g_v, u_v, ae, routed_intermediate, kb_dn, bps_dn, rw_ptr, sh, dst_row_out, use_32);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQc)
            {
                if (w_dn.codebook_id == 26u)
                    m1MappedDirectDown<26, true>(w_dn, col_b, g_v, u_v, ae, routed_intermediate, kb_dn, bps_dn, rw_ptr, sh, dst_row_out, use_32);
                else
                    m1MappedDirectDown<4, true>(w_dn, col_b, g_v, u_v, ae, routed_intermediate, kb_dn, bps_dn, rw_ptr, sh, dst_row_out, use_32);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if (w_dn.codebook_id == 26u)
                    m1MappedDirectDown<26, true>(w_dn, col_b, g_v, u_v, ae, routed_intermediate, kb_dn, bps_dn, rw_ptr, sh, dst_row_out, use_32);
                else if (w_dn.codebook_id == 4u)
                    m1MappedDirectDown<4, true>(w_dn, col_b, g_v, u_v, ae, routed_intermediate, kb_dn, bps_dn, rw_ptr, sh, dst_row_out, use_32);
                else
                    m1MappedDirectDown<6, true>(w_dn, col_b, g_v, u_v, ae, routed_intermediate, kb_dn, bps_dn, rw_ptr, sh, dst_row_out, use_32);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
            {
                m1MappedDirectDown<26, true>(w_dn, col_b, g_v, u_v, ae, routed_intermediate, kb_dn, bps_dn, rw_ptr, sh, dst_row_out, use_32);
            }
        }

        /** @brief Device-scope spin-wait helper on a grid-shared uint32 flag/counter (`>= target`). */
        __device__ __forceinline__ void waitDeviceCountAtLeast(
            const std::uint32_t *ptr, std::uint32_t target) noexcept
        {
            if (threadIdx.x == 0u)
            {
                ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_device> ref(
                    *const_cast<std::uint32_t *>(ptr));
#pragma unroll 1
                while (ref.load(::cuda::memory_order_acquire) < target)
                    __nanosleep(256u);
            }
            __syncthreads();
        }

        /** @brief Fast 8-warp M=1 Softmax + Top-K + local compaction (`num_experts <= 512 && top_k <= 16`). */
        __device__ __forceinline__ void runM1FastTopK512(
            const MappedGroupedVerifierHCFFNInvocation &inv,
            const float *__restrict__ router_logits,
            const std::uint8_t *__restrict__ local_mask,
            std::int32_t *__restrict__ active_experts,
            std::int32_t *__restrict__ counters,
            std::int32_t *__restrict__ packed_src,
            gm1::VerifierHCFFNM1Shared &sh)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const int e0 = static_cast<int>(tid);
            const int e1 = e0 + 256;
            float v0 = (e0 < inv.num_experts) ? router_logits[e0] : -INFINITY;
            float v1 = (e1 < inv.num_experts) ? router_logits[e1] : -INFINITY;
            float rmax = fmaxf(v0, v1);
#pragma unroll
            for (int m = 16; m > 0; m >>= 1)
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
            if (lane == 0u) sh.router.warp_max[warp] = rmax;
            __syncthreads();
            float max_val = sh.router.warp_max[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
            __syncthreads();
            v0 = (e0 < inv.num_experts) ? expf(v0 - max_val) : 0.0f;
            v1 = (e1 < inv.num_experts) ? expf(v1 - max_val) : 0.0f;
            float rsum = v0 + v1;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1)
                rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
            if (lane == 0u) sh.router.warp_max[warp] = rsum;
            __syncthreads();
            float gs = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
            const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
            float p0 = (e0 < inv.num_experts) ? (v0 * inv_sum) : -2.0f;
            float p1 = (e1 < inv.num_experts) ? (v1 * inv_sum) : -2.0f;
            __syncthreads();

            const int tk = inv.top_k;
#pragma unroll 1
            for (int k = 0; k < tk; ++k)
            {
                float bv = p0;
                int32_t bi = e0;
                if (p1 > bv || (p1 == bv && e1 < bi)) { bv = p1; bi = e1; }
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0u)
                {
                    const unsigned dst = warp * static_cast<unsigned>(tk) + static_cast<unsigned>(k);
                    sh.router.cand_val[dst] = bv;
                    sh.router.cand_idx[dst] = bi;
                }
                if (e0 == bi) p0 = -2.0f;
                if (e1 == bi) p1 = -2.0f;
            }
            __syncthreads();

            if (warp == 0u)
            {
                const int n_cand = 8 * tk;
                float cv[4];
                int32_t ci[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int idx = static_cast<int>(lane) + i * 32;
                    cv[i] = (idx < n_cand) ? sh.router.cand_val[idx] : -2.0f;
                    ci[i] = (idx < n_cand) ? sh.router.cand_idx[idx] : inv.num_experts;
                }
#pragma unroll 1
                for (int k = 0; k < tk; ++k)
                {
                    float bv = cv[0];
                    int32_t bi = ci[0];
#pragma unroll
                    for (int i = 1; i < 4; ++i)
                    {
                        if (cv[i] > bv || (cv[i] == bv && ci[i] < bi)) { bv = cv[i]; bi = ci[i]; }
                    }
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                    {
                        const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0u) { sh.router.top_val[k] = bv; sh.router.top_idx[k] = bi; }
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        if (ci[i] == bi) cv[i] = -2.0f;
                }
            }
            __syncthreads();

            if (static_cast<int>(tid) < tk)
            {
                const int32_t eid = sh.router.top_idx[tid];
                float wv = sh.router.top_val[tid];
                if (inv.norm_topk_prob)
                {
                    float ts = 0.0f;
                    for (int k = 0; k < tk; ++k) ts += sh.router.top_val[k];
                    if (ts > 0.0f) wv /= ts;
                }
                inv.routing_indices_out[tid] = static_cast<float>(eid);
                inv.routing_weights_out[tid] = wv;
                sh.router.cand_idx[tid] = (local_mask == nullptr || __ldg(local_mask + eid) != 0u) ? 1 : 0;
            }
            __syncthreads();
            if (tid == 0u)
            {
                int n_active = 0;
                for (int slot = 0; slot < tk; ++slot)
                {
                    if (sh.router.cand_idx[slot] != 0)
                    {
                        active_experts[n_active] = sh.router.top_idx[slot];
                        packed_src[n_active] = slot;
                        ++n_active;
                    }
                }
                counters[0] = n_active;
            }
            __syncthreads();
        }
    } // namespace m1_mapped_detail

    /**
     * @brief Dedicated <=80-reg (3 CTAs/SM = 240 CTAs) M=1 persistent cooperative CUDA TieredOverlay
     *        Continuation Region-1 HC+MoE FFN megakernel (strict 0-ULP!).
     */
    template <PrefillHCFFNCodebookShard Shard>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    __global__ __launch_bounds__(256, 3)
#else
    __global__ __launch_bounds__(256, 2)
#endif
    void cudaMappedGroupedVerifierHCFFNM1Kernel(
        const __grid_constant__ MappedGroupedVerifierHCFFNInvocation inv)
    {
        const int live_rows = inv.live_rows ? *inv.live_rows : 1;
        if (live_rows < 0 || live_rows > 1)
            return;

        __shared__ m1_mapped_detail::gm1::VerifierHCFFNM1Shared sh;
        __shared__ detail::MappedBankCache mapped_bank_sh;
        static_assert(sizeof(sh.hc_norm) == 11264u, "sh.hc_norm overlay must hold protocol SMEM structs");

        auto grid = cooperative_groups::this_grid();

        if (threadIdx.x == 0u)
        {
            const DeviceMoEPlacementBank *b = detail::resolveMappedPlacementBank(inv.runtime_layer);
            mapped_bank_sh.bank = b;
            mapped_bank_sh.rt_exp = b ? b->experts : nullptr;
            mapped_bank_sh.local_mask = b ? b->local_compute_mask : inv.direct_local_mask;
        }
        __syncthreads();

        // Empty-bucket protocol path: keep remote followers and peer sparse lanes deadlock-free.
        if (live_rows == 0)
        {
            detail::invokePublishRuntimeLedger(&sh.hc_norm, inv, mapped_bank_sh, 0);
            if (inv.dispatch_lane_count > 0u && inv.dispatch_lanes != nullptr)
            {
                if (inv.dispatch_has_begin_original)
                {
                    protocol::phaseMappedDispatchBeginOriginal(
                        inv.dispatch_lanes, inv.dispatch_lane_count, &sh.hc_norm);
                    grid.sync();
                }
                protocol::phaseMappedDispatchAcquireStage0(
                    inv.dispatch_lanes, inv.dispatch_lane_count, &sh.hc_norm);
                protocol::phaseMappedDispatchMetadata(
                    inv.dispatch_lanes, inv.dispatch_lane_count, &sh.hc_norm);
                grid.sync();
                if (detail::gv::readCtaIdFresh() == 0)
                    protocol::phaseMappedDispatchReleaseTimelines(inv.dispatch_lanes, inv.dispatch_lane_count);
            }
            if (inv.ticket_publish != nullptr && detail::gv::readCtaIdFresh() == 0)
            {
                protocol::phaseMappedTicketPublishSingleCta(inv.ticket_publish, 0);
            }
            if (inv.has_node_local_publish)
            {
                auto *nl_state = reinterpret_cast<protocol::NodeLocalPublishSharedState *>(
                    static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[18]);
                if (detail::gv::readCtaIdFresh() == 0)
                    protocol::phaseMappedNodeLocalBegin(&inv.node_local_publish, nl_state);
                grid.sync();
                if (detail::gv::readCtaIdFresh() == 0)
                    protocol::phaseMappedNodeLocalFinish(&inv.node_local_publish, nl_state);
            }
            return;
        }

        // ---------------------------------------------------------------------
        // Phase 1a: 4-CTA HC Write + RMSNorm + Q8 || Peer NodeLocalBegin (Sync #1)
        // ---------------------------------------------------------------------
        {
            const unsigned tid = threadIdx.x;
            const int cta_id = detail::gv::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            if (cta_id == 0 && tid < 8u)
            {
                reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[tid] = 0;
                if (tid <= static_cast<unsigned>(inv.num_experts))
                    reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[12])[tid] = 0u;
            }
            const unsigned lr_blks = static_cast<unsigned>(inv.low_rank >> 5);
            if (cta_id == 0 && lr_blks <= static_cast<unsigned>(inv.num_experts))
            {
                auto *hd_done = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
                for (unsigned bi = tid; bi < lr_blks; bi += 256u)
                    hd_done[bi] = 0u;
            }
            if (inv.has_node_local_publish && num_ctas > 4 && cta_id == num_ctas - 1)
            {
                auto *nl_state = reinterpret_cast<protocol::NodeLocalPublishSharedState *>(
                    sb + inv.scratch_off[18]);
                protocol::phaseMappedNodeLocalBegin(&inv.node_local_publish, nl_state);
            }

            m1_mapped_detail::gm1::m1HCWriteNormQ8(
                sh, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.hc_norm_gain, inv.hc_normalized_out,
                reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]),
                reinterpret_cast<float *>(sb + inv.scratch_off[1]),
                cta_id, num_ctas);
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 1b: Fused HCDown + atomic Reduce/SiLU/TwoTerm || HC Injection (Sync #2)
        // ---------------------------------------------------------------------
        {
            const int cta_id = detail::gv::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const auto *norm_codes  = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[0]);
            const auto *norm_scales = reinterpret_cast<const float *>(sb + inv.scratch_off[1]);
            auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
            auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
            auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
            auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);

            const bool has_float_inj = (inv.hc_injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::FP32 ||
                 inv.hc_injection.encoding == WeightEncoding::FP16 ||
                 inv.hc_injection.encoding == WeightEncoding::BF16);
            const bool has_quant_inj = (inv.hc_injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
            const unsigned aw_inj_tasks = has_float_inj ? 4u : (has_quant_inj ? 1u : 0u);
            const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots1 = (static_cast<unsigned>(inv.top_k) * static_cast<unsigned>(inv.hidden)) / static_cast<unsigned>(inv.low_rank);
            const int hd_ctas = num_ctas - static_cast<int>(aw_inj_tasks);

            const bool hc_dn_iq4 =
                (Shard == PrefillHCFFNCodebookShard::ShardIQd) && (inv.hc_down.weights.codebook_id == 4u);
            const bool fuse_hc_down_reduce =
                ((inv.hc_down.weights.codebook_id == 19u) || hc_dn_iq4) &&
                ((inv.low_rank & 31) == 0) &&
                (static_cast<unsigned>(inv.low_rank >> 5) <= static_cast<unsigned>(inv.num_experts)) &&
                (static_cast<unsigned>(inv.hc_down.k_partitions) <= hd_slots0 + hd_slots1) &&
                (hd_ctas > 0);
            auto *hd_done = fuse_hc_down_reduce
                ? reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]) : nullptr;

            const bool use_super_hc_down =
                fuse_hc_down_reduce &&
                (inv.hc_down.weights.codebook_id == 19u) &&
                (inv.hc_down.blocks_per_partition > 0) &&
                (inv.hc_down.blocks_per_partition <= 24) &&
                ((inv.low_rank & 15) == 0) &&
                (hd_ctas >= ((inv.low_rank >> 4) * inv.hc_down.k_partitions + 1) / 2);

            if (cta_id < hd_ctas)
            {
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if (inv.hc_down.weights.codebook_id == 4u)
                    {
                        m1_mapped_detail::gm1::m1HCDownIQ4NLPipelined(
                            inv.hc_down, norm_codes, norm_scales,
                            hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                            cta_id, hd_ctas,
                            hd_done, inv.hc_activated_down_out,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc);
                    }
                    else if (use_super_hc_down)
                    {
                        m1_mapped_detail::m1MappedHCDownQ8Super(
                            inv.hc_down, norm_codes, norm_scales,
                            hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                            cta_id, hd_ctas,
                            hd_done, inv.hc_activated_down_out,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc, sh);
                    }
                    else
                    {
                        m1_mapped_detail::gm1::m1HCDownQ8Pipelined(
                            inv.hc_down, norm_codes, norm_scales,
                            hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                            cta_id, hd_ctas,
                            hd_done, inv.hc_activated_down_out,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc);
                    }
                }
                else if (use_super_hc_down)
                {
                    m1_mapped_detail::m1MappedHCDownQ8Super(
                        inv.hc_down, norm_codes, norm_scales,
                        hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                        cta_id, hd_ctas,
                        hd_done, inv.hc_activated_down_out,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc, sh);
                }
                else
                {
                    m1_mapped_detail::gm1::m1HCDownQ8Pipelined(
                        inv.hc_down, norm_codes, norm_scales,
                        hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                        cta_id, hd_ctas,
                        hd_done, inv.hc_activated_down_out,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc);
                }
            }
            else
            {
                const unsigned task = static_cast<unsigned>(cta_id - hd_ctas);
                if (has_float_inj)
                {
                    if (inv.hc_injection.encoding == WeightEncoding::FP16)
                    {
                        m1_mapped_detail::m1MappedFloatingInjFP16(
                            inv.hc_normalized_out, inv.hc_injection.floating_weights,
                            inv.hc_injection_out, inv.hidden * 4, sh, static_cast<int>(task));
                    }
                    else
                    {
                        m1_mapped_detail::gm1::m1FloatingInjCol(
                            inv.hc_normalized_out, inv.hc_injection.floating_weights,
                            static_cast<std::uint8_t>(inv.hc_injection.encoding),
                            inv.hc_injection_out, inv.hidden * 4, sh, static_cast<int>(task));
                    }
                }
                else if (has_quant_inj)
                {
                    if (inv.hc_injection_quant.weights.n <= 4)
                    {
                        m1_mapped_detail::gm1::m1QuantInjQ8Fast(inv.hc_injection_quant, norm_codes, norm_scales, sh);
                    }
                    else
                    {
                        m1_mapped_detail::gm1::m1Tile16Q8Coalesced(
                            inv.hc_injection_quant.weights,
                            static_cast<unsigned>(inv.hc_injection_quant.k_partitions),
                            static_cast<unsigned>(inv.hc_injection_quant.blocks_per_partition),
                            0u, norm_codes, norm_scales, sh, inv.hc_injection_quant.output, 0u);
                    }
                }
            }
            grid.sync();

            if (!fuse_hc_down_reduce)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    1, inv.low_rank, static_cast<unsigned>(inv.hc_down.k_partitions),
                    hd_slots0, inv.hc_read_logits_out, hd_slots1, inv.route_partials,
                    inv.hc_down.output, inv.hc_activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
                grid.sync();
            }
        }

        // ---------------------------------------------------------------------
        // Phase 1c: 1-Sync Fused 80-CTA HC Up + HC Read + Q8 (Sync #3)
        // ---------------------------------------------------------------------
        {
            const int cta_id = detail::gv::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const auto *down_p_codes = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[2]);
            const auto *down_p_sc    = reinterpret_cast<const float *>(sb + inv.scratch_off[3]);
            const auto *down_r_codes = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[4]);
            const auto *down_r_sc    = reinterpret_cast<const float *>(sb + inv.scratch_off[5]);
            auto *ffn_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
            auto *ffn_scales = reinterpret_cast<float *>(sb + inv.scratch_off[7]);

            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if (inv.hc_up_weights.codebook_id == 4u)
                {
                    m1_mapped_detail::gm1::m1HCUpReadIQ4NLFused80(
                        inv.hc_up_weights, inv.hidden, inv.hc_normalized_out,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_read_logits_out, inv.hc_mixed_out,
                        ffn_codes, ffn_scales, sh, cta_id, num_ctas);
                }
                else
                {
                    m1_mapped_detail::gm1::m1HCUpReadQ8Fused80(
                        inv.hc_up_weights, inv.hidden, inv.hc_normalized_out,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_read_logits_out, inv.hc_mixed_out,
                        ffn_codes, ffn_scales, sh, cta_id, num_ctas);
                }
            }
            else
            {
                m1_mapped_detail::gm1::m1HCUpReadQ8Fused80(
                    inv.hc_up_weights, inv.hidden, inv.hc_normalized_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_read_logits_out, inv.hc_mixed_out,
                    ffn_codes, ffn_scales, sh, cta_id, num_ctas);
            }
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Shared helper lambdas for Phase 2 + Phase 3 (zero code duplication across fast/legacy paths)
        // ---------------------------------------------------------------------
        auto run_shared_down_task = [&](int sh_task) __attribute__((always_inline)) {
            constexpr bool kAllowShQ6Down128 =
                (Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQb);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const float *sh_g = reinterpret_cast<const float *>(sb + inv.scratch_off[0]);
            const float *sh_u = sh_g + static_cast<unsigned>(inv.shared_intermediate);
            if (inv.shared_down.weights.codebook_id == 19u)
            {
                m1_mapped_detail::gm1::m1SharedQ8Down64FromF32(
                    inv.shared_down.weights, static_cast<unsigned>(sh_task) << 6,
                    sh_g, sh_u, inv.shared_output, sh);
            }
            else if constexpr (kAllowShQ6Down128)
            {
                if ((inv.shared_down.weights.codebook_id == 8u) && ((inv.hidden & 127) == 0))
                {
                    m1_mapped_detail::gm1::m1DirectDownCoalesced128<8, false>(
                        inv.shared_down.weights, static_cast<unsigned>(sh_task) << 7,
                        sh_g, sh_u, 0u, inv.shared_intermediate, sh, inv.shared_output, false);
                }
                else
                {
                    m1_mapped_detail::gm1::m1DispatchDirectDown<Shard, true>(
                        inv.shared_down.weights, static_cast<unsigned>(sh_task * 256),
                        sh_g, sh_u, 0u, inv.shared_intermediate, sh, inv.shared_output);
                }
            }
            else
            {
                m1_mapped_detail::gm1::m1DispatchDirectDown<Shard, true>(
                    inv.shared_down.weights, static_cast<unsigned>(sh_task * 256),
                    sh_g, sh_u, 0u, inv.shared_intermediate, sh, inv.shared_output);
            }
        };

        auto stage_p3a_luts = [&]() __attribute__((always_inline)) {
            const unsigned tid = threadIdx.x;
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
            {
                if ((inv.routed_gate_up_codebook_mask & (1ULL << 15)) != 0u)
                    grouped_verifier::stageVerifierIq2XxsLutNoSync(sh.dp16.iq2_xxs_lut, tid);
                if ((inv.routed_gate_up_codebook_mask & (1ULL << 14)) != 0u)
                    grouped_verifier::stageVerifierIq2XsLutNoSync(sh.dp16.iq2_xs_lut, tid);
                if ((inv.routed_gate_up_codebook_mask & (1ULL << 13)) != 0u)
                    grouped_verifier::stageVerifierIq2SLutNoSync(sh.dp16.iq2_s_lut, tid);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if ((inv.routed_gate_up_codebook_mask & (1ULL << 13)) != 0u)
                    grouped_verifier::stageVerifierIq2SLutNoSync(sh.dp16.iq2_s_lut, tid);
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if ((inv.routed_gate_up_codebook_mask & (1ULL << 12)) != 0u)
                        sh.dp16.iq2_xxs_lut[tid] = __ldg(::llaminar2::cuda_native_quantised::d_iq3xxs_grid + tid);
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
            {
                sh.dp16.iq2_xxs_lut[tid] = __ldg(::llaminar2::cuda_native_quantised::d_iq3xxs_grid + tid);
            }
        };

        auto run_p3a_routed_task = [&](int task, int per_exp, int rt_tiles16) __attribute__((always_inline)) {
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const int ae = task / per_exp;
            const int rem = task - ae * per_exp;
            const bool is_up = (rem >= rt_tiles16);
            const unsigned t16 = static_cast<unsigned>(is_up ? (rem - rt_tiles16) : rem);
            const int32_t eid = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13])[ae];
            const auto *rt_exp = mapped_bank_sh.rt_exp;
            const DeviceNativeQuantisedMatrixDesc &w_cur = is_up
                ? (rt_exp ? rt_exp[eid].up : inv.direct_up_descs[eid])
                : (rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid]);
            const std::size_t rt_half_off = is_up
                ? (static_cast<std::size_t>(inv.top_k) * static_cast<std::size_t>(inv.routed_intermediate))
                : 0u;
            float *dst_f32 = reinterpret_cast<float *>(sb + inv.scratch_off[17]) + rt_half_off;
            const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
            const unsigned bps_rt = (static_cast<unsigned>(inv.hidden >> 5) + kb_rt - 1u) / kb_rt;
            m1_mapped_detail::gm1::m1DispatchTile16<Shard, true>(
                w_cur, kb_rt, bps_rt, t16 << 4,
                reinterpret_cast<const int8_t *>(sb + inv.scratch_off[6]),
                reinterpret_cast<const float *>(sb + inv.scratch_off[7]),
                sh, dst_f32, static_cast<unsigned>(ae));
        };

        auto compute_use_fast_down = [&]() __attribute__((always_inline)) -> bool {
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                          Shard == PrefillHCFFNCodebookShard::ShardQ45b)
            {
                return (inv.routed_down_codebook_mask != 0u) &&
                       ((inv.routed_down_codebook_mask & ~((1ULL << 7) | (1ULL << 19))) == 0u);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
            {
                return (inv.routed_down_codebook_mask != 0u) &&
                       ((inv.routed_down_codebook_mask & ~((1ULL << 8) | (1ULL << 19))) == 0u);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQb)
            {
                return (inv.routed_down_codebook_mask != 0u) &&
                       ((inv.routed_down_codebook_mask & ~((1ULL << 4) | (1ULL << 6))) == 0u);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQc)
            {
                return (inv.routed_down_codebook_mask != 0u) &&
                       ((inv.routed_down_codebook_mask & ~((1ULL << 26) | (1ULL << 4))) == 0u);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                return (inv.routed_down_codebook_mask != 0u) &&
                       ((inv.routed_down_codebook_mask & ~((1ULL << 26) | (1ULL << 4) | (1ULL << 6))) == 0u);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
            {
                return (inv.routed_down_codebook_mask == (1ULL << 26));
            }
            else
            {
                return false;
            }
        };

        auto run_p3b_down_task = [&](unsigned task, unsigned mode, unsigned d_tiles) __attribute__((always_inline)) {
            // mode: 0=Tile32, 1=Tile64, 2=Fallback256
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const bool do_preweight = (inv.route_publication == MappedRoutePublicationMode::Preweighted);
            const unsigned kb_dn = static_cast<unsigned>(inv.routed_down_k_partitions);
            const unsigned blocks_dn = static_cast<unsigned>(inv.routed_intermediate >> 5);
            const unsigned bps_dn = (blocks_dn + kb_dn - 1u) / kb_dn;
            const unsigned ae = task / d_tiles;
            const unsigned tile_in_exp = task - ae * d_tiles;
            const unsigned col_b = (mode == 0u) ? (tile_in_exp << 5)
                                 : ((mode == 1u) ? (tile_in_exp << 6) : (tile_in_exp << 8));
            const int32_t eid = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13])[ae];
            const auto *rt_exp = mapped_bank_sh.rt_exp;
            const DeviceNativeQuantisedMatrixDesc &w_dn = rt_exp ? rt_exp[eid].down : inv.direct_down_descs[eid];
            const std::size_t rt_half_floats =
                static_cast<std::size_t>(inv.top_k) * static_cast<std::size_t>(inv.routed_intermediate);
            const float *g_v = reinterpret_cast<const float *>(sb + inv.scratch_off[17]);
            const float *u_v = g_v + rt_half_floats;
            if (mode <= 1)
            {
                const int32_t slot = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[8 + ae];
                float *dst_row_out = inv.route_partials + static_cast<std::size_t>(slot) * inv.hidden;
                const float *rw_ptr = do_preweight ? (inv.routing_weights_out + slot) : nullptr;
                m1_mapped_detail::m1DispatchMappedDirectDown<Shard>(
                    w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                    kb_dn, bps_dn, rw_ptr, sh, dst_row_out, mode == 0);
            }
            else
            {
                const float acc = m1_mapped_detail::m1MappedDirectDown256Fallback<Shard>(
                    w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                    kb_dn, bps_dn, sh);
                const unsigned col = col_b + threadIdx.x;
                if (col < static_cast<unsigned>(w_dn.n))
                {
                    const int32_t slot = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[8 + ae];
                    float *dst_row_out = inv.route_partials + static_cast<std::size_t>(slot) * inv.hidden;
                    dst_row_out[col] = do_preweight ? __fmul_rn(__ldg(inv.routing_weights_out + slot), acc) : acc;
                }
            }
        };

        // ---------------------------------------------------------------------
        // Phase 2 + Phase 3: Zero-grid.sync() Decoupled Router->TopK->SingleCTA SuperDispatch
        //                    overlapped with SharedGU->SharedDown + Routed Gate/Up/Down!
        // ---------------------------------------------------------------------
        {
            const int cta_id = detail::gv::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const bool has_shared = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
            const int sh_gu_tasks = has_shared ? ((inv.shared_intermediate >> 4) * 2) : 0;
            const bool has_disp = (inv.dispatch_lane_count > 0u && inv.dispatch_lanes != nullptr);
            const bool can_overlap_disp = has_disp && protocol::canOverlapMappedDispatchMetaAndHidden(
                inv.dispatch_lanes, inv.dispatch_lane_count, 1,
                inv.dispatch_has_begin_original, inv.dispatch_uses_shared_physical_hidden);
            const int kRtrCtas = (num_ctas >= 208) ? 128 : 64;
            constexpr int kZeroCtas = 20;
            const bool use_fast_decoupled =
                (can_overlap_disp || !has_disp) &&
                (inv.num_experts >= 4) && (inv.num_experts <= 512) &&
                (inv.top_k <= 16) &&
                (inv.dispatch_lane_count <= 8u) &&
                (num_ctas >= kRtrCtas + sh_gu_tasks + 1 + kZeroCtas + 16);

            constexpr bool kAllowShQ6Down128 =
                (Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQb);
            const bool fast_sh_q8_dn = has_shared && (inv.shared_down.weights.codebook_id == 19u);
            const bool fast_sh_q6_dn = kAllowShQ6Down128 && has_shared &&
                (inv.shared_down.weights.codebook_id == 8u) && ((inv.hidden & 127) == 0);
            const int sh_dn_tasks = has_shared
                ? (fast_sh_q8_dn
                    ? static_cast<int>((static_cast<unsigned>(inv.hidden) + 63u) >> 6)
                    : (fast_sh_q6_dn
                        ? static_cast<int>((static_cast<unsigned>(inv.hidden) + 127u) >> 7)
                        : static_cast<int>((static_cast<unsigned>(inv.hidden) + 255u) >> 8)))
                : 0;

            if (use_fast_decoupled)
            {
                const auto *ffn_codes  = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[6]);
                const auto *ffn_scales = reinterpret_cast<const float *>(sb + inv.scratch_off[7]);
                auto *router_logits    = reinterpret_cast<float *>(sb + inv.scratch_off[10]);
                auto *p2_ctrl          = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[12]);
                auto *active_experts   = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13]);
                auto *counters         = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
                auto *packed_src       = counters + 8;
                auto *gu_cursor        = reinterpret_cast<std::uint32_t *>(counters) + 4u;

                const int sh_base = kRtrCtas;
                const int ldg_cta = sh_base + sh_gu_tasks;
                const int zero_base = ldg_cta + 1;
                const int zero_end = zero_base + kZeroCtas;
                const bool use_prepack_hid =
                    can_overlap_disp && (inv.num_experts >= 8) && (num_ctas > zero_end) &&
                    protocol::canPrepackExactQ8MappedDispatch(
                        inv.dispatch_lanes, inv.dispatch_lane_count, 1,
                        inv.dispatch_has_begin_original, inv.dispatch_uses_shared_physical_hidden);
                const int ticket_cta = use_prepack_hid ? (zero_end + 1) : zero_end;
                const bool use_ticket_prepack =
                    (inv.ticket_publish != nullptr) && (num_ctas > ticket_cta);

                if (cta_id < kRtrCtas)
                {
                    m1_mapped_detail::gm1::m1FloatRouterWarp(
                        inv.hc_mixed_out, inv.router_weights_alt.floating_weights,
                        static_cast<std::uint8_t>(inv.router_weights_alt.encoding),
                        router_logits, inv.num_experts, inv.hidden, cta_id, kRtrCtas);
                    __threadfence();
                    __syncthreads();
                    if (threadIdx.x == 0u)
                    {
                        ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_device> rtr_ref(p2_ctrl[0]);
                        const std::uint32_t prev = rtr_ref.fetch_add(1u, ::cuda::memory_order_acq_rel);
                        sh.loop_meta[7] = (prev == static_cast<std::uint32_t>(kRtrCtas - 1)) ? 1 : 0;
                    }
                    __syncthreads();
                    if (sh.loop_meta[7] != 0)
                    {
                        m1_mapped_detail::runM1FastTopK512(
                            inv, router_logits, mapped_bank_sh.local_mask,
                            active_experts, counters, packed_src, sh);
                        if ((threadIdx.x >> 5) == 0u)
                            __threadfence();
                        __syncthreads();
                        if (threadIdx.x == 0u)
                        {
                            ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_device> tk_ref(p2_ctrl[1]);
                            tk_ref.store(1u, ::cuda::memory_order_release);
                        }
                        if (inv.ticket_publish != nullptr && !use_ticket_prepack)
                        {
                            protocol::phaseMappedTicketPublishSingleCta(inv.ticket_publish, 1);
                        }
                        if (can_overlap_disp)
                        {
                            m1_mapped_detail::m1SingleCtaSuperDispatch(
                                inv.dispatch_lanes, inv.dispatch_lane_count, &sh.hc_norm,
                                use_prepack_hid ? &p2_ctrl[5] : nullptr);
                        }
                    }
                    else
                    {
                        m1_mapped_detail::waitDeviceCountAtLeast(&p2_ctrl[1], 1u);
                    }
                }
                else if (cta_id < sh_base + sh_gu_tasks)
                {
                    const int task = cta_id - sh_base;
                    const int sh_gu_half = sh_gu_tasks >> 1;
                    const bool is_up = (task >= sh_gu_half);
                    const unsigned t = static_cast<unsigned>(is_up ? (task - sh_gu_half) : task);
                    const auto &p_desc = is_up ? inv.shared_up : inv.shared_gate;
                    float *dst_f32 = reinterpret_cast<float *>(sb + inv.scratch_off[0]) +
                        (is_up ? static_cast<unsigned>(inv.shared_intermediate) : 0u);
                    m1_mapped_detail::gm1::m1DispatchTile16<Shard, false>(
                        p_desc.weights, static_cast<unsigned>(p_desc.k_partitions),
                        static_cast<unsigned>(p_desc.blocks_per_partition),
                        t << 4, ffn_codes, ffn_scales, sh, dst_f32, 0u);
                    if ((threadIdx.x >> 4) == 0u)
                        __threadfence();
                    __syncthreads();
                    if (threadIdx.x == 0u)
                    {
                        ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_device> sg_ref(p2_ctrl[2]);
                        sg_ref.fetch_add(1u, ::cuda::memory_order_release);
                    }
                    m1_mapped_detail::waitDeviceCountAtLeast(&p2_ctrl[2], static_cast<std::uint32_t>(sh_gu_tasks));
#pragma unroll 1
                    for (int dt = task; dt < sh_dn_tasks; dt += sh_gu_tasks)
                        run_shared_down_task(dt);
                    m1_mapped_detail::waitDeviceCountAtLeast(&p2_ctrl[1], 1u);
                }
                else if (cta_id == ldg_cta)
                {
                    m1_mapped_detail::waitDeviceCountAtLeast(&p2_ctrl[1], 1u);
                    m1_mapped_detail::invokePublishRuntimeLedgerSingleCta(&sh.hc_norm, inv, mapped_bank_sh, 1);
                }
                else if (cta_id < zero_end)
                {
                    m1_mapped_detail::waitDeviceCountAtLeast(&p2_ctrl[1], 1u);
                    if (mapped_bank_sh.local_mask != nullptr)
                    {
                        protocol::phaseMappedZeroNonLocalSlotsRange(
                            inv.route_partials, inv.routing_indices_out, mapped_bank_sh.local_mask,
                            inv.top_k, inv.hidden, cta_id - zero_base, kZeroCtas);
                    }
                }
                else if (use_prepack_hid && cta_id == zero_end)
                {
                    protocol::phaseMappedDispatchHiddenPrepackAndFlushRow(
                        inv.dispatch_lanes, inv.dispatch_lane_count, 0u,
                        &p2_ctrl[1], &p2_ctrl[5], ~0u, &sh.hc_norm);
                }
                else if (use_ticket_prepack && cta_id == ticket_cta)
                {
                    // Overlap 0-ULP ExactQ8 CPU ticket hidden PCIe write (exact serial-vs-grouped
                    // byte equivalence with M=2..16 `phaseMappedTicketPublishSingleCta`!) with
                    // Router + TopK AND finish header + routes + ONE single __threadfence_system()
                    // + publication_signal on this dedicated CTA so CPU:0 and CPU:1 wake together
                    // with zero CPU-side FP32->Q8 re-quantization!
                    const auto *tp = inv.ticket_publish;
                    const bool use_exact_q8 =
                        (tp != nullptr && tp->valid() && tp->bucket_rows >= 1 &&
                         tp->hidden_wire_encoding_dst != nullptr && ((tp->d_model & 31) == 0));
                    if (tp != nullptr && tp->valid() && tp->bucket_rows >= 1)
                    {
                        const std::size_t width = static_cast<std::size_t>(tp->d_model);
                        if (use_exact_q8)
                        {
                            auto &sdisp = *reinterpret_cast<m1_mapped_detail::SuperDispSmem *>(&sh.hc_norm);
                            if (threadIdx.x == 0u)
                            {
                                sdisp.src_row = tp->hidden_rows_src;
                                sdisp.dst_row = tp->hidden_rows_dst;
                                sdisp.width = static_cast<std::uint32_t>(width);
                                sdisp.shared_bytes_out = nullptr;
                            }
                            __syncthreads();
                            m1_mapped_detail::m1SuperDispPackExactQ8NoShfl(sdisp, threadIdx.x, blockDim.x);
                        }
                        else
                        {
                            const bool vec4_ok =
                                ((tp->d_model & 3) == 0) &&
                                (((reinterpret_cast<std::uintptr_t>(tp->hidden_rows_src) |
                                   reinterpret_cast<std::uintptr_t>(tp->hidden_rows_dst)) & 15u) == 0u);
                            if (vec4_ok)
                            {
                                const auto *src4 = reinterpret_cast<const uint4 *>(tp->hidden_rows_src);
                                auto *dst4 = reinterpret_cast<uint4 *>(tp->hidden_rows_dst);
                                const std::size_t vecs = width >> 2u;
                                for (std::size_t i = threadIdx.x; i < vecs; i += blockDim.x)
                                {
                                    const uint4 v = src4[i];
                                    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                                                 :: "l"(dst4 + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
                                }
                            }
                            else
                            {
                                for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
                                    tp->hidden_rows_dst[i] = tp->hidden_rows_src[i];
                            }
                        }
                    }
                    m1_mapped_detail::waitDeviceCountAtLeast(&p2_ctrl[1], 1u);
                    if (tp != nullptr && tp->valid() && tp->bucket_rows >= 1)
                    {
                        const std::size_t route_elems = static_cast<std::size_t>(tp->top_k);
                        if (tp->routing_indices_src != nullptr && tp->routing_weights_src != nullptr &&
                            threadIdx.x < route_elems)
                        {
                            tp->routing_indices_dst[threadIdx.x] = tp->routing_indices_src[threadIdx.x];
                            tp->routing_weights_dst[threadIdx.x] = tp->routing_weights_src[threadIdx.x];
                        }
                        if (threadIdx.x == 0u)
                        {
                            if (tp->logical_row_count_dst != nullptr)
                            {
                                const std::int32_t pub_rows = tp->logical_row_count_src != nullptr
                                    ? *tp->logical_row_count_src
                                    : 1;
                                *tp->logical_row_count_dst = pub_rows;
                            }
                            if (tp->residency_epoch_dst != nullptr && tp->residency_epoch_src != nullptr)
                                *tp->residency_epoch_dst = *tp->residency_epoch_src;
                            if (tp->hidden_wire_encoding_dst != nullptr)
                                *tp->hidden_wire_encoding_dst = use_exact_q8 ? 1u : 0u;
                        }
                        __syncthreads();
                        if (threadIdx.x == 0u)
                        {
                            __threadfence_system();
                            ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_system> sig_ref(
                                *tp->publication_signal_dst);
                            sig_ref.store(std::uint64_t{1u}, ::cuda::memory_order_release);
                        }
                    }
                }
                else
                {
                    m1_mapped_detail::waitDeviceCountAtLeast(&p2_ctrl[1], 1u);
                }

                // Dynamic work-stealing Phase 3a (Routed Gate/Up) -> task-counted transition -> Phase 3b (Routed Down)
                const int n_act = counters[0];
                if (n_act > 0)
                {
                    stage_p3a_luts();
                    const int rt_tiles16 = inv.routed_intermediate >> 4;
                    const int per_exp = rt_tiles16 * 2;
                    const int total_gu = n_act * per_exp;
                    if (threadIdx.x == 0u)
                        sh.loop_meta[4] = static_cast<int>(atomicAdd(gu_cursor, 1u));
                    __syncthreads();
#pragma unroll 1
                    while (sh.loop_meta[4] < total_gu)
                    {
                        run_p3a_routed_task(sh.loop_meta[4], per_exp, rt_tiles16);
                        if ((threadIdx.x >> 4) == 0u)
                            __threadfence();
                        __syncthreads();
                        if (threadIdx.x == 0u)
                        {
                            ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_device> p3a_ref(p2_ctrl[3]);
                            p3a_ref.fetch_add(1u, ::cuda::memory_order_release);
                            sh.loop_meta[4] = static_cast<int>(atomicAdd(gu_cursor, 1u));
                        }
                        __syncthreads();
                    }

                    // Wait for all total_gu Routed Gate/Up tasks to land in scratch_off[17] before unified Phase 3b!
                    m1_mapped_detail::waitDeviceCountAtLeast(&p2_ctrl[3], static_cast<std::uint32_t>(total_gu));
                }
            }
            else
            {
                // Legacy general path (stage_ordinal == 0, E > 512, top_k > 16, L > 8, or small grids)
                const auto *ffn_codes  = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[6]);
                const auto *ffn_scales = reinterpret_cast<const float *>(sb + inv.scratch_off[7]);
                auto *router_logits    = reinterpret_cast<float *>(sb + inv.scratch_off[10]);
                const bool overlap_sh = (sh_gu_tasks > 0) && (num_ctas > sh_gu_tasks);
                const unsigned sh_step = overlap_sh ? (static_cast<unsigned>(num_ctas) / static_cast<unsigned>(sh_gu_tasks)) : 1u;
                const unsigned u_cta = static_cast<unsigned>(cta_id);
                const bool is_sh_cta = overlap_sh && ((u_cta % sh_step) == 0u) &&
                                       ((u_cta / sh_step) < static_cast<unsigned>(sh_gu_tasks));

                if (!is_sh_cta)
                {
                    const int rtr_num_ctas = overlap_sh ? (num_ctas - sh_gu_tasks) : num_ctas;
                    const int rtr_cta_id = overlap_sh
                        ? (cta_id - static_cast<int>(min(static_cast<unsigned>(sh_gu_tasks), (u_cta / sh_step) + 1u)))
                        : cta_id;
                    m1_mapped_detail::gm1::m1FloatRouterWarp(
                        inv.hc_mixed_out, inv.router_weights_alt.floating_weights,
                        static_cast<std::uint8_t>(inv.router_weights_alt.encoding),
                        router_logits, inv.num_experts, inv.hidden, rtr_cta_id, rtr_num_ctas);
                }

                int sh_init = sh_gu_tasks;
                int sh_stride = num_ctas;
                if (sh_gu_tasks > 0)
                {
                    if (overlap_sh)
                    {
                        if (is_sh_cta) sh_init = static_cast<int>(u_cta / sh_step);
                        sh_stride = sh_gu_tasks;
                    }
                    else
                    {
                        sh_init = cta_id;
                    }
                }
#pragma unroll 1
                for (int task = sh_init; task < sh_gu_tasks; task += sh_stride)
                {
                    const int sh_gu_half = sh_gu_tasks >> 1;
                    const bool is_up = (task >= sh_gu_half);
                    const unsigned t = static_cast<unsigned>(is_up ? (task - sh_gu_half) : task);
                    const auto &p_desc = is_up ? inv.shared_up : inv.shared_gate;
                    float *dst_f32 = reinterpret_cast<float *>(sb + inv.scratch_off[0]) +
                        (is_up ? static_cast<unsigned>(inv.shared_intermediate) : 0u);
                    m1_mapped_detail::gm1::m1DispatchTile16<Shard, false>(
                        p_desc.weights, static_cast<unsigned>(p_desc.k_partitions),
                        static_cast<unsigned>(p_desc.blocks_per_partition),
                        t << 4, ffn_codes, ffn_scales, sh, dst_f32, 0u);
                }
                grid.sync();

                // Phase 2b: Top-K + Local Compaction
                {
                    const unsigned tid = threadIdx.x;
                    const unsigned warp = tid >> 5;
                    const unsigned lane = tid & 31u;
                    const std::uint8_t *local_mask = mapped_bank_sh.local_mask;
                    auto *active_experts = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13]);
                    auto *counters       = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
                    auto *packed_src     = counters + 8;

                    if (cta_id == 0)
                    {
                        if (inv.num_experts <= 512 && inv.top_k <= 16)
                        {
                            m1_mapped_detail::runM1FastTopK512(
                                inv, router_logits, local_mask, active_experts, counters, packed_src, sh);
                        }
                        else
                        {
                            float rmax = -INFINITY;
                            for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                                rmax = fmaxf(rmax, router_logits[e]);
#pragma unroll
                            for (int m = 16; m > 0; m >>= 1)
                                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
                            if (lane == 0u) sh.router.warp_max[warp] = rmax;
                            __syncthreads();
                            float max_val = sh.router.warp_max[0];
#pragma unroll
                            for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                            __syncthreads();
                            float rsum = 0.0f;
                            for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                            {
                                const float pv = expf(router_logits[e] - max_val);
                                router_logits[e] = pv;
                                rsum += pv;
                            }
#pragma unroll
                            for (int m = 16; m > 0; m >>= 1)
                                rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
                            if (lane == 0u) sh.router.warp_max[warp] = rsum;
                            __syncthreads();
                            float gs = 0.0f;
#pragma unroll
                            for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                            const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                            for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                                router_logits[e] *= inv_sum;
                            __syncthreads();
                            for (int k = 0; k < inv.top_k; ++k)
                            {
                                float bv = -1.0f;
                                int32_t bi = inv.num_experts;
                                for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                                {
                                    const float v = router_logits[e];
                                    if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                                }
#pragma unroll
                                for (int m = 16; m > 0; m >>= 1)
                                {
                                    const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                                    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                                }
                                if (lane == 0u) { sh.router.warp_max[warp] = bv; sh.router.warp_idx[warp] = bi; }
                                __syncthreads();
                                if (tid == 0u)
                                {
                                    float gv = -1.0f; int32_t gi = inv.num_experts;
                                    for (int w = 0; w < 8; ++w)
                                    {
                                        if (sh.router.warp_max[w] > gv || (sh.router.warp_max[w] == gv && sh.router.warp_idx[w] < gi))
                                        { gv = sh.router.warp_max[w]; gi = sh.router.warp_idx[w]; }
                                    }
                                    sh.router.top_val[k] = gv;
                                    sh.router.top_idx[k] = gi;
                                    router_logits[gi] = -2.0f;
                                }
                                __syncthreads();
                            }
                            if (static_cast<int>(tid) < inv.top_k)
                            {
                                const int32_t eid = sh.router.top_idx[tid];
                                float wv = sh.router.top_val[tid];
                                if (inv.norm_topk_prob)
                                {
                                    float ts = 0.0f;
                                    for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                                    if (ts > 0.0f) wv /= ts;
                                }
                                inv.routing_indices_out[tid] = static_cast<float>(eid);
                                inv.routing_weights_out[tid] = wv;
                                sh.router.cand_idx[tid] = (local_mask == nullptr || __ldg(local_mask + eid) != 0u) ? 1 : 0;
                            }
                            __syncthreads();
                            if (tid == 0u)
                            {
                                int n_active = 0;
                                for (int slot = 0; slot < inv.top_k; ++slot)
                                {
                                    if (sh.router.cand_idx[slot] != 0)
                                    {
                                        active_experts[n_active] = sh.router.top_idx[slot];
                                        packed_src[n_active] = slot;
                                        ++n_active;
                                    }
                                }
                                counters[0] = n_active;
                            }
                        }
                    }
                    grid.sync();
                }

                // Phase 2c: Dispatch + RuntimeLedger + SharedDown + NonLocalZero
                {
                    if (threadIdx.x == 0u)
                    {
                        sh.loop_meta[6] = sh_dn_tasks;
                        std::uint32_t pf = 0u;
                        if (!has_shared) pf |= 1u;
                        if (mapped_bank_sh.local_mask == nullptr) pf |= 2u;
                        mapped_bank_sh.phase_flags = pf;
                    }
                    __syncthreads();

                    if (has_disp)
                    {
                        const std::uint32_t L = inv.dispatch_lane_count;
                        if (can_overlap_disp && num_ctas >= static_cast<int>(L) + 3)
                        {
                            const int ledger_cta = static_cast<int>(L) + 1;
                            const int sh_base_cta = static_cast<int>(L) + 2;
                            const bool overlap_sh_dn = has_shared && (num_ctas >= sh_base_cta + sh_dn_tasks);
                            const int zero_base_cta = overlap_sh_dn ? (sh_base_cta + sh_dn_tasks) : sh_base_cta;
                            const bool overlap_zero = (mapped_bank_sh.local_mask != nullptr) && (num_ctas > zero_base_cta);

                            if (cta_id < static_cast<int>(L))
                                protocol::phaseMappedDispatchMetadata(inv.dispatch_lanes, L, &sh.hc_norm);
                            else if (cta_id == static_cast<int>(L))
                                protocol::phaseMappedDispatchHiddenSingleRow(inv.dispatch_lanes, L, 0u, &sh.hc_norm);
                            else if (cta_id == ledger_cta)
                                m1_mapped_detail::invokePublishRuntimeLedgerSingleCta(&sh.hc_norm, inv, mapped_bank_sh, 1);
                            else if (overlap_sh_dn && cta_id < sh_base_cta + sh_dn_tasks)
                                run_shared_down_task(cta_id - sh_base_cta);
                            else if (overlap_zero && cta_id >= zero_base_cta)
                                protocol::phaseMappedZeroNonLocalSlotsRange(
                                    inv.route_partials, inv.routing_indices_out, mapped_bank_sh.local_mask,
                                    inv.top_k, inv.hidden, cta_id - zero_base_cta, num_ctas - zero_base_cta);
                            if (threadIdx.x == 0u)
                            {
                                if (overlap_sh_dn) mapped_bank_sh.phase_flags |= 1u;
                                if (overlap_zero) mapped_bank_sh.phase_flags |= 2u;
                            }
                            grid.sync();
                            if (cta_id == 0)
                                protocol::phaseMappedDispatchReleaseTimelines(inv.dispatch_lanes, L);
                        }
                        else
                        {
                            detail::invokePublishRuntimeLedger(&sh.hc_norm, inv, mapped_bank_sh, 1);
                            if (inv.dispatch_has_begin_original)
                            {
                                protocol::phaseMappedDispatchBeginOriginal(inv.dispatch_lanes, L, &sh.hc_norm);
                                grid.sync();
                            }
                            protocol::phaseMappedDispatchAcquireStage0(inv.dispatch_lanes, L, &sh.hc_norm);
                            protocol::phaseMappedDispatchMetadata(inv.dispatch_lanes, L, &sh.hc_norm);
                            grid.sync();
                            protocol::phaseMappedDispatchHidden(inv.dispatch_lanes, L, 1, &sh.hc_norm);
                            grid.sync();
                            if (cta_id == 0)
                                protocol::phaseMappedDispatchReleaseTimelines(inv.dispatch_lanes, L);
                        }
                    }
                    else
                    {
                        if (cta_id == 0)
                            m1_mapped_detail::invokePublishRuntimeLedgerSingleCta(&sh.hc_norm, inv, mapped_bank_sh, 1);
                    }
                    if (inv.ticket_publish != nullptr && cta_id == 0)
                    {
                        protocol::phaseMappedTicketPublishSingleCta(inv.ticket_publish, 1);
                    }
                }

                // Phase 3a: Routed Gate + Up (+ tail SharedDown / NonLocalZero)
                {
                    stage_p3a_luts();
                    if (threadIdx.x == 0u)
                    {
                        const int n_act = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[0];
                        const int rt_tiles16 = inv.routed_intermediate >> 4;
                        const int total_gu = n_act * rt_tiles16 * 2;
                        const int tail_sh = ((mapped_bank_sh.phase_flags & 1u) != 0u) ? 0 : sh.loop_meta[6];
                        sh.loop_meta[0] = rt_tiles16 * 2;
                        sh.loop_meta[1] = rt_tiles16;
                        sh.loop_meta[2] = total_gu;
                        sh.loop_meta[3] = n_act;
                        sh.loop_meta[4] = cta_id;
                        sh.loop_meta[5] = total_gu + tail_sh;
                    }
                    __syncthreads();
#pragma unroll 1
                    while (sh.loop_meta[4] < sh.loop_meta[5])
                    {
                        const int task = sh.loop_meta[4];
                        if (task < sh.loop_meta[2])
                            run_p3a_routed_task(task, sh.loop_meta[0], sh.loop_meta[1]);
                        else
                            run_shared_down_task(task - sh.loop_meta[2]);
                        if (sh.loop_meta[5] <= num_ctas)
                            break;
                        __syncthreads();
                        if (threadIdx.x == 0u)
                        {
                            auto *gu_cursor = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[14]) + 4u;
                            sh.loop_meta[4] = num_ctas + static_cast<int>(atomicAdd(gu_cursor, 1u));
                        }
                        __syncthreads();
                    }
                    if ((mapped_bank_sh.phase_flags & 2u) == 0u)
                    {
                        protocol::phaseMappedZeroNonLocalSlotsRange(
                            inv.route_partials, inv.routing_indices_out, mapped_bank_sh.local_mask,
                            inv.top_k, inv.hidden, cta_id, num_ctas);
                    }
                    if (sh.loop_meta[2] > 0 || inv.has_node_local_publish)
                        grid.sync();
                }
            }

            // Unified Phase 3b: Adaptive 32-col / 64-col Pipelined Routed Down (inlined ONCE!)
            {
                const int n_act = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[0];
                if (n_act > 0)
                {
                    const bool fast_dn_ok = compute_use_fast_down() && ((inv.hidden & 63) == 0);
                    const bool use_32 = fast_dn_ok && ((inv.hidden & 31) == 0) &&
                        (n_act * (inv.hidden >> 5) <= num_ctas);
                    const unsigned dn_mode = fast_dn_ok ? (use_32 ? 0u : 1u) : 2u;
                    const unsigned d_tiles = (dn_mode == 0u) ? (static_cast<unsigned>(inv.hidden) >> 5)
                                           : (dn_mode == 1u) ? (static_cast<unsigned>(inv.hidden) >> 6)
                                                             : ((static_cast<unsigned>(inv.hidden) + 255u) >> 8);
                    const int total_dn = n_act * static_cast<int>(d_tiles);
                    if (threadIdx.x == 0u)
                    {
                        auto *dn_cursor = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[12]) + 4u;
                        sh.loop_meta[0] = static_cast<int>(dn_mode);
                        sh.loop_meta[1] = static_cast<int>(d_tiles);
                        sh.loop_meta[2] = total_dn;
                        sh.loop_meta[3] = use_fast_decoupled ? 1 : 0;
                        sh.loop_meta[4] = use_fast_decoupled ? static_cast<int>(atomicAdd(dn_cursor, 1u)) : cta_id;
                    }
                    __syncthreads();
#pragma unroll 1
                    while (sh.loop_meta[4] < sh.loop_meta[2])
                    {
                        run_p3b_down_task(
                            static_cast<unsigned>(sh.loop_meta[4]),
                            static_cast<unsigned>(sh.loop_meta[0]),
                            static_cast<unsigned>(sh.loop_meta[1]));
                        if (threadIdx.x == 0u)
                        {
                            auto *dn_cursor = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[12]) + 4u;
                            sh.loop_meta[4] = (sh.loop_meta[3] != 0)
                                ? static_cast<int>(atomicAdd(dn_cursor, 1u))
                                : (sh.loop_meta[4] + num_ctas);
                        }
                        __syncthreads();
                    }
                }
            }
        }

        // ---------------------------------------------------------------------
        // Phase 3c (Peer CUDA:1 only): Inline NodeLocalRoutePublish Payload + Finish
        // ---------------------------------------------------------------------
        if (inv.has_node_local_publish)
        {
            auto *nl_state = reinterpret_cast<protocol::NodeLocalPublishSharedState *>(
                static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[18]);
            grid.sync();
            if (static_cast<int>(gridDim.x) <= 4)
            {
                if (detail::gv::readCtaIdFresh() == 0)
                    protocol::phaseMappedNodeLocalBegin(&inv.node_local_publish, nl_state);
                grid.sync();
            }
            protocol::phaseMappedNodeLocalPayload(
                &inv.node_local_publish,
                nl_state,
                static_cast<std::uint32_t>(inv.top_k),
                inv.node_local_publish_shared ? inv.shared_output : nullptr,
                1u);
            grid.sync();
            if (detail::gv::readCtaIdFresh() == 0)
                protocol::phaseMappedNodeLocalFinish(&inv.node_local_publish, nl_state);
        }
    }
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn
