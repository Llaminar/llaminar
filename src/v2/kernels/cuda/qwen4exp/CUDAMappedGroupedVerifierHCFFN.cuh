/**
 * @file CUDAMappedGroupedVerifierHCFFN.cuh
 * @brief Persistent cooperative per-layer CUDA M = 1..16 TieredOverlay Continuation
 *        Grouped Verifier HC+MoE FFN megakernel (Region 1).
 *
 * Strictly 0-ULP serial-row byte equivalent to `CUDARetainedHCFFN` / `CUDAGroupedVerifierHCFFN`
 * across all 19 NativeQuantised codebooks + Q8_0, while replacing the unfused
 * `{HC, Router, Multi-lane DispatchPackBatch, SharedExpertFFN, LocalRouted, PeerSparsePublish}`
 * chain with ONE persistent cooperative kernel per layer (`O(1)` in remote lanes).
 *
 * Key invariants:
 * - Dynamic Expert Movement RCU bank safety: resolves execution bank via `overlay_epoch_ticket`
 *   (falling back to `active_bank` only for non-overlay tables) and `overlay_placement_banks`.
 * - Inline multi-lane `DispatchPackBatch` (when `dispatch_lane_count > 0`) runs right after
 *   Router + Top-K + Runtime Ledger publication, waking all remote followers before local
 *   routed expert computation begins.
 * - Publishes `DenseOriginalRouteSlots` `route_partials` (either `Raw` or `Preweighted` via
 *   exact `__fmul_rn(route_weight, down_val)`) with all non-local slots strictly zeroed.
 * - Handles `live_rows == 0` without hanging remote followers or peer sparse lanes.
 */
#pragma once

#include "kernels/common/MoEIntermediateShardRowExecution.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.cuh"
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.h"
#include "kernels/cuda/qwen4exp/CUDAMappedOverlayInlineProtocol.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn
{
    namespace detail
    {
        namespace gv = llaminar2::cuda::grouped_verifier_hc_ffn::detail;

        __device__ __forceinline__ unsigned readTidFresh() noexcept
        {
#if defined(__CUDA_ARCH__)
            unsigned t;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
            return t;
#else
            return threadIdx.x;
#endif
        }

        /**
         * @brief Resolve the request-pinned RCU placement bank for @p runtime.
         *
         * Matches `runtime_placement_banks` / `runtime_execution_bank` in `CUDAMoEKernelsCommon.cuh`:
         * durable overlay tables read `overlay_placement_banks[overlay_epoch_ticket->selector & 1]`,
         * transient LLEP children read `banks[...]`, and non-overlay tables read `banks[active_bank & 1]`.
         */
        __device__ __forceinline__ const DeviceMoEPlacementBank *resolveMappedPlacementBank(
            const DeviceMoELayerRuntime *runtime) noexcept
        {
            if (!runtime)
                return nullptr;
            const DeviceMoEPlacementBank *banks =
                (runtime->current_batch_llep_transient_bank_active != 0u)
                    ? runtime->banks
                    : (runtime->overlay_placement_banks ? runtime->overlay_placement_banks : runtime->banks);
            const std::uint32_t bank_idx = runtime->overlay_epoch_ticket
                ? static_cast<std::uint32_t>(runtime->overlay_epoch_ticket->selector & 1u)
                : (runtime->active_bank & 1u);
            return &banks[bank_idx];
        }

        struct MappedBankCache
        {
            const DeviceMoEPlacementBank *bank;
            const DeviceMoEExpertDescriptor *rt_exp;
            const std::uint8_t *local_mask;
            std::uint32_t phase_flags; // bit0: sh_gu_done, bit1: sh_dn_done, bit2: zero_done, bit3: nl_begin_done, bit4: early_wake
            int rtr_ctas;
            alignas(grouped_verifier::VerifierProjection)
                unsigned char sh_gu_proj_bytes[sizeof(grouped_verifier::VerifierProjection)];
            alignas(16) unsigned char phase3_args[112];
        };

        struct MappedDown128Args
        {
            const DeviceNativeQuantisedMatrixDesc *w;
            const std::int32_t *packed_rows;
            const int8_t *rt_q8_c;
            const float *rt_q8_s;
            const float *routing_weights_out;
            float *dst_out;
            unsigned col_base128;
            unsigned row_base;
            unsigned kb;
            unsigned bps;
            int r_cnt;
            int dst_stride_n;
            int top_k;
            int do_preweight;
        };
        static_assert(sizeof(MappedDown128Args) <= 112u, "MappedDown128Args must fit inside MappedBankCache::phase3_args");

        /** @brief Stage SMEM args and invoke 1-CTA `__noinline__` runtime route-ledger publisher. */
        __device__ __forceinline__ void invokePublishRuntimeLedgerSingleCta(
            void *args_smem,
            const MappedGroupedVerifierHCFFNInvocation &inv,
            const MappedBankCache &bc,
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

        /** @brief Stage SMEM args and invoke 1-arg `__noinline__` runtime route-ledger publisher. */
        __device__ __forceinline__ void invokePublishRuntimeLedger(
            void *args_smem,
            const MappedGroupedVerifierHCFFNInvocation &inv,
            const MappedBankCache &bc,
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
            protocol::phaseMappedPublishRuntimeLedger(args_smem);
            __syncthreads();
        }

        /** @brief GeneralCompat 32-col Fused Gate + Up + SwiGLU-Q8 fallback for arbitrary shapes/codebooks. */
        template <PrefillHCFFNCodebookShard Shard>
        __device__ __forceinline__ void dispatchMappedFusedGateUpCompat(
            const DeviceNativeQuantisedMatrixDesc &w_gate,
            const DeviceNativeQuantisedMatrixDesc &w_up,
            int r_cnt,
            unsigned kb,
            const std::int32_t *__restrict__ packed_rows,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            int act_stride_k,
            int act_stride_blocks,
            grouped_verifier::VerifierProjectShared &sh,
            const int *__restrict__ loop_meta,
            unsigned char *__restrict__ sb,
            const MappedGroupedVerifierHCFFNInvocation &inv,
            int live_rows)
        {
            const unsigned col_base32 = static_cast<unsigned>(loop_meta[6] << 5);
            const bool gather_input = (loop_meta[7] == 0);
            const unsigned blocks = static_cast<unsigned>(w_gate.blocks_per_row);
            const unsigned bps = (blocks + kb - 1u) / kb;
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            float g_lo = 0.0f, g_hi = 0.0f, u_lo = 0.0f, u_hi = 0.0f;
            gv::dispatchVerifierReduceTile<Shard, false>(
                w_gate, col_base32, r_cnt, kb, bps, packed_rows, gather_input,
                act_codes, act_scales, act_stride_k, act_stride_blocks, sh, g_lo, g_hi);
            gv::dispatchVerifierReduceTile<Shard, false>(
                w_up, col_base32, r_cnt, kb, bps, packed_rows, gather_input,
                act_codes, act_scales, act_stride_k, act_stride_blocks, sh, u_lo, u_hi);
            const bool is_sh_out = (loop_meta[7] != 0);
            int8_t *dst_codes = is_sh_out
                ? reinterpret_cast<int8_t *>(sb + inv.scratch_off[17])
                : reinterpret_cast<int8_t *>(sb + inv.scratch_off[15]);
            float *dst_scales = is_sh_out
                ? reinterpret_cast<float *>(sb + inv.scratch_off[17] +
                    ((static_cast<unsigned>(live_rows) * static_cast<unsigned>(inv.shared_intermediate) + 63u) & ~63u))
                : reinterpret_cast<float *>(sb + inv.scratch_off[16]);
            const unsigned row_idx_base = static_cast<unsigned>(loop_meta[4]);
            const unsigned blocks_per_row = static_cast<unsigned>(loop_meta[5]);
            const unsigned blk_in_row = static_cast<unsigned>(loop_meta[6]);
            if (static_cast<int>(warp) < r_cnt)
            {
                const float y = (g_lo / (1.0f + expf(-g_lo))) * u_lo;
                const unsigned blk = (row_idx_base + warp) * blocks_per_row + blk_in_row;
                grouped_verifier::verifierQuantizeBlock32(y, dst_codes + static_cast<std::size_t>(blk) * 32u, dst_scales + blk, lane);
            }
            if (static_cast<int>(warp) + 8 < r_cnt)
            {
                const float y = (g_hi / (1.0f + expf(-g_hi))) * u_hi;
                const unsigned blk = (row_idx_base + warp + 8u) * blocks_per_row + blk_in_row;
                grouped_verifier::verifierQuantizeBlock32(y, dst_codes + static_cast<std::size_t>(blk) * 32u, dst_scales + blk, lane);
            }
            __syncthreads();
        }

        /**
         * @brief 128-col (`20` tiles/expert on H=2560, `2` lanes/col coalesced) `PartitionedBps` +
         *        fused `Preweighted` (`__fmul_rn`) Routed Down for `1 <= r_cnt <= 4` (0-ULP!).
         *
         * Covers `Q2_0 (26)`, `Q8_0 (19)`, `Q5_1/Q5_K (7)`, `Q5_0 (6)`, `IQ4_NL (4)`, `Q6_K (8)`.
         * Doubles active CTAs vs 256-col (`256` vs `128` at `f7` Q4, `480` vs `240` at `f15` Q4),
         * pipelines `ld.global.cs` weight loads, amortizes weight decodes across `r_cnt = 1..4` rows,
         * and fuses `Preweighted` scaling straight into `route_partials` (eliminating Phase 3c!).
         */
        template <uint8_t CB, bool PrimaryOnly = true>
        static __device__ __forceinline__ void mappedDirectDownCoalesced128PreQ8(
            const MappedDown128Args *a_ptr,
            grouped_verifier::VerifierProjectShared *sh_ptr)
        {
            static_assert(CB == 26u || CB == 19u || CB == 7u || CB == 6u || CB == 4u || CB == 8u);
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::native_quantised_scale;
            using Traits = CodebookTraits<CB>;
            constexpr bool kNeedsSums = Traits::is_asymmetric;

            auto &sh = *sh_ptr;
            const DeviceNativeQuantisedMatrixDesc &w = *a_ptr->w;
            const unsigned col_base128 = a_ptr->col_base128;
            const int r_cnt = a_ptr->r_cnt;
            const std::int32_t *__restrict__ packed_rows = a_ptr->packed_rows;
            const int8_t *__restrict__ rt_q8_c = a_ptr->rt_q8_c;
            const float *__restrict__ rt_q8_s = a_ptr->rt_q8_s;
            const unsigned row_base = a_ptr->row_base;
            const unsigned bps = a_ptr->bps;

            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned bps_eff = max(1u, bps);

            // Stage r_cnt (<= 4) rows of pre-quantized SwiGLU-Q8 into sh.dn_f32 (<= 5,632 B)
            {
                const unsigned tid_st = readTidFresh();
                const unsigned total_blks = static_cast<unsigned>(r_cnt) * blocks;
#pragma unroll 1
                for (unsigned bi = tid_st; bi < total_blks; bi += 256u)
                {
                    const unsigned ri = bi / blocks;
                    const unsigned b = bi - ri * blocks;
                    const std::size_t g_blk = static_cast<std::size_t>(row_base + ri) * blocks + b;
                    const int4 *src4 = reinterpret_cast<const int4 *>(rt_q8_c + g_blk * 32u);
                    int4 *dst4 = reinterpret_cast<int4 *>(sh.dn_f32.codes[ri] + b * 32u);
                    const int4 lo = __ldg(src4);
                    const int4 hi = __ldg(src4 + 1);
                    dst4[0] = lo;
                    dst4[1] = hi;
                    sh.dn_f32.scales[ri][b] = __ldg(rt_q8_s + g_blk);
                    if constexpr (kNeedsSums)
                    {
                        sh.dn_f32.s0[ri][b] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                        sh.dn_f32.s1[ri][b] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                        sh.dn_f32.s2[ri][b] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                        sh.dn_f32.s3[ri][b] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                    }
                }
                if (tid_st < static_cast<unsigned>(r_cnt))
                {
                    const int32_t pk = __ldg(packed_rows + tid_st);
                    const std::size_t rs = static_cast<std::size_t>(pk >> 8) * static_cast<unsigned>(a_ptr->top_k) +
                                           static_cast<unsigned>(pk & 0xFF);
                    reinterpret_cast<std::size_t *>(reinterpret_cast<unsigned char *>(&sh) + 5632u)[tid_st] = rs;
                    reinterpret_cast<float *>(reinterpret_cast<unsigned char *>(&sh) + 5664u)[tid_st] =
                        (a_ptr->do_preweight != 0) ? __ldg(a_ptr->routing_weights_out + rs) : 1.0f;
                }
            }
            __syncthreads();

            // Stage dst_slot[4] and rw_r[4] right after sh.dn_f32; register-resident acc[4]/part[4]
            // on hot production Q2_0/Q8_0/Q5_1 (0 SMEM RMW!), SMEM acc/part for r_cnt>1 on IQ4_NL/Q5_0/Q6_K (0B spills)!
            constexpr bool kRegAccum = (CB == 26u || CB == 19u || CB == 7u);
            static_assert(sizeof(sh.dn_f32) <= 5632u && sizeof(sh) >= 9792u,
                          "s_dst_slot/s_rw_r/s_acc staging must sit disjointly after sh.dn_f32");
            auto dst_slot_ref = [&](unsigned r) __attribute__((always_inline)) -> std::size_t & {
                return reinterpret_cast<std::size_t *>(reinterpret_cast<unsigned char *>(&sh) + 5632u)[r];
            };
            auto rw_ref = [&](unsigned r) __attribute__((always_inline)) -> float & {
                return reinterpret_cast<float *>(reinterpret_cast<unsigned char *>(&sh) + 5664u)[r];
            };
            auto acc_ref = [&](unsigned w_i, unsigned hl, int r) __attribute__((always_inline)) -> float & {
                return reinterpret_cast<float (*)[16][4]>(reinterpret_cast<unsigned char *>(&sh) + 5696u)[w_i][hl][r];
            };
            auto part_ref = [&](unsigned w_i, unsigned hl, int r) __attribute__((always_inline)) -> float & {
                return reinterpret_cast<float (*)[16][4]>(reinterpret_cast<unsigned char *>(&sh) + 7744u)[w_i][hl][r];
            };

            const unsigned tid = readTidFresh();
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned half_lane = lane >> 1;
            const unsigned half = lane & 1u;
            const unsigned col = col_base128 + warp * 16u + half_lane;
            const bool valid_col = (col < n);

            grouped_verifier::withVerifierMetadataForm<CB, PrimaryOnly>(metadataPlanes(w), [&](auto form_tag) __attribute__((always_inline)) {
                constexpr auto kForm = form_tag.value;
                float acc[kRegAccum ? 4 : 1] = {};
                float part[kRegAccum ? 4 : 1] = {};
                if constexpr (!kRegAccum)
                {
                    if (r_cnt > 1 && half == 0u)
                    {
#pragma unroll 1
                        for (int r = 0; r < r_cnt; ++r)
                        {
                            acc_ref(warp, half_lane, r) = 0.0f;
                            part_ref(warp, half_lane, r) = 0.0f;
                        }
                    }
                }
                unsigned rem = bps_eff;

                auto accum_row = [&](int r, float term, bool flush) __attribute__((always_inline)) {
                    if constexpr (kRegAccum)
                    {
                        part[r] = __fadd_rn(part[r], term);
                        if (flush) { acc[r] = __fadd_rn(acc[r], part[r]); part[r] = 0.0f; }
                    }
                    else
                    {
                        if (r_cnt == 1)
                        {
                            part[0] = __fadd_rn(part[0], term);
                            if (flush) { acc[0] = __fadd_rn(acc[0], part[0]); part[0] = 0.0f; }
                        }
                        else
                        {
                            float pv = __fadd_rn(part_ref(warp, half_lane, r), term);
                            if (flush)
                            {
                                acc_ref(warp, half_lane, r) = __fadd_rn(acc_ref(warp, half_lane, r), pv);
                                pv = 0.0f;
                            }
                            part_ref(warp, half_lane, r) = pv;
                        }
                    }
                };

                if constexpr (CB == 26u)
                {
                    const auto *w_u32 = reinterpret_cast<const uint32_t *>(w.payload);
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    auto expand_q2_0 = [](uint32_t byte) __attribute__((always_inline)) {
                        const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                        const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                        return static_cast<int32_t>(__byte_perm(0x020100ffu, 0u, sel));
                    };
                    if (blocks > 0u && valid_col)
                    {
                        std::size_t elem = static_cast<std::size_t>(col);
                        uint32_t w_cur = grouped_verifier::ldGlobalCsU32(w_u32 + elem * 2u + half);
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint32_t w_nxt = 0u;
                            if (b + 1u < blocks)
                                w_nxt = grouped_verifier::ldGlobalCsU32(w_u32 + (elem + n) * 2u + half);
                            const int32_t q0 = expand_q2_0(w_cur & 0xffu);
                            const int32_t q1 = expand_q2_0((w_cur >> 8) & 0xffu);
                            const int32_t q2 = expand_q2_0((w_cur >> 16) & 0xffu);
                            const int32_t q3 = expand_q2_0((w_cur >> 24) & 0xffu);
                            const float ws = (half == 0u)
                                ? __half2float(__ushort_as_half(grouped_verifier::ldGlobalCsU16(w_scales + elem)))
                                : 0.0f;
                            const bool flush = (--rem == 0u || b + 1u == blocks);
                            if (flush) rem = bps_eff;
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                if (r < r_cnt)
                                {
                                    const int4 av = reinterpret_cast<const int4 *>(sh.dn_f32.codes[r])[b * 2u + half];
                                    int32_t d = __dp4a(q3, av.w, __dp4a(q2, av.z, __dp4a(q1, av.y, __dp4a(q0, av.x, 0))));
                                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                                    if (half == 0u)
                                        accum_row(r, device_native_quantised_contract::singleScaleBlock(d, ws, sh.dn_f32.scales[r][b]), flush);
                                }
                            }
                            elem += n;
                            w_cur = w_nxt;
                        }
                    }
                }
                else if constexpr (CB == 19u)
                {
                    const auto *w_u4 = reinterpret_cast<const uint4 *>(w.payload);
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    if (blocks > 0u && valid_col)
                    {
                        std::size_t elem = static_cast<std::size_t>(col);
                        uint4 w_cur = grouped_verifier::ldGlobalCsU4(w_u4 + elem * 2u + half);
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint4 w_nxt{};
                            if (b + 1u < blocks)
                                w_nxt = grouped_verifier::ldGlobalCsU4(w_u4 + (elem + n) * 2u + half);
                            const float ws = (half == 0u)
                                ? __half2float(__ushort_as_half(grouped_verifier::ldGlobalCsU16(w_scales + elem)))
                                : 0.0f;
                            const bool flush = (--rem == 0u || b + 1u == blocks);
                            if (flush) rem = bps_eff;
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                if (r < r_cnt)
                                {
                                    const int4 av = reinterpret_cast<const int4 *>(sh.dn_f32.codes[r])[b * 2u + half];
                                    int32_t d = __dp4a(static_cast<int32_t>(w_cur.w), av.w,
                                                       __dp4a(static_cast<int32_t>(w_cur.z), av.z,
                                                              __dp4a(static_cast<int32_t>(w_cur.y), av.y,
                                                                     __dp4a(static_cast<int32_t>(w_cur.x), av.x, 0))));
                                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                                    if (half == 0u)
                                        accum_row(r, device_native_quantised_contract::singleScaleBlock(d, ws, sh.dn_f32.scales[r][b]), flush);
                                }
                            }
                            elem += n;
                            w_cur = w_nxt;
                        }
                    }
                }
                else if constexpr (CB == 7u && kForm == NativeQuantisedMetadataReadForm::PerBlock)
                {
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    const auto *w_mins   = static_cast<const uint16_t *>(w.mins);
                    if (blocks > 0u && valid_col)
                    {
                        std::size_t elem = static_cast<std::size_t>(col);
                        const uint32_t *p32_0 = reinterpret_cast<const uint32_t *>(w.payload + elem * 20u);
                        uint32_t ql0_cur = grouped_verifier::ldGlobalCsU32(p32_0 + half * 2u);
                        uint32_t ql1_cur = grouped_verifier::ldGlobalCsU32(p32_0 + half * 2u + 1u);
                        uint32_t qh_cur  = (half == 0u) ? grouped_verifier::ldGlobalCsU32(p32_0 + 4) : 0u;
                        const unsigned g0 = half * 2u;
                        const unsigned g1 = g0 + 1u;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint32_t ql0_nxt = 0u, ql1_nxt = 0u, qh_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const uint32_t *p32_n = reinterpret_cast<const uint32_t *>(w.payload + (elem + n) * 20u);
                                ql0_nxt = grouped_verifier::ldGlobalCsU32(p32_n + half * 2u);
                                ql1_nxt = grouped_verifier::ldGlobalCsU32(p32_n + half * 2u + 1u);
                                if (half == 0u)
                                    qh_nxt = grouped_verifier::ldGlobalCsU32(p32_n + 4);
                            }
                            const uint16_t sc_cur = (half == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
                            const uint16_t mn_cur = (half == 0u && w_mins != nullptr) ? grouped_verifier::ldGlobalCsU16(w_mins + elem) : 0u;
                            const uint32_t qh = __shfl_sync(0xffffffffu, qh_cur, lane & ~1u);
                            const uint32_t l0 = (ql0_cur & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g0 * 4u)) & 0xFu);
                            const uint32_t h0 = ((ql0_cur >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g0 * 4u + 16u)) & 0xFu);
                            const uint32_t l1 = (ql1_cur & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g1 * 4u)) & 0xFu);
                            const uint32_t h1 = ((ql1_cur >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g1 * 4u + 16u)) & 0xFu);
                            const auto ws = (half == 0u)
                                ? grouped_verifier::decodeBlockScaleOnce<7>(sc_cur, mn_cur, 0u, uint16_t{0})
                                : grouped_verifier::DecodedVerifierBlockScale{};
                            const bool flush = (--rem == 0u || b + 1u == blocks);
                            if (flush) rem = bps_eff;
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                if (r < r_cnt)
                                {
                                    const auto *a_i2 = reinterpret_cast<const int2 *>(sh.dn_f32.codes[r]);
                                    const int2 av_lo = a_i2[b * 4u + half];
                                    const int2 av_hi = a_i2[b * 4u + 2u + half];
                                    int32_t dl = __dp4a(static_cast<int32_t>(h1), av_hi.y,
                                                        __dp4a(static_cast<int32_t>(h0), av_hi.x,
                                                               __dp4a(static_cast<int32_t>(l1), av_lo.y,
                                                                      __dp4a(static_cast<int32_t>(l0), av_lo.x, 0))));
                                    dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                                    if (half == 0u)
                                    {
                                        accum_row(r,
                                            grouped_verifier::evalReducedTermsPreDecoded<7>(
                                                dl, 0, sh.dn_f32.scales[r][b], ws,
                                                static_cast<int32_t>(sh.dn_f32.s0[r][b]),
                                                static_cast<int32_t>(sh.dn_f32.s1[r][b]),
                                                static_cast<int32_t>(sh.dn_f32.s2[r][b]),
                                                static_cast<int32_t>(sh.dn_f32.s3[r][b])),
                                            flush);
                                    }
                                }
                            }
                            elem += n;
                            ql0_cur = ql0_nxt;
                            ql1_cur = ql1_nxt;
                            qh_cur  = qh_nxt;
                        }
                    }
                }
                else
                {
                    std::size_t cached_sb_idx = ~std::size_t{0};
                    uint32_t cached_sb_raw = 0u;
                    (void)cached_sb_idx;
                    (void)cached_sb_raw;
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                        uint32_t l0 = 0u, h0 = 0u, l1 = 0u, h1 = 0u;
                        if constexpr (CB == 4u)
                        {
                            const uint2 w_cur = valid_col
                                ? grouped_verifier::ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + elem * 16u) + half)
                                : make_uint2(0u, 0u);
                            nibble_lut_decode_word<4>(w_cur.x, l0, h0);
                            nibble_lut_decode_word<4>(w_cur.y, l1, h1);
                        }
                        else if constexpr (CB == 7u || CB == 6u)
                        {
                            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(w.payload + elem * 20u);
                            const uint32_t ql0 = valid_col ? grouped_verifier::ldGlobalCsU32(p32 + half * 2u) : 0u;
                            const uint32_t ql1 = valid_col ? grouped_verifier::ldGlobalCsU32(p32 + half * 2u + 1u) : 0u;
                            uint32_t qh = (valid_col && half == 0u) ? grouped_verifier::ldGlobalCsU32(p32 + 4) : 0u;
                            qh = __shfl_sync(0xffffffffu, qh, lane & ~1u);
                            const unsigned g0 = half * 2u;
                            const unsigned g1 = g0 + 1u;
                            l0 = (ql0 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g0 * 4u)) & 0xFu);
                            h0 = ((ql0 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g0 * 4u + 16u)) & 0xFu);
                            l1 = (ql1 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g1 * 4u)) & 0xFu);
                            h1 = ((ql1 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g1 * 4u + 16u)) & 0xFu);
                            if constexpr (CB == 6u)
                            {
                                l0 = __vsub4(l0, 0x10101010u); h0 = __vsub4(h0, 0x10101010u);
                                l1 = __vsub4(l1, 0x10101010u); h1 = __vsub4(h1, 0x10101010u);
                            }
                        }
                        else // CB == 8u (Q6_K)
                        {
                            const uint2 *p2 = reinterpret_cast<const uint2 *>(w.payload + elem * 24u);
                            const uint2 ql = valid_col ? grouped_verifier::ldGlobalCsU2(p2 + half) : make_uint2(0u, 0u);
                            uint2 qh = (valid_col && half == 0u) ? grouped_verifier::ldGlobalCsU2(p2 + 2) : make_uint2(0u, 0u);
                            qh.x = __shfl_sync(0xffffffffu, qh.x, lane & ~1u);
                            qh.y = __shfl_sync(0xffffffffu, qh.y, lane & ~1u);
                            const unsigned sh0 = half * 16u;
                            l0 = q6k_decode_4_signed(ql.x & 0x0F0F0F0Fu, (qh.x >> sh0) & 0xFFu);
                            h0 = q6k_decode_4_signed((ql.x >> 4) & 0x0F0F0F0Fu, (qh.y >> sh0) & 0xFFu);
                            l1 = q6k_decode_4_signed(ql.y & 0x0F0F0F0Fu, (qh.x >> (sh0 + 8u)) & 0xFFu);
                            h1 = q6k_decode_4_signed((ql.y >> 4) & 0x0F0F0F0Fu, (qh.y >> (sh0 + 8u)) & 0xFFu);
                        }

                        grouped_verifier::DecodedVerifierBlockScale ws{};
                        if (half == 0u && valid_col)
                        {
                            const auto mp_loc = metadataPlanes(w);
                            const auto addr = blockMajorAddress(mp_loc, b, col, n);
                            const auto meta = grouped_verifier::loadVerifierBlockMetadataCached<CB, kForm>(
                                mp_loc, addr, 0u, cached_sb_idx, cached_sb_raw);
                            ws = grouped_verifier::decodeBlockScaleOnce<CB>(
                                meta.primary, meta.secondary, meta.emin, uint16_t{0});
                        }

                        const bool flush = (--rem == 0u || b + 1u == blocks);
                        if (flush) rem = bps_eff;
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                        {
                            if (r < r_cnt)
                            {
                                const auto *a_i2 = reinterpret_cast<const int2 *>(sh.dn_f32.codes[r]);
                                const int2 av_lo = a_i2[b * 4u + half];
                                const int2 av_hi = a_i2[b * 4u + 2u + half];
                                int32_t dl = 0, dh = 0;
                                if constexpr (CB == 8u)
                                {
                                    dl = __dp4a(static_cast<int32_t>(l1), av_lo.y, __dp4a(static_cast<int32_t>(l0), av_lo.x, 0));
                                    dh = __dp4a(static_cast<int32_t>(h1), av_hi.y, __dp4a(static_cast<int32_t>(h0), av_hi.x, 0));
                                    dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                                    dh += __shfl_xor_sync(0xffffffffu, dh, 1);
                                }
                                else
                                {
                                    dl = __dp4a(static_cast<int32_t>(h1), av_hi.y,
                                                __dp4a(static_cast<int32_t>(h0), av_hi.x,
                                                       __dp4a(static_cast<int32_t>(l1), av_lo.y,
                                                              __dp4a(static_cast<int32_t>(l0), av_lo.x, 0))));
                                    dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                                }
                                if (half == 0u && valid_col)
                                {
                                    accum_row(r,
                                        grouped_verifier::evalReducedTermsPreDecoded<CB>(
                                            dl, dh, sh.dn_f32.scales[r][b], ws,
                                            kNeedsSums ? static_cast<int32_t>(sh.dn_f32.s0[r][b]) : 0,
                                            kNeedsSums ? static_cast<int32_t>(sh.dn_f32.s1[r][b]) : 0,
                                            kNeedsSums ? static_cast<int32_t>(sh.dn_f32.s2[r][b]) : 0,
                                            kNeedsSums ? static_cast<int32_t>(sh.dn_f32.s3[r][b]) : 0),
                                        flush);
                                }
                            }
                        }
                    }
                }

                if (half == 0u && valid_col)
                {
                    const bool pad_zero = ((blocks + bps_eff - 1u) / bps_eff < a_ptr->kb);
                    const bool do_pw = (a_ptr->do_preweight != 0);
                    float *dst_out = a_ptr->dst_out;
                    const unsigned dst_stride = static_cast<unsigned>(a_ptr->dst_stride_n);
                    if constexpr (kRegAccum)
                    {
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                        {
                            if (r < r_cnt)
                            {
                                float out_v = acc[r];
                                if (pad_zero)
                                    out_v = __fadd_rn(out_v, 0.0f);
                                dst_out[dst_slot_ref(static_cast<unsigned>(r)) * dst_stride + col] =
                                    do_pw ? __fmul_rn(rw_ref(static_cast<unsigned>(r)), out_v) : out_v;
                            }
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int r = 0; r < r_cnt; ++r)
                        {
                            float out_v = (r_cnt == 1) ? acc[0] : acc_ref(warp, half_lane, r);
                            if (pad_zero)
                                out_v = __fadd_rn(out_v, 0.0f);
                            dst_out[dst_slot_ref(static_cast<unsigned>(r)) * dst_stride + col] =
                                do_pw ? __fmul_rn(rw_ref(static_cast<unsigned>(r)), out_v) : out_v;
                        }
                    }
                }
                __syncthreads();
            });
        }

        /**
         * @brief CTA-constant SMEM context (<= 128 B at `&sh.proj + 23040`) for zero-barrier
         *        independent-warp `32`-col Mapped Routed Down (`bps >= 1`, fused `Preweighted`!).
         */
        struct alignas(16) MappedWarpDownCtx
        {
            const unsigned char *down_desc_base;
            std::int32_t *ctrs;
            const std::int32_t *active_experts;
            const std::uint32_t *expert_counts;
            const std::uint32_t *expert_offsets;
            const int8_t *rt_q8_c;
            const float *rt_q8_s;
            const std::int16_t *rt_q8_asum;
            const float *routing_weights_out;
            float *dst_out;
            std::uint32_t down_desc_stride;
            std::uint32_t kb;
            std::uint32_t bps;
            int dst_stride_n;
            int top_k;
            int do_preweight;
            int d32_w;
            int tot_w;
        };
        static_assert(sizeof(MappedWarpDownCtx) <= 128u);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        /**
         * @brief Zero-Barrier Independent-Warp `32`-col Mapped Routed Down loop (`CB in {0, 4, 6, 7, 19}`).
         *
         * Generalizes `gvWarpDown32Loop` to arbitrary `bps >= 1` (whole-expert `Fr=640`, `kb=16`,
         * `bps=2`, `blocks=20` with exact ascending K-partition `__fadd_rn` + `-0.0f` tail parity!)
         * AND fused `MappedRoutePublicationMode::Preweighted` (`__fmul_rn(rw, v)`), running across
         * all `1,280` independent warps with ZERO `__syncthreads()` (`1`-blk-ahead DP4A for
         * `r_cnt <= 4`, 1-PASS `ldmatrix` IMMA + coalesced SMEM transpose for `r_cnt >= 5`, `0B` spills).
         */
        template <uint8_t CB>
        static __device__ __forceinline__ void mappedWarpDown32Loop(
            grouped_verifier::VerifierProjectShared *sh_ptr)
        {
            static_assert(CB == 0u || CB == 4u || CB == 6u || CB == 7u || CB == 19u);
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::native_quantised_scale;
            using namespace ::llaminar2::device_native_quantised_contract;
            using WarpSmem = ::llaminar2::cuda::grouped_verifier_hc_ffn::roofline_detail::WarpDown32Smem;
            constexpr bool kHasAsum = (CB == 7u);

            const auto *ctx = reinterpret_cast<const MappedWarpDownCtx *>(
                reinterpret_cast<const unsigned char *>(sh_ptr) + 23040u);
            const auto *vctx = reinterpret_cast<const volatile MappedWarpDownCtx *>(
                reinterpret_cast<const unsigned char *>(sh_ptr) + 23040u);
            const unsigned tf_w = readTidFresh();
            const unsigned warp_w = tf_w >> 5;
            const unsigned lane = tf_w & 31u;
            auto &wsh = reinterpret_cast<WarpSmem *>(sh_ptr)[warp_w];

#pragma unroll 1
            while (true)
            {
                int task = (lane == 0u) ? atomicAdd(&ctx->ctrs[2], 1) : 0;
                task = __shfl_sync(0xffffffffu, task, 0);
                if (task >= vctx->tot_w)
                    break;
                const int d32_w = vctx->d32_w;
                const int ae = task / d32_w;
                const unsigned col_base32 = static_cast<unsigned>(task - ae * d32_w) << 5;
                const std::int32_t eid = ctx->active_experts[ae];
                const int r_cnt = static_cast<int>(ctx->expert_counts[eid]);
                const unsigned row_base = static_cast<unsigned>(ctx->expert_offsets[eid]);
                const DeviceNativeQuantisedMatrixDesc &w = *reinterpret_cast<const DeviceNativeQuantisedMatrixDesc *>(
                    ctx->down_desc_base + static_cast<std::size_t>(eid) * ctx->down_desc_stride);
                const unsigned n = static_cast<unsigned>(w.n);
                const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
                if (col_base32 >= n || blocks == 0u)
                    continue;

                const unsigned col = col_base32 + lane;
                const bool valid_col = (col < n);
                const unsigned bps_eff = (vctx->bps > 0u) ? static_cast<unsigned>(vctx->bps) : 1u;

                auto load_my_slot = [&]() __attribute__((always_inline)) -> uint32_t {
                    if (static_cast<int>(lane) < r_cnt)
                    {
                        const int32_t pk = __ldg(ctx->ctrs + 8u + row_base + lane);
                        return static_cast<uint32_t>(pk >> 8) * static_cast<uint32_t>(vctx->top_k) +
                               static_cast<uint32_t>(pk & 0xFF);
                    }
                    return 0u;
                };

                bool fast_aligned = ((reinterpret_cast<std::uintptr_t>(w.payload) & 15u) == 0u) && (col_base32 + 32u <= n);
                if constexpr (CB == 7u)
                {
                    fast_aligned = fast_aligned &&
                        (metadataPlanes(w).representation == NativeQuantisedMetadataRepresentation::PerBlockPlanes) &&
                        ((n & 3u) == 0u) && ((col_base32 & 3u) == 0u);
                }
                else if constexpr (CB == 6u)
                {
                    fast_aligned = fast_aligned && ((n & 3u) == 0u) && ((col_base32 & 3u) == 0u);
                }

                if (!fast_aligned)
                {
                    const auto mp = metadataPlanes(w);
                    const uint32_t my_slot = load_my_slot();
                    const bool do_pw_fb = (vctx->do_preweight != 0);
                    const bool tail_zero_fb = (((blocks + bps_eff - 1u) / bps_eff) < static_cast<unsigned>(vctx->kb));
                    const float my_rw = (do_pw_fb && static_cast<int>(lane) < r_cnt)
                        ? __ldg(ctx->routing_weights_out + my_slot) : 1.0f;
#pragma unroll 1
                    for (int r0 = 0; r0 < r_cnt; r0 += 4)
                    {
                        const int rc = min(4, r_cnt - r0);
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                        unsigned rem = bps_eff;
                        if (valid_col)
                        {
                            std::size_t sb_idx = ~std::size_t{0};
                            uint32_t sb_raw = 0u;
                            (void)sb_idx;
                            (void)sb_raw;
#pragma unroll 1
                            for (unsigned b = 0u; b < blocks; ++b)
                            {
                                int32_t ww[8];
                                grouped_verifier::DecodedVerifierBlockScale ws;
                                if constexpr (CB == 7u)
                                {
                                    if (mp.representation == NativeQuantisedMetadataRepresentation::SuperblockCoded)
                                        grouped_verifier::decodeSingleColBlockWordsAs<7, grouped_verifier::verifierPrimaryMetadataForm<7>()>(
                                            w, mp, b, col, ww, ws, nullptr, &sb_idx, &sb_raw);
                                    else
                                        grouped_verifier::decodeSingleColBlockWordsAs<7, NativeQuantisedMetadataReadForm::PerBlock>(
                                            w, mp, b, col, ww, ws, nullptr, &sb_idx, &sb_raw);
                                }
                                else
                                {
                                    grouped_verifier::decodeSingleColBlockWordsAs<CB, NativeQuantisedMetadataReadForm::PerBlock>(
                                        w, mp, b, col, ww, ws, nullptr, &sb_idx, &sb_raw);
                                }
                                auto ev_fb = [&](unsigned r) __attribute__((always_inline)) -> float {
                                    const std::size_t gb = static_cast<std::size_t>(row_base + static_cast<unsigned>(r0) + r) * blocks + b;
                                    const int4 *a4 = reinterpret_cast<const int4 *>(ctx->rt_q8_c + gb * 32u);
                                    const int4 al = __ldg(a4), ah = __ldg(a4 + 1);
                                    int32_t d = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                                    d = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, d))));
                                    const float asc = __ldg(ctx->rt_q8_s + gb);
                                    if constexpr (kHasAsum)
                                    {
                                        return accumulate(
                                            singleScaleBlock(d, ws.s_lo, asc),
                                            singleScaleCorrection(static_cast<int32_t>(__ldg(ctx->rt_q8_asum + gb)), ws.s_hi, asc));
                                    }
                                    else
                                    {
                                        return singleScaleBlock(d, ws.s_lo, asc);
                                    }
                                };
                                p0 = __fadd_rn(p0, ev_fb(0u));
                                if (rc > 1) p1 = __fadd_rn(p1, ev_fb(1u));
                                if (rc > 2) p2 = __fadd_rn(p2, ev_fb(2u));
                                if (rc > 3) p3 = __fadd_rn(p3, ev_fb(3u));
                                if (--rem == 0u || b + 1u == blocks)
                                {
                                    a0 = __fadd_rn(a0, p0); p0 = 0.0f;
                                    if (rc > 1) { a1 = __fadd_rn(a1, p1); p1 = 0.0f; }
                                    if (rc > 2) { a2 = __fadd_rn(a2, p2); p2 = 0.0f; }
                                    if (rc > 3) { a3 = __fadd_rn(a3, p3); p3 = 0.0f; }
                                    rem = bps_eff;
                                }
                            }
                            if (tail_zero_fb)
                            {
                                a0 = __fadd_rn(a0, 0.0f);
                                if (rc > 1) a1 = __fadd_rn(a1, 0.0f);
                                if (rc > 2) a2 = __fadd_rn(a2, 0.0f);
                                if (rc > 3) a3 = __fadd_rn(a3, 0.0f);
                            }
                        }
                        const std::size_t sl0 = static_cast<std::size_t>(__shfl_sync(0xffffffffu, my_slot, r0 + 0));
                        const std::size_t sl1 = static_cast<std::size_t>(__shfl_sync(0xffffffffu, my_slot, r0 + 1));
                        const std::size_t sl2 = static_cast<std::size_t>(__shfl_sync(0xffffffffu, my_slot, r0 + 2));
                        const std::size_t sl3 = static_cast<std::size_t>(__shfl_sync(0xffffffffu, my_slot, r0 + 3));
                        if (do_pw_fb)
                        {
                            a0 = __fmul_rn(__shfl_sync(0xffffffffu, my_rw, r0 + 0), a0);
                            if (rc > 1) a1 = __fmul_rn(__shfl_sync(0xffffffffu, my_rw, r0 + 1), a1);
                            if (rc > 2) a2 = __fmul_rn(__shfl_sync(0xffffffffu, my_rw, r0 + 2), a2);
                            if (rc > 3) a3 = __fmul_rn(__shfl_sync(0xffffffffu, my_rw, r0 + 3), a3);
                        }
                        if (valid_col)
                        {
                            float *dst_out = ctx->dst_out;
                            const unsigned stride = static_cast<unsigned>(ctx->dst_stride_n);
                            dst_out[sl0 * stride + col] = a0;
                            if (rc > 1) dst_out[sl1 * stride + col] = a1;
                            if (rc > 2) dst_out[sl2 * stride + col] = a2;
                            if (rc > 3) dst_out[sl3 * stride + col] = a3;
                        }
                    }
                    continue;
                }

                if (r_cnt <= 4)
                {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    unsigned rem = bps_eff;
                    auto ev_dp4a = [&](unsigned b, int32_t l0, int32_t l1, int32_t l2, int32_t l3,
                                       int32_t h0, int32_t h1, int32_t h2, int32_t h3,
                                       float w_slo, float w_shi) __attribute__((always_inline)) {
                        auto ev_r = [&](unsigned r) __attribute__((always_inline)) -> float {
                            const std::size_t gb = static_cast<std::size_t>(row_base + r) * blocks + b;
                            const int4 *a4 = reinterpret_cast<const int4 *>(ctx->rt_q8_c + gb * 32u);
                            const int4 al = __ldg(a4), ah = __ldg(a4 + 1);
                            int32_t d = __dp4a(l3, al.w, __dp4a(l2, al.z, __dp4a(l1, al.y, __dp4a(l0, al.x, 0))));
                            d = __dp4a(h3, ah.w, __dp4a(h2, ah.z, __dp4a(h1, ah.y, __dp4a(h0, ah.x, d))));
                            const float asc = __ldg(ctx->rt_q8_s + gb);
                            if constexpr (kHasAsum)
                            {
                                return accumulate(
                                    singleScaleBlock(d, w_slo, asc),
                                    singleScaleCorrection(static_cast<int32_t>(__ldg(ctx->rt_q8_asum + gb)), w_shi, asc));
                            }
                            else
                            {
                                return singleScaleBlock(d, w_slo, asc);
                            }
                        };
                        p0 = __fadd_rn(p0, ev_r(0u));
                        if (r_cnt > 1) p1 = __fadd_rn(p1, ev_r(1u));
                        if (r_cnt > 2) p2 = __fadd_rn(p2, ev_r(2u));
                        if (r_cnt > 3) p3 = __fadd_rn(p3, ev_r(3u));
                        if (--rem == 0u || b + 1u == blocks)
                        {
                            a0 = __fadd_rn(a0, p0); p0 = 0.0f;
                            if (r_cnt > 1) { a1 = __fadd_rn(a1, p1); p1 = 0.0f; }
                            if (r_cnt > 2) { a2 = __fadd_rn(a2, p2); p2 = 0.0f; }
                            if (r_cnt > 3) { a3 = __fadd_rn(a3, p3); p3 = 0.0f; }
                            rem = bps_eff;
                        }
                    };

                    if constexpr (CB == 6u || CB == 7u)
                    {
                        const uint4 *p4_0 = reinterpret_cast<const uint4 *>(w.payload + static_cast<std::size_t>(col_base32) * 20u);
                        uint4 v0_cur = grouped_verifier::ldGlobalCsU4(p4_0 + lane);
                        uint4 v1_cur = (lane < 8u) ? grouped_verifier::ldGlobalCsU4(p4_0 + 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
                        uint16_t sc_cur = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + col);
                        uint16_t mn_cur = (kHasAsum && w.mins != nullptr) ? grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.mins) + col) : 0u;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint32_t *raw_p = reinterpret_cast<uint32_t *>(&wsh.s.w_u4[0][0]);
                            uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u), v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                            uint16_t sc_nxt = 0u, mn_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const std::size_t eb_n = static_cast<std::size_t>(b + 1u) * n + col_base32;
                                const uint4 *p4_n = reinterpret_cast<const uint4 *>(w.payload + eb_n * 20u);
                                v0_nxt = grouped_verifier::ldGlobalCsU4(p4_n + lane);
                                if (lane < 8u) v1_nxt = grouped_verifier::ldGlobalCsU4(p4_n + 32u + lane);
                                sc_nxt = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + eb_n + lane);
                                if constexpr (kHasAsum)
                                    if (w.mins != nullptr) mn_nxt = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.mins) + eb_n + lane);
                            }
                            reinterpret_cast<uint4 *>(raw_p)[lane] = v0_cur;
                            if (lane < 8u) reinterpret_cast<uint4 *>(raw_p)[32u + lane] = v1_cur;
                            __syncwarp(0xffffffffu);
                            const uint32_t *my5 = raw_p + lane * 5u;
                            const uint32_t ql0 = my5[0], ql1 = my5[1], ql2 = my5[2], ql3 = my5[3], qh = my5[4];
                            uint32_t l0 = (ql0 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 0u) & 0xFu);
                            uint32_t h0 = ((ql0 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 16u) & 0xFu);
                            uint32_t l1 = (ql1 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 4u) & 0xFu);
                            uint32_t h1 = ((ql1 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 20u) & 0xFu);
                            uint32_t l2 = (ql2 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 8u) & 0xFu);
                            uint32_t h2 = ((ql2 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 24u) & 0xFu);
                            uint32_t l3 = (ql3 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 12u) & 0xFu);
                            uint32_t h3 = ((ql3 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 28u) & 0xFu);
                            if constexpr (CB == 6u)
                            {
                                l0 = __vsub4(l0, 0x10101010u); h0 = __vsub4(h0, 0x10101010u);
                                l1 = __vsub4(l1, 0x10101010u); h1 = __vsub4(h1, 0x10101010u);
                                l2 = __vsub4(l2, 0x10101010u); h2 = __vsub4(h2, 0x10101010u);
                                l3 = __vsub4(l3, 0x10101010u); h3 = __vsub4(h3, 0x10101010u);
                            }
                            const auto ws = grouped_verifier::decodeBlockScaleOnce<CB>(sc_cur, mn_cur, 0u, 0u);
                            ev_dp4a(b, static_cast<int32_t>(l0), static_cast<int32_t>(l1), static_cast<int32_t>(l2), static_cast<int32_t>(l3),
                                       static_cast<int32_t>(h0), static_cast<int32_t>(h1), static_cast<int32_t>(h2), static_cast<int32_t>(h3),
                                       ws.s_lo, ws.s_hi);
                            __syncwarp(0xffffffffu);
                            v0_cur = v0_nxt; v1_cur = v1_nxt; sc_cur = sc_nxt; mn_cur = mn_nxt;
                        }
                    }
                    else if constexpr (CB == 4u || CB == 0u)
                    {
                        const uint4 *w_u4 = reinterpret_cast<const uint4 *>(w.payload);
                        const uint16_t *w_sc = static_cast<const uint16_t *>(w.scales);
                        uint4 v_cur = grouped_verifier::ldGlobalCsU4(w_u4 + col);
                        uint16_t sc_cur = grouped_verifier::ldGlobalCsU16(w_sc + col);
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint4 v_nxt = make_uint4(0u, 0u, 0u, 0u);
                            uint16_t sc_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const std::size_t e_n = static_cast<std::size_t>(b + 1u) * n + col;
                                v_nxt = grouped_verifier::ldGlobalCsU4(w_u4 + e_n);
                                sc_nxt = grouped_verifier::ldGlobalCsU16(w_sc + e_n);
                            }
                            uint32_t l0, h0, l1, h1, l2, h2, l3, h3;
                            if constexpr (CB == 4u)
                            {
                                nibble_lut_decode_word<4>(v_cur.x, l0, h0);
                                nibble_lut_decode_word<4>(v_cur.y, l1, h1);
                                nibble_lut_decode_word<4>(v_cur.z, l2, h2);
                                nibble_lut_decode_word<4>(v_cur.w, l3, h3);
                            }
                            else
                            {
                                l0 = __vsub4(v_cur.x & 0x0F0F0F0Fu, 0x08080808u); h0 = __vsub4((v_cur.x >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                                l1 = __vsub4(v_cur.y & 0x0F0F0F0Fu, 0x08080808u); h1 = __vsub4((v_cur.y >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                                l2 = __vsub4(v_cur.z & 0x0F0F0F0Fu, 0x08080808u); h2 = __vsub4((v_cur.z >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                                l3 = __vsub4(v_cur.w & 0x0F0F0F0Fu, 0x08080808u); h3 = __vsub4((v_cur.w >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                            }
                            const float w_slo = __half2float(__ushort_as_half(sc_cur));
                            ev_dp4a(b, static_cast<int32_t>(l0), static_cast<int32_t>(l1), static_cast<int32_t>(l2), static_cast<int32_t>(l3),
                                       static_cast<int32_t>(h0), static_cast<int32_t>(h1), static_cast<int32_t>(h2), static_cast<int32_t>(h3),
                                       w_slo, 0.0f);
                            v_cur = v_nxt; sc_cur = sc_nxt;
                        }
                    }
                    else // CB == 19u (Q8_0)
                    {
                        const uint4 *w_u4 = reinterpret_cast<const uint4 *>(w.payload);
                        const uint16_t *w_sc = static_cast<const uint16_t *>(w.scales);
                        const unsigned c0 = lane >> 1;
                        const unsigned h0 = lane & 1u;
                        const std::size_t eb0 = static_cast<std::size_t>(col_base32);
                        uint4 v0_cur = grouped_verifier::ldGlobalCsU4(w_u4 + eb0 * 2u + lane);
                        uint4 v1_cur = grouped_verifier::ldGlobalCsU4(w_u4 + eb0 * 2u + 32u + lane);
                        uint16_t sc_cur = grouped_verifier::ldGlobalCsU16(w_sc + col);
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint4 v0_nxt{}, v1_nxt{};
                            uint16_t sc_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const std::size_t eb_n = static_cast<std::size_t>(b + 1u) * n + col_base32;
                                v0_nxt = grouped_verifier::ldGlobalCsU4(w_u4 + eb_n * 2u + lane);
                                v1_nxt = grouped_verifier::ldGlobalCsU4(w_u4 + eb_n * 2u + 32u + lane);
                                sc_nxt = grouped_verifier::ldGlobalCsU16(w_sc + eb_n + lane);
                            }
                            wsh.s.w_u4[c0][h0 ^ (c0 & 1u)] = v0_cur;
                            wsh.s.w_u4[16u + c0][h0 ^ (c0 & 1u)] = v1_cur;
                            __syncwarp(0xffffffffu);
                            const uint4 lo = wsh.s.w_u4[lane][0u ^ (lane & 1u)];
                            const uint4 hi = wsh.s.w_u4[lane][1u ^ (lane & 1u)];
                            const float w_slo = __half2float(__ushort_as_half(sc_cur));
                            ev_dp4a(b, static_cast<int32_t>(lo.x), static_cast<int32_t>(lo.y), static_cast<int32_t>(lo.z), static_cast<int32_t>(lo.w),
                                       static_cast<int32_t>(hi.x), static_cast<int32_t>(hi.y), static_cast<int32_t>(hi.z), static_cast<int32_t>(hi.w),
                                       w_slo, 0.0f);
                            __syncwarp(0xffffffffu);
                            v0_cur = v0_nxt; v1_cur = v1_nxt; sc_cur = sc_nxt;
                        }
                    }

                    if (((blocks + bps_eff - 1u) / bps_eff) < static_cast<unsigned>(vctx->kb))
                    {
                        a0 = __fadd_rn(a0, 0.0f);
                        if (r_cnt > 1) a1 = __fadd_rn(a1, 0.0f);
                        if (r_cnt > 2) a2 = __fadd_rn(a2, 0.0f);
                        if (r_cnt > 3) a3 = __fadd_rn(a3, 0.0f);
                    }
                    const bool do_pw_dp = (vctx->do_preweight != 0);
                    const uint32_t my_slot = load_my_slot();
                    const float my_rw = (do_pw_dp && static_cast<int>(lane) < r_cnt)
                        ? __ldg(ctx->routing_weights_out + my_slot) : 1.0f;
                    const std::size_t sl0 = static_cast<std::size_t>(__shfl_sync(0xffffffffu, my_slot, 0));
                    const std::size_t sl1 = static_cast<std::size_t>(__shfl_sync(0xffffffffu, my_slot, 1));
                    const std::size_t sl2 = static_cast<std::size_t>(__shfl_sync(0xffffffffu, my_slot, 2));
                    const std::size_t sl3 = static_cast<std::size_t>(__shfl_sync(0xffffffffu, my_slot, 3));
                    if (do_pw_dp)
                    {
                        a0 = __fmul_rn(__shfl_sync(0xffffffffu, my_rw, 0), a0);
                        if (r_cnt > 1) a1 = __fmul_rn(__shfl_sync(0xffffffffu, my_rw, 1), a1);
                        if (r_cnt > 2) a2 = __fmul_rn(__shfl_sync(0xffffffffu, my_rw, 2), a2);
                        if (r_cnt > 3) a3 = __fmul_rn(__shfl_sync(0xffffffffu, my_rw, 3), a3);
                    }
                    float *dst_out = ctx->dst_out;
                    const unsigned stride = static_cast<unsigned>(ctx->dst_stride_n);
                    dst_out[sl0 * stride + col] = a0;
                    if (r_cnt > 1) dst_out[sl1 * stride + col] = a1;
                    if (r_cnt > 2) dst_out[sl2 * stride + col] = a2;
                    if (r_cnt > 3) dst_out[sl3 * stride + col] = a3;
                    continue;
                }

                // r_cnt >= 5: ZERO-BARRIER 1-PASS ldmatrix IMMA directly reading L1-hot rt_q8_c/s(/asum)
                // with exact bps >= 1 ordered K-partition reduction (strict 0-ULP for Fr=320 & Fr=640!).
                // Partition loop outside grp avoids holding phA/phB live (-8 regs, zero spills!).
                const bool has_hi = (r_cnt > 8);
                float alA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float alB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (has_hi)
                {
#pragma unroll
                    for (unsigned h = 0u; h < 2u; ++h)
#pragma unroll
                        for (unsigned q = 0u; q < 4u; ++q)
                            wsh.s.hi_acc[h][q][lane] = 0.0f;
                }
                const unsigned n_parts = (blocks + bps_eff - 1u) / bps_eff;
                const unsigned n_grp = has_hi ? 2u : 1u;
#pragma unroll 1
                for (unsigned p = 0u; p < n_parts; ++p)
                {
                    const unsigned b0 = p * bps_eff;
                    const unsigned b1 = min(blocks, b0 + bps_eff);
#pragma unroll 1
                    for (unsigned grp = 0u; grp < n_grp; ++grp)
                    {
                        float plA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float plB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        const unsigned r_off = grp * 8u;
#pragma unroll 1
                        for (unsigned b = b0; b < b1; ++b)
                        {
                            const std::size_t eb = static_cast<std::size_t>(b) * n + col_base32;
                            if constexpr (CB == 6u || CB == 7u)
                            {
                                uint32_t *raw_p = reinterpret_cast<uint32_t *>(&wsh.s.w_u4[0][0]);
                                const uint4 *p4 = reinterpret_cast<const uint4 *>(w.payload + eb * 20u);
                                reinterpret_cast<uint4 *>(raw_p)[lane] = grouped_verifier::ldGlobalCsU4(p4 + lane);
                                if (lane < 8u)
                                    reinterpret_cast<uint4 *>(raw_p)[32u + lane] = grouped_verifier::ldGlobalCsU4(p4 + 32u + lane);
                                const uint16_t sc_v = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + eb + lane);
                                const uint16_t mn_v = (kHasAsum && w.mins != nullptr)
                                    ? grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.mins) + eb + lane) : 0u;
                                __syncwarp(0xffffffffu);
                                const uint32_t *my5 = raw_p + lane * 5u;
                                const uint32_t ql0 = my5[0], ql1 = my5[1], ql2 = my5[2], ql3 = my5[3], qh = my5[4];
                                __syncwarp(0xffffffffu);
                                {
                                    uint32_t l0 = (ql0 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 0u) & 0xFu);
                                    uint32_t l1 = (ql1 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 4u) & 0xFu);
                                    uint32_t l2 = (ql2 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 8u) & 0xFu);
                                    uint32_t l3 = (ql3 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 12u) & 0xFu);
                                    if constexpr (CB == 6u)
                                    {
                                        l0 = __vsub4(l0, 0x10101010u); l1 = __vsub4(l1, 0x10101010u);
                                        l2 = __vsub4(l2, 0x10101010u); l3 = __vsub4(l3, 0x10101010u);
                                    }
                                    wsh.s.w_u4[lane][0u ^ (lane & 1u)] = make_uint4(l0, l1, l2, l3);
                                }
                                {
                                    uint32_t h0 = ((ql0 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 16u) & 0xFu);
                                    uint32_t h1 = ((ql1 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 20u) & 0xFu);
                                    uint32_t h2 = ((ql2 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 24u) & 0xFu);
                                    uint32_t h3 = ((ql3 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 28u) & 0xFu);
                                    if constexpr (CB == 6u)
                                    {
                                        h0 = __vsub4(h0, 0x10101010u); h1 = __vsub4(h1, 0x10101010u);
                                        h2 = __vsub4(h2, 0x10101010u); h3 = __vsub4(h3, 0x10101010u);
                                    }
                                    wsh.s.w_u4[lane][1u ^ (lane & 1u)] = make_uint4(h0, h1, h2, h3);
                                }
                                const auto ws = grouped_verifier::decodeBlockScaleOnce<CB>(sc_v, mn_v, 0u, 0u);
                                wsh.s.w_slo[lane] = ws.s_lo;
                                if constexpr (kHasAsum)
                                    wsh.s.w_shi[lane] = ws.s_hi;
                            }
                            else if constexpr (CB == 4u || CB == 0u)
                            {
                                const uint4 v = grouped_verifier::ldGlobalCsU4(reinterpret_cast<const uint4 *>(w.payload) + eb + lane);
                                const uint16_t sc_v = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + eb + lane);
                                uint32_t l0, h0, l1, h1, l2, h2, l3, h3;
                                if constexpr (CB == 4u)
                                {
                                    nibble_lut_decode_word<4>(v.x, l0, h0);
                                    nibble_lut_decode_word<4>(v.y, l1, h1);
                                    nibble_lut_decode_word<4>(v.z, l2, h2);
                                    nibble_lut_decode_word<4>(v.w, l3, h3);
                                }
                                else
                                {
                                    l0 = __vsub4(v.x & 0x0F0F0F0Fu, 0x08080808u); h0 = __vsub4((v.x >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                                    l1 = __vsub4(v.y & 0x0F0F0F0Fu, 0x08080808u); h1 = __vsub4((v.y >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                                    l2 = __vsub4(v.z & 0x0F0F0F0Fu, 0x08080808u); h2 = __vsub4((v.z >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                                    l3 = __vsub4(v.w & 0x0F0F0F0Fu, 0x08080808u); h3 = __vsub4((v.w >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                                }
                                wsh.s.w_u4[lane][0u ^ (lane & 1u)] = make_uint4(l0, l1, l2, l3);
                                wsh.s.w_u4[lane][1u ^ (lane & 1u)] = make_uint4(h0, h1, h2, h3);
                                wsh.s.w_slo[lane] = __half2float(__ushort_as_half(sc_v));
                            }
                            else // CB == 19u (Q8_0)
                            {
                                const unsigned c0 = lane >> 1;
                                const unsigned h0 = lane & 1u;
                                const uint4 *w_u4 = reinterpret_cast<const uint4 *>(w.payload);
                                wsh.s.w_u4[c0][h0 ^ (c0 & 1u)] = grouped_verifier::ldGlobalCsU4(w_u4 + eb * 2u + lane);
                                wsh.s.w_u4[16u + c0][h0 ^ (c0 & 1u)] = grouped_verifier::ldGlobalCsU4(w_u4 + eb * 2u + 32u + lane);
                                const uint16_t sc_v = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + eb + lane);
                                wsh.s.w_slo[lane] = __half2float(__ushort_as_half(sc_v));
                            }
                            __syncwarp(0xffffffffu);

                            const unsigned lane_row = lane >> 2, kword = lane & 3u;
                            const unsigned r_c0 = kword * 2u, r_c1 = r_c0 + 1u;
                            const unsigned Fr_w = blocks * 8u;
                            const auto *act_w = reinterpret_cast<const uint32_t *>(ctx->rt_q8_c);
                            const float my_sc = (static_cast<int>(lane) < r_cnt)
                                ? __ldg(ctx->rt_q8_s + static_cast<std::size_t>(row_base + lane) * blocks + b) : 0.0f;
                            const int32_t my_sm = (kHasAsum && static_cast<int>(lane) < r_cnt)
                                ? static_cast<int32_t>(__ldg(ctx->rt_q8_asum + static_cast<std::size_t>(row_base + lane) * blocks + b)) : 0;
                            const uint32_t wA_addr = static_cast<uint32_t>(
                                __cvta_generic_to_shared(&wsh.s.w_u4[lane & 15u][(lane >> 4) ^ (lane & 1u)]));
                            const unsigned r_idx = static_cast<unsigned>(min(static_cast<int>(lane_row + r_off), r_cnt - 1));
                            const std::size_t ao = static_cast<std::size_t>(row_base + r_idx) * Fr_w + b * 8u + kword;
                            const uint32_t xb[2] = {__ldg(act_w + ao), __ldg(act_w + ao + 4u)};
                            const float sc0 = __shfl_sync(0xffffffffu, my_sc, r_off + r_c0);
                            const float sc1 = __shfl_sync(0xffffffffu, my_sc, r_off + r_c1);
                            const int32_t s0 = kHasAsum ? __shfl_sync(0xffffffffu, my_sm, r_off + r_c0) : 0;
                            const int32_t s1 = kHasAsum ? __shfl_sync(0xffffffffu, my_sm, r_off + r_c1) : 0;
                            auto rh = [&](uint32_t wa_a, unsigned co, float (&pl)[4])
                                __attribute__((always_inline)) {
                                uint32_t wa[4];
                                grouped_verifier::verifierLdmatrixX4(wa, wa_a);
                                grouped_verifier::DecodedVerifierBlockScale ws0{}, ws1{};
                                ws0.s_lo = wsh.s.w_slo[co + lane_row];
                                ws1.s_lo = wsh.s.w_slo[co + lane_row + 8u];
                                if constexpr (kHasAsum)
                                {
                                    ws0.s_hi = wsh.s.w_shi[co + lane_row];
                                    ws1.s_hi = wsh.s.w_shi[co + lane_row + 8u];
                                }
                                int32_t d[4] = {0, 0, 0, 0};
                                grouped_verifier::mmaM16N8K32(d, wa, xb);
                                pl[0] = __fadd_rn(pl[0], grouped_verifier::evalReducedTermsPreDecoded<CB>(d[0], 0, sc0, ws0, s0, 0, 0, 0));
                                pl[1] = __fadd_rn(pl[1], grouped_verifier::evalReducedTermsPreDecoded<CB>(d[1], 0, sc1, ws0, s1, 0, 0, 0));
                                pl[2] = __fadd_rn(pl[2], grouped_verifier::evalReducedTermsPreDecoded<CB>(d[2], 0, sc0, ws1, s0, 0, 0, 0));
                                pl[3] = __fadd_rn(pl[3], grouped_verifier::evalReducedTermsPreDecoded<CB>(d[3], 0, sc1, ws1, s1, 0, 0, 0));
                            };
                            rh(wA_addr, 0u, plA);
                            rh(wA_addr + 512u, 16u, plB);
                            __syncwarp(0xffffffffu);
                        }
                        if (grp == 0u)
                        {
                            alA[0] = __fadd_rn(alA[0], plA[0]); alA[1] = __fadd_rn(alA[1], plA[1]);
                            alA[2] = __fadd_rn(alA[2], plA[2]); alA[3] = __fadd_rn(alA[3], plA[3]);
                            alB[0] = __fadd_rn(alB[0], plB[0]); alB[1] = __fadd_rn(alB[1], plB[1]);
                            alB[2] = __fadd_rn(alB[2], plB[2]); alB[3] = __fadd_rn(alB[3], plB[3]);
                        }
                        else
                        {
                            wsh.s.hi_acc[0][0][lane] = __fadd_rn(wsh.s.hi_acc[0][0][lane], plA[0]);
                            wsh.s.hi_acc[0][1][lane] = __fadd_rn(wsh.s.hi_acc[0][1][lane], plA[1]);
                            wsh.s.hi_acc[0][2][lane] = __fadd_rn(wsh.s.hi_acc[0][2][lane], plA[2]);
                            wsh.s.hi_acc[0][3][lane] = __fadd_rn(wsh.s.hi_acc[0][3][lane], plA[3]);
                            wsh.s.hi_acc[1][0][lane] = __fadd_rn(wsh.s.hi_acc[1][0][lane], plB[0]);
                            wsh.s.hi_acc[1][1][lane] = __fadd_rn(wsh.s.hi_acc[1][1][lane], plB[1]);
                            wsh.s.hi_acc[1][2][lane] = __fadd_rn(wsh.s.hi_acc[1][2][lane], plB[2]);
                            wsh.s.hi_acc[1][3][lane] = __fadd_rn(wsh.s.hi_acc[1][3][lane], plB[3]);
                        }
                    }
                }

                const bool tail_zero_imma = (n_parts < static_cast<unsigned>(vctx->kb));
                if (tail_zero_imma)
                {
#pragma unroll
                    for (unsigned q = 0u; q < 4u; ++q)
                    {
                        alA[q] = __fadd_rn(alA[q], 0.0f);
                        alB[q] = __fadd_rn(alB[q], 0.0f);
                    }
                }
                // tr[0..7] sits at bytes [0..1024), strictly disjoint from s.hi_acc at [1280..2304)!
                const unsigned lane_row = lane >> 2;
                const unsigned r_c0 = (lane & 3u) * 2u, r_c1 = r_c0 + 1u;
                wsh.tr[r_c0][lane_row]       = alA[0]; wsh.tr[r_c1][lane_row]       = alA[1];
                wsh.tr[r_c0][lane_row + 8u]  = alA[2]; wsh.tr[r_c1][lane_row + 8u]  = alA[3];
                wsh.tr[r_c0][16u + lane_row] = alB[0]; wsh.tr[r_c1][16u + lane_row] = alB[1];
                wsh.tr[r_c0][24u + lane_row] = alB[2]; wsh.tr[r_c1][24u + lane_row] = alB[3];
                if (has_hi)
                {
                    float hA0 = wsh.s.hi_acc[0][0][lane], hA1 = wsh.s.hi_acc[0][1][lane];
                    float hA2 = wsh.s.hi_acc[0][2][lane], hA3 = wsh.s.hi_acc[0][3][lane];
                    float hB0 = wsh.s.hi_acc[1][0][lane], hB1 = wsh.s.hi_acc[1][1][lane];
                    float hB2 = wsh.s.hi_acc[1][2][lane], hB3 = wsh.s.hi_acc[1][3][lane];
                    if (tail_zero_imma)
                    {
                        hA0 = __fadd_rn(hA0, 0.0f); hA1 = __fadd_rn(hA1, 0.0f);
                        hA2 = __fadd_rn(hA2, 0.0f); hA3 = __fadd_rn(hA3, 0.0f);
                        hB0 = __fadd_rn(hB0, 0.0f); hB1 = __fadd_rn(hB1, 0.0f);
                        hB2 = __fadd_rn(hB2, 0.0f); hB3 = __fadd_rn(hB3, 0.0f);
                    }
                    __syncwarp(0xffffffffu);
                    wsh.tr[r_c0 + 8u][lane_row]       = hA0; wsh.tr[r_c1 + 8u][lane_row]       = hA1;
                    wsh.tr[r_c0 + 8u][lane_row + 8u]  = hA2; wsh.tr[r_c1 + 8u][lane_row + 8u]  = hA3;
                    wsh.tr[r_c0 + 8u][16u + lane_row] = hB0; wsh.tr[r_c1 + 8u][16u + lane_row] = hB1;
                    wsh.tr[r_c0 + 8u][24u + lane_row] = hB2; wsh.tr[r_c1 + 8u][24u + lane_row] = hB3;
                }
                __syncwarp(0xffffffffu);
                const bool do_pw_im = (vctx->do_preweight != 0);
                const uint32_t my_slot = load_my_slot();
                const float my_rw = (do_pw_im && static_cast<int>(lane) < r_cnt)
                    ? __ldg(ctx->routing_weights_out + my_slot) : 1.0f;
                float *dst_out = ctx->dst_out;
                const unsigned stride = static_cast<unsigned>(vctx->dst_stride_n);
#pragma unroll 1
                for (int r = 0; r < r_cnt; ++r)
                {
                    const std::size_t sl = static_cast<std::size_t>(__shfl_sync(0xffffffffu, my_slot, r));
                    float v = wsh.tr[r][lane];
                    if (do_pw_im) v = __fmul_rn(__shfl_sync(0xffffffffu, my_rw, r), v);
                    dst_out[sl * stride + col] = v;
                }
                __syncwarp(0xffffffffu);
            }
        }
#endif

        /**
         * @brief Phase 3b dynamic work-stealing Shared (non-Q8) + Local Routed Down
         *        (Zero-Barrier Independent-Warp `32`-col `CB in {0,4,6,7,19}` + `128`-col coalesced,
         *         exact arbitrary `bps >= 1`, fused `Preweighted` `__fmul_rn`!).
         *
         * Eliminates `Phase 3c` (`phaseMappedPostScaleAndZero` + `grid.sync()`) completely on all
         * specialized shards by fusing `Preweighted` scaling into both the zero-barrier `32`-col
         * and `128`-col fast paths as well as L1-hot fallback!
         */
        template <PrefillHCFFNCodebookShard Shard>
        __device__ __forceinline__ void phaseMappedRoutedDownFast(
            const MappedGroupedVerifierHCFFNInvocation &inv,
            MappedBankCache &mapped_bank_sh,
            gv::VerifierHCFFNShared &sh,
            bool rt_asum_ok)
        {
            constexpr bool kAllowNonQ8SharedDown =
                (Shard != PrefillHCFFNCodebookShard::ShardQ45a) &&
                (Shard != PrefillHCFFNCodebookShard::ShardQ45b) &&
                (Shard != PrefillHCFFNCodebookShard::ShardIQa) &&
                (Shard != PrefillHCFFNCodebookShard::ShardIQb) &&
                (Shard != PrefillHCFFNCodebookShard::ShardIQc);
            constexpr bool kAlwaysPreQ8 = !kAllowNonQ8SharedDown;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            constexpr bool kShardHasWarpDown =
                (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                 Shard == PrefillHCFFNCodebookShard::ShardHomA1);
            int warp_dn_cb = -1;
            if constexpr (kShardHasWarpDown)
            {
                const bool need_non_q8_sh_chk = kAllowNonQ8SharedDown &&
                    (inv.shared_intermediate > 0 && inv.shared_output != nullptr) &&
                    (inv.shared_down.weights.codebook_id != 19u);
                if (!need_non_q8_sh_chk && ((inv.hidden & 31) == 0))
                {
                    const std::uint64_t dm = inv.routed_down_codebook_mask;
                    if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                                  Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                    {
                        if (dm == (1ULL << 7) && rt_asum_ok) warp_dn_cb = 7;
                        else if (dm == (1ULL << 19)) warp_dn_cb = 19;
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                    {
                        if (dm == (1ULL << 19)) warp_dn_cb = 19;
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                                       Shard == PrefillHCFFNCodebookShard::ShardIQb)
                    {
                        if (dm == (1ULL << 6)) warp_dn_cb = 6;
                        else if (dm == (1ULL << 4)) warp_dn_cb = 4;
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                    {
                        if (dm == (1ULL << 4)) warp_dn_cb = 4;
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                    {
                        if (dm == (1ULL << 0)) warp_dn_cb = 0;
                        else if (dm == (1ULL << 6)) warp_dn_cb = 6;
                    }
                }
            }
            if (warp_dn_cb >= 0)
            {
                if (threadIdx.x == 0u)
                {
                    auto *sbp = static_cast<unsigned char *>(inv.scratch);
                    auto &ctx = *reinterpret_cast<MappedWarpDownCtx *>(
                        reinterpret_cast<unsigned char *>(&sh.proj) + 23040u);
                    const auto *rt_exp = mapped_bank_sh.rt_exp;
                    ctx.down_desc_base = rt_exp
                        ? reinterpret_cast<const unsigned char *>(&rt_exp[0].down)
                        : reinterpret_cast<const unsigned char *>(inv.direct_down_descs);
                    ctx.down_desc_stride = rt_exp
                        ? static_cast<std::uint32_t>(sizeof(*rt_exp))
                        : static_cast<std::uint32_t>(sizeof(DeviceNativeQuantisedMatrixDesc));
                    ctx.ctrs = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]);
                    ctx.active_experts = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13]);
                    ctx.expert_counts = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11]);
                    ctx.expert_offsets = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12]);
                    ctx.rt_q8_c = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[15]);
                    ctx.rt_q8_s = reinterpret_cast<const float *>(sbp + inv.scratch_off[16]);
                    ctx.rt_q8_asum = rt_asum_ok ? reinterpret_cast<const std::int16_t *>(sbp + inv.scratch_off[0]) : nullptr;
                    ctx.routing_weights_out = inv.routing_weights_out;
                    ctx.dst_out = inv.route_partials;
                    const unsigned rt_blocks_dn = static_cast<unsigned>(inv.routed_intermediate) >> 5;
                    const unsigned rt_kb_dn = static_cast<unsigned>(inv.routed_down_k_partitions);
                    ctx.kb = rt_kb_dn;
                    ctx.bps = (rt_blocks_dn + rt_kb_dn - 1u) / rt_kb_dn;
                    ctx.dst_stride_n = inv.hidden;
                    ctx.top_k = inv.top_k;
                    ctx.do_preweight = (inv.route_publication == MappedRoutePublicationMode::Preweighted) ? 1 : 0;
                    ctx.d32_w = inv.hidden >> 5;
                    ctx.tot_w = ctx.ctrs[0] * ctx.d32_w;
                }
                __syncthreads();
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                              Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                {
                    if (warp_dn_cb == 7) mappedWarpDown32Loop<7>(&sh.proj);
                    else mappedWarpDown32Loop<19>(&sh.proj);
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                {
                    mappedWarpDown32Loop<19>(&sh.proj);
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQb)
                {
                    if (warp_dn_cb == 6) mappedWarpDown32Loop<6>(&sh.proj);
                    else mappedWarpDown32Loop<4>(&sh.proj);
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                {
                    if (warp_dn_cb == 0) mappedWarpDown32Loop<0>(&sh.proj);
                    else mappedWarpDown32Loop<6>(&sh.proj);
                }
                return;
            }
            constexpr bool kShardCan128 =
                (Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQd ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                 Shard == PrefillHCFFNCodebookShard::ShardHomA2);
#else
            (void)rt_asum_ok;
            constexpr bool kShardCan128 =
                (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                 Shard == PrefillHCFFNCodebookShard::ShardHomA2);
#endif
            if (threadIdx.x == 0u)
            {
                const bool use_128_loc = kShardCan128 && ((inv.hidden & 127) == 0);
                auto *ctrs = reinterpret_cast<std::int32_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                const int d256 = static_cast<int>((static_cast<unsigned>(inv.hidden) + 255u) >> 8);
                const int rt_dn_tiles = use_128_loc ? (inv.hidden >> 7) : d256;
                int sh_tasks = 0;
                if constexpr (kAllowNonQ8SharedDown)
                {
                    const bool need_non_q8_sh = (inv.shared_intermediate > 0 && inv.shared_output != nullptr) &&
                        (inv.shared_down.weights.codebook_id != 19u);
                    sh_tasks = need_non_q8_sh ? d256 : 0;
                }
                const int rt_tasks = ctrs[0] * rt_dn_tiles;
                sh.loop_meta[0] = rt_dn_tiles;
                sh.loop_meta[1] = sh_tasks;
                sh.loop_meta[2] = sh_tasks + rt_tasks;
                sh.loop_meta[3] = (sh_tasks + rt_tasks > 0) ? atomicAdd(&ctrs[2], 1) : 0;
                const unsigned rt_blocks_dn = static_cast<unsigned>(inv.routed_intermediate) >> 5;
                const unsigned rt_kb_dn = static_cast<unsigned>(inv.routed_down_k_partitions);
                sh.loop_meta[4] = static_cast<int>((rt_blocks_dn + rt_kb_dn - 1u) / rt_kb_dn);
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    *reinterpret_cast<DeviceNativeQuantisedMatrixDesc *>(mapped_bank_sh.sh_gu_proj_bytes) =
                        inv.shared_down.weights;
                }
            }
            __syncthreads();
#pragma unroll 1
            while (sh.loop_meta[3] < sh.loop_meta[2])
            {
                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                const int task = sh.loop_meta[3];
                const bool is_sh = kAllowNonQ8SharedDown && (task < sh.loop_meta[1]);
                if (threadIdx.x == 0u)
                {
                    sh.loop_meta[5] = 0;
                    sh.loop_meta[6] = 0;
                }
                __syncthreads();
                if (!is_sh)
                {
                    if constexpr (kShardCan128)
                    {
                        if ((inv.hidden & 127) == 0)
                        {
                            if (threadIdx.x == 0u)
                            {
                                const auto *rt_exp = mapped_bank_sh.rt_exp;
                                const int rt_dn_tiles = sh.loop_meta[0];
                                const int rt_task = kAllowNonQ8SharedDown ? (sh.loop_meta[3] - sh.loop_meta[1]) : sh.loop_meta[3];
                                const int ae = rt_task / rt_dn_tiles;
                                const int col_tile = rt_task - ae * rt_dn_tiles;
                                const std::int32_t eid = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                                const int r_cnt = static_cast<int>(reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                                if (r_cnt <= 4)
                                {
                                    const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                                    const DeviceNativeQuantisedMatrixDesc *w_dn = rt_exp ? &rt_exp[eid].down : &inv.direct_down_descs[eid];
                                    const std::uint32_t cb = w_dn->codebook_id;
                                    int kind = 0;
                                    if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                                                  Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                                    {
                                        if (cb == 19u) kind = 19;
                                        else if (cb == 7u) kind = 7;
                                    }
                                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                                    {
                                        if (cb == 8u) kind = 8;
                                    }
                                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                                                       Shard == PrefillHCFFNCodebookShard::ShardIQb)
                                    {
                                        if (cb == 4u) kind = 4;
                                        else if (cb == 6u) kind = 6;
                                    }
                                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                                                       Shard == PrefillHCFFNCodebookShard::ShardIQc)
                                    {
                                        if (cb == 26u) kind = 26;
                                        else if (cb == 4u) kind = 4;
                                    }
                                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                                    {
                                        if (cb == 4u) kind = 4;
                                    }
                                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
                                    {
                                        if (cb == 26u) kind = 26;
                                    }
                                    if (kind != 0)
                                    {
                                        auto &a = *reinterpret_cast<MappedDown128Args *>(mapped_bank_sh.phase3_args);
                                        a.w = w_dn;
                                        a.packed_rows = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                                        a.rt_q8_c = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[15]);
                                        a.rt_q8_s = reinterpret_cast<const float *>(sbp + inv.scratch_off[16]);
                                        a.routing_weights_out = inv.routing_weights_out;
                                        a.dst_out = inv.route_partials;
                                        a.col_base128 = static_cast<unsigned>(col_tile) << 7;
                                        a.row_base = start;
                                        a.kb = static_cast<unsigned>(inv.routed_down_k_partitions);
                                        a.bps = static_cast<unsigned>(sh.loop_meta[4]);
                                        a.r_cnt = r_cnt;
                                        a.dst_stride_n = inv.hidden;
                                        a.top_k = inv.top_k;
                                        a.do_preweight = (inv.route_publication == MappedRoutePublicationMode::Preweighted) ? 1 : 0;
                                        sh.loop_meta[6] = kind;
                                        sh.loop_meta[5] = 1;
                                    }
                                }
                            }
                            __syncthreads();
                            const int kind = sh.loop_meta[6];
                            if (kind != 0)
                            {
                                const auto *a_ptr = reinterpret_cast<const MappedDown128Args *>(mapped_bank_sh.phase3_args);
                                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                                              Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                                {
                                    if (kind == 19) mappedDirectDownCoalesced128PreQ8<19, true>(a_ptr, &sh.proj);
                                    else mappedDirectDownCoalesced128PreQ8<7, false>(a_ptr, &sh.proj);
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                                {
                                    mappedDirectDownCoalesced128PreQ8<8, false>(a_ptr, &sh.proj);
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                                                   Shard == PrefillHCFFNCodebookShard::ShardIQb)
                                {
                                    if (kind == 4) mappedDirectDownCoalesced128PreQ8<4, true>(a_ptr, &sh.proj);
                                    else mappedDirectDownCoalesced128PreQ8<6, true>(a_ptr, &sh.proj);
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                                                   Shard == PrefillHCFFNCodebookShard::ShardIQc)
                                {
                                    if (kind == 26) mappedDirectDownCoalesced128PreQ8<26, true>(a_ptr, &sh.proj);
                                    else mappedDirectDownCoalesced128PreQ8<4, true>(a_ptr, &sh.proj);
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                                {
                                    mappedDirectDownCoalesced128PreQ8<4, true>(a_ptr, &sh.proj);
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
                                {
                                    mappedDirectDownCoalesced128PreQ8<26, true>(a_ptr, &sh.proj);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                if (sh.loop_meta[5] == 0)
                {
                    const int cur_task = sh.loop_meta[3];
                    const bool is_sh_cur = kAllowNonQ8SharedDown && (cur_task < sh.loop_meta[1]);
                    bool run_256 = true;
                    unsigned col_b = 0u;
                    int r_cnt = 0;
                    const DeviceNativeQuantisedMatrixDesc *d_ptr = nullptr;
                    const std::int32_t *pk_v = nullptr;
                    const void *act_p0 = nullptr;
                    const void *act_p1 = nullptr;
                    unsigned row_base = 0u;
                    int inter_dim = inv.routed_intermediate;
                    float *out_v = inv.route_partials;
                    if constexpr (kAllowNonQ8SharedDown)
                    {
                        if (is_sh_cur)
                        {
                            auto *sb2 = static_cast<unsigned char *>(inv.scratch);
                            const int lr_b = sh.loop_meta[7];
                            r_cnt = lr_b;
                            d_ptr = (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                                ? reinterpret_cast<const DeviceNativeQuantisedMatrixDesc *>(mapped_bank_sh.sh_gu_proj_bytes)
                                : &inv.shared_down.weights;
                            col_b = static_cast<unsigned>(cur_task * 256);
                            const float *sh_g = reinterpret_cast<const float *>(sb2 + inv.scratch_off[0]);
                            act_p0 = sh_g;
                            act_p1 = sh_g + static_cast<std::size_t>(lr_b) * static_cast<unsigned>(inv.shared_intermediate);
                            inter_dim = inv.shared_intermediate;
                            out_v = inv.shared_output;
                        }
                    }
                    if (!is_sh_cur)
                    {
                        const int rt_dn_tiles = sh.loop_meta[0];
                        const int rt_task = kAllowNonQ8SharedDown ? (cur_task - sh.loop_meta[1]) : cur_task;
                        const int ae = rt_task / rt_dn_tiles;
                        const int col_tile = rt_task - ae * rt_dn_tiles;
                        const bool use_128_rt = kShardCan128 && ((inv.hidden & 127) == 0);
                        run_256 = (!use_128_rt) || ((col_tile & 1) == 0);
                        if (run_256)
                        {
                            auto *sb2 = static_cast<unsigned char *>(inv.scratch);
                            const std::int32_t eid = reinterpret_cast<std::int32_t *>(sb2 + inv.scratch_off[13])[ae];
                            r_cnt = static_cast<int>(reinterpret_cast<std::uint32_t *>(sb2 + inv.scratch_off[11])[eid]);
                            const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sb2 + inv.scratch_off[12])[eid];
                            const auto *rt_exp = mapped_bank_sh.rt_exp;
                            d_ptr = rt_exp ? &rt_exp[eid].down : &inv.direct_down_descs[eid];
                            pk_v = reinterpret_cast<std::int32_t *>(sb2 + inv.scratch_off[14]) + 8 + start;
                            act_p0 = sb2 + inv.scratch_off[15];
                            act_p1 = sb2 + inv.scratch_off[16];
                            row_base = start;
                            col_b = use_128_rt
                                ? (static_cast<unsigned>(col_tile) << 7)
                                : (static_cast<unsigned>(col_tile) << 8);
                        }
                    }
                    if (run_256)
                    {
                        constexpr bool kDownFallbackMma =
                            (Shard != PrefillHCFFNCodebookShard::ShardQ45a) &&
                            (Shard != PrefillHCFFNCodebookShard::ShardQ45b) &&
                            (Shard != PrefillHCFFNCodebookShard::ShardQ6) &&
                            (Shard != PrefillHCFFNCodebookShard::ShardIQa) &&
                            (Shard != PrefillHCFFNCodebookShard::ShardIQb) &&
                            (Shard != PrefillHCFFNCodebookShard::ShardIQd) &&
                            (Shard != PrefillHCFFNCodebookShard::ShardHomA1);
                        gv::dispatchVerifierDirectDownFromF32<Shard, kDownFallbackMma, true, kAlwaysPreQ8>(
                            *d_ptr, col_b, r_cnt, is_sh_cur ? nullptr : pk_v,
                            act_p0, act_p1, kAlwaysPreQ8 || (!is_sh_cur), row_base,
                            inter_dim, sh.proj, out_v, inv.hidden, !is_sh_cur,
                            inv.top_k, is_sh_cur ? 1u : static_cast<unsigned>(gv::readLmFresh(sh.loop_meta, 4)));
                        if (!is_sh_cur && inv.route_publication == MappedRoutePublicationMode::Preweighted)
                        {
                            auto *sb_pw = static_cast<unsigned char *>(inv.scratch);
                            const int rt_dn_t = sh.loop_meta[0];
                            const int rt_tk = kAllowNonQ8SharedDown ? (sh.loop_meta[3] - sh.loop_meta[1]) : sh.loop_meta[3];
                            const int ae_pw = rt_tk / rt_dn_t;
                            const int ct_pw = rt_tk - ae_pw * rt_dn_t;
                            const bool u128 = kShardCan128 && ((inv.hidden & 127) == 0);
                            const unsigned col_pw = (u128 ? (static_cast<unsigned>(ct_pw) << 7)
                                                          : (static_cast<unsigned>(ct_pw) << 8)) + threadIdx.x;
                            if (col_pw < static_cast<unsigned>(inv.hidden))
                            {
                                const std::int32_t eid_pw = reinterpret_cast<std::int32_t *>(sb_pw + inv.scratch_off[13])[ae_pw];
                                const int rc_pw = static_cast<int>(reinterpret_cast<std::uint32_t *>(sb_pw + inv.scratch_off[11])[eid_pw]);
                                const std::uint32_t st_pw = reinterpret_cast<std::uint32_t *>(sb_pw + inv.scratch_off[12])[eid_pw];
                                const std::int32_t *pk_pw = reinterpret_cast<std::int32_t *>(sb_pw + inv.scratch_off[14]) + 8 + st_pw;
#pragma unroll 1
                                for (int r0 = 0; r0 < rc_pw; ++r0)
                                {
                                    const int32_t pk = __ldg(pk_pw + r0);
                                    const std::size_t rs = static_cast<std::size_t>(pk >> 8) * static_cast<unsigned>(inv.top_k) +
                                                           static_cast<unsigned>(pk & 0xFF);
                                    float *p = inv.route_partials + rs * static_cast<unsigned>(inv.hidden) + col_pw;
                                    *p = __fmul_rn(__ldg(inv.routing_weights_out + rs), *p);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0u)
                {
                    auto *ctrs = reinterpret_cast<std::int32_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                    sh.loop_meta[3] = atomicAdd(&ctrs[2], 1);
                }
                __syncthreads();
            }
        }

        /**
         * @brief Register-lean 0-ULP bps-general `Q8_0` Shared Down (`bps >= 1`, 0B spills).
         */
        static __device__ __forceinline__ void mappedVerifierSharedQ8DownLeafBps64(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base_cta,
            int live_rows,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            unsigned act_row_stride,
            unsigned scale_row_stride,
            unsigned bps,
            float *__restrict__ dst_out,
            int dst_stride_n)
        {
            const unsigned bps_eff = max(1u, bps);
#pragma unroll 1
            for (int r = 0; r < live_rows; ++r)
            {
                const unsigned col = col_base_cta + ((threadIdx.x >> 5) << 3) + ((threadIdx.x & 31u) >> 1);
                const unsigned hp = threadIdx.x & 1u;
                const bool active = ((threadIdx.x & 16u) == 0u) && (col < static_cast<unsigned>(w.n));
                float s0 = 0.0f;
                float p0 = 0.0f;
                unsigned in_p = 0u;
                const unsigned blks = static_cast<unsigned>(w.blocks_per_row);
#pragma unroll 1
                for (unsigned b = 0u; b < blks; ++b)
                {
                    int32_t d0 = 0;
                    float ws = 0.0f;
                    if (active)
                    {
                        const std::size_t elem = static_cast<std::size_t>(b) * static_cast<unsigned>(w.n) + col;
                        const auto *wp = reinterpret_cast<const int32_t *>(w.payload + (elem << 5)) + (hp << 2);
                        const auto *ap = reinterpret_cast<const int32_t *>(
                            act_codes + static_cast<unsigned>(r) * act_row_stride + (b << 5)) + (hp << 2);
                        d0 = __dp4a(wp[0], ap[0], d0);
                        d0 = __dp4a(wp[1], ap[1], d0);
                        d0 = __dp4a(wp[2], ap[2], d0);
                        d0 = __dp4a(wp[3], ap[3], d0);
                        if (hp == 0u)
                            ws = __half2float(__ushort_as_half(static_cast<const uint16_t *>(w.scales)[elem]));
                    }
                    d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
                    if (hp == 0u)
                    {
                        p0 = __fadd_rn(p0, device_native_quantised_contract::singleScaleBlock(
                            d0, ws, act_scales[static_cast<unsigned>(r) * scale_row_stride + b]));
                        if (++in_p == bps_eff || b + 1u == blks)
                        {
                            s0 = __fadd_rn(s0, p0);
                            p0 = 0.0f;
                            in_p = 0u;
                        }
                    }
                }
                if (hp == 0u && active)
                    dst_out[static_cast<std::size_t>(r) * dst_stride_n + col] = s0;
            }
            __syncthreads();
        }
    } // namespace detail

    /**
     * @brief Persistent cooperative CUDA Region-1 TieredOverlay Continuation M = 1..16
     *        Grouped Verifier HC+MoE FFN megakernel.
     */
    template <PrefillHCFFNCodebookShard Shard>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    __global__ __launch_bounds__(256, 1)
#else
    __global__ __launch_bounds__(256, Shard == PrefillHCFFNCodebookShard::GeneralCompat ? 1 : 2)
#endif
    void cudaMappedGroupedVerifierHCFFNKernel(
        const __grid_constant__ MappedGroupedVerifierHCFFNInvocation inv)
    {
        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows < 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ detail::gv::VerifierHCFFNShared sh;
        __shared__ detail::MappedBankCache mapped_bank_sh;

        if (threadIdx.x == 0u)
        {
            const DeviceMoEPlacementBank *b = detail::resolveMappedPlacementBank(inv.runtime_layer);
            mapped_bank_sh.bank = b;
            mapped_bank_sh.rt_exp = b ? b->experts : nullptr;
            mapped_bank_sh.local_mask = b ? b->local_compute_mask : inv.direct_local_mask;
            mapped_bank_sh.phase_flags = 0u;
        }
        __syncthreads();

        // Empty-bucket protocol path: keep remote followers and peer sparse lanes deadlock-free
        // without launching any HC/Router/Shared/Routed compute work!
        if (live_rows == 0)
        {
            detail::invokePublishRuntimeLedger(&sh.proj, inv, mapped_bank_sh, 0);
            if (inv.dispatch_lane_count > 0u && inv.dispatch_lanes != nullptr)
            {
                if (inv.dispatch_has_begin_original)
                {
                    protocol::phaseMappedDispatchBeginOriginal(
                        inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
                    cooperative_groups::this_grid().sync();
                }
                protocol::phaseMappedDispatchAcquireStage0(
                    inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
                protocol::phaseMappedDispatchMetadata(
                    inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
                cooperative_groups::this_grid().sync();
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
                cooperative_groups::this_grid().sync();
                if (detail::gv::readCtaIdFresh() == 0)
                    protocol::phaseMappedNodeLocalFinish(&inv.node_local_publish, nl_state);
            }
            return;
        }

        constexpr bool kCompat = (Shard == PrefillHCFFNCodebookShard::GeneralCompat);
        auto shPreQ8Ok = [&](int lr_v) __attribute__((always_inline)) -> bool {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            return (!kCompat) && (Shard != PrefillHCFFNCodebookShard::ShardIQd) &&
                   (Shard != PrefillHCFFNCodebookShard::ShardIQ1) &&
                   (lr_v >= 2) &&
                   (inv.shared_intermediate > 0 && inv.shared_output != nullptr) &&
                   ((inv.shared_intermediate & 31) == 0) &&
                   ((inv.shared_intermediate >> 5) <= 64) &&
                   (inv.shared_gate.weights.codebook_id == 19u) &&
                   (inv.shared_up.weights.codebook_id == 19u) &&
                   (inv.shared_down.weights.codebook_id == 19u);
#else
            (void)lr_v;
            return false;
#endif
        };
        auto rtAsumOk = [&](int lr_v) __attribute__((always_inline)) -> bool {
            const bool has_sh = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
            const bool sh_uses_off0_in_p3b = has_sh && (inv.shared_down.weights.codebook_id != 19u);
            const std::size_t need_bytes =
                static_cast<std::size_t>(lr_v) * static_cast<std::size_t>(inv.top_k) *
                static_cast<std::size_t>(inv.routed_intermediate >> 5) * sizeof(std::int16_t);
            return (!sh_uses_off0_in_p3b) && (inv.scratch_off[1] >= inv.scratch_off[0] + need_bytes);
        };
        auto runSharedQ8DownRange = [&](int lr_s, int sh_base, int sh_stride) __attribute__((always_inline)) {
            constexpr bool kAllowShBpsGt1 = (Shard != PrefillHCFFNCodebookShard::ShardIQ2);
            const bool sh_preq8_done =
                (Shard != PrefillHCFFNCodebookShard::ShardIQd &&
                 Shard != PrefillHCFFNCodebookShard::ShardIQ1) &&
                ((mapped_bank_sh.phase_flags & 1u) != 0u);
            const unsigned sh_bps = static_cast<unsigned>(inv.shared_down.blocks_per_partition);
            const int sh_dn_tasks = static_cast<int>((static_cast<unsigned>(inv.hidden) + 63u) >> 6);
            auto *sbp = static_cast<unsigned char *>(inv.scratch);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (Shard != PrefillHCFFNCodebookShard::ShardIQd &&
                          Shard != PrefillHCFFNCodebookShard::ShardIQ1)
            {
                if (sh_preq8_done && (!kAllowShBpsGt1 || sh_bps <= 1u))
                {
#pragma unroll 1
                    for (int task = sh_base; task < sh_dn_tasks; task += sh_stride)
                    {
                        grouped_verifier::verifierSharedQ8DownPreQ8<64u>(
                            inv.shared_down.weights, static_cast<unsigned>(task) << 6, lr_s,
                            reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[15]),
                            reinterpret_cast<const float *>(sbp + inv.scratch_off[16]),
                            inv.shared_intermediate,
                            inv.shared_output, inv.hidden, sh.proj);
                    }
                    return;
                }
            }
#endif
            if constexpr (!kAllowShBpsGt1)
            {
                const float *sh_g = reinterpret_cast<const float *>(sbp + inv.scratch_off[0]);
                const float *sh_u = sh_g + static_cast<unsigned>(lr_s) * static_cast<unsigned>(inv.shared_intermediate);
#pragma unroll 1
                for (int task = sh_base; task < sh_dn_tasks; task += sh_stride)
                {
                    grouped_verifier::verifierSharedQ8DownFromF32<64u>(
                        inv.shared_down.weights, static_cast<unsigned>(task) << 6, lr_s,
                        sh_g, sh_u, inv.shared_intermediate,
                        inv.shared_output, inv.hidden, sh.proj);
                }
                return;
            }
            else
            {
                if (!sh_preq8_done)
                {
                    const float *sh_g = reinterpret_cast<const float *>(sbp + inv.scratch_off[0]);
                    const float *sh_u = sh_g + static_cast<unsigned>(lr_s) * static_cast<unsigned>(inv.shared_intermediate);
                    const unsigned q_blocks = static_cast<unsigned>(inv.shared_down.weights.blocks_per_row);
                    const unsigned q_stride = (q_blocks <= 31u) ? (q_blocks * 32u + 16u) : 1024u;
                    int8_t *act_dst = &sh.proj.shared_act.codes[0][0];
                    const unsigned warp = threadIdx.x >> 5;
                    const unsigned lane = threadIdx.x & 31u;
                    const int total_blks = lr_s * static_cast<int>(q_blocks);
#pragma unroll 1
                    for (int blk = static_cast<int>(warp); blk < total_blks; blk += 8)
                    {
                        const int r = blk / static_cast<int>(q_blocks);
                        const int bi = blk - r * static_cast<int>(q_blocks);
                        const std::size_t off = static_cast<std::size_t>(r) * inv.shared_intermediate + static_cast<std::size_t>(bi) * 32u + lane;
                        const float g = sh_g[off];
                        const float u = sh_u[off];
                        const float y = (g / (1.0f + expf(-g))) * u;
                        grouped_verifier::verifierQuantizeBlock32(
                            y, act_dst + static_cast<unsigned>(r) * q_stride + static_cast<unsigned>(bi) * 32u,
                            &sh.proj.shared_act.scales[r][bi], lane);
                    }
                    __syncthreads();
                }
                const unsigned blocks = static_cast<unsigned>(inv.shared_down.weights.blocks_per_row);
                const int8_t *a_codes = sh_preq8_done
                    ? reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[15])
                    : &sh.proj.shared_act.codes[0][0];
                const float *a_scales = sh_preq8_done
                    ? reinterpret_cast<const float *>(sbp + inv.scratch_off[16])
                    : &sh.proj.shared_act.scales[0][0];
                const unsigned a_row_stride = sh_preq8_done
                    ? static_cast<unsigned>(inv.shared_intermediate)
                    : ((blocks <= 31u) ? (blocks * 32u + 16u) : 1024u);
                const unsigned s_row_stride = sh_preq8_done ? blocks : 32u;
#pragma unroll 1
                for (int task = sh_base; task < sh_dn_tasks; task += sh_stride)
                {
                    detail::mappedVerifierSharedQ8DownLeafBps64(
                        inv.shared_down.weights, static_cast<unsigned>(task) << 6, lr_s,
                        a_codes, a_scales, a_row_stride, s_row_stride, sh_bps,
                        inv.shared_output, inv.hidden);
                }
            }
        };

        {
            const int cta_id = detail::gv::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            const unsigned tid = threadIdx.x;
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            auto *expert_counts = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
            auto *counters      = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
            for (int e = cta_id * 256 + static_cast<int>(tid); e < inv.num_experts; e += num_ctas * 256)
                expert_counts[e] = 0u;
            if (cta_id == 0 && tid < 8u)
                counters[tid] = 0;
            if constexpr (!kCompat)
            {
                if (cta_id == num_ctas - 1 && shPreQ8Ok(live_rows))
                {
                    auto *sh_done = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[17]);
                    const unsigned sh_tiles = static_cast<unsigned>(inv.shared_intermediate >> 5);
                    if (tid <= sh_tiles)
                        sh_done[tid] = 0u;
                }
            }
            if (tid == 0u)
                sh.loop_meta[7] = live_rows;
        }

        // ---------------------------------------------------------------------
        // Phase 1: Roofline HC Prefix (0-ULP identical to CUDAGroupedVerifierHCFFN)
        // ---------------------------------------------------------------------
        {
            const int cta_id = detail::gv::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            auto *norm_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
            auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
            grouped_verifier::verifierHCWriteNormQ8(
                sh.proj, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.hc_norm_gain, inv.hc_normalized_out,
                norm_codes, norm_scales, &inv.hc_down.weights, cta_id, num_ctas);
            cooperative_groups::this_grid().sync();

            const bool has_float_inj = (inv.hc_injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::FP32 ||
                 inv.hc_injection.encoding == WeightEncoding::FP16 ||
                 inv.hc_injection.encoding == WeightEncoding::BF16);
            const bool has_quant_inj = (inv.hc_injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
            const unsigned inj_tasks = has_float_inj ? 4u : (has_quant_inj ? 1u : 0u);

            const unsigned hd_kb = static_cast<unsigned>(inv.hc_down.k_partitions);
            const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots1 = (static_cast<unsigned>(inv.top_k) * static_cast<unsigned>(inv.hidden)) / static_cast<unsigned>(inv.low_rank);
            constexpr bool kAllowSlowHC = kCompat || (Shard == PrefillHCFFNCodebookShard::ShardIQd);
            const bool use_allwarp_hd = (!kAllowSlowHC) ||
                ((inv.hc_down.weights.codebook_id == 19u) &&
                 (hd_kb >= 8u) && ((static_cast<unsigned>(inv.low_rank) & 15u) == 0u) &&
                 (hd_kb <= hd_slots0 + hd_slots1) && (num_ctas >= 1));

            if (use_allwarp_hd)
            {
                const int lr_hd = kCompat ? live_rows : detail::gv::readLmFresh(sh.loop_meta, 7);
                grouped_verifier::phaseVerifierHCDownAndInj<kCompat>(
                    inv.hc_down, lr_hd, inv.hidden, inv.low_rank,
                    hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                    has_float_inj, has_quant_inj, inv.hc_normalized_out,
                    inv.hc_injection.floating_weights, static_cast<std::uint8_t>(inv.hc_injection.encoding),
                    inv.hc_injection_out, inv.hc_injection_quant, norm_codes, norm_scales,
                    sh.proj, cta_id, num_ctas);
            }
            else if constexpr (kAllowSlowHC)
            {
                const int lr_shc = kCompat ? live_rows : detail::gv::readLmFresh(sh.loop_meta, 7);
                if (inv.hc_down.weights.codebook_id == 19u)
                {
                    const unsigned down_tiles4 = (static_cast<unsigned>(inv.low_rank) + 3u) >> 2;
                    for (unsigned task = static_cast<unsigned>(cta_id); task < inj_tasks + down_tiles4; task += static_cast<unsigned>(num_ctas))
                    {
                        if (task < inj_tasks)
                        {
                            if (has_float_inj)
                                grouped_verifier::verifierFloatingRowProjection(
                                    inv.hc_normalized_out, inv.hc_injection.floating_weights,
                                    static_cast<std::uint8_t>(inv.hc_injection.encoding),
                                    inv.hc_injection_out, lr_shc, 4, inv.hidden * 4, sh.proj,
                                    static_cast<int>(task), 4);
                            else if constexpr (kCompat)
                                grouped_verifier::verifierProjectTile32Dynamic(
                                    inv.hc_injection_quant, 0u, lr_shc, norm_codes, norm_scales, sh.proj);
                            else
                                grouped_verifier::verifierProjectTile32<19, false, false>(
                                    inv.hc_injection_quant, 0u, lr_shc, norm_codes, norm_scales, sh.proj);
                        }
                        else
                        {
                            const unsigned tile4 = task - inj_tasks;
                            grouped_verifier::verifierHCDownQ8SubWarp4Col(
                                inv.hc_down, tile4 << 2, lr_shc, norm_codes, norm_scales, sh.proj);
                        }
                    }
                }
                else
                {
                    const unsigned down_tiles = (static_cast<unsigned>(inv.low_rank) + 31u) >> 5;
                    for (unsigned task = static_cast<unsigned>(cta_id); task < inj_tasks + down_tiles; task += static_cast<unsigned>(num_ctas))
                    {
                        if (task < inj_tasks)
                        {
                            if (has_float_inj)
                                grouped_verifier::verifierFloatingRowProjection(
                                    inv.hc_normalized_out, inv.hc_injection.floating_weights,
                                    static_cast<std::uint8_t>(inv.hc_injection.encoding),
                                    inv.hc_injection_out, lr_shc, 4, inv.hidden * 4, sh.proj,
                                    static_cast<int>(task), 4);
                            else if constexpr (kCompat)
                                grouped_verifier::verifierProjectTile32Dynamic(
                                    inv.hc_injection_quant, 0u, lr_shc, norm_codes, norm_scales, sh.proj);
                            else
                                grouped_verifier::verifierProjectTile32<19, false, false>(
                                    inv.hc_injection_quant, 0u, lr_shc, norm_codes, norm_scales, sh.proj);
                        }
                        else
                        {
                            const unsigned tile = task - inj_tasks;
                            if constexpr (kCompat)
                                grouped_verifier::verifierProjectTile32Dynamic(
                                    inv.hc_down, tile << 5, lr_shc, norm_codes, norm_scales, sh.proj);
                            else
                                grouped_verifier::verifierProjectTile32<4, false, false>(
                                    inv.hc_down, tile << 5, lr_shc, norm_codes, norm_scales, sh.proj);
                        }
                    }
                }
            }
            cooperative_groups::this_grid().sync();

            auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
            auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
            auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
            auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
            const int lr_red = kCompat ? live_rows : detail::gv::readLmFresh(sh.loop_meta, 7);
            if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    lr_red, inv.low_rank, hd_kb, hd_slots0, inv.hc_read_logits_out,
                    hd_slots1, inv.route_partials, inv.hc_down.output, inv.hc_activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            else if constexpr (kAllowSlowHC)
            {
                retained_prefill::phasePrefillHCDownSiluTwoTerm(
                    lr_red, inv.low_rank, inv.hc_down.output, inv.hc_activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            cooperative_groups::this_grid().sync();

            const int lr_up = kCompat ? live_rows : sh.loop_meta[7];
            if (!kAllowSlowHC || inv.hc_up_weights.codebook_id == 19u)
            {
                grouped_verifier::verifierTwoTermUpQ8Fast(
                    inv.hc_up_weights, lr_up,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_read_logits_out, sh.proj, cta_id, num_ctas);
            }
            else if constexpr (kAllowSlowHC)
            {
                const unsigned up_tiles = (static_cast<unsigned>(inv.hidden * 4) + 255u) >> 8;
                for (unsigned tile = static_cast<unsigned>(cta_id); tile < up_tiles; tile += static_cast<unsigned>(num_ctas))
                {
                    if constexpr (kCompat)
                        grouped_verifier::verifierTwoTermUpTile256Dynamic(
                            inv.hc_up_weights, tile << 8, lr_up,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.hc_read_logits_out);
                    else
                        grouped_verifier::verifierTwoTermUpTile256<4>(
                            inv.hc_up_weights, tile << 8, lr_up,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.hc_read_logits_out);
                }
            }
            cooperative_groups::this_grid().sync();

            grouped_verifier::verifierHCReadNormQ8(
                sh.proj, lr_up, inv.hidden, inv.hc_normalized_out, inv.hc_read_logits_out, inv.hc_mixed_out,
                false, nullptr, 1e-6f, false, nullptr,
                reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]),
                reinterpret_cast<float *>(sb + inv.scratch_off[7]),
                nullptr, nullptr, cta_id, num_ctas, nullptr);
            cooperative_groups::this_grid().sync();
        }

        // ---------------------------------------------------------------------
        // Phase 2: Router (FP32 x FP16/BF16/FP32) + Overlapped SharedGU ->
        //          Top-K + Runtime Ledger + Local-Expert Compaction || SharedQ8Down
        // ---------------------------------------------------------------------
        {
            {
                {
                    const int cta_id = detail::gv::readCtaIdFresh();
                    const int num_ctas = static_cast<int>(gridDim.x);
                    auto *sb = static_cast<unsigned char *>(inv.scratch);
                    auto *router_logits = reinterpret_cast<float *>(sb + inv.scratch_off[10]);
                    const float *ffn_in = inv.hc_mixed_out;

                    constexpr bool kUse4ColRouter =
                        (!kCompat) &&
                        (Shard != PrefillHCFFNCodebookShard::ShardIQd) &&
                        (Shard != PrefillHCFFNCodebookShard::ShardQ6);
                    constexpr bool kRtrUnroll2 =
                        (Shard != PrefillHCFFNCodebookShard::ShardIQ1) &&
                        (Shard != PrefillHCFFNCodebookShard::ShardQ6) &&
                        (Shard != PrefillHCFFNCodebookShard::ShardIQd) &&
                        (Shard != PrefillHCFFNCodebookShard::ShardHomA1);
                    const int lr_p2 = kCompat ? live_rows : detail::gv::readLmFresh(sh.loop_meta, 7);
                    const std::uint8_t rtr_enc = static_cast<std::uint8_t>(inv.router_weights_alt.encoding);
                    const bool use_4col_rtr = kUse4ColRouter && (lr_p2 >= 4) &&
                        ((inv.num_experts & 3) == 0) && ((inv.hidden & 3) == 0) &&
                        (!kRtrUnroll2 || (rtr_enc == 3u) || (rtr_enc == 2u) || (((inv.hidden >> 2) & 63) == 0));
                    const int rtr_tasks = use_4col_rtr ? (inv.num_experts >> 2) : ((inv.num_experts + 7) >> 3);
                    const int rc_loc = (rtr_tasks < num_ctas) ? rtr_tasks : num_ctas;
                    bool ew_loc = false;
                    if constexpr (!kCompat)
                    {
                        const bool has_sh_q8_dn_ew =
                            (inv.shared_intermediate > 0 && inv.shared_output != nullptr &&
                             inv.shared_down.weights.codebook_id == 19u);
                        ew_loc =
                            (!inv.has_node_local_publish) &&
                            (!has_sh_q8_dn_ew || shPreQ8Ok(lr_p2)) &&
                            (inv.dispatch_lane_count > 0u && inv.dispatch_lanes != nullptr) &&
                            (inv.num_experts <= 512) && (inv.top_k <= 16) &&
                            (lr_p2 >= 1) && (lr_p2 <= 16) &&
                            protocol::canPrepackExactQ8MappedDispatch(
                                inv.dispatch_lanes, inv.dispatch_lane_count, lr_p2,
                                inv.dispatch_has_begin_original, inv.dispatch_uses_shared_physical_hidden) &&
                            (num_ctas > rc_loc + lr_p2) &&
                            (rc_loc > static_cast<int>(inv.dispatch_lane_count) + lr_p2);
                    }
                    if (threadIdx.x == 0u)
                    {
                        mapped_bank_sh.rtr_ctas = rc_loc;
                        mapped_bank_sh.phase_flags = ew_loc ? (4u | 16u) : 0u;
                    }
                    __syncthreads();
                    if (cta_id < rc_loc)
                    {
                        if constexpr (kUse4ColRouter)
                        {
                            grouped_verifier::verifierFloatRouterProjection4Col<kRtrUnroll2, true, true>(
                                ffn_in, inv.router_weights_alt.floating_weights, rtr_enc,
                                router_logits, lr_p2, inv.num_experts, inv.hidden, cta_id, rc_loc);
                        }
                        else
                        {
                            grouped_verifier::verifierFloatRouterProjectionWarp<8, true>(
                                ffn_in, inv.router_weights_alt.floating_weights, rtr_enc,
                                router_logits, lr_p2, inv.num_experts, inv.hidden, cta_id, rc_loc);
                        }
                        if constexpr (!kCompat)
                        {
                            if ((mapped_bank_sh.phase_flags & 16u) != 0u)
                            {
                                __threadfence();
                                __syncthreads();
                                if (threadIdx.x == 0u)
                                {
                                    auto *ctrs_u = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[14]);
                                    protocol::atomicAddAcqRelGpuU32(&ctrs_u[5], 1u);
                                }
                            }
                        }
                    }
                }
                if constexpr (!kCompat)
                {
                    // Overlap Shared GU (both Q8 PreQ8 TMMA+atomic-SwiGLU-Q8 AND non-PreQ8) + Peer NodeLocalBegin
                    // (and when use_early_wake, SMEM-prepacked ExactQ8 DispatchHidden on [rtr_ctas .. rtr_ctas+lr-1])
                    // on free CTAs [rtr_ctas .. gridDim.x - 1] alongside Router (wakes MI50 ~35-40 us/L earlier!).
                    const int lr_sh_gu = detail::gv::readLmFresh(sh.loop_meta, 7);
                    const int c_fresh = detail::gv::readCtaIdFresh();
                    const int gd_fresh = static_cast<int>(gridDim.x);
                    const int rc_sh = mapped_bank_sh.rtr_ctas;
                    const bool ew_sh = (mapped_bank_sh.phase_flags & 16u) != 0u;
                    const int sh_preq8_tasks = (inv.shared_intermediate >> 5) * 2;
                    const int nl_reserve = inv.has_node_local_publish ? 1 : 0;
                    const int sh_gu_base = ew_sh ? (rc_sh + lr_sh_gu) : rc_sh;
                    const bool overlap_sh_preq8 = shPreQ8Ok(lr_sh_gu) &&
                        (ew_sh
                            ? (gd_fresh > sh_gu_base)
                            : (gd_fresh >= rc_sh + sh_preq8_tasks + nl_reserve));
                    const bool has_shared_loc = (inv.shared_intermediate > 0 && inv.shared_output != nullptr) &&
                        !overlap_sh_preq8;
                    const int max_sh_ctas = overlap_sh_preq8
                        ? sh_preq8_tasks
                        : (has_shared_loc ? ((inv.shared_intermediate >> 4) * 2) : 0);
                    const bool overlap_nl_begin = (!ew_sh) && inv.has_node_local_publish &&
                        (gd_fresh > rc_sh + max_sh_ctas);
                    if (threadIdx.x == 0u)
                    {
                        std::uint32_t pf = ew_sh ? (4u | 16u) : 0u;
                        if (overlap_sh_preq8) pf |= 1u;
                        if (overlap_nl_begin) pf |= 8u;
                        mapped_bank_sh.phase_flags = pf;
                    }
                    __syncthreads();

                    if (ew_sh && c_fresh >= rc_sh && c_fresh < sh_gu_base)
                    {
                        auto *ctrs_u = reinterpret_cast<std::uint32_t *>(
                            static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                        const std::uint32_t L = inv.dispatch_lane_count;
                        protocol::phaseMappedDispatchHiddenPrepackAndFlushRow(
                            inv.dispatch_lanes, L,
                            static_cast<std::uint32_t>(c_fresh - rc_sh),
                            &ctrs_u[6], &ctrs_u[7],
                            L + static_cast<std::uint32_t>(lr_sh_gu) - 1u,
                            &sh.proj);
                    }
                    if (overlap_nl_begin && c_fresh == gd_fresh - 1)
                    {
                        auto *nl_state = reinterpret_cast<protocol::NodeLocalPublishSharedState *>(
                            static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[18]);
                        protocol::phaseMappedNodeLocalBegin(&inv.node_local_publish, nl_state);
                    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    if constexpr (Shard != PrefillHCFFNCodebookShard::ShardIQd &&
                                  Shard != PrefillHCFFNCodebookShard::ShardIQ1)
                    {
                        if (overlap_sh_preq8 && c_fresh >= sh_gu_base &&
                            (ew_sh || c_fresh < sh_gu_base + sh_preq8_tasks))
                        {
                            if (threadIdx.x == 0u)
                            {
                                sh.loop_meta[0] = c_fresh - sh_gu_base;
                                sh.loop_meta[1] = ew_sh ? (gd_fresh - sh_gu_base) : sh_preq8_tasks;
                                sh.loop_meta[2] = sh_preq8_tasks;
                            }
                            __syncthreads();
#pragma unroll 1
                            while (sh.loop_meta[0] < sh.loop_meta[2])
                            {
                                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
                                {
                                    if (threadIdx.x == 0u)
                                    {
                                        const int task = sh.loop_meta[0];
                                        const int sh_gu_half = inv.shared_intermediate >> 5;
                                        const bool is_up = (task >= sh_gu_half);
                                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
                                        const int lr_cur = sh.loop_meta[7];
                                        auto &sh_gu_proj = *reinterpret_cast<grouped_verifier::VerifierProjection *>(
                                            mapped_bank_sh.sh_gu_proj_bytes);
                                        sh_gu_proj = is_up ? inv.shared_up : inv.shared_gate;
                                        sh_gu_proj.output = reinterpret_cast<float *>(sbp + inv.scratch_off[0]) +
                                            (is_up ? (static_cast<unsigned>(lr_cur) * static_cast<unsigned>(inv.shared_intermediate)) : 0u);
                                        sh.loop_meta[4] = is_up ? (task - sh_gu_half) : task;
                                    }
                                    __syncthreads();
                                    {
                                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
                                        const auto &sh_gu_proj = *reinterpret_cast<const grouped_verifier::VerifierProjection *>(
                                            mapped_bank_sh.sh_gu_proj_bytes);
                                        grouped_verifier::verifierDenseTile32LdmTmma<19, false, true>(
                                            sh_gu_proj,
                                            static_cast<unsigned>(detail::gv::readLmFresh(sh.loop_meta, 4)) << 5,
                                            detail::gv::readLmFresh(sh.loop_meta, 7),
                                            reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]),
                                            reinterpret_cast<const float *>(sbp + inv.scratch_off[7]),
                                            sh.proj);
                                    }
                                }
                                else
                                {
                                    const int task = sh.loop_meta[0];
                                    const int sh_gu_half = inv.shared_intermediate >> 5;
                                    const bool is_up = (task >= sh_gu_half);
                                    const unsigned t = static_cast<unsigned>(is_up ? (task - sh_gu_half) : task);
                                    auto *sbp = static_cast<unsigned char *>(inv.scratch);
                                    const int lr_cur = sh.loop_meta[7];
                                    grouped_verifier::VerifierProjection sh_p = is_up ? inv.shared_up : inv.shared_gate;
                                    sh_p.output = reinterpret_cast<float *>(sbp + inv.scratch_off[0]) +
                                        (is_up ? (static_cast<unsigned>(lr_cur) * static_cast<unsigned>(inv.shared_intermediate)) : 0u);
                                    grouped_verifier::verifierDenseTile32LdmTmma<19, false, true>(
                                        sh_p, t << 5, lr_cur,
                                        reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]),
                                        reinterpret_cast<const float *>(sbp + inv.scratch_off[7]),
                                        sh.proj);
                                }
                                __syncthreads();
                                {
                                    const int tk_q = detail::gv::readLmFresh(sh.loop_meta, 0);
                                    const int half_q = inv.shared_intermediate >> 5;
                                    const unsigned t_q = static_cast<unsigned>((tk_q >= half_q) ? (tk_q - half_q) : tk_q);
                                    auto *sbq = static_cast<unsigned char *>(inv.scratch);
                                    if (threadIdx.x == 0u)
                                    {
                                        auto *sh_done = reinterpret_cast<std::uint32_t *>(sbq + inv.scratch_off[17]);
                                        std::uint32_t prev_done = 0u;
                                        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                                     : "=r"(prev_done) : "l"(&sh_done[t_q]) : "memory");
                                        sh.loop_meta[3] = (prev_done == 1u) ? 1 : 0;
                                    }
                                    __syncthreads();
                                    if (detail::gv::readLmFresh(sh.loop_meta, 3) != 0)
                                    {
                                        const int lr_q = detail::gv::readLmFresh(sh.loop_meta, 7);
                                        const unsigned tf_sq = grouped_verifier::verifierReadTidFresh();
                                        const unsigned w_sq = tf_sq >> 5;
                                        const unsigned l_sq = tf_sq & 31u;
                                        const float *sh_g = reinterpret_cast<const float *>(sbq + inv.scratch_off[0]);
                                        const float *sh_u = sh_g + static_cast<std::size_t>(lr_q) * static_cast<unsigned>(inv.shared_intermediate);
                                        auto *sh_qc = reinterpret_cast<int8_t *>(sbq + inv.scratch_off[15]);
                                        auto *sh_qs = reinterpret_cast<float *>(sbq + inv.scratch_off[16]);
                                        for (int r_sq = static_cast<int>(w_sq); r_sq < lr_q; r_sq += 8)
                                        {
                                            const std::size_t fo = static_cast<std::size_t>(r_sq) * static_cast<unsigned>(inv.shared_intermediate) + t_q * 32u + l_sq;
                                            const float gv = detail::gv::ldGlobalCgF32(sh_g + fo);
                                            const float uv = detail::gv::ldGlobalCgF32(sh_u + fo);
                                            const float yv = (gv / (1.0f + expf(-gv))) * uv;
                                            const std::size_t bi = static_cast<std::size_t>(r_sq) * static_cast<unsigned>(half_q) + t_q;
                                            grouped_verifier::verifierQuantizeBlock32(yv, sh_qc + bi * 32u, sh_qs + bi, l_sq);
                                        }
                                        if ((mapped_bank_sh.phase_flags & 16u) != 0u)
                                        {
                                            __syncthreads();
                                            if (threadIdx.x == 0u)
                                            {
                                                __threadfence();
                                                auto *sh_done = reinterpret_cast<std::uint32_t *>(sbq + inv.scratch_off[17]);
                                                protocol::atomicAddAcqRelGpuU32(&sh_done[half_q], 1u);
                                            }
                                        }
                                    }
                                    __syncthreads();
                                }
                                if (threadIdx.x == 0u)
                                    sh.loop_meta[0] += sh.loop_meta[1];
                                __syncthreads();
                            }
                        }
                    }
#endif
                    if (has_shared_loc)
                    {
                        const int eff_gd = overlap_nl_begin ? (gd_fresh - 1) : gd_fresh;
                        const bool sep = ew_sh || (eff_gd > sh_gu_base);
                        const int sh_base = sep ? (c_fresh - sh_gu_base) : c_fresh;
                        const int sh_stride = sep ? (eff_gd - sh_gu_base) : eff_gd;
                        if (sh_base >= 0 && c_fresh < eff_gd)
                        {
                            bool ran_sh_q8_iq1 = false;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ1)
                            {
                                const int lr_s1 = detail::gv::readLmFresh(sh.loop_meta, 7);
                                if (lr_s1 >= 2 &&
                                    ((inv.shared_intermediate & 31) == 0) &&
                                    (inv.shared_gate.weights.codebook_id == 19u) &&
                                    (inv.shared_up.weights.codebook_id == 19u))
                                {
                                    if (threadIdx.x == 0u)
                                    {
                                        sh.loop_meta[0] = sh_base;
                                        sh.loop_meta[1] = sh_stride;
                                        sh.loop_meta[2] = (inv.shared_intermediate >> 5) * 2;
                                    }
                                    __syncthreads();
#pragma unroll 1
                                    while (sh.loop_meta[0] < sh.loop_meta[2])
                                    {
                                        const int task = sh.loop_meta[0];
                                        const int sh_gu_half = inv.shared_intermediate >> 5;
                                        const bool is_up = (task >= sh_gu_half);
                                        const unsigned t = static_cast<unsigned>(is_up ? (task - sh_gu_half) : task);
                                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
                                        const int lr_cur = sh.loop_meta[7];
                                        grouped_verifier::VerifierProjection sh_p = is_up ? inv.shared_up : inv.shared_gate;
                                        sh_p.output = reinterpret_cast<float *>(sbp + inv.scratch_off[0]) +
                                            (is_up ? (static_cast<unsigned>(lr_cur) * static_cast<unsigned>(inv.shared_intermediate)) : 0u);
                                        grouped_verifier::verifierDenseTile32LdmTmma<19, false, true>(
                                            sh_p, t << 5, lr_cur,
                                            reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]),
                                            reinterpret_cast<const float *>(sbp + inv.scratch_off[7]),
                                            sh.proj);
                                        __syncthreads();
                                        if (threadIdx.x == 0u)
                                            sh.loop_meta[0] += sh.loop_meta[1];
                                        __syncthreads();
                                    }
                                    ran_sh_q8_iq1 = true;
                                }
                            }
#endif
                            if (!ran_sh_q8_iq1)
                            {
                                if (threadIdx.x == 0u)
                                {
                                    sh.loop_meta[0] = sh_base;
                                    sh.loop_meta[1] = sh_stride;
                                    sh.loop_meta[2] = (inv.shared_intermediate >> 4) * 2;
                                }
                                __syncthreads();
#pragma unroll 1
                                while (sh.loop_meta[0] < sh.loop_meta[2])
                                {
                                    auto *sbp = static_cast<unsigned char *>(inv.scratch);
                                    const int task = sh.loop_meta[0];
                                    const int sh_gu_half = inv.shared_intermediate >> 4;
                                    const bool is_up = (task >= sh_gu_half);
                                    const unsigned t = static_cast<unsigned>(is_up ? (task - sh_gu_half) : task);
                                    const auto &p_desc = is_up ? inv.shared_up : inv.shared_gate;
                                    const int lr_s = sh.loop_meta[7];
                                    float *dst_f32 = reinterpret_cast<float *>(sbp + inv.scratch_off[0]) +
                                        (is_up ? (static_cast<unsigned>(lr_s) * static_cast<unsigned>(inv.shared_intermediate)) : 0u);
                                    detail::gv::dispatchVerifierTile16Row8<Shard, false>(
                                        p_desc.weights, static_cast<unsigned>(p_desc.k_partitions),
                                        static_cast<unsigned>(p_desc.blocks_per_partition),
                                        t << 4, lr_s,
                                        reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]),
                                        reinterpret_cast<const float *>(sbp + inv.scratch_off[7]),
                                        sh.proj, dst_f32, 0u, nullptr);
                                    __syncthreads();
                                    if (threadIdx.x == 0u)
                                        sh.loop_meta[0] += sh.loop_meta[1];
                                    __syncthreads();
                                }
                            }
                        }
                    }
                }
                if ((mapped_bank_sh.phase_flags & 16u) == 0u)
                    cooperative_groups::this_grid().sync();
            }

            const bool fuse_topk_compact = (!kCompat) && (inv.num_experts <= 512) && (inv.top_k <= 16);
            if (fuse_topk_compact)
            {
                if constexpr (!kCompat)
                {
                    const int lr = sh.loop_meta[7];
                    const int c_tk = detail::gv::readCtaIdFresh();
                    const int gd_tk = static_cast<int>(gridDim.x);
                    const int tk_ctas = (lr < gd_tk) ? lr : gd_tk;
                    const bool is_ew = (mapped_bank_sh.phase_flags & 16u) != 0u;
                    if (c_tk < tk_ctas)
                    {
                        if (is_ew)
                        {
                            auto *ctrs_u = reinterpret_cast<std::uint32_t *>(
                                static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                            protocol::waitDeviceCountAtLeastU32(
                                &ctrs_u[5], static_cast<std::uint32_t>(mapped_bank_sh.rtr_ctas));
                        }
                        const unsigned t_loc = threadIdx.x;
                        const unsigned w_loc = t_loc >> 5;
                        const unsigned l_loc = t_loc & 31u;
                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
                        const std::uint8_t *local_mask = mapped_bank_sh.local_mask;
                        const auto *router_logits = reinterpret_cast<const float *>(sbp + inv.scratch_off[10]);
                        auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[11]);
                        auto *expert_offsets = reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[12]);
                        auto *active_experts = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[13]);
                        auto *counters       = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]);
                        auto *packed_src     = counters + 8;
                        const int E = inv.num_experts;

#pragma unroll 1
                        for (int r = c_tk; r < lr; r += tk_ctas)
                        {
                            const float *logits = router_logits + static_cast<std::size_t>(r) * E;
                            const int e0 = static_cast<int>(t_loc);
                            const int e1 = e0 + 256;
                            float v0 = (e0 < E) ? logits[e0] : -INFINITY;
                            float v1 = (e1 < E) ? logits[e1] : -INFINITY;
                            float rmax = fmaxf(v0, v1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                            for (int m = 16; m > 0; m >>= 1)
                                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
                            if (l_loc == 0u) sh.router.warp_max[w_loc] = rmax;
                            __syncthreads();
                            float max_val = sh.router.warp_max[0];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                            for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                            __syncthreads();

                            v0 = (e0 < E) ? expf(v0 - max_val) : 0.0f;
                            v1 = (e1 < E) ? expf(v1 - max_val) : 0.0f;
                            float rsum = v0 + v1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                            for (int m = 16; m > 0; m >>= 1)
                                rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
                            if (l_loc == 0u) sh.router.warp_max[w_loc] = rsum;
                            __syncthreads();
                            float gs = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                            for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                            const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                            float p0 = (e0 < E) ? (v0 * inv_sum) : -2.0f;
                            float p1 = (e1 < E) ? (v1 * inv_sum) : -2.0f;
#pragma unroll 1
                            for (int k = 0; k < inv.top_k; ++k)
                            {
                                const bool take1 = (p1 > p0);
                                float bv = take1 ? p1 : p0;
                                std::int32_t bi = take1 ? static_cast<std::int32_t>(e1) : static_cast<std::int32_t>(e0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                                for (int m = 16; m > 0; m >>= 1)
                                {
                                    const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                                    const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                                }
                                const int db = k & 1;
                                if (l_loc == 0u) { sh.router.warp_max_db[db][w_loc] = bv; sh.router.warp_idx_db[db][w_loc] = bi; }
                                __syncthreads();
                                float gv = sh.router.warp_max_db[db][0];
                                std::int32_t gi = sh.router.warp_idx_db[db][0];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                                for (int w = 1; w < 8; ++w)
                                {
                                    const float ov = sh.router.warp_max_db[db][w];
                                    const std::int32_t oi = sh.router.warp_idx_db[db][w];
                                    if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
                                }
                                if (t_loc == 0u) { sh.router.top_val[k] = gv; sh.router.top_idx[k] = gi; }
                                if (e0 == gi) p0 = -2.0f;
                                if (e1 == gi) p1 = -2.0f;
                            }
                            __syncthreads();

                            if (w_loc == 0u)
                            {
                                if (static_cast<int>(l_loc) < inv.top_k)
                                {
                                    const std::int32_t eid = sh.router.top_idx[l_loc];
                                    float wv = sh.router.top_val[l_loc];
                                    if (inv.norm_topk_prob)
                                    {
                                        float ts = 0.0f;
                                        for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                                        if (ts > 0.0f) wv /= ts;
                                    }
                                    const std::size_t sidx = static_cast<std::size_t>(r) * inv.top_k + l_loc;
                                    inv.routing_indices_out[sidx] = static_cast<float>(eid);
                                    inv.routing_weights_out[sidx] = wv;
                                    if (lr > 1 && (local_mask == nullptr || local_mask[eid] != 0u))
                                        atomicAdd(&expert_counts[eid], 1u);
                                }
                                if (lr == 1 && l_loc == 0u)
                                {
                                    int n_active = 0;
                                    for (int slot = 0; slot < inv.top_k; ++slot)
                                    {
                                        const std::int32_t eid = sh.router.top_idx[slot];
                                        if (local_mask == nullptr || local_mask[eid] != 0u)
                                        {
                                            active_experts[n_active] = eid;
                                            expert_offsets[eid] = static_cast<std::uint32_t>(n_active);
                                            expert_counts[eid] = 1u;
                                            packed_src[n_active] = slot;
                                            ++n_active;
                                        }
                                    }
                                    expert_offsets[E] = static_cast<std::uint32_t>(n_active);
                                    counters[0] = n_active;
                                    counters[4] = n_active;
                                }
                            }
                            if (r + tk_ctas < lr)
                                __syncthreads();
                        }

                        if (lr == 1 && is_ew)
                        {
                            __syncthreads();
                            if (t_loc == 0u)
                            {
                                __threadfence();
                                protocol::storeReleaseGpuU32(reinterpret_cast<std::uint32_t *>(&counters[6]), 1u);
                            }
                        }

                        if (lr > 1)
                        {
                            __syncthreads();
                            if (t_loc == 0u)
                            {
                                __threadfence();
                                const std::uint32_t prev_tk = protocol::atomicAddAcqRelGpuU32(
                                    reinterpret_cast<std::uint32_t *>(&counters[3]), 1u);
                                sh.loop_meta[6] = (prev_tk == static_cast<std::uint32_t>(tk_ctas - 1)) ? 1 : 0;
                                if (is_ew && sh.loop_meta[6] != 0)
                                    protocol::storeReleaseGpuU32(reinterpret_cast<std::uint32_t *>(&counters[6]), 1u);
                            }
                            if (t_loc < 16u)
                                sh.router.warp_act_sum[t_loc] = 0u;
                            __syncthreads();
                            if (sh.loop_meta[6] != 0)
                            {
                                auto ld_cg_u32 = [](const std::uint32_t *p) __attribute__((always_inline)) -> std::uint32_t {
                                    std::uint32_t v;
                                    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
                                    return v;
                                };
                                const uint32_t c0 = (static_cast<int>(t_loc) < E) ? ld_cg_u32(&expert_counts[t_loc]) : 0u;
                                const uint32_t c1 = (static_cast<int>(t_loc + 256u) < E) ? ld_cg_u32(&expert_counts[t_loc + 256u]) : 0u;
                                uint32_t sc0 = c0, sc1 = c1;
#pragma unroll
                                for (int off = 1; off < 32; off <<= 1)
                                {
                                    const uint32_t vc0 = __shfl_up_sync(0xffffffffu, sc0, off);
                                    const uint32_t vc1 = __shfl_up_sync(0xffffffffu, sc1, off);
                                    if (l_loc >= static_cast<unsigned>(off))
                                    {
                                        sc0 += vc0;
                                        sc1 += vc1;
                                    }
                                }
                                if (l_loc == 31u)
                                {
                                    sh.router.warp_cnt_sum[w_loc]      = sc0;
                                    sh.router.warp_cnt_sum[w_loc + 8u] = sc1;
                                }
                                uint32_t b0 = 0u, b1 = 0u, rank0 = 0u, rank1 = 0u;
                                {
                                    const unsigned m0 = __ballot_sync(0xffffffffu, c0 == 1u);
                                    unsigned base0 = 0u;
                                    const int leader0 = (m0 != 0u) ? (__ffs(static_cast<int>(m0)) - 1) : 0;
                                    if (m0 != 0u && static_cast<int>(l_loc) == leader0)
                                        base0 = atomicAdd(&sh.router.warp_act_sum[15], static_cast<uint32_t>(__popc(m0)));
                                    base0 = __shfl_sync(0xffffffffu, base0, leader0);
                                    if (c0 == 1u)
                                    {
                                        b0 = 15u;
                                        rank0 = base0 + static_cast<uint32_t>(__popc(m0 & ((1u << l_loc) - 1u)));
                                    }
                                    else if (c0 > 1u)
                                    {
                                        b0 = (c0 >= 16u) ? 0u : (16u - c0);
                                        rank0 = atomicAdd(&sh.router.warp_act_sum[b0], 1u);
                                    }
                                }
                                {
                                    const unsigned m1 = __ballot_sync(0xffffffffu, c1 == 1u);
                                    unsigned base1 = 0u;
                                    const int leader1 = (m1 != 0u) ? (__ffs(static_cast<int>(m1)) - 1) : 0;
                                    if (m1 != 0u && static_cast<int>(l_loc) == leader1)
                                        base1 = atomicAdd(&sh.router.warp_act_sum[15], static_cast<uint32_t>(__popc(m1)));
                                    base1 = __shfl_sync(0xffffffffu, base1, leader1);
                                    if (c1 == 1u)
                                    {
                                        b1 = 15u;
                                        rank1 = base1 + static_cast<uint32_t>(__popc(m1 & ((1u << l_loc) - 1u)));
                                    }
                                    else if (c1 > 1u)
                                    {
                                        b1 = (c1 >= 16u) ? 0u : (16u - c1);
                                        rank1 = atomicAdd(&sh.router.warp_act_sum[b1], 1u);
                                    }
                                }
                                __syncthreads();
                                if (t_loc == 0u)
                                {
                                    uint32_t rc = 0u, ra = 0u;
                                    for (int w = 0; w < 16; ++w)
                                    {
                                        const uint32_t vc = sh.router.warp_cnt_sum[w];
                                        const uint32_t va = sh.router.warp_act_sum[w];
                                        sh.router.warp_cnt_sum[w] = rc;
                                        sh.router.warp_act_sum[w] = ra;
                                        rc += vc;
                                        ra += va;
                                    }
                                    expert_offsets[E] = rc;
                                    counters[0] = static_cast<std::int32_t>(ra);
                                    counters[4] = static_cast<std::int32_t>(sh.router.warp_act_sum[14]);
                                }
                                __syncthreads();
                                if (static_cast<int>(t_loc) < E)
                                {
                                    const uint32_t off0 = sh.router.warp_cnt_sum[w_loc] + (sc0 - c0);
                                    expert_offsets[t_loc] = off0;
                                    sh.router.scan_cnt[t_loc] = off0;
                                    if (c0 > 0u)
                                        active_experts[sh.router.warp_act_sum[b0] + rank0] = static_cast<std::int32_t>(t_loc);
                                }
                                if (static_cast<int>(t_loc + 256u) < E)
                                {
                                    const uint32_t off1 = sh.router.warp_cnt_sum[w_loc + 8u] + (sc1 - c1);
                                    expert_offsets[t_loc + 256u] = off1;
                                    sh.router.scan_cnt[t_loc + 256u] = off1;
                                    if (c1 > 0u)
                                        active_experts[sh.router.warp_act_sum[b1] + rank1] = static_cast<std::int32_t>(t_loc + 256u);
                                }
                                __syncthreads();
                                const int total_pairs = lr * inv.top_k;
                                for (int p = static_cast<int>(t_loc); p < total_pairs; p += 256)
                                {
                                    const int r = p / inv.top_k;
                                    const int slot = p - r * inv.top_k;
                                    float rf;
                                    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(rf) : "l"(inv.routing_indices_out + p));
                                    const std::int32_t eid = static_cast<std::int32_t>(rf);
                                    if (local_mask == nullptr || local_mask[eid] != 0u)
                                    {
                                        const uint32_t pos = atomicAdd(&sh.router.scan_cnt[eid], 1u);
                                        packed_src[pos] = (r << 8) | slot;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            else
            {
                const int cta_id = detail::gv::readCtaIdFresh();
                const int num_ctas = static_cast<int>(gridDim.x);
                const unsigned tid = threadIdx.x;
                const unsigned warp = tid >> 5;
                const unsigned lane = tid & 31u;
                auto *sb = static_cast<unsigned char *>(inv.scratch);
                const std::uint8_t *local_mask = mapped_bank_sh.local_mask;
                auto *router_logits  = reinterpret_cast<float *>(sb + inv.scratch_off[10]);
                auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
                auto *expert_offsets = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[12]);
                auto *active_experts = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13]);
                auto *counters       = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
                auto *packed_src     = counters + 8;

                if (kCompat && inv.num_experts <= 512)
                {
                    for (int r = cta_id; r < live_rows; r += num_ctas)
                    {
                        const float *logits = router_logits + static_cast<std::size_t>(r) * inv.num_experts;
                        const int e0 = static_cast<int>(tid);
                        const int e1 = e0 + 256;
                        float v0 = (e0 < inv.num_experts) ? logits[e0] : -INFINITY;
                        float v1 = (e1 < inv.num_experts) ? logits[e1] : -INFINITY;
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
                        sh.router.probs[e0] = (e0 < inv.num_experts) ? (v0 * inv_sum) : -2.0f;
                        sh.router.probs[e1] = (e1 < inv.num_experts) ? (v1 * inv_sum) : -2.0f;
                        __syncthreads();
                        if (warp == 0u)
                        {
                            float p[16];
#pragma unroll
                            for (int i = 0; i < 16; ++i)
                                p[i] = sh.router.probs[static_cast<int>(lane) + i * 32];
#pragma unroll 1
                            for (int k = 0; k < inv.top_k; ++k)
                            {
                                float bv = p[0];
                                std::int32_t bi = static_cast<std::int32_t>(lane);
#pragma unroll
                                for (int i = 1; i < 16; ++i)
                                {
                                    const std::int32_t ei = static_cast<std::int32_t>(lane) + i * 32;
                                    if (p[i] > bv || (p[i] == bv && ei < bi)) { bv = p[i]; bi = ei; }
                                }
#pragma unroll
                                for (int m = 16; m > 0; m >>= 1)
                                {
                                    const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                                    const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                                }
                                if (lane == 0u) { sh.router.top_val[k] = bv; sh.router.top_idx[k] = bi; }
                                if ((bi & 31) == static_cast<std::int32_t>(lane))
                                {
                                    const int slot_i = bi >> 5;
#pragma unroll
                                    for (int i = 0; i < 16; ++i)
                                        if (i == slot_i) p[i] = -2.0f;
                                }
                            }
                        }
                        __syncthreads();
                        if (static_cast<int>(tid) < inv.top_k)
                        {
                            const std::int32_t eid = sh.router.top_idx[tid];
                            float w = sh.router.top_val[tid];
                            if (inv.norm_topk_prob)
                            {
                                float ts = 0.0f;
                                for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                                if (ts > 0.0f) w /= ts;
                            }
                            const std::size_t sidx = static_cast<std::size_t>(r) * inv.top_k + tid;
                            inv.routing_indices_out[sidx] = static_cast<float>(eid);
                            inv.routing_weights_out[sidx] = w;
                            if (live_rows > 1 && (local_mask == nullptr || local_mask[eid] != 0u))
                                atomicAdd(&expert_counts[eid], 1u);
                        }
                        __syncthreads();
                        if (live_rows == 1 && tid == 0u)
                        {
                            int n_active = 0;
                            for (int slot = 0; slot < inv.top_k; ++slot)
                            {
                                const std::int32_t eid = sh.router.top_idx[slot];
                                if (local_mask == nullptr || local_mask[eid] != 0u)
                                {
                                    active_experts[n_active] = eid;
                                    expert_offsets[eid] = static_cast<std::uint32_t>(n_active);
                                    expert_counts[eid] = 1u;
                                    packed_src[n_active] = slot;
                                    ++n_active;
                                }
                            }
                            expert_offsets[inv.num_experts] = static_cast<std::uint32_t>(n_active);
                            counters[0] = n_active;
                        }
                    }
                }
                else
                {
                    const int lr_tk = kCompat ? live_rows : sh.loop_meta[7];
                    for (int r = cta_id; r < lr_tk; r += num_ctas)
                    {
                        float *logits = router_logits + static_cast<std::size_t>(r) * inv.num_experts;
                        float rmax = -INFINITY;
                        for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                            rmax = fmaxf(rmax, logits[e]);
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
                            const float p = expf(logits[e] - max_val);
                            logits[e] = p;
                            rsum += p;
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
                            logits[e] *= inv_sum;
                        __syncthreads();

                        for (int k = 0; k < inv.top_k; ++k)
                        {
                            float bv = -1.0f;
                            std::int32_t bi = inv.num_experts;
                            for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                            {
                                const float v = logits[e];
                                if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                            }
#pragma unroll
                            for (int m = 16; m > 0; m >>= 1)
                            {
                                const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                                const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                            }
                            if (lane == 0u) { sh.router.warp_max[warp] = bv; sh.router.warp_idx[warp] = bi; }
                            __syncthreads();
                            if (tid == 0u)
                            {
                                float gv = -1.0f; std::int32_t gi = inv.num_experts;
                                for (int w = 0; w < 8; ++w)
                                {
                                    if (sh.router.warp_max[w] > gv || (sh.router.warp_max[w] == gv && sh.router.warp_idx[w] < gi))
                                    { gv = sh.router.warp_max[w]; gi = sh.router.warp_idx[w]; }
                                }
                                sh.router.top_val[k] = gv;
                                sh.router.top_idx[k] = gi;
                                logits[gi] = -2.0f;
                            }
                            __syncthreads();
                        }
                        if (static_cast<int>(tid) < inv.top_k)
                        {
                            const std::int32_t eid = sh.router.top_idx[tid];
                            float w = sh.router.top_val[tid];
                            if (inv.norm_topk_prob)
                            {
                                float ts = 0.0f;
                                for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                                if (ts > 0.0f) w /= ts;
                            }
                            const std::size_t sidx = static_cast<std::size_t>(r) * inv.top_k + tid;
                            inv.routing_indices_out[sidx] = static_cast<float>(eid);
                            inv.routing_weights_out[sidx] = w;
                            if (lr_tk > 1 && (local_mask == nullptr || local_mask[eid] != 0u))
                                atomicAdd(&expert_counts[eid], 1u);
                        }
                        __syncthreads();
                        if (lr_tk == 1 && tid == 0u)
                        {
                            int n_active = 0;
                            for (int slot = 0; slot < inv.top_k; ++slot)
                            {
                                const std::int32_t eid = sh.router.top_idx[slot];
                                if (local_mask == nullptr || local_mask[eid] != 0u)
                                {
                                    active_experts[n_active] = eid;
                                    expert_offsets[eid] = static_cast<std::uint32_t>(n_active);
                                    expert_counts[eid] = 1u;
                                    packed_src[n_active] = slot;
                                    ++n_active;
                                }
                            }
                            expert_offsets[inv.num_experts] = static_cast<std::uint32_t>(n_active);
                            counters[0] = n_active;
                        }
                    }
                }
            }

            if constexpr (!kCompat)
            {
                const int lr = detail::gv::readLmFresh(sh.loop_meta, 7);
                const int c_fresh = detail::gv::readCtaIdFresh();
                const int gd_fresh = static_cast<int>(gridDim.x);
                const bool is_ew = (mapped_bank_sh.phase_flags & 16u) != 0u;
                const bool has_sh_q8_dn = (inv.shared_intermediate > 0 && inv.shared_output != nullptr &&
                    inv.shared_down.weights.codebook_id == 19u);
                bool did_act_sums = false;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                // Precompute L1-hot int16_t 32-element activation byte sums into dead scratch_off[1]
                // on tail CTA (hidden completely behind Top-K -> 0.0 us on critical path!).
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                              Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                              Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                              Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                {
                    if (c_fresh == gd_fresh - 1 &&
                        ((inv.routed_gate_up_codebook_mask & ((1ULL << 5) | (1ULL << 7))) != 0u))
                    {
                        auto *sba = static_cast<unsigned char *>(inv.scratch);
                        ::llaminar2::cuda::grouped_verifier_hc_ffn::roofline_detail::precomputeVerifierActSums(
                            reinterpret_cast<const int8_t *>(sba + inv.scratch_off[6]),
                            reinterpret_cast<std::int16_t *>(sba + inv.scratch_off[1]),
                            lr, inv.hidden);
                        did_act_sums = true;
                    }
                }
#endif
                if (threadIdx.x == 0u)
                {
                    sh.loop_meta[0] = 0;
                    sh.loop_meta[1] = 1;
                    sh.loop_meta[2] = 0;
                }
                __syncthreads();
                if (is_ew)
                {
                    if (c_fresh >= lr && c_fresh < mapped_bank_sh.rtr_ctas)
                    {
                        const int disp_end = lr + static_cast<int>(inv.dispatch_lane_count);
                        if (c_fresh < disp_end)
                        {
                            {
                                auto *ctrs_u = reinterpret_cast<std::uint32_t *>(
                                    static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                                protocol::waitDeviceCountAtLeastU32(&ctrs_u[6], 1u);
                            }
                            protocol::phaseMappedDispatchMetadataSingleLane(
                                inv.dispatch_lanes,
                                static_cast<std::uint32_t>(
                                    detail::gv::readCtaIdFresh() - detail::gv::readLmFresh(sh.loop_meta, 7)),
                                &sh.proj);
                            auto *ctrs_u = reinterpret_cast<std::uint32_t *>(
                                static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                            protocol::phaseMappedDispatchSignalAndRelease(
                                &ctrs_u[7],
                                static_cast<std::uint32_t>(inv.dispatch_lane_count) +
                                    static_cast<std::uint32_t>(detail::gv::readLmFresh(sh.loop_meta, 7)) - 1u,
                                inv.dispatch_lanes, inv.dispatch_lane_count);
                        }
                        else if (has_sh_q8_dn && ((mapped_bank_sh.phase_flags & 1u) != 0u))
                        {
                            auto *sh_done = reinterpret_cast<std::uint32_t *>(
                                static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[17]);
                            const std::uint32_t sh_tiles = static_cast<std::uint32_t>(inv.shared_intermediate >> 5);
                            protocol::waitDeviceCountAtLeastU32(&sh_done[sh_tiles], sh_tiles);
                            if (threadIdx.x == 0u)
                            {
                                sh.loop_meta[0] = c_fresh - disp_end;
                                sh.loop_meta[1] = mapped_bank_sh.rtr_ctas - disp_end;
                                sh.loop_meta[2] = 1;
                            }
                            __syncthreads();
                        }
                    }
                }
                else if (has_sh_q8_dn)
                {
                    const int skip_ctas = (lr < gd_fresh) ? lr : gd_fresh;
                    const bool sep = (gd_fresh > skip_ctas);
                    if (!sep || did_act_sums) __syncthreads();
                    const int s_base = sep ? (c_fresh - skip_ctas) : c_fresh;
                    const int s_stride = sep ? (gd_fresh - skip_ctas) : gd_fresh;
                    if (threadIdx.x == 0u)
                    {
                        sh.loop_meta[0] = s_base;
                        sh.loop_meta[1] = s_stride;
                        sh.loop_meta[2] = (s_base >= 0) ? 1 : 0;
                    }
                    __syncthreads();
                }
                if (detail::gv::readLmFresh(sh.loop_meta, 2) != 0)
                {
                    runSharedQ8DownRange(
                        detail::gv::readLmFresh(sh.loop_meta, 7),
                        detail::gv::readLmFresh(sh.loop_meta, 0),
                        detail::gv::readLmFresh(sh.loop_meta, 1));
                }
            }
            cooperative_groups::this_grid().sync();
            if constexpr (kCompat)
            {
                detail::invokePublishRuntimeLedger(&sh.proj, inv, mapped_bank_sh, live_rows);
            }

            if ((kCompat || inv.num_experts > 512 || inv.top_k > 16) && (kCompat ? live_rows : sh.loop_meta[7]) > 1)
            {
                if (detail::gv::readCtaIdFresh() == 0)
                {
                    if (kCompat && inv.num_experts <= 512)
                    {
                        const unsigned tid = threadIdx.x;
                        const unsigned warp = tid >> 5;
                        const unsigned lane = tid & 31u;
                        auto *sb = static_cast<unsigned char *>(inv.scratch);
                        const std::uint8_t *local_mask = mapped_bank_sh.local_mask;
                        auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
                        auto *expert_offsets = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[12]);
                        auto *active_experts = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13]);
                        auto *counters       = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
                        auto *packed_src     = counters + 8;
                        const int E = inv.num_experts;
                        uint32_t c0 = (static_cast<int>(tid) < E) ? expert_counts[tid] : 0u;
                        uint32_t c1 = (static_cast<int>(tid + 256u) < E) ? expert_counts[tid + 256u] : 0u;
                        uint32_t a0 = (c0 > 0u) ? 1u : 0u;
                        uint32_t a1 = (c1 > 0u) ? 1u : 0u;
                        uint32_t sc0 = c0, sc1 = c1, sa0 = a0, sa1 = a1;
#pragma unroll
                        for (int off = 1; off < 32; off <<= 1)
                        {
                            const uint32_t vc0 = __shfl_up_sync(0xffffffffu, sc0, off);
                            const uint32_t vc1 = __shfl_up_sync(0xffffffffu, sc1, off);
                            const uint32_t va0 = __shfl_up_sync(0xffffffffu, sa0, off);
                            const uint32_t va1 = __shfl_up_sync(0xffffffffu, sa1, off);
                            if (lane >= static_cast<unsigned>(off))
                            {
                                sc0 += vc0; sc1 += vc1;
                                sa0 += va0; sa1 += va1;
                            }
                        }
                        if (lane == 31u)
                        {
                            sh.router.warp_cnt_sum[warp]      = sc0;
                            sh.router.warp_cnt_sum[warp + 8u] = sc1;
                            sh.router.warp_act_sum[warp]      = sa0;
                            sh.router.warp_act_sum[warp + 8u] = sa1;
                        }
                        __syncthreads();
                        if (tid == 0u)
                        {
                            uint32_t rc = 0u, ra = 0u;
                            for (int w = 0; w < 16; ++w)
                            {
                                const uint32_t vc = sh.router.warp_cnt_sum[w];
                                const uint32_t va = sh.router.warp_act_sum[w];
                                sh.router.warp_cnt_sum[w] = rc;
                                sh.router.warp_act_sum[w] = ra;
                                rc += vc;
                                ra += va;
                            }
                            expert_offsets[E] = rc;
                            counters[0] = static_cast<std::int32_t>(ra);
                        }
                        __syncthreads();
                        if (static_cast<int>(tid) < E)
                        {
                            expert_offsets[tid] = sh.router.warp_cnt_sum[warp] + (sc0 - c0);
                            if (c0 > 0u) active_experts[sh.router.warp_act_sum[warp] + (sa0 - a0)] = static_cast<std::int32_t>(tid);
                            expert_counts[tid] = 0u;
                        }
                        if (static_cast<int>(tid + 256u) < E)
                        {
                            expert_offsets[tid + 256u] = sh.router.warp_cnt_sum[warp + 8u] + (sc1 - c1);
                            if (c1 > 0u) active_experts[sh.router.warp_act_sum[warp + 8u] + (sa1 - a1)] = static_cast<std::int32_t>(tid + 256u);
                            expert_counts[tid + 256u] = 0u;
                        }
                        __syncthreads();
                        const int total_pairs = (kCompat ? live_rows : sh.loop_meta[7]) * inv.top_k;
                        for (int p = static_cast<int>(tid); p < total_pairs; p += 256)
                        {
                            const int r = p / inv.top_k;
                            const int slot = p - r * inv.top_k;
                            const std::int32_t eid = static_cast<std::int32_t>(inv.routing_indices_out[p]);
                            if (local_mask == nullptr || local_mask[eid] != 0u)
                            {
                                const uint32_t pos = expert_offsets[eid] + atomicAdd(&expert_counts[eid], 1u);
                                packed_src[pos] = (r << 8) | slot;
                            }
                        }
                    }
                    else if (threadIdx.x == 0u)
                    {
                        auto *sb = static_cast<unsigned char *>(inv.scratch);
                        const std::uint8_t *local_mask = mapped_bank_sh.local_mask;
                        auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
                        auto *expert_offsets = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[12]);
                        auto *active_experts = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13]);
                        auto *counters       = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
                        auto *packed_src     = counters + 8;
                        std::uint32_t running = 0u;
                        int n_active = 0;
                        for (int e = 0; e < inv.num_experts; ++e)
                        {
                            expert_offsets[e] = running;
                            const std::uint32_t cnt = expert_counts[e];
                            if (cnt > 0u)
                            {
                                active_experts[n_active++] = e;
                                running += cnt;
                            }
                            expert_counts[e] = 0u;
                        }
                        expert_offsets[inv.num_experts] = running;
                        counters[0] = n_active;
                        const int lr_c = kCompat ? live_rows : sh.loop_meta[7];
                        for (int r = 0; r < lr_c; ++r)
                        {
                            for (int slot = 0; slot < inv.top_k; ++slot)
                            {
                                const std::int32_t eid = static_cast<std::int32_t>(inv.routing_indices_out[r * inv.top_k + slot]);
                                if (local_mask == nullptr || local_mask[eid] != 0u)
                                {
                                    const std::uint32_t pos = expert_offsets[eid] + expert_counts[eid]++;
                                    packed_src[pos] = (r << 8) | slot;
                                }
                            }
                        }
                    }
                }
                cooperative_groups::this_grid().sync();
            }
        }

        // ---------------------------------------------------------------------
        // Phase 2b: 1-Wave Super-Overlapped DispatchMeta || DispatchHidden ||
        //           RuntimeLedger || NonLocalZero (CUDA root) OR Ledger || NonLocalZero (peer)
        //           (Skipped when use_early_wake already dispatched & released MI50 in Phase 2!)
        // ---------------------------------------------------------------------
        if constexpr (!kCompat)
        {
            if ((mapped_bank_sh.phase_flags & 16u) == 0u &&
                inv.dispatch_lane_count > 0u && inv.dispatch_lanes != nullptr)
            {
                detail::invokePublishRuntimeLedger(
                    &sh.proj, inv, mapped_bank_sh, detail::gv::readLmFresh(sh.loop_meta, 7));
                if (inv.dispatch_has_begin_original)
                {
                    protocol::phaseMappedDispatchBeginOriginal(
                        inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
                    cooperative_groups::this_grid().sync();
                }
                protocol::phaseMappedDispatchAcquireStage0(
                    inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
                protocol::phaseMappedDispatchMetadata(
                    inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
                cooperative_groups::this_grid().sync();
                protocol::phaseMappedDispatchHidden(
                    inv.dispatch_lanes, inv.dispatch_lane_count,
                    detail::gv::readLmFresh(sh.loop_meta, 7), &sh.proj);
                cooperative_groups::this_grid().sync();
                if (detail::gv::readCtaIdFresh() == 0)
                {
                    protocol::phaseMappedDispatchReleaseTimelines(
                        inv.dispatch_lanes, inv.dispatch_lane_count);
                }
            }
            else
            {
                // Early-wake root (MI50 already released in Phase 2!), non-root peer (CUDA:1),
                // or local-only: publish ledger on CTA 0 and zero non-local slots on remaining CTAs
                // with ZERO extra grid.sync() (Phase 3a does not touch route_partials or runtime_layer,
                // and ends with an unconditional grid.sync()!).
                if (detail::gv::readCtaIdFresh() == 0)
                {
                    detail::invokePublishRuntimeLedgerSingleCta(
                        &sh.proj, inv, mapped_bank_sh, detail::gv::readLmFresh(sh.loop_meta, 7));
                }
                if (mapped_bank_sh.local_mask != nullptr)
                {
                    const int z_cta = detail::gv::readCtaIdFresh();
                    const int z_num = static_cast<int>(gridDim.x);
                    const int z_id = (z_num > 1) ? (z_cta - 1) : 0;
                    const int z_cnt = (z_num > 1) ? (z_num - 1) : 1;
                    if (z_id >= 0)
                    {
                        protocol::phaseMappedZeroNonLocalSlotsRange(
                            inv.route_partials, inv.routing_indices_out, mapped_bank_sh.local_mask,
                            detail::gv::readLmFresh(sh.loop_meta, 7) * inv.top_k, inv.hidden, z_id, z_cnt);
                    }
                }
                if (threadIdx.x == 0u)
                    mapped_bank_sh.phase_flags |= 4u;
                __syncthreads();
            }
        }
        else if (inv.dispatch_lane_count > 0u && inv.dispatch_lanes != nullptr)
        {
            if (inv.dispatch_has_begin_original)
            {
                protocol::phaseMappedDispatchBeginOriginal(
                    inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
                cooperative_groups::this_grid().sync();
            }
            protocol::phaseMappedDispatchAcquireStage0(
                inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
            protocol::phaseMappedDispatchMetadata(
                inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
            cooperative_groups::this_grid().sync();
            protocol::phaseMappedDispatchHidden(
                inv.dispatch_lanes, inv.dispatch_lane_count, live_rows, &sh.proj);
            cooperative_groups::this_grid().sync();
            if (detail::gv::readCtaIdFresh() == 0)
            {
                protocol::phaseMappedDispatchReleaseTimelines(inv.dispatch_lanes, inv.dispatch_lane_count);
            }
        }
        if (inv.ticket_publish != nullptr && detail::gv::readCtaIdFresh() == 0)
        {
            protocol::phaseMappedTicketPublishSingleCta(
                inv.ticket_publish, kCompat ? live_rows : detail::gv::readLmFresh(sh.loop_meta, 7));
        }

        // ---------------------------------------------------------------------
        // Phase 3a: Dynamic Work-Stealing Local Routed Gate + Up
        // ---------------------------------------------------------------------
        if constexpr (!kCompat)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            constexpr bool kShardHasFusedIq2 =
                (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQc);
            if constexpr (kShardHasFusedIq2)
            {
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
                {
                    const std::uint64_t mask = inv.routed_gate_up_codebook_mask
                        ? inv.routed_gate_up_codebook_mask : ~std::uint64_t{0};
                    if ((mask & (1ULL << 15)) != 0u)
                        grouped_verifier::stageVerifierIq2XxsLutNoSync(sh.proj.ldm_iq2.lut_xxs, threadIdx.x);
                    if ((mask & (1ULL << 14)) != 0u)
                        grouped_verifier::stageVerifierIq2XsLutNoSync(sh.proj.ldm_iq2.lut_xs, threadIdx.x);
                    if ((mask & (1ULL << 13)) != 0u)
                        grouped_verifier::stageVerifierIq2SLutNoSync(sh.proj.ldm_iq2.lut_s, threadIdx.x);
                }
                else
                {
                    grouped_verifier::stageVerifierIq2SLutNoSync(sh.proj.ldm_iq2.lut_s, threadIdx.x);
                }

                constexpr bool kAllowAll = (Shard == PrefillHCFFNCodebookShard::ShardIQ2);
                auto fetch_next_iq2_task = [&](int dst_slot) __attribute__((always_inline)) {
                    auto *sbp = static_cast<unsigned char *>(inv.scratch);
                    auto *ctrs = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]);
                    const int task = atomicAdd(&ctrs[1], 1);
                    sh.loop_meta[3 + dst_slot] = task;
                    if (task < sh.loop_meta[2])
                    {
                        const int ae = task / sh.loop_meta[0];
                        const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                        const int rc = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                        const auto *rt_exp = mapped_bank_sh.rt_exp;
                        const DeviceNativeQuantisedMatrixDesc &wg = rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid];
                        const DeviceNativeQuantisedMatrixDesc &wu = rt_exp ? rt_exp[eid].up   : inv.direct_up_descs[eid];
                        const unsigned bps_rt = static_cast<unsigned>(sh.loop_meta[1]);
                        int mode = 2;
                        if (rc <= 4)
                        {
                            if constexpr (kAllowAll)
                            {
                                if (wg.codebook_id == 15u && wu.codebook_id == 15u &&
                                    bps_rt == 5u && (static_cast<unsigned>(wg.blocks_per_row) % 5u) == 0u &&
                                    grouped_verifier::verifierIq2FastPrimaryEligible<15>(wg) &&
                                    grouped_verifier::verifierIq2FastPrimaryEligible<15>(wu))
                                {
                                    mode = 0;
                                }
                                else if (wg.codebook_id == 14u && wu.codebook_id == 14u &&
                                         grouped_verifier::verifierIq2FastPrimaryEligible<14>(wg) &&
                                         grouped_verifier::verifierIq2FastPrimaryEligible<14>(wu))
                                {
                                    mode = 3;
                                }
                            }
                            if (mode == 2 &&
                                wg.codebook_id == 13u && wu.codebook_id == 13u &&
                                grouped_verifier::verifierIq2FastPrimaryEligible<13>(wg) &&
                                grouped_verifier::verifierIq2FastPrimaryEligible<13>(wu))
                            {
                                mode = 1;
                            }
                        }
                        sh.loop_meta[5 + dst_slot] = mode;
                        if constexpr (kAllowAll)
                        {
                            if (mode == 0)
                            {
                                const std::uint32_t st_f = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                                const auto *pk_f = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + st_f;
                                std::uint32_t sp = static_cast<std::uint32_t>(pk_f[0] >> 8) & 0xffu;
                                if (rc > 1) sp |= (static_cast<std::uint32_t>(pk_f[1] >> 8) & 0xffu) << 8u;
                                if (rc > 2) sp |= (static_cast<std::uint32_t>(pk_f[2] >> 8) & 0xffu) << 16u;
                                if (rc > 3) sp |= (static_cast<std::uint32_t>(pk_f[3] >> 8) & 0xffu) << 24u;
                                sh.loop_meta[10 + dst_slot] = static_cast<int>(sp);
                            }
                        }
                    }
                };
                if (threadIdx.x == 0u)
                {
                    auto *ctrs = reinterpret_cast<std::int32_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                    const int rt_tiles32 = inv.routed_intermediate >> 5;
                    const unsigned kb_i = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                    const int tot_iq2 = ctrs[0] * rt_tiles32;
                    sh.loop_meta[0] = rt_tiles32;
                    sh.loop_meta[1] = static_cast<int>((static_cast<unsigned>(inv.hidden >> 5) + kb_i - 1u) / kb_i);
                    sh.loop_meta[2] = tot_iq2;
                    sh.loop_meta[9] = 0;
                    if (tot_iq2 > 0)
                    {
                        fetch_next_iq2_task(0);
                    }
                    else
                    {
                        sh.loop_meta[3] = 0;
                        sh.loop_meta[5] = -1;
                    }
                }
                __syncthreads();
#pragma unroll 1
                while (sh.loop_meta[3] < sh.loop_meta[2])
                {
                    auto quant_pair = [&](float g0, float u0, bool do_hi, float g1, float u1) __attribute__((always_inline)) {
                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
                        const int task = sh.loop_meta[3];
                        const int rt_tiles32 = sh.loop_meta[0];
                        const int ae = task / rt_tiles32;
                        const unsigned blk = static_cast<unsigned>(task - ae * rt_tiles32);
                        const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                        const int r_cnt_q = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                        const std::uint32_t start_q = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                        auto *rt_q8_c = reinterpret_cast<int8_t *>(sbp + inv.scratch_off[15]);
                        auto *rt_q8_s = reinterpret_cast<float *>(sbp + inv.scratch_off[16]);
                        const unsigned tf_q = grouped_verifier::verifierReadTidFresh();
                        const unsigned w_loc = tf_q >> 5;
                        const unsigned l_loc = tf_q & 31u;
                        const int n_hi = do_hi ? 2 : 1;
#pragma unroll 1
                        for (int hi = 0; hi < n_hi; ++hi)
                        {
                            const unsigned rr = w_loc + (hi ? 8u : 0u);
                            if (static_cast<int>(rr) < r_cnt_q)
                            {
                                const float gv = hi ? g1 : g0;
                                const float uv = hi ? u1 : u0;
                                const float y = (gv / (1.0f + expf(-gv))) * uv;
                                const std::size_t bi = static_cast<std::size_t>(start_q + rr) * static_cast<unsigned>(rt_tiles32) + blk;
                                grouped_verifier::verifierQuantizeBlock32(
                                    y, rt_q8_c + bi * 32u, rt_q8_s + bi, l_loc);
                            }
                        }
                    };
                    {
                        float fg0 = 0.0f, fu0 = 0.0f;
                        bool do_fast_q = false;
                        const int cur_m = sh.loop_meta[5];
                        if (kAllowAll && cur_m == 0)
                        {
                            if constexpr (kAllowAll)
                            {
                                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                                const int task = sh.loop_meta[3];
                                const int rt_tiles32 = sh.loop_meta[0];
                                const int ae = task / rt_tiles32;
                                const unsigned blk = static_cast<unsigned>(task - ae * rt_tiles32);
                                const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                                const int rc = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                                const auto *rt_exp = mapped_bank_sh.rt_exp;
                                static_assert(offsetof(detail::gv::VerifierHCFFNShared, proj) == 0u);
                                constexpr unsigned kUnsafeModeOff = static_cast<unsigned>(
                                    offsetof(detail::gv::VerifierHCFFNShared, loop_meta) + 5u * sizeof(int));
                                constexpr unsigned kSrPackOff = static_cast<unsigned>(
                                    offsetof(detail::gv::VerifierHCFFNShared, loop_meta) + 10u * sizeof(int));
                                grouped_verifier::verifierIq2XxsBps5DualGateUpDp4a32<kUnsafeModeOff, kSrPackOff>(
                                    rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid],
                                    rt_exp ? rt_exp[eid].up   : inv.direct_up_descs[eid],
                                    static_cast<unsigned>(inv.routed_gate_up_k_partitions),
                                    blk << 5, rc,
                                    nullptr,
                                    reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]),
                                    reinterpret_cast<const float *>(sbp + inv.scratch_off[7]),
                                    sh.proj, fg0, fu0);
                                do_fast_q = (detail::gv::readLmFresh(sh.loop_meta, 5) == 0);
                            }
                        }
                        else if (cur_m == 1)
                        {
                            auto *sbp = static_cast<unsigned char *>(inv.scratch);
                            const int task = sh.loop_meta[3];
                            const int rt_tiles32 = sh.loop_meta[0];
                            const int ae = task / rt_tiles32;
                            const unsigned blk = static_cast<unsigned>(task - ae * rt_tiles32);
                            const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                            const int rc = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                            const std::uint32_t st = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                            const auto *rt_exp = mapped_bank_sh.rt_exp;
                            grouped_verifier::verifierIq2NineByteDualGateUpDp4a32<13>(
                                rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid],
                                rt_exp ? rt_exp[eid].up   : inv.direct_up_descs[eid],
                                static_cast<unsigned>(inv.routed_gate_up_k_partitions),
                                static_cast<unsigned>(sh.loop_meta[1]), blk << 5, rc,
                                reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + st,
                                reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]),
                                reinterpret_cast<const float *>(sbp + inv.scratch_off[7]),
                                sh.proj, fg0, fu0);
                            do_fast_q = true;
                        }
                        else if (kAllowAll && cur_m == 3)
                        {
                            if constexpr (kAllowAll)
                            {
                                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                                const int task = sh.loop_meta[3];
                                const int rt_tiles32 = sh.loop_meta[0];
                                const int ae = task / rt_tiles32;
                                const unsigned blk = static_cast<unsigned>(task - ae * rt_tiles32);
                                const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                                const int rc = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                                const std::uint32_t st = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                                const auto *rt_exp = mapped_bank_sh.rt_exp;
                                grouped_verifier::verifierIq2NineByteDualGateUpDp4a32<14>(
                                    rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid],
                                    rt_exp ? rt_exp[eid].up   : inv.direct_up_descs[eid],
                                    static_cast<unsigned>(inv.routed_gate_up_k_partitions),
                                    static_cast<unsigned>(sh.loop_meta[1]), blk << 5, rc,
                                    reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + st,
                                    reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]),
                                    reinterpret_cast<const float *>(sbp + inv.scratch_off[7]),
                                    sh.proj, fg0, fu0,
                                    static_cast<std::uint32_t>(__cvta_generic_to_shared(&sh.loop_meta[5])));
                                do_fast_q = (detail::gv::readLmFresh(sh.loop_meta, 5) == 3);
                            }
                        }
                        if (do_fast_q)
                            quant_pair(fg0, fu0, false, 0.0f, 0.0f);
                    }
                    if (detail::gv::readLmFresh(sh.loop_meta, 5) == 2)
                    {
                        if (threadIdx.x == 0u) sh.loop_meta[9] = 0;
                        __syncthreads();
#pragma unroll 1
                        while (sh.loop_meta[9] < 2)
                        {
                            float o0 = 0.0f, o1 = 0.0f;
                            {
                                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                                const int task = sh.loop_meta[3];
                                const int rt_tiles32 = sh.loop_meta[0];
                                const int ae = task / rt_tiles32;
                                const unsigned blk = static_cast<unsigned>(task - ae * rt_tiles32);
                                const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                                const int rc = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                                const std::uint32_t st = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                                const auto *rt_exp = mapped_bank_sh.rt_exp;
                                const auto &w = (sh.loop_meta[9] == 0)
                                    ? (rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid])
                                    : (rt_exp ? rt_exp[eid].up   : inv.direct_up_descs[eid]);
                                const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                                const unsigned bps_rt = static_cast<unsigned>(sh.loop_meta[1]);
                                const auto *pk = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + st;
                                const auto *ac = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]);
                                const auto *as = reinterpret_cast<const float *>(sbp + inv.scratch_off[7]);
                                if (rc >= 5 && grouped_verifier::verifierIq2FastEligibleDyn<kAllowAll>(w))
                                {
                                    grouped_verifier::verifierIq2Tile32LdmTmmaDyn<kAllowAll>(
                                        w, kb_rt, bps_rt, blk << 5, rc, pk, ac, as, sh.proj, o0, o1);
                                }
                                else
                                {
                                    detail::gv::verifierTile32Dp4aRegsGeneral<Shard>(
                                        w, kb_rt, bps_rt, blk << 5, rc, ac, as, sh.proj, pk, o0, o1);
                                }
                            }
                            {
                                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                                const int task = sh.loop_meta[3];
                                const int rt_tiles32 = sh.loop_meta[0];
                                const int ae = task / rt_tiles32;
                                const unsigned blk = static_cast<unsigned>(task - ae * rt_tiles32);
                                const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                                const int rc = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                                const std::uint32_t st = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                                auto *rt_g = reinterpret_cast<float *>(sbp + inv.scratch_off[17]);
                                const unsigned tf_m2 = grouped_verifier::verifierReadTidFresh();
                                const unsigned w_loc = tf_m2 >> 5;
                                const unsigned l_loc = tf_m2 & 31u;
                                const std::size_t bi0 = static_cast<std::size_t>(st + w_loc) * static_cast<unsigned>(rt_tiles32) + blk;
                                const std::size_t bi1 = static_cast<std::size_t>(st + w_loc + 8u) * static_cast<unsigned>(rt_tiles32) + blk;
                                if (sh.loop_meta[9] == 0)
                                {
                                    if (static_cast<int>(w_loc) < rc) rt_g[bi0 * 32u + l_loc] = o0;
                                    if (static_cast<int>(w_loc + 8u) < rc) rt_g[bi1 * 32u + l_loc] = o1;
                                }
                                else
                                {
                                    const float g0 = (static_cast<int>(w_loc) < rc) ? rt_g[bi0 * 32u + l_loc] : 0.0f;
                                    const float g1 = (static_cast<int>(w_loc + 8u) < rc) ? rt_g[bi1 * 32u + l_loc] : 0.0f;
                                    quant_pair(g0, o0, true, g1, o1);
                                }
                            }
                            __syncthreads();
                            if (threadIdx.x == 0u) sh.loop_meta[9] += 1;
                            __syncthreads();
                        }
                    }
                    if (threadIdx.x == 224u)
                        fetch_next_iq2_task(1);
                    __syncthreads();
                    if (threadIdx.x == 0u)
                    {
                        sh.loop_meta[3] = sh.loop_meta[4];
                        sh.loop_meta[5] = sh.loop_meta[6];
                        if constexpr (kAllowAll)
                            sh.loop_meta[10] = sh.loop_meta[11];
                    }
                    __syncthreads();
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                               Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                               Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQd ||
                               Shard == PrefillHCFFNCodebookShard::ShardHomA1)
            {
                namespace rl = ::llaminar2::cuda::grouped_verifier_hc_ffn::roofline_detail;
                static_assert(alignof(decltype(sh.proj)) >= 16u && sizeof(sh.proj) >= 23040u + 128u,
                              "GvDualGuArgs overlay must fit in VerifierProjectShared tail [23040..23168)");
                auto *gv_phase3_args = reinterpret_cast<unsigned char *>(&sh.proj) + 23040u;
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
                {
                    sh.proj.dp16.iq2_lut[threadIdx.x] =
                        __ldg(::llaminar2::cuda_native_quantised::d_iq3xxs_grid + threadIdx.x);
                }
                if (threadIdx.x == 0u)
                {
                    auto *ctrs = reinterpret_cast<std::int32_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                    const int rt_tiles32 = inv.routed_intermediate >> 5;
                    const int tot_t32 = ctrs[0] * rt_tiles32;
                    sh.loop_meta[0] = rt_tiles32;
                    sh.loop_meta[2] = tot_t32;
                    sh.loop_meta[1] = -1;
                }
                __syncthreads();
#pragma unroll 1
                while (true)
                {
                    if (threadIdx.x == 0u)
                    {
                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
                        auto *ctrs = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]);
                        int task = 0;
                        if (sh.loop_meta[2] > 0)
                        {
                            if (sh.loop_meta[1] < 0)
                            {
                                task = detail::gv::readCtaIdFresh();
                                sh.loop_meta[1] = 0;
                            }
                            else
                            {
                                task = static_cast<int>(gridDim.x) + atomicAdd(&ctrs[1], 1);
                            }
                        }
                        sh.loop_meta[3] = task;
                        sh.loop_meta[6] = 0;
                        if (task < sh.loop_meta[2])
                        {
                            const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                            const unsigned bps_rt = (static_cast<unsigned>(inv.hidden >> 5) + kb_rt - 1u) / kb_rt;
                            const int rt_tiles32 = sh.loop_meta[0];
                            const int ae = task / rt_tiles32;
                            const unsigned blk = static_cast<unsigned>(task - ae * rt_tiles32);
                            const std::int32_t eid = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                            const int r_cnt_gu = static_cast<int>(reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                            const auto *rt_exp = mapped_bank_sh.rt_exp;
                            const DeviceNativeQuantisedMatrixDesc *wg = rt_exp ? &rt_exp[eid].gate : &inv.direct_gate_descs[eid];
                            const DeviceNativeQuantisedMatrixDesc *wu = rt_exp ? &rt_exp[eid].up   : &inv.direct_up_descs[eid];
                            if (kb_rt <= 16u && wg->codebook_id == wu->codebook_id)
                            {
                                int kind = 0;
                                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
                                {
                                    if (wg->codebook_id == 5u &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wg) &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wu))
                                        kind = (r_cnt_gu <= 4) ? 5 : 105;
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                                {
                                    if (wg->codebook_id == 19u)
                                        kind = (r_cnt_gu <= 4) ? 19 : 119;
                                    else if (wg->codebook_id == 7u &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<7>(*wg) &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<7>(*wu))
                                        kind = (r_cnt_gu <= 4) ? 7 : 107;
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                                {
                                    if (wg->codebook_id == 8u &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<8>(*wg) &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<8>(*wu))
                                        kind = (r_cnt_gu <= 4) ? 8 : 108;
                                    else if (r_cnt_gu <= 4 && wg->codebook_id == 5u &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wg) &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wu))
                                        kind = 5;
                                    else if (r_cnt_gu <= 4 && wg->codebook_id == 7u &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<7>(*wg) &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<7>(*wu))
                                        kind = 7;
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
                                {
                                    if (wg->codebook_id == 12u &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<12>(*wg) &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<12>(*wu))
                                        kind = (r_cnt_gu <= 4) ? 12 : 112;
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
                                {
                                    if (wg->codebook_id == 24u &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<24>(*wg) &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<24>(*wu))
                                        kind = (r_cnt_gu <= 4) ? 24 : 124;
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                                {
                                    if (wg->codebook_id == 4u && r_cnt_gu <= 4)
                                        kind = 4;
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                                {
                                    if (wg->codebook_id == 0u)
                                        kind = (r_cnt_gu <= 4) ? 0x100 : 100;
                                    else if (r_cnt_gu <= 4 && wg->codebook_id == 5u &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wg) &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wu))
                                        kind = 5;
                                    else if (wg->codebook_id == 6u)
                                        kind = (r_cnt_gu <= 4) ? 6 : 106;
                                }
                                if (kind != 0)
                                {
                                    const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                                    auto &a = *reinterpret_cast<rl::GvDualGuArgs *>(gv_phase3_args);
                                    constexpr bool kShardHasPrecompSums =
                                        (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                                         Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                                         Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                                         Shard == PrefillHCFFNCodebookShard::ShardHomA1);
                                    a.wg = wg;
                                    a.wu = wu;
                                    a.packed_rows = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                                    a.act_codes = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]);
                                    a.act_scales = reinterpret_cast<const float *>(sbp + inv.scratch_off[7]);
                                    a.act_sums = (kShardHasPrecompSums &&
                                                  ((inv.routed_gate_up_codebook_mask & ((1ULL << 5) | (1ULL << 7))) != 0u))
                                        ? reinterpret_cast<const std::int16_t *>(sbp + inv.scratch_off[1]) : nullptr;
                                    a.rt_q8_c = reinterpret_cast<int8_t *>(sbp + inv.scratch_off[15]);
                                    a.rt_q8_s = reinterpret_cast<float *>(sbp + inv.scratch_off[16]);
                                    a.rt_q8_asum = rtAsumOk(detail::gv::readLmFresh(sh.loop_meta, 7))
                                        ? reinterpret_cast<std::int16_t *>(sbp + inv.scratch_off[0]) : nullptr;
                                    a.smem_iq3_lut = (kind == 12) ? sh.proj.dp16.iq2_lut : nullptr;
                                    a.kb = kb_rt;
                                    a.bps = bps_rt;
                                    a.col_base32 = blk << 5;
                                    a.start_row = start;
                                    a.rt_tiles32 = static_cast<unsigned>(rt_tiles32);
                                    a.blk_idx = blk;
                                    a.r_cnt = r_cnt_gu;
                                    sh.loop_meta[6] = kind;
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (detail::gv::readLmFresh(sh.loop_meta, 3) >= detail::gv::readLmFresh(sh.loop_meta, 2))
                        break;
                    const int kind = detail::gv::readLmFresh(sh.loop_meta, 6);
                    if (kind != 0)
                    {
                        if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
                        {
                            if (kind == 5) rl::gvLargeQuantDualGateUpDp4a32<5, true, true, true>(&sh.proj);
                            else rl::gvDual32LdmTmmaSwiGLU<5>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                        {
                            if (kind == 19) rl::gvLargeQuantDualGateUpDp4a32<19, true, false, true>(&sh.proj);
                            else if (kind == 119) rl::gvDual32LdmTmmaSwiGLU<19>(&sh.proj);
                            else if (kind == 7) rl::gvLargeQuantDualGateUpDp4a32<7, true, true, true>(&sh.proj);
                            else rl::gvDual32LdmTmmaSwiGLU<7>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                        {
                            if (kind == 8) rl::gvLargeQuantDualGateUpDp4a32<8, true>(&sh.proj);
                            else if (kind == 108) rl::gvDual32LdmTmmaSwiGLU<8>(&sh.proj);
                            else if (kind == 5) rl::gvLargeQuantDualGateUpDp4a32<5, true, true>(&sh.proj);
                            else rl::gvLargeQuantDualGateUpDp4a32<7, true, true>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
                        {
                            if (kind == 12) rl::gvLargeQuantDualGateUpDp4a32<12, true>(&sh.proj);
                            else rl::gvDual32LdmTmmaSwiGLU<12>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
                        {
                            if (kind == 24) rl::gvLargeQuantDualGateUpDp4a32<24, true>(&sh.proj);
                            else rl::gvDual32LdmTmmaSwiGLU<24>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                        {
                            rl::gvLargeQuantDualGateUpDp4a32<4, true>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                        {
                            if (kind == 0x100) rl::gvLargeQuantDualGateUpDp4a32<0, true>(&sh.proj);
                            else if (kind == 100) rl::gvDual32LdmTmmaSwiGLU<0>(&sh.proj);
                            else if (kind == 5) rl::gvLargeQuantDualGateUpDp4a32<5, true, true>(&sh.proj);
                            else if (kind == 6) rl::gvLargeQuantDualGateUpDp4a32<6, true>(&sh.proj);
                            else rl::gvDual32LdmTmmaSwiGLU<6>(&sh.proj);
                        }
                    }
                    else
                    {
                        if (threadIdx.x == 0u) sh.loop_meta[5] = 0;
                        __syncthreads();
#pragma unroll 1
                        while (detail::gv::readLmFresh(sh.loop_meta, 5) < 4)
                        {
                            auto *sbp = static_cast<unsigned char *>(inv.scratch);
                            const int sub = detail::gv::readLmFresh(sh.loop_meta, 5);
                            const int task = detail::gv::readLmFresh(sh.loop_meta, 3);
                            const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                            const unsigned bps_rt = (static_cast<unsigned>(inv.hidden >> 5) + kb_rt - 1u) / kb_rt;
                            const int rt_tiles32 = detail::gv::readLmFresh(sh.loop_meta, 0);
                            const int ae = task / rt_tiles32;
                            const unsigned blk = static_cast<unsigned>(task - ae * rt_tiles32);
                            const std::int32_t eid = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                            const int r_cnt_gu = static_cast<int>(reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                            const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                            const auto *rt_exp = mapped_bank_sh.rt_exp;
                            const bool is_up_s = (sub >= 2);
                            const DeviceNativeQuantisedMatrixDesc &w_s = is_up_s
                                ? (rt_exp ? rt_exp[eid].up : inv.direct_up_descs[eid])
                                : (rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid]);
                            const std::size_t rt_half_floats = is_up_s
                                ? (static_cast<std::size_t>(detail::gv::readLmFresh(sh.loop_meta, 7)) *
                                   static_cast<std::size_t>(inv.top_k) *
                                   static_cast<std::size_t>(inv.routed_intermediate))
                                : 0u;
                            float *dst_s = reinterpret_cast<float *>(sbp + inv.scratch_off[17]) + rt_half_floats;
                            detail::gv::dispatchVerifierTile16Row8<Shard, true, false, true>(
                                w_s, kb_rt, bps_rt, (blk << 5) + ((sub & 1) ? 16u : 0u), r_cnt_gu,
                                reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]),
                                reinterpret_cast<const float *>(sbp + inv.scratch_off[7]),
                                sh.proj, dst_s, start,
                                reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start);
                            __syncthreads();
                            if (threadIdx.x == 0u) sh.loop_meta[5] += 1;
                            __syncthreads();
                        }
                        {
                            auto *sbp = static_cast<unsigned char *>(inv.scratch);
                            const int task = sh.loop_meta[3];
                            const int rt_tiles32 = sh.loop_meta[0];
                            const int ae = task / rt_tiles32;
                            const unsigned blk = static_cast<unsigned>(task - ae * rt_tiles32);
                            const std::int32_t eid = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                            const int r_cnt_gu = static_cast<int>(reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                            const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                            const std::size_t rt_half_floats =
                                static_cast<std::size_t>(sh.loop_meta[7]) * static_cast<std::size_t>(inv.top_k) *
                                static_cast<std::size_t>(inv.routed_intermediate);
                            const float *rt_g = reinterpret_cast<const float *>(sbp + inv.scratch_off[17]);
                            const float *rt_u = rt_g + rt_half_floats;
                            auto *rt_q8_c = reinterpret_cast<int8_t *>(sbp + inv.scratch_off[15]);
                            auto *rt_q8_s = reinterpret_cast<float *>(sbp + inv.scratch_off[16]);
                            auto *rt_q8_asum = rtAsumOk(detail::gv::readLmFresh(sh.loop_meta, 7))
                                ? reinterpret_cast<std::int16_t *>(sbp + inv.scratch_off[0]) : nullptr;
                            const unsigned tf_q = grouped_verifier::verifierReadTidFresh();
                            const unsigned w_q = tf_q >> 5;
                            const unsigned l_q = tf_q & 31u;
                            for (int rr = static_cast<int>(w_q); rr < r_cnt_gu; rr += 8)
                            {
                                const std::size_t bi = static_cast<std::size_t>(start + static_cast<unsigned>(rr)) *
                                                       static_cast<unsigned>(rt_tiles32) + blk;
                                const std::size_t fo = bi * 32u + l_q;
                                const float gv = rt_g[fo];
                                const float uv = rt_u[fo];
                                const float yv = (gv / (1.0f + expf(-gv))) * uv;
                                rl::quantBlock32OptAsum(
                                    yv, rt_q8_c + bi * 32u, rt_q8_s + bi,
                                    rt_q8_asum ? (rt_q8_asum + bi) : nullptr, l_q);
                            }
                            __syncthreads();
                        }
                    }
                }
            }
            else
#else
            if constexpr (true)
#endif
            {
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
                {
                    if ((inv.routed_gate_up_codebook_mask & (1ULL << 15)) != 0u)
                        grouped_verifier::stageVerifierIq2XxsLutNoSync(sh.proj.iq2_tmma.lut_xxs, threadIdx.x);
                    if ((inv.routed_gate_up_codebook_mask & (1ULL << 14)) != 0u)
                        grouped_verifier::stageVerifierIq2XsLutNoSync(sh.proj.iq2_tmma.lut_xs, threadIdx.x);
                    if ((inv.routed_gate_up_codebook_mask & (1ULL << 13)) != 0u)
                        grouped_verifier::stageVerifierIq2SLutNoSync(sh.proj.iq2_tmma.lut_s, threadIdx.x);
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
                {
                    grouped_verifier::stageVerifierIq2SLutNoSync(sh.proj.iq2_tmma.lut_s, threadIdx.x);
                }
#endif
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                              Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    sh.proj.dp16.iq2_lut[threadIdx.x] =
                        __ldg(::llaminar2::cuda_native_quantised::d_iq3xxs_grid + threadIdx.x);
                }
                if (threadIdx.x == 0u)
                {
                    auto *ctrs = reinterpret_cast<std::int32_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                    const int rt_tiles16 = inv.routed_intermediate >> 4;
                    sh.loop_meta[0] = rt_tiles16 * 2;
                    sh.loop_meta[1] = rt_tiles16;
                    sh.loop_meta[2] = ctrs[0] * rt_tiles16 * 2;
                    sh.loop_meta[3] = atomicAdd(&ctrs[1], 1);
                    const unsigned kb_rt0 = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                    sh.loop_meta[4] = static_cast<int>((static_cast<unsigned>(inv.hidden >> 5) + kb_rt0 - 1u) / kb_rt0);
                }
                __syncthreads();
#pragma unroll 1
                while (detail::gv::readLmFresh(sh.loop_meta, 3) < detail::gv::readLmFresh(sh.loop_meta, 2))
                {
                    struct FallbackGuArgs
                    {
                        const DeviceNativeQuantisedMatrixDesc *w;
                        float *dst_f32;
                        const std::int32_t *pk_gu;
                        unsigned col_base16;
                        int r_cnt_gu;
                        std::uint32_t start;
                    };
                    static_assert(sizeof(FallbackGuArgs) <= sizeof(mapped_bank_sh.phase3_args));
                    if (threadIdx.x == 0u)
                    {
                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
                        const int task = sh.loop_meta[3];
                        const int per_exp = sh.loop_meta[0];
                        const int rt_tiles16 = sh.loop_meta[1];
                        const int ae = task / per_exp;
                        const int rem = task - ae * per_exp;
                        const bool is_up = (rem >= rt_tiles16);
                        const unsigned t16 = static_cast<unsigned>(is_up ? (rem - rt_tiles16) : rem);
                        const std::int32_t eid = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                        const int r_cnt_gu = static_cast<int>(reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                        const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                        const auto *rt_exp = mapped_bank_sh.rt_exp;
                        const std::size_t rt_half_floats = is_up
                            ? (static_cast<std::size_t>(sh.loop_meta[7]) * static_cast<std::size_t>(inv.top_k) *
                               static_cast<std::size_t>(inv.routed_intermediate))
                            : 0u;
                        auto &fa = *reinterpret_cast<FallbackGuArgs *>(mapped_bank_sh.phase3_args);
                        fa.w = is_up
                            ? (rt_exp ? &rt_exp[eid].up : &inv.direct_up_descs[eid])
                            : (rt_exp ? &rt_exp[eid].gate : &inv.direct_gate_descs[eid]);
                        fa.dst_f32 = reinterpret_cast<float *>(sbp + inv.scratch_off[17]) + rt_half_floats;
                        fa.pk_gu = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                        fa.col_base16 = t16 << 4;
                        fa.r_cnt_gu = r_cnt_gu;
                        fa.start = start;
                    }
                    __syncthreads();
                    {
                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
                        const auto &fa = *reinterpret_cast<const FallbackGuArgs *>(mapped_bank_sh.phase3_args);
                        constexpr bool kMappedGuLargeQuantMma =
                            (Shard != PrefillHCFFNCodebookShard::ShardQ6) &&
                            (Shard != PrefillHCFFNCodebookShard::ShardIQd);
                        detail::gv::dispatchVerifierTile16Row8<Shard, true, kMappedGuLargeQuantMma>(
                            *fa.w,
                            static_cast<unsigned>(inv.routed_gate_up_k_partitions),
                            static_cast<unsigned>(detail::gv::readLmFresh(sh.loop_meta, 4)),
                            fa.col_base16, fa.r_cnt_gu,
                            reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]),
                            reinterpret_cast<const float *>(sbp + inv.scratch_off[7]),
                            sh.proj, fa.dst_f32, fa.start, fa.pk_gu);
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u)
                    {
                        auto *ctrs = reinterpret_cast<std::int32_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                        sh.loop_meta[3] = atomicAdd(&ctrs[1], 1);
                    }
                    __syncthreads();
                }
            }
        }
        else
        {
            const unsigned tid = threadIdx.x;
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            if (tid == 0u)
            {
                const int n_act = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[0];
                const bool has_shared_loc = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
                const int sh_gu_tiles32 = has_shared_loc ? static_cast<int>((static_cast<unsigned>(inv.shared_intermediate) + 31u) >> 5) : 0;
                const int rt_gu_tiles = static_cast<int>((static_cast<unsigned>(inv.routed_intermediate) + 31u) >> 5);
                sh.loop_meta[0] = sh_gu_tiles32;
                sh.loop_meta[1] = rt_gu_tiles;
                sh.loop_meta[2] = sh_gu_tiles32 + n_act * rt_gu_tiles;
            }
            __syncthreads();
            const int gd = static_cast<int>(gridDim.x);
#pragma unroll 1
            for (int task = detail::gv::readCtaIdFresh(); task < sh.loop_meta[2]; task += gd)
            {
                const int sh_gu_tasks = sh.loop_meta[0];
                const bool is_sh = (task < sh_gu_tasks);
                const DeviceNativeQuantisedMatrixDesc *wg_p = &inv.shared_gate.weights;
                const DeviceNativeQuantisedMatrixDesc *wu_p = &inv.shared_up.weights;
                int blk_in_row = task;
                int r_cnt_gu = live_rows;
                unsigned kb_gu = static_cast<unsigned>(inv.shared_gate.k_partitions);
                const std::int32_t *pk_gu = nullptr;
                int row_base_gu = 0;
                int bpr_gu = inv.shared_intermediate >> 5;
                if (!is_sh)
                {
                    const auto *rt_exp = mapped_bank_sh.rt_exp;
                    const int rt_gu_tiles = sh.loop_meta[1];
                    const int rt_task = task - sh_gu_tasks;
                    const int ae = rt_task / rt_gu_tiles;
                    blk_in_row = rt_task - ae * rt_gu_tiles;
                    const std::int32_t eid = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13])[ae];
                    r_cnt_gu = static_cast<int>(reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11])[eid]);
                    const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[12])[eid];
                    wg_p = rt_exp ? &rt_exp[eid].gate : &inv.direct_gate_descs[eid];
                    wu_p = rt_exp ? &rt_exp[eid].up   : &inv.direct_up_descs[eid];
                    kb_gu = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                    pk_gu = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]) + 8 + start;
                    row_base_gu = static_cast<int>(start);
                    bpr_gu = inv.routed_intermediate >> 5;
                }
                if (tid == 0u) { sh.loop_meta[4] = row_base_gu; sh.loop_meta[5] = bpr_gu; sh.loop_meta[6] = blk_in_row; sh.loop_meta[7] = is_sh ? 1 : 0; }
                __syncthreads();
                detail::dispatchMappedFusedGateUpCompat<Shard>(
                    *wg_p, *wu_p, r_cnt_gu, kb_gu, pk_gu,
                    reinterpret_cast<const int8_t *>(sb + inv.scratch_off[6]),
                    reinterpret_cast<const float *>(sb + inv.scratch_off[7]),
                    inv.hidden, inv.hidden >> 5, sh.proj, sh.loop_meta, sb, inv, live_rows);
            }
        }
        cooperative_groups::this_grid().sync();

        // ---------------------------------------------------------------------
        // Phase 3b: Routed SwiGLU-Q8 Pre-Pass + Shared Down (non-Q8) + Local Routed Down
        // Always materializes DenseOriginalRouteSlots into `route_partials`!
        // ---------------------------------------------------------------------
        if constexpr (!kCompat)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            constexpr bool kSkippedPreQ8 =
                (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQd ||
                 Shard == PrefillHCFFNCodebookShard::ShardHomA1);
#else
            constexpr bool kSkippedPreQ8 = false;
#endif
            if constexpr (!kSkippedPreQ8)
            {
                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                const int lr_q = sh.loop_meta[7];
                const unsigned n_rt_rows = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[inv.num_experts];
                const unsigned rt_blocks = static_cast<unsigned>(inv.routed_intermediate >> 5);
                const unsigned total_rt_blks = n_rt_rows * rt_blocks;
                const float *rt_g = reinterpret_cast<const float *>(sbp + inv.scratch_off[17]);
                const float *rt_u = rt_g + static_cast<std::size_t>(lr_q) * static_cast<std::size_t>(inv.top_k) *
                                           static_cast<std::size_t>(inv.routed_intermediate);
                auto *rt_q8_c = reinterpret_cast<int8_t *>(sbp + inv.scratch_off[15]);
                auto *rt_q8_s = reinterpret_cast<float *>(sbp + inv.scratch_off[16]);
                const unsigned g_warp = static_cast<unsigned>(detail::gv::readCtaIdFresh()) * 8u + (threadIdx.x >> 5);
                const unsigned g_warps = static_cast<unsigned>(gridDim.x) * 8u;
                const unsigned l_q = threadIdx.x & 31u;
#pragma unroll 1
                for (unsigned bi = g_warp; bi < total_rt_blks; bi += g_warps)
                {
                    const std::size_t off = static_cast<std::size_t>(bi) * 32u + l_q;
                    const float g = __ldg(rt_g + off);
                    const float u = __ldg(rt_u + off);
                    const float y = (g / (1.0f + expf(-g))) * u;
                    grouped_verifier::verifierQuantizeBlock32(y, rt_q8_c + static_cast<std::size_t>(bi) * 32u, rt_q8_s + bi, l_q);
                }
                cooperative_groups::this_grid().sync();
            }

            detail::phaseMappedRoutedDownFast<Shard>(
                inv, mapped_bank_sh, sh, rtAsumOk(detail::gv::readLmFresh(sh.loop_meta, 7)));
        }
        else
        {
            const unsigned tid = threadIdx.x;
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const bool has_shared_c = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
            if (tid == 0u)
            {
                const int n_act = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[0];
                const int d256 = static_cast<int>((static_cast<unsigned>(inv.hidden) + 255u) >> 8);
                const int sh_tasks = has_shared_c ? d256 : 0;
                sh.loop_meta[0] = d256;
                sh.loop_meta[1] = sh_tasks;
                sh.loop_meta[2] = sh_tasks + n_act * d256;
            }
            __syncthreads();
#pragma unroll 1
            for (int task = detail::gv::readCtaIdFresh(); task < sh.loop_meta[2]; task += static_cast<int>(gridDim.x))
            {
                const bool is_sh = (task < sh.loop_meta[1]);
                unsigned col_b = 0u, kb_v = static_cast<unsigned>(inv.routed_down_k_partitions);
                int r_cnt = live_rows;
                const DeviceNativeQuantisedMatrixDesc *d_ptr = &inv.shared_down.weights;
                const std::int32_t *pk_v = nullptr;
                const int8_t *ac_v = nullptr;
                const float *as_v = nullptr;
                float *out_v = inv.shared_output;
                int stride_k = inv.shared_intermediate, stride_b = inv.shared_intermediate / 32;
                if (is_sh)
                {
                    col_b = static_cast<unsigned>(task * 256);
                    kb_v = static_cast<unsigned>(inv.shared_down.k_partitions);
                    ac_v = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[17]);
                    as_v = reinterpret_cast<const float *>(
                        sb + inv.scratch_off[17] + ((static_cast<unsigned>(live_rows) * static_cast<unsigned>(inv.shared_intermediate) + 63u) & ~63u));
                }
                else
                {
                    const auto *rt_exp = mapped_bank_sh.rt_exp;
                    const int d256 = sh.loop_meta[0];
                    const int rt_task = task - sh.loop_meta[1];
                    const int ae = rt_task / d256;
                    col_b = static_cast<unsigned>((rt_task - ae * d256) * 256);
                    const std::int32_t eid = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13])[ae];
                    r_cnt = static_cast<int>(reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11])[eid]);
                    const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[12])[eid];
                    d_ptr = rt_exp ? &rt_exp[eid].down : &inv.direct_down_descs[eid];
                    pk_v = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]) + 8 + start;
                    ac_v = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[15]) +
                        static_cast<std::size_t>(start) * inv.routed_intermediate;
                    as_v = reinterpret_cast<const float *>(sb + inv.scratch_off[16]) +
                        static_cast<std::size_t>(start) * (inv.routed_intermediate / 32);
                    out_v = inv.route_partials;
                    stride_k = inv.routed_intermediate;
                    stride_b = inv.routed_intermediate / 32;
                }
                const unsigned col = col_b + tid;
                if (col < static_cast<unsigned>(d_ptr->n))
                {
                    const unsigned blocks_v = static_cast<unsigned>(d_ptr->blocks_per_row);
                    const unsigned bps_v = (blocks_v + kb_v - 1u) / kb_v;
#pragma unroll 1
                    for (int r0 = 0; r0 < r_cnt; ++r0)
                    {
                        float acc = 0.0f;
                        float part = 0.0f;
                        unsigned rem = bps_v;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks_v; ++b)
                        {
                            int32_t ww[8];
                            grouped_verifier::DecodedVerifierBlockScale ws;
                            const uint8_t mode = detail::gv::dispatchDecodeSingleCol<Shard, true>(*d_ptr, b, col, ww, ws);
                            const float term = grouped_verifier::evalDirectBlockByMode<true>(
                                mode, ww,
                                ac_v + static_cast<std::size_t>(r0) * static_cast<unsigned>(stride_k) + b * 32u,
                                __ldg(as_v + static_cast<std::size_t>(r0) * static_cast<unsigned>(stride_b) + b),
                                ws);
                            part = __fadd_rn(part, term);
                            if (--rem == 0u || b + 1u == blocks_v)
                            {
                                acc = __fadd_rn(acc, part);
                                part = 0.0f;
                                rem = bps_v;
                            }
                        }
                        if (blocks_v < kb_v * bps_v)
                            acc = __fadd_rn(acc, 0.0f);
                        grouped_verifier::storeVerifierOutputRow(
                            out_v, inv.hidden, col, r0, acc, !is_sh, pk_v, inv.top_k);
                    }
                }
            }
        }
        // ---------------------------------------------------------------------
        // Phase 3c: GeneralCompat PostScale/Zero + Optional Inline Peer Sparse Publish
        // (Specialized shards fused Preweighted into Phase 3b & NonLocalZero into Phase 2b,
        //  skipping BOTH Phase 3c AND its trailing grid.sync() on CUDA:0!)
        // ---------------------------------------------------------------------
        {
            const int lr3 = kCompat ? live_rows : sh.loop_meta[7];
            const int total_pairs = lr3 * inv.top_k;
            const bool do_preweight = (inv.route_publication == MappedRoutePublicationMode::Preweighted);
            const bool need_post_scale_zero = kCompat
                ? (do_preweight || mapped_bank_sh.local_mask != nullptr)
                : ((mapped_bank_sh.phase_flags & 4u) == 0u && mapped_bank_sh.local_mask != nullptr);
            if (need_post_scale_zero)
            {
                cooperative_groups::this_grid().sync();
                if (threadIdx.x == 0u)
                {
                    auto &a = *reinterpret_cast<protocol::PostScaleZeroArgs *>(&sh.proj);
                    a.route_partials = inv.route_partials;
                    a.routing_indices_out = inv.routing_indices_out;
                    a.routing_weights_out = inv.routing_weights_out;
                    a.local_mask = mapped_bank_sh.local_mask;
                    a.total_pairs = total_pairs;
                    a.hidden = inv.hidden;
                    a.do_preweight = (kCompat && do_preweight) ? 1u : 0u;
                }
                __syncthreads();
                protocol::phaseMappedPostScaleAndZero(&sh.proj);
                __syncthreads();
            }

            if (inv.has_node_local_publish)
            {
                cooperative_groups::this_grid().sync();
                auto *nl_state = reinterpret_cast<protocol::NodeLocalPublishSharedState *>(
                    static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[18]);
                if (kCompat || (mapped_bank_sh.phase_flags & 8u) == 0u)
                {
                    if (detail::gv::readCtaIdFresh() == 0)
                        protocol::phaseMappedNodeLocalBegin(&inv.node_local_publish, nl_state);
                    cooperative_groups::this_grid().sync();
                }
                const int lr_nl = kCompat ? live_rows : detail::gv::readLmFresh(sh.loop_meta, 7);
                protocol::phaseMappedNodeLocalPayload(
                    &inv.node_local_publish,
                    nl_state,
                    static_cast<std::uint32_t>(lr_nl * inv.top_k),
                    inv.node_local_publish_shared ? inv.shared_output : nullptr,
                    static_cast<std::uint32_t>(lr_nl),
                    inv.routing_weights_out);
                cooperative_groups::this_grid().sync();
                if (detail::gv::readCtaIdFresh() == 0)
                    protocol::phaseMappedNodeLocalFinish(&inv.node_local_publish, nl_state);
            }
        }
    }
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn
