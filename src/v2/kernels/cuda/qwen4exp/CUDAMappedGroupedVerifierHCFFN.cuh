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
            std::uint32_t phase_flags; // bit0: sh_gu_done, bit1: sh_dn_done, bit2: zero_done, bit3: nl_begin_done
            alignas(grouped_verifier::VerifierProjection)
                unsigned char sh_gu_proj_bytes[sizeof(grouped_verifier::VerifierProjection)];
            alignas(16) unsigned char phase3_args[112];
        };

        struct MappedDualGuArgs
        {
            const DeviceNativeQuantisedMatrixDesc *wg;
            const DeviceNativeQuantisedMatrixDesc *wu;
            const std::int32_t *packed_rows;
            const int8_t *act_codes;
            const float *act_scales;
            int8_t *rt_q8_c;
            float *rt_q8_s;
            const uint32_t *smem_iq3_lut;
            unsigned kb;
            unsigned bps;
            unsigned col_base32;
            std::uint32_t start_row;
            unsigned rt_tiles32;
            unsigned blk_idx;
            int r_cnt;
        };
        static_assert(sizeof(MappedDualGuArgs) <= 112u, "MappedDualGuArgs must fit inside MappedBankCache::phase3_args");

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
         * @brief Fused 32-col Dual `Gate+Up+SwiGLU-Q8` DP4A (`r_cnt <= 4`, `kb <= 16`, 0-ULP!) for
         *        large/medium quants (`Q4_K`, `Q8_0`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`).
         *
         * Uses `sh.proj8.partials32[2][16][4][32]` (`[0..16,384 B)`, disjoint from `sh.dp16.iq2_lut`
         * at `22,016 B`!), reads each activation block ONCE across Gate & Up, keeps all 32 warp lanes
         * coalesced across 32 consecutive output columns, and quantizes SwiGLU-Q8 directly into
         * `rt_q8_c`/`rt_q8_s` with zero FP32 DRAM round-trip and zero separate SwiGLU-Q8 sync!
         */
        template <uint8_t CB, bool PrimaryOnly = true>
        static __device__ __forceinline__ void mappedLargeQuantDualGateUpDp4a32(
            const MappedDualGuArgs *a_ptr,
            grouped_verifier::VerifierProjectShared *sh_ptr)
        {
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::native_quantised_scale;
            auto &sh = *sh_ptr;
            static_assert(sizeof(sh.proj8.partials32) <= 22016u,
                          "partials32 must remain disjoint from sh.dp16.iq2_lut");

            const DeviceNativeQuantisedMatrixDesc &wg = *a_ptr->wg;
            const DeviceNativeQuantisedMatrixDesc &wu = *a_ptr->wu;
            const unsigned kb = a_ptr->kb;
            const unsigned bps = a_ptr->bps;
            const unsigned col_base32 = a_ptr->col_base32;
            const int r_cnt = a_ptr->r_cnt;
            const std::int32_t *__restrict__ packed_rows = a_ptr->packed_rows;
            const int8_t *__restrict__ act_codes = a_ptr->act_codes;
            const float *__restrict__ act_scales = a_ptr->act_scales;
            const uint32_t *__restrict__ smem_iq3_lut = a_ptr->smem_iq3_lut;

            const unsigned tf = readTidFresh();
            const unsigned warp = tf >> 5;
            const unsigned lane = tf & 31u;
            const unsigned n = static_cast<unsigned>(wg.n);
            const unsigned blocks = static_cast<unsigned>(wg.blocks_per_row);
            const unsigned K = blocks * 32u;
            const unsigned col = col_base32 + lane;
            const bool valid_col = (col < n);

            uint32_t sr_pack = 0u;
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                if (r < r_cnt)
                    sr_pack |= (static_cast<uint32_t>(__ldg(packed_rows + r) >> 8) & 0xFFu) << (r * 8);
            }

            auto run_form = [&](auto form_tag) __attribute__((always_inline)) {
                constexpr auto kForm = form_tag.value;
#pragma unroll 1
                for (unsigned gu = 0u; gu < 2u; ++gu)
                {
                    const DeviceNativeQuantisedMatrixDesc &w_cur = (gu == 0u) ? wg : wu;
                    const auto mp_cur = metadataPlanes(w_cur);
#pragma unroll 1
                    for (unsigned p = warp; p < kb; p += 8u)
                    {
                        const unsigned b0 = p * bps;
                        const unsigned b1 = min(blocks, b0 + bps);
                        if constexpr (CB == 8u)
                        {
                            if (r_cnt == 1)
                            {
                                float acc0 = 0.0f;
                                if (valid_col && b0 < b1)
                                {
                                    std::size_t sb_idx = ~std::size_t{0};
                                    uint32_t sb_raw = 0u;
                                    const unsigned sr0 = sr_pack & 0xFFu;
                                    const int8_t *ac0 = act_codes + static_cast<std::size_t>(sr0) * K;
                                    const float *as0 = act_scales + static_cast<std::size_t>(sr0) * blocks;
#pragma unroll 1
                                    for (unsigned b = b0; b < b1; ++b)
                                    {
                                        int32_t ww[8];
                                        grouped_verifier::DecodedVerifierBlockScale ws;
                                        grouped_verifier::decodeSingleColBlockWordsAs<8, kForm>(
                                            w_cur, mp_cur, b, col, ww, ws, smem_iq3_lut, &sb_idx, &sb_raw);
                                        acc0 = __fadd_rn(
                                            acc0,
                                            grouped_verifier::evalDirectBlockContribution<8>(
                                                ww, ac0 + b * 32u, __ldg(as0 + b), ws));
                                    }
                                }
                                sh.proj8.partials32[gu][p][0][lane] = acc0;
                            }
                            else
                            {
#pragma unroll 1
                                for (int r = 0; r < r_cnt; ++r)
                                    sh.proj8.partials32[gu][p][r][lane] = 0.0f;
                                if (valid_col && b0 < b1)
                                {
                                    std::size_t sb_idx = ~std::size_t{0};
                                    uint32_t sb_raw = 0u;
#pragma unroll 1
                                    for (unsigned b = b0; b < b1; ++b)
                                    {
                                        int32_t ww[8];
                                        grouped_verifier::DecodedVerifierBlockScale ws;
                                        grouped_verifier::decodeSingleColBlockWordsAs<8, kForm>(
                                            w_cur, mp_cur, b, col, ww, ws, smem_iq3_lut, &sb_idx, &sb_raw);
#pragma unroll 1
                                        for (int r = 0; r < r_cnt; ++r)
                                        {
                                            const unsigned sr = (sr_pack >> (r * 8)) & 0xFFu;
                                            sh.proj8.partials32[gu][p][r][lane] = __fadd_rn(
                                                sh.proj8.partials32[gu][p][r][lane],
                                                grouped_verifier::evalDirectBlockContribution<8>(
                                                    ww,
                                                    act_codes + static_cast<std::size_t>(sr) * K + b * 32u,
                                                    __ldg(act_scales + static_cast<std::size_t>(sr) * blocks + b),
                                                    ws));
                                        }
                                    }
                                }
                            }
                        }
                        else
                        {
                            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                            if (valid_col && b0 < b1)
                            {
                                std::size_t sb_idx = ~std::size_t{0};
                                uint32_t sb_raw = 0u;
#pragma unroll 1
                                for (unsigned b = b0; b < b1; ++b)
                                {
                                    int32_t ww[8];
                                    grouped_verifier::DecodedVerifierBlockScale ws;
                                    grouped_verifier::decodeSingleColBlockWordsAs<CB, kForm>(
                                        w_cur, mp_cur, b, col, ww, ws, smem_iq3_lut, &sb_idx, &sb_raw);
                                    const unsigned sr0 = sr_pack & 0xFFu;
                                    acc0 = __fadd_rn(
                                        acc0,
                                        grouped_verifier::evalDirectBlockContribution<CB>(
                                            ww,
                                            act_codes + static_cast<std::size_t>(sr0) * K + b * 32u,
                                            __ldg(act_scales + static_cast<std::size_t>(sr0) * blocks + b),
                                            ws));
                                    if (r_cnt > 1)
                                    {
                                        const unsigned sr1 = (sr_pack >> 8) & 0xFFu;
                                        acc1 = __fadd_rn(
                                            acc1,
                                            grouped_verifier::evalDirectBlockContribution<CB>(
                                                ww,
                                                act_codes + static_cast<std::size_t>(sr1) * K + b * 32u,
                                                __ldg(act_scales + static_cast<std::size_t>(sr1) * blocks + b),
                                                ws));
                                        if (r_cnt > 2)
                                        {
                                            const unsigned sr2 = (sr_pack >> 16) & 0xFFu;
                                            acc2 = __fadd_rn(
                                                acc2,
                                                grouped_verifier::evalDirectBlockContribution<CB>(
                                                    ww,
                                                    act_codes + static_cast<std::size_t>(sr2) * K + b * 32u,
                                                    __ldg(act_scales + static_cast<std::size_t>(sr2) * blocks + b),
                                                    ws));
                                            if (r_cnt > 3)
                                            {
                                                const unsigned sr3 = (sr_pack >> 24) & 0xFFu;
                                                acc3 = __fadd_rn(
                                                    acc3,
                                                    grouped_verifier::evalDirectBlockContribution<CB>(
                                                        ww,
                                                        act_codes + static_cast<std::size_t>(sr3) * K + b * 32u,
                                                        __ldg(act_scales + static_cast<std::size_t>(sr3) * blocks + b),
                                                        ws));
                                            }
                                        }
                                    }
                                }
                            }
                            sh.proj8.partials32[gu][p][0][lane] = acc0;
                            if (r_cnt > 1) sh.proj8.partials32[gu][p][1][lane] = acc1;
                            if (r_cnt > 2) sh.proj8.partials32[gu][p][2][lane] = acc2;
                            if (r_cnt > 3) sh.proj8.partials32[gu][p][3][lane] = acc3;
                        }
                    }
                }
            };

            if constexpr (PrimaryOnly)
            {
                run_form(std::integral_constant<
                    NativeQuantisedMetadataReadForm,
                    grouped_verifier::verifierPrimaryMetadataForm<CB>()>{});
            }
            else
            {
                grouped_verifier::withVerifierMetadataForm<CB, false>(metadataPlanes(wg), run_form);
            }

            __syncthreads();
            if (static_cast<int>(warp) < r_cnt && valid_col)
            {
                float gv = 0.0f, uv = 0.0f;
#pragma unroll 1
                for (unsigned p = 0u; p < kb; ++p)
                {
                    gv = __fadd_rn(gv, sh.proj8.partials32[0][p][warp][lane]);
                    uv = __fadd_rn(uv, sh.proj8.partials32[1][p][warp][lane]);
                }
                const float y = (gv / (1.0f + expf(-gv))) * uv;
                const std::size_t bi = static_cast<std::size_t>(a_ptr->start_row + warp) * a_ptr->rt_tiles32 + a_ptr->blk_idx;
                grouped_verifier::verifierQuantizeBlock32(y, a_ptr->rt_q8_c + bi * 32u, a_ptr->rt_q8_s + bi, lane);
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
         * @brief Phase 3b dynamic work-stealing Shared (non-Q8) + Local Routed Down
         *        (`128`-col coalesced `r_cnt <= 4` + IMMA `r_cnt >= 5`, fused `Preweighted` `__fmul_rn`!).
         *
         * Eliminates `Phase 3c` (`phaseMappedPostScaleAndZero` + `grid.sync()`) completely on all
         * specialized shards by fusing `Preweighted` scaling into both the `128`-col fast path and
         * L1-hot immediately after `dispatchVerifierDirectDownFromF32` on `r_cnt >= 5`!
         */
        template <PrefillHCFFNCodebookShard Shard>
        __device__ __forceinline__ void phaseMappedRoutedDownFast(
            const MappedGroupedVerifierHCFFNInvocation &inv,
            MappedBankCache &mapped_bank_sh,
            gv::VerifierHCFFNShared &sh)
        {
            constexpr bool kAllowNonQ8SharedDown =
                (Shard != PrefillHCFFNCodebookShard::ShardQ45a) &&
                (Shard != PrefillHCFFNCodebookShard::ShardQ45b) &&
                (Shard != PrefillHCFFNCodebookShard::ShardIQa) &&
                (Shard != PrefillHCFFNCodebookShard::ShardIQb) &&
                (Shard != PrefillHCFFNCodebookShard::ShardIQc);
            constexpr bool kAlwaysPreQ8 = !kAllowNonQ8SharedDown;
            constexpr bool kShardCan128 =
                (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                 Shard == PrefillHCFFNCodebookShard::ShardHomA2);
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
                                        if (cb == 19u) kind = 19;
                                        else if (cb == 8u) kind = 8;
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
                                        if (cb == 26u) kind = 26;
                                        else if (cb == 4u) kind = 4;
                                        else if (cb == 6u) kind = 6;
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
                                    if (kind == 19) mappedDirectDownCoalesced128PreQ8<19, true>(a_ptr, &sh.proj);
                                    else mappedDirectDownCoalesced128PreQ8<8, false>(a_ptr, &sh.proj);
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
                                    if (kind == 26) mappedDirectDownCoalesced128PreQ8<26, true>(a_ptr, &sh.proj);
                                    else if (kind == 4) mappedDirectDownCoalesced128PreQ8<4, true>(a_ptr, &sh.proj);
                                    else mappedDirectDownCoalesced128PreQ8<6, true>(a_ptr, &sh.proj);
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
                        gv::dispatchVerifierDirectDownFromF32<Shard, true, true, kAlwaysPreQ8>(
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
    } // namespace detail

    /**
     * @brief Persistent cooperative CUDA Region-1 TieredOverlay Continuation M = 1..16
     *        Grouped Verifier HC+MoE FFN megakernel.
     */
    template <PrefillHCFFNCodebookShard Shard>
    __global__ __launch_bounds__(256, Shard == PrefillHCFFNCodebookShard::GeneralCompat ? 1 : 2)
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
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
                    if (tid < sh_tiles)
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
                int rtr_ctas = 0;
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
                        (Shard != PrefillHCFFNCodebookShard::ShardIQd);
                    const int lr_p2 = kCompat ? live_rows : detail::gv::readLmFresh(sh.loop_meta, 7);
                    const std::uint8_t rtr_enc = static_cast<std::uint8_t>(inv.router_weights_alt.encoding);
                    const bool use_4col_rtr = kUse4ColRouter && (lr_p2 >= 4) &&
                        ((inv.num_experts & 3) == 0) && ((inv.hidden & 3) == 0) &&
                        (!kRtrUnroll2 || (rtr_enc == 3u) || (rtr_enc == 2u) || (((inv.hidden >> 2) & 63) == 0));
                    const int rtr_tasks = use_4col_rtr ? (inv.num_experts >> 2) : ((inv.num_experts + 7) >> 3);
                    rtr_ctas = (rtr_tasks < num_ctas) ? rtr_tasks : num_ctas;
                    if (cta_id < rtr_ctas)
                    {
                        if constexpr (kUse4ColRouter)
                        {
                            grouped_verifier::verifierFloatRouterProjection4Col<kRtrUnroll2, true, true>(
                                ffn_in, inv.router_weights_alt.floating_weights, rtr_enc,
                                router_logits, lr_p2, inv.num_experts, inv.hidden, cta_id, rtr_ctas);
                        }
                        else
                        {
                            grouped_verifier::verifierFloatRouterProjectionWarp<8, true>(
                                ffn_in, inv.router_weights_alt.floating_weights, rtr_enc,
                                router_logits, lr_p2, inv.num_experts, inv.hidden, cta_id, rtr_ctas);
                        }
                    }
                }
                if constexpr (!kCompat)
                {
                    // Overlap Shared GU (both Q8 PreQ8 TMMA+atomic-SwiGLU-Q8 AND non-PreQ8) + Peer NodeLocalBegin
                    // on free CTAs [rtr_ctas .. gridDim.x - 1] alongside Router (0 delay to TopK/MI50 wake,
                    // eliminates Phase 2c + 2 grid.sync()s!).
                    const int lr_sh_gu = detail::gv::readLmFresh(sh.loop_meta, 7);
                    const int c_fresh = detail::gv::readCtaIdFresh();
                    const int gd_fresh = static_cast<int>(gridDim.x);
                    const int sh_preq8_tasks = (inv.shared_intermediate >> 5) * 2;
                    const int nl_reserve = inv.has_node_local_publish ? 1 : 0;
                    const bool overlap_sh_preq8 = shPreQ8Ok(lr_sh_gu) &&
                        (gd_fresh >= rtr_ctas + sh_preq8_tasks + nl_reserve);
                    const bool has_shared_loc = (inv.shared_intermediate > 0 && inv.shared_output != nullptr) &&
                        !overlap_sh_preq8;
                    const int max_sh_ctas = overlap_sh_preq8
                        ? sh_preq8_tasks
                        : (has_shared_loc ? ((inv.shared_intermediate >> 4) * 2) : 0);
                    const bool overlap_nl_begin = inv.has_node_local_publish &&
                        (gd_fresh > rtr_ctas + max_sh_ctas);
                    if (threadIdx.x == 0u)
                    {
                        std::uint32_t pf = 0u;
                        if (overlap_sh_preq8) pf |= 1u;
                        if (overlap_nl_begin) pf |= 8u;
                        mapped_bank_sh.phase_flags = pf;
                    }
                    __syncthreads();

                    if (overlap_nl_begin && c_fresh == gd_fresh - 1)
                    {
                        auto *nl_state = reinterpret_cast<protocol::NodeLocalPublishSharedState *>(
                            static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[18]);
                        protocol::phaseMappedNodeLocalBegin(&inv.node_local_publish, nl_state);
                    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
                    if constexpr (Shard != PrefillHCFFNCodebookShard::ShardIQd &&
                                  Shard != PrefillHCFFNCodebookShard::ShardIQ1)
                    {
                        if (overlap_sh_preq8 && c_fresh >= rtr_ctas && c_fresh < rtr_ctas + sh_preq8_tasks)
                        {
                            if (threadIdx.x == 0u)
                            {
                                sh.loop_meta[0] = c_fresh - rtr_ctas;
                                sh.loop_meta[1] = sh_preq8_tasks;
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
                        const bool sep = (eff_gd > rtr_ctas);
                        const int sh_base = sep ? (c_fresh - rtr_ctas) : c_fresh;
                        const int sh_stride = sep ? (eff_gd - rtr_ctas) : eff_gd;
                        if (sh_base >= 0 && c_fresh < eff_gd)
                        {
                            bool ran_sh_q8_iq1 = false;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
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
                    if (c_tk < tk_ctas)
                    {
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
#pragma unroll
                            for (int m = 16; m > 0; m >>= 1)
                                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
                            if (l_loc == 0u) sh.router.warp_max[w_loc] = rmax;
                            __syncthreads();
                            float max_val = sh.router.warp_max[0];
#pragma unroll
                            for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                            __syncthreads();

                            v0 = (e0 < E) ? expf(v0 - max_val) : 0.0f;
                            v1 = (e1 < E) ? expf(v1 - max_val) : 0.0f;
                            float rsum = v0 + v1;
#pragma unroll
                            for (int m = 16; m > 0; m >>= 1)
                                rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
                            if (l_loc == 0u) sh.router.warp_max[w_loc] = rsum;
                            __syncthreads();
                            float gs = 0.0f;
#pragma unroll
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
#pragma unroll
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
#pragma unroll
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
                                    counters[5] = 0;
                                }
                            }
                            if (r + tk_ctas < lr)
                                __syncthreads();
                        }

                        if (lr > 1)
                        {
                            __syncthreads();
                            if (t_loc == 0u)
                            {
                                __threadfence();
                                sh.loop_meta[6] = (atomicAdd(&counters[3], 1) == tk_ctas - 1) ? 1 : 0;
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
                                    counters[5] = 0;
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
                const int lr = sh.loop_meta[7];
                const bool sh_preq8_done = (mapped_bank_sh.phase_flags & 1u) != 0u;
                if (inv.shared_intermediate > 0 && inv.shared_output != nullptr &&
                    inv.shared_down.weights.codebook_id == 19u)
                {
                    const int c_fresh = detail::gv::readCtaIdFresh();
                    const int gd_fresh = static_cast<int>(gridDim.x);
                    const int skip_ctas = (lr < gd_fresh) ? lr : gd_fresh;
                    const bool sep = (gd_fresh > skip_ctas);
                    if (!sep) __syncthreads();
                    const int sh_base = sep ? (c_fresh - skip_ctas) : c_fresh;
                    const int sh_stride = sep ? (gd_fresh - skip_ctas) : gd_fresh;
                    if (sh_base >= 0)
                    {
                        const int sh_dn_tasks = static_cast<int>((static_cast<unsigned>(inv.hidden) + 63u) >> 6);
                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
                        if constexpr (Shard != PrefillHCFFNCodebookShard::ShardIQd &&
                                      Shard != PrefillHCFFNCodebookShard::ShardIQ1)
                        {
                            if (sh_preq8_done)
                            {
#pragma unroll 1
                                for (int task = sh_base; task < sh_dn_tasks; task += sh_stride)
                                {
                                    grouped_verifier::verifierSharedQ8DownPreQ8<64u>(
                                        inv.shared_down.weights, static_cast<unsigned>(task) << 6, lr,
                                        reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[15]),
                                        reinterpret_cast<const float *>(sbp + inv.scratch_off[16]),
                                        inv.shared_intermediate,
                                        inv.shared_output, inv.hidden, sh.proj);
                                }
                            }
                            else
                            {
                                const float *sh_g = reinterpret_cast<const float *>(sbp + inv.scratch_off[0]);
                                const float *sh_u = sh_g + static_cast<unsigned>(lr) * static_cast<unsigned>(inv.shared_intermediate);
#pragma unroll 1
                                for (int task = sh_base; task < sh_dn_tasks; task += sh_stride)
                                {
                                    grouped_verifier::verifierSharedQ8DownFromF32<64u>(
                                        inv.shared_down.weights, static_cast<unsigned>(task) << 6, lr,
                                        sh_g, sh_u, inv.shared_intermediate,
                                        inv.shared_output, inv.hidden, sh.proj);
                                }
                            }
                        }
                        else
#endif
                        {
                            const float *sh_g = reinterpret_cast<const float *>(sbp + inv.scratch_off[0]);
                            const float *sh_u = sh_g + static_cast<unsigned>(lr) * static_cast<unsigned>(inv.shared_intermediate);
#pragma unroll 1
                            for (int task = sh_base; task < sh_dn_tasks; task += sh_stride)
                            {
                                grouped_verifier::verifierSharedQ8DownFromF32<64u>(
                                    inv.shared_down.weights, static_cast<unsigned>(task) << 6, lr,
                                    sh_g, sh_u, inv.shared_intermediate,
                                    inv.shared_output, inv.hidden, sh.proj);
                            }
                        }
                    }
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
                    if (kCompat && inv.num_experts <= 512)
                    {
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
                    else if (tid == 0u)
                    {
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
        // ---------------------------------------------------------------------
        if constexpr (!kCompat)
        {
            const int lr_d = sh.loop_meta[7];
            const int cta_id = detail::gv::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            const int total_pairs_d = lr_d * inv.top_k;
            if (inv.dispatch_lane_count > 0u && inv.dispatch_lanes != nullptr)
            {
                const std::uint32_t L = inv.dispatch_lane_count;
                const bool can_overlap_disp = protocol::canOverlapMappedDispatchMetaAndHidden(
                    inv.dispatch_lanes, L, lr_d, inv.dispatch_has_begin_original,
                    inv.dispatch_uses_shared_physical_hidden);
                if (can_overlap_disp && num_ctas >= static_cast<int>(L) + lr_d + 1)
                {
                    const int ledger_cta = static_cast<int>(L) + lr_d;
                    const int zero_base_cta = ledger_cta + 1;
                    const bool overlap_zero = (mapped_bank_sh.local_mask != nullptr) && (num_ctas > zero_base_cta);
                    if (cta_id < static_cast<int>(L))
                    {
                        protocol::phaseMappedDispatchMetadata(inv.dispatch_lanes, L, &sh.proj);
                    }
                    else if (cta_id < ledger_cta)
                    {
                        protocol::phaseMappedDispatchHiddenSingleRow(
                            inv.dispatch_lanes, L, static_cast<std::uint32_t>(cta_id - static_cast<int>(L)), &sh.proj);
                    }
                    else if (cta_id == ledger_cta)
                    {
                        detail::invokePublishRuntimeLedgerSingleCta(&sh.proj, inv, mapped_bank_sh, lr_d);
                    }
                    else if (overlap_zero)
                    {
                        protocol::phaseMappedZeroNonLocalSlotsRange(
                            inv.route_partials, inv.routing_indices_out, mapped_bank_sh.local_mask,
                            total_pairs_d, inv.hidden, cta_id - zero_base_cta, num_ctas - zero_base_cta);
                    }
                    if (overlap_zero || mapped_bank_sh.local_mask == nullptr)
                    {
                        if (threadIdx.x == 0u)
                            mapped_bank_sh.phase_flags |= 4u;
                    }
                    cooperative_groups::this_grid().sync();
                    if (cta_id == 0)
                        protocol::phaseMappedDispatchReleaseTimelines(inv.dispatch_lanes, L);
                }
                else
                {
                    detail::invokePublishRuntimeLedger(&sh.proj, inv, mapped_bank_sh, lr_d);
                    if (inv.dispatch_has_begin_original)
                    {
                        protocol::phaseMappedDispatchBeginOriginal(inv.dispatch_lanes, L, &sh.proj);
                        cooperative_groups::this_grid().sync();
                    }
                    protocol::phaseMappedDispatchAcquireStage0(inv.dispatch_lanes, L, &sh.proj);
                    protocol::phaseMappedDispatchMetadata(inv.dispatch_lanes, L, &sh.proj);
                    cooperative_groups::this_grid().sync();
                    protocol::phaseMappedDispatchHidden(inv.dispatch_lanes, L, lr_d, &sh.proj);
                    if (mapped_bank_sh.local_mask != nullptr)
                    {
                        protocol::phaseMappedZeroNonLocalSlotsRange(
                            inv.route_partials, inv.routing_indices_out, mapped_bank_sh.local_mask,
                            total_pairs_d, inv.hidden, cta_id, num_ctas);
                    }
                    if (threadIdx.x == 0u)
                        mapped_bank_sh.phase_flags |= 4u;
                    cooperative_groups::this_grid().sync();
                    if (cta_id == 0)
                        protocol::phaseMappedDispatchReleaseTimelines(inv.dispatch_lanes, L);
                }
            }
            else
            {
                // Non-root peer (CUDA:1) or local-only: publish ledger on CTA 0 and zero non-local
                // slots on remaining CTAs with ZERO extra grid.sync() (Phase 3a does not touch
                // route_partials or runtime_layer, and ends with an unconditional grid.sync()!).
                if (cta_id == 0)
                    detail::invokePublishRuntimeLedgerSingleCta(&sh.proj, inv, mapped_bank_sh, lr_d);
                if (mapped_bank_sh.local_mask != nullptr)
                {
                    if (num_ctas > 1)
                    {
                        if (cta_id > 0)
                        {
                            protocol::phaseMappedZeroNonLocalSlotsRange(
                                inv.route_partials, inv.routing_indices_out, mapped_bank_sh.local_mask,
                                total_pairs_d, inv.hidden, cta_id - 1, num_ctas - 1);
                        }
                    }
                    else
                    {
                        protocol::phaseMappedZeroNonLocalSlotsRange(
                            inv.route_partials, inv.routing_indices_out, mapped_bank_sh.local_mask,
                            total_pairs_d, inv.hidden, 0, 1);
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
                protocol::phaseMappedDispatchReleaseTimelines(inv.dispatch_lanes, inv.dispatch_lane_count);
        }

        // ---------------------------------------------------------------------
        // Phase 3a: Dynamic Work-Stealing Local Routed Gate + Up
        // ---------------------------------------------------------------------
        if constexpr (!kCompat)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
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
                               Shard == PrefillHCFFNCodebookShard::ShardIQb)
            {
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                              Shard == PrefillHCFFNCodebookShard::ShardIQd)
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
                    sh.loop_meta[3] = (tot_t32 > 0) ? atomicAdd(&ctrs[1], 1) : 0;
                }
                __syncthreads();
#pragma unroll 1
                while (sh.loop_meta[3] < sh.loop_meta[2])
                {
                    if (threadIdx.x == 0u)
                    {
                        sh.loop_meta[5] = 0;
                        sh.loop_meta[6] = 0;
                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
                        const int task = sh.loop_meta[3];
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
                        if (r_cnt_gu <= 4 && kb_rt <= 16u && wg->codebook_id == wu->codebook_id)
                        {
                            int kind = 0;
                            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
                            {
                                if (wg->codebook_id == 5u &&
                                    grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wg) &&
                                    grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wu))
                                    kind = 5;
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                            {
                                if (wg->codebook_id == 19u) kind = 19;
                                else if (wg->codebook_id == 7u &&
                                         grouped_verifier::verifierUsesPrimaryMetadataForm<7>(*wg) &&
                                         grouped_verifier::verifierUsesPrimaryMetadataForm<7>(*wu))
                                    kind = 7;
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                            {
                                if (wg->codebook_id == 8u &&
                                    grouped_verifier::verifierUsesPrimaryMetadataForm<8>(*wg) &&
                                    grouped_verifier::verifierUsesPrimaryMetadataForm<8>(*wu))
                                    kind = 8;
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
                            {
                                if (wg->codebook_id == 12u &&
                                    grouped_verifier::verifierUsesPrimaryMetadataForm<12>(*wg) &&
                                    grouped_verifier::verifierUsesPrimaryMetadataForm<12>(*wu))
                                    kind = 12;
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
                            {
                                if (wg->codebook_id == 24u) kind = 24;
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                            {
                                if (wg->codebook_id == 4u) kind = 4;
                                else if (wg->codebook_id == 12u &&
                                         grouped_verifier::verifierUsesPrimaryMetadataForm<12>(*wg) &&
                                         grouped_verifier::verifierUsesPrimaryMetadataForm<12>(*wu))
                                    kind = 12;
                            }
                            if (kind != 0)
                            {
                                const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                                auto &a = *reinterpret_cast<detail::MappedDualGuArgs *>(mapped_bank_sh.phase3_args);
                                a.wg = wg;
                                a.wu = wu;
                                a.packed_rows = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                                a.act_codes = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]);
                                a.act_scales = reinterpret_cast<const float *>(sbp + inv.scratch_off[7]);
                                a.rt_q8_c = reinterpret_cast<int8_t *>(sbp + inv.scratch_off[15]);
                                a.rt_q8_s = reinterpret_cast<float *>(sbp + inv.scratch_off[16]);
                                a.smem_iq3_lut = (kind == 12) ? sh.proj.dp16.iq2_lut : nullptr;
                                a.kb = kb_rt;
                                a.bps = bps_rt;
                                a.col_base32 = blk << 5;
                                a.start_row = start;
                                a.rt_tiles32 = static_cast<unsigned>(rt_tiles32);
                                a.blk_idx = blk;
                                a.r_cnt = r_cnt_gu;
                                sh.loop_meta[6] = kind;
                                sh.loop_meta[5] = 1;
                            }
                        }
                    }
                    __syncthreads();
                    {
                        const int kind = sh.loop_meta[6];
                        if (kind != 0)
                        {
                            const auto *a_ptr = reinterpret_cast<const detail::MappedDualGuArgs *>(mapped_bank_sh.phase3_args);
                            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
                            {
                                detail::mappedLargeQuantDualGateUpDp4a32<5, true>(a_ptr, &sh.proj);
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                            {
                                if (kind == 19) detail::mappedLargeQuantDualGateUpDp4a32<19, true>(a_ptr, &sh.proj);
                                else detail::mappedLargeQuantDualGateUpDp4a32<7, true>(a_ptr, &sh.proj);
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                            {
                                detail::mappedLargeQuantDualGateUpDp4a32<8, true>(a_ptr, &sh.proj);
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
                            {
                                detail::mappedLargeQuantDualGateUpDp4a32<12, true>(a_ptr, &sh.proj);
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
                            {
                                detail::mappedLargeQuantDualGateUpDp4a32<24, true>(a_ptr, &sh.proj);
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                            {
                                if (kind == 4) detail::mappedLargeQuantDualGateUpDp4a32<4, true>(a_ptr, &sh.proj);
                                else detail::mappedLargeQuantDualGateUpDp4a32<12, true>(a_ptr, &sh.proj);
                            }
                        }
                    }
                    __syncthreads();

                    if (sh.loop_meta[5] == 0)
                    {
                        if (threadIdx.x == 0u) sh.loop_meta[6] = 0;
                        __syncthreads();
#pragma unroll 1
                        while (detail::gv::readLmFresh(sh.loop_meta, 6) < 4)
                        {
                            auto *sbp = static_cast<unsigned char *>(inv.scratch);
                            const int sub = detail::gv::readLmFresh(sh.loop_meta, 6);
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
                            constexpr bool kMappedGuLargeQuantMma =
                                (Shard != PrefillHCFFNCodebookShard::ShardQ6) &&
                                (Shard != PrefillHCFFNCodebookShard::ShardIQd);
                            detail::gv::dispatchVerifierTile16Row8<Shard, true, kMappedGuLargeQuantMma>(
                                w_s, kb_rt, bps_rt, (blk << 5) + ((sub & 1) ? 16u : 0u), r_cnt_gu,
                                reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]),
                                reinterpret_cast<const float *>(sbp + inv.scratch_off[7]),
                                sh.proj, dst_s, start,
                                reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start);
                            __syncthreads();
                            if (threadIdx.x == 0u) sh.loop_meta[6] += 1;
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
                                grouped_verifier::verifierQuantizeBlock32(yv, rt_q8_c + bi * 32u, rt_q8_s + bi, l_q);
                            }
                            __syncthreads();
                        }
                    }

                    if (threadIdx.x == 0u)
                    {
                        auto *ctrs = reinterpret_cast<std::int32_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                        sh.loop_meta[3] = atomicAdd(&ctrs[1], 1);
                    }
                    __syncthreads();
                }
            }
            else
#else
            if constexpr (true)
#endif
            {
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860)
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
            constexpr bool kSkippedPreQ8 =
                (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQb);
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

            detail::phaseMappedRoutedDownFast<Shard>(inv, mapped_bank_sh, sh);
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
                protocol::phaseMappedNodeLocalPayload(
                    &inv.node_local_publish,
                    nl_state,
                    static_cast<std::uint32_t>(total_pairs),
                    inv.node_local_publish_shared ? inv.shared_output : nullptr,
                    static_cast<std::uint32_t>(lr3));
                cooperative_groups::this_grid().sync();
                if (detail::gv::readCtaIdFresh() == 0)
                    protocol::phaseMappedNodeLocalFinish(&inv.node_local_publish, nl_state);
            }
        }
    }
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn
