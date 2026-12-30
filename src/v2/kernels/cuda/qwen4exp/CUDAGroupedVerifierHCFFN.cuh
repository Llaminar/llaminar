/**
 * @file CUDAGroupedVerifierHCFFN.cuh
 * @brief Persistent cooperative per-layer CUDA M = 1..16 MTP Grouped Verifier HC+MoE FFN megakernel.
 *
 * Covers BOTH the 48-layer `main_verifier` / `M1` decode AND the `1L` `mtp_decode_sidecar`/`chained`
 * FFN stage in ONE resident cooperative CUDA launch across arbitrary live speculative rows
 * (`1 <= live_rows <= 16`) with strict 0-ULP serial-row byte equivalence (`384/384 ord == mtp`)!
 *
 * Key sm_86 economy:
 * - Single-pass M = 1..16 weight reuse across HC Down (80-CTA Q8_0), HC Up (1,280-warp Q8_0),
 *   Router (8-row parallel 1-sync reduction), Shared Expert, and Expert-Grouped Routed MoE!
 * - Fused `Shared + Routed` `Gate + Up + SwiGLU-Q8` in registers (zero `gate_buf`/`up_buf`
 *   global memory round-trips, zero separate SwiGLU pass, Shared overlapped with Routed!).
 * - Combined `Shared + Routed` `Down` with unified Dual-Tile 64-col packing for `kb <= 4`
 *   (100% of all 8 warps active, zero live weight descriptors across loops, `0B` spills!).
 * - Supports heterogeneous `gate_cb != up_cb` (e.g. UD-IQ1_S L18 IQ2_S/IQ2_XXS + Q2_0) natively.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierFloat.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNRoofline.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierMma.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_hc_ffn
{
    namespace detail
    {
        struct VerifierHCFFNShared
        {
            union
            {
                float norm_256[256];
                grouped_verifier::VerifierProjectShared proj; // 20,992 B
                struct
                {
                    float top_val[16];
                    int32_t top_idx[16];
                    float warp_max[8];
                    int32_t warp_idx[8];
                    float warp_max_db[2][8];
                    int32_t warp_idx_db[2][8];
                    union
                    {
                        uint32_t scan_cnt[512];
                        float probs[512];
                    };
                    uint32_t scan_act[512];
                    uint32_t warp_cnt_sum[16];
                    uint32_t warp_act_sum[16];
                } router;
            };
            int loop_meta[12]; // 48 B, outside union (never clobbered by proj/mma/hc_down_sp!)
        };
        static_assert(sizeof(VerifierHCFFNShared) <= 24576u);

        /** @brief Compact 19-codebook GeneralCompat K-parallel tile helper (zero ABI spills under -rdc=true). */
        template <bool Dual64>
        __device__ __forceinline__ void dispatchVerifierReduceTileCompatBody(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base,
            int r_cnt,
            unsigned kb,
            unsigned bps,
            const std::int32_t *__restrict__ packed_rows,
            bool gather_input,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            int act_stride_k,
            int act_stride_blocks,
            grouped_verifier::VerifierProjectShared &sh,
            float &t_lo,
            float &t_hi,
            float *__restrict__ dst_out,
            int dst_stride_n,
            bool scatter_route_partials,
            int top_k)
        {
#define LLAMINAR_RED_COMPAT(CB)                                                                    \
    grouped_verifier::verifierReduceOrDualWriteTile<CB, Dual64, false>(                            \
        w, col_base, r_cnt, kb, bps, packed_rows, gather_input,                                    \
        act_codes, act_scales, act_stride_k, act_stride_blocks, sh, t_lo, t_hi,                    \
        dst_out, dst_stride_n, scatter_route_partials, top_k)
            switch (w.codebook_id)
            {
            case 19: LLAMINAR_RED_COMPAT(19); return;
            case 8:  LLAMINAR_RED_COMPAT(8);  return;
            case 7:  LLAMINAR_RED_COMPAT(7);  return;
            case 5:  LLAMINAR_RED_COMPAT(5);  return;
            case 6:  LLAMINAR_RED_COMPAT(6);  return;
            case 0:  LLAMINAR_RED_COMPAT(0);  return;
            case 4:  LLAMINAR_RED_COMPAT(4);  return;
            case 24: LLAMINAR_RED_COMPAT(24); return;
            case 25: LLAMINAR_RED_COMPAT(25); return;
            case 26: LLAMINAR_RED_COMPAT(26); return;
            case 9:  LLAMINAR_RED_COMPAT(9);  return;
            case 10: LLAMINAR_RED_COMPAT(10); return;
            case 11: LLAMINAR_RED_COMPAT(11); return;
            case 12: LLAMINAR_RED_COMPAT(12); return;
            case 13: LLAMINAR_RED_COMPAT(13); return;
            case 14: LLAMINAR_RED_COMPAT(14); return;
            case 15: LLAMINAR_RED_COMPAT(15); return;
            case 16: LLAMINAR_RED_COMPAT(16); return;
            case 17: LLAMINAR_RED_COMPAT(17); return;
            default: __trap();
            }
#undef LLAMINAR_RED_COMPAT
        }

        /**
         * @brief Unified 1D shard-specialized K-parallel fallback (`GeneralCompat`, `kb > 16`, or `!bps1`).
         *        Instantiates ONLY the shard's own 2-7 codebooks (`RegRows8=false`, 0B spills!).
         */
        template <PrefillHCFFNCodebookShard Shard, bool Dual64 = false>
        __device__ __forceinline__ void dispatchVerifierReduceTile(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base,
            int r_cnt,
            unsigned kb,
            unsigned bps,
            const std::int32_t *__restrict__ packed_rows,
            bool gather_input,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            int act_stride_k,
            int act_stride_blocks,
            grouped_verifier::VerifierProjectShared &sh,
            float &t_lo,
            float &t_hi,
            float *__restrict__ dst_out = nullptr,
            int dst_stride_n = 0,
            bool scatter_route_partials = false,
            int top_k = 0)
        {
#define LLAMINAR_RED_SHARD(CB)                                                                     \
    grouped_verifier::verifierReduceOrDualWriteTile<CB, Dual64, false>(                            \
        w, col_base, r_cnt, kb, bps, packed_rows, gather_input,                                    \
        act_codes, act_scales, act_stride_k, act_stride_blocks, sh, t_lo, t_hi,                    \
        dst_out, dst_stride_n, scatter_route_partials, top_k)

            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
            {
                if (w.codebook_id == 5u)      LLAMINAR_RED_SHARD(5);
                else if (w.codebook_id == 7u) LLAMINAR_RED_SHARD(7);
                else                          LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
            {
                if (w.codebook_id == 7u)      LLAMINAR_RED_SHARD(7);
                else                          LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
            {
                if (w.codebook_id == 12u)     LLAMINAR_RED_SHARD(12);
                else if (w.codebook_id == 6u) LLAMINAR_RED_SHARD(6);
                else if (w.codebook_id == 4u) LLAMINAR_RED_SHARD(4);
                else if (w.codebook_id == 8u) LLAMINAR_RED_SHARD(8);
                else                          LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
            {
                if (w.codebook_id == 24u)     LLAMINAR_RED_SHARD(24);
                else if (w.codebook_id == 6u) LLAMINAR_RED_SHARD(6);
                else if (w.codebook_id == 4u) LLAMINAR_RED_SHARD(4);
                else if (w.codebook_id == 8u) LLAMINAR_RED_SHARD(8);
                else                          LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
            {
                if (w.codebook_id == 13u)      LLAMINAR_RED_SHARD(13);
                else if (w.codebook_id == 26u) LLAMINAR_RED_SHARD(26);
                else if (w.codebook_id == 4u)  LLAMINAR_RED_SHARD(4);
                else if (w.codebook_id == 8u)  LLAMINAR_RED_SHARD(8);
                else                           LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
            {
                if (w.codebook_id == 8u)       LLAMINAR_RED_SHARD(8);
                else if (w.codebook_id == 7u)  LLAMINAR_RED_SHARD(7);
                else if (w.codebook_id == 5u)  LLAMINAR_RED_SHARD(5);
                else                           LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if (w.codebook_id == 13u)      LLAMINAR_RED_SHARD(13);
                else if (w.codebook_id == 6u)  LLAMINAR_RED_SHARD(6);
                else if (w.codebook_id == 12u) LLAMINAR_RED_SHARD(12);
                else if (w.codebook_id == 26u) LLAMINAR_RED_SHARD(26);
                else if (w.codebook_id == 4u)  LLAMINAR_RED_SHARD(4);
                else if (w.codebook_id == 8u)  LLAMINAR_RED_SHARD(8);
                else                           LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
            {
                if (w.codebook_id == 15u)      LLAMINAR_RED_SHARD(15);
                else if (w.codebook_id == 14u) LLAMINAR_RED_SHARD(14);
                else if (w.codebook_id == 13u) LLAMINAR_RED_SHARD(13);
                else if (w.codebook_id == 26u) LLAMINAR_RED_SHARD(26);
                else if (w.codebook_id == 4u)  LLAMINAR_RED_SHARD(4);
                else if (w.codebook_id == 8u)  LLAMINAR_RED_SHARD(8);
                else                           LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
            {
                if (w.codebook_id == 0u)       LLAMINAR_RED_SHARD(0);
                else if (w.codebook_id == 5u)  LLAMINAR_RED_SHARD(5);
                else if (w.codebook_id == 6u)  LLAMINAR_RED_SHARD(6);
                else if (w.codebook_id == 7u)  LLAMINAR_RED_SHARD(7);
                else if (w.codebook_id == 8u)  LLAMINAR_RED_SHARD(8);
                else                           LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
            {
                if (w.codebook_id == 24u)      LLAMINAR_RED_SHARD(24);
                else if (w.codebook_id == 25u) LLAMINAR_RED_SHARD(25);
                else if (w.codebook_id == 26u) LLAMINAR_RED_SHARD(26);
                else if (w.codebook_id == 8u)  LLAMINAR_RED_SHARD(8);
                else                           LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB1)
            {
                if (w.codebook_id == 9u)       LLAMINAR_RED_SHARD(9);
                else if (w.codebook_id == 11u) LLAMINAR_RED_SHARD(11);
                else if (w.codebook_id == 12u) LLAMINAR_RED_SHARD(12);
                else if (w.codebook_id == 8u)  LLAMINAR_RED_SHARD(8);
                else                           LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB2)
            {
                if (w.codebook_id == 13u)      LLAMINAR_RED_SHARD(13);
                else if (w.codebook_id == 14u) LLAMINAR_RED_SHARD(14);
                else if (w.codebook_id == 15u) LLAMINAR_RED_SHARD(15);
                else if (w.codebook_id == 8u)  LLAMINAR_RED_SHARD(8);
                else                           LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ1)
            {
                if (w.codebook_id == 10u)      LLAMINAR_RED_SHARD(10);
                else if (w.codebook_id == 16u) LLAMINAR_RED_SHARD(16);
                else if (w.codebook_id == 17u) LLAMINAR_RED_SHARD(17);
                else if (w.codebook_id == 8u)  LLAMINAR_RED_SHARD(8);
                else                           LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X)
            {
                if (w.codebook_id == 11u)      LLAMINAR_RED_SHARD(11);
                else if (w.codebook_id == 24u) LLAMINAR_RED_SHARD(24);
                else if (w.codebook_id == 5u)  LLAMINAR_RED_SHARD(5);
                else                           LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
            {
                if (w.codebook_id == 12u)      LLAMINAR_RED_SHARD(12);
                else if (w.codebook_id == 11u) LLAMINAR_RED_SHARD(11);
                else if (w.codebook_id == 24u) LLAMINAR_RED_SHARD(24);
                else if (w.codebook_id == 5u)  LLAMINAR_RED_SHARD(5);
                else if (w.codebook_id == 8u)  LLAMINAR_RED_SHARD(8);
                else                           LLAMINAR_RED_SHARD(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ4All)
            {
                LLAMINAR_RED_SHARD(5);
            }
            else
            {
                dispatchVerifierReduceTileCompatBody<Dual64>(
                    w, col_base, r_cnt, kb, bps, packed_rows, gather_input,
                    act_codes, act_scales, act_stride_k, act_stride_blocks, sh, t_lo, t_hi,
                    dst_out, dst_stride_n, scatter_route_partials, top_k);
            }
#undef LLAMINAR_RED_SHARD
        }

        /** @brief Compile-time predicate: true iff any codebook in `Shard` requires activation byte sums. */
        template <PrefillHCFFNCodebookShard Shard>
        __host__ __device__ __forceinline__ constexpr bool shardNeedsActSums() noexcept
        {
            using grouped_verifier::verifierScaleModeOf;
            constexpr auto need = [](uint8_t m) noexcept { return m >= 2u; };
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
                return need(verifierScaleModeOf<5>()) || need(verifierScaleModeOf<7>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                return need(verifierScaleModeOf<7>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
                return need(verifierScaleModeOf<12>()) || need(verifierScaleModeOf<6>()) || need(verifierScaleModeOf<4>()) || need(verifierScaleModeOf<8>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
                return need(verifierScaleModeOf<24>()) || need(verifierScaleModeOf<6>()) || need(verifierScaleModeOf<4>()) || need(verifierScaleModeOf<8>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
                return need(verifierScaleModeOf<13>()) || need(verifierScaleModeOf<26>()) || need(verifierScaleModeOf<4>()) || need(verifierScaleModeOf<8>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                return need(verifierScaleModeOf<8>()) || need(verifierScaleModeOf<7>()) || need(verifierScaleModeOf<5>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                return need(verifierScaleModeOf<13>()) || need(verifierScaleModeOf<6>()) || need(verifierScaleModeOf<12>()) || need(verifierScaleModeOf<26>()) || need(verifierScaleModeOf<4>()) || need(verifierScaleModeOf<8>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
                return need(verifierScaleModeOf<15>()) || need(verifierScaleModeOf<14>()) || need(verifierScaleModeOf<13>()) || need(verifierScaleModeOf<26>()) || need(verifierScaleModeOf<4>()) || need(verifierScaleModeOf<8>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                return need(verifierScaleModeOf<0>()) || need(verifierScaleModeOf<5>()) || need(verifierScaleModeOf<6>()) || need(verifierScaleModeOf<7>()) || need(verifierScaleModeOf<8>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
                return need(verifierScaleModeOf<24>()) || need(verifierScaleModeOf<25>()) || need(verifierScaleModeOf<26>()) || need(verifierScaleModeOf<8>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB1)
                return need(verifierScaleModeOf<9>()) || need(verifierScaleModeOf<11>()) || need(verifierScaleModeOf<12>()) || need(verifierScaleModeOf<8>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB2)
                return need(verifierScaleModeOf<13>()) || need(verifierScaleModeOf<14>()) || need(verifierScaleModeOf<15>()) || need(verifierScaleModeOf<8>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ1)
                return need(verifierScaleModeOf<10>()) || need(verifierScaleModeOf<16>()) || need(verifierScaleModeOf<17>()) || need(verifierScaleModeOf<8>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X)
                return need(verifierScaleModeOf<11>()) || need(verifierScaleModeOf<24>()) || need(verifierScaleModeOf<5>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
                return need(verifierScaleModeOf<12>()) || need(verifierScaleModeOf<11>()) || need(verifierScaleModeOf<24>()) || need(verifierScaleModeOf<5>()) || need(verifierScaleModeOf<8>()) || need(verifierScaleModeOf<19>());
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ4All)
                return need(verifierScaleModeOf<5>());
            else
                return true;
        }

        /**
         * @brief Direction-pruned shard codebook decoder (`IsDown=false` for GU, `IsDown=true` for DN).
         * Keeps every shard strictly within its admitted codebook set from `selectPrefillHCFFNCodebookShard`
         * so `.text` fits cleanly inside sm_86's 128 KB L1 I-cache with 0B spills!
         */
        template <PrefillHCFFNCodebookShard Shard, bool IsDown>
        __device__ __forceinline__ uint8_t dispatchDecodeSingleCol(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned b,
            unsigned col,
            int32_t (&ww)[8],
            grouped_verifier::DecodedVerifierBlockScale &ws,
            std::size_t *cached_sb_idx = nullptr,
            uint32_t *cached_sb_raw = nullptr)
        {
#define LLAMINAR_DEC_COL_CB(CB)                                                                    \
    do {                                                                                           \
        grouped_verifier::decodeSingleColBlockWords<CB>(w, b, col, ww, ws, nullptr, cached_sb_idx, cached_sb_raw); \
        return grouped_verifier::verifierScaleModeOf<CB>();                                        \
    } while (0)
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
            {
                if constexpr (!IsDown) { if (w.codebook_id == 5u) LLAMINAR_DEC_COL_CB(5); else LLAMINAR_DEC_COL_CB(19); }
                else                   { if (w.codebook_id == 7u) LLAMINAR_DEC_COL_CB(7); else LLAMINAR_DEC_COL_CB(19); }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
            {
                if (w.codebook_id == 7u)      LLAMINAR_DEC_COL_CB(7);
                else                          LLAMINAR_DEC_COL_CB(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
            {
                if constexpr (!IsDown)
                {
                    if (w.codebook_id == 12u)     LLAMINAR_DEC_COL_CB(12);
                    else if (w.codebook_id == 8u) LLAMINAR_DEC_COL_CB(8);
                    else                          LLAMINAR_DEC_COL_CB(19);
                }
                else
                {
                    if (w.codebook_id == 6u)      LLAMINAR_DEC_COL_CB(6);
                    else if (w.codebook_id == 4u) LLAMINAR_DEC_COL_CB(4);
                    else                          LLAMINAR_DEC_COL_CB(19);
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
            {
                if constexpr (!IsDown)
                {
                    if (w.codebook_id == 24u)     LLAMINAR_DEC_COL_CB(24);
                    else if (w.codebook_id == 8u) LLAMINAR_DEC_COL_CB(8);
                    else                          LLAMINAR_DEC_COL_CB(19);
                }
                else
                {
                    if (w.codebook_id == 6u)      LLAMINAR_DEC_COL_CB(6);
                    else if (w.codebook_id == 4u) LLAMINAR_DEC_COL_CB(4);
                    else                          LLAMINAR_DEC_COL_CB(19);
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
            {
                if constexpr (!IsDown)
                {
                    if (w.codebook_id == 13u)      LLAMINAR_DEC_COL_CB(13);
                    else if (w.codebook_id == 8u)  LLAMINAR_DEC_COL_CB(8);
                    else                           LLAMINAR_DEC_COL_CB(19);
                }
                else
                {
                    if (w.codebook_id == 26u)      LLAMINAR_DEC_COL_CB(26);
                    else if (w.codebook_id == 4u)  LLAMINAR_DEC_COL_CB(4);
                    else                           LLAMINAR_DEC_COL_CB(19);
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
            {
                if constexpr (!IsDown)
                {
                    if (w.codebook_id == 8u)       LLAMINAR_DEC_COL_CB(8);
                    else if (w.codebook_id == 7u)  LLAMINAR_DEC_COL_CB(7);
                    else if (w.codebook_id == 5u)  LLAMINAR_DEC_COL_CB(5);
                    else                           LLAMINAR_DEC_COL_CB(19);
                }
                else
                {
                    if (w.codebook_id == 8u)       LLAMINAR_DEC_COL_CB(8);
                    else                           LLAMINAR_DEC_COL_CB(19);
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if constexpr (!IsDown)
                {
                    if (w.codebook_id == 13u)      LLAMINAR_DEC_COL_CB(13);
                    else if (w.codebook_id == 12u) LLAMINAR_DEC_COL_CB(12);
                    else if (w.codebook_id == 4u)  LLAMINAR_DEC_COL_CB(4);
                    else if (w.codebook_id == 8u)  LLAMINAR_DEC_COL_CB(8);
                    else                           LLAMINAR_DEC_COL_CB(19);
                }
                else
                {
                    if (w.codebook_id == 6u)       LLAMINAR_DEC_COL_CB(6);
                    else if (w.codebook_id == 26u) LLAMINAR_DEC_COL_CB(26);
                    else if (w.codebook_id == 4u)  LLAMINAR_DEC_COL_CB(4);
                    else if (w.codebook_id == 8u)  LLAMINAR_DEC_COL_CB(8);
                    else                           LLAMINAR_DEC_COL_CB(19);
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
            {
                if constexpr (!IsDown)
                {
                    if (w.codebook_id == 15u)      LLAMINAR_DEC_COL_CB(15);
                    else if (w.codebook_id == 14u) LLAMINAR_DEC_COL_CB(14);
                    else if (w.codebook_id == 13u) LLAMINAR_DEC_COL_CB(13);
                    else if (w.codebook_id == 8u)  LLAMINAR_DEC_COL_CB(8);
                    else                           LLAMINAR_DEC_COL_CB(19);
                }
                else
                {
                    if (w.codebook_id == 26u)      LLAMINAR_DEC_COL_CB(26);
                    else if (w.codebook_id == 4u)  LLAMINAR_DEC_COL_CB(4);
                    else if (w.codebook_id == 8u)  LLAMINAR_DEC_COL_CB(8);
                    else                           LLAMINAR_DEC_COL_CB(19);
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
            {
                if (w.codebook_id == 0u)       LLAMINAR_DEC_COL_CB(0);
                else if (w.codebook_id == 5u)  LLAMINAR_DEC_COL_CB(5);
                else if (w.codebook_id == 6u)  LLAMINAR_DEC_COL_CB(6);
                else if (w.codebook_id == 7u)  LLAMINAR_DEC_COL_CB(7);
                else if (w.codebook_id == 8u)  LLAMINAR_DEC_COL_CB(8);
                else                           LLAMINAR_DEC_COL_CB(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
            {
                if (w.codebook_id == 24u)      LLAMINAR_DEC_COL_CB(24);
                else if (w.codebook_id == 25u) LLAMINAR_DEC_COL_CB(25);
                else if (w.codebook_id == 26u) LLAMINAR_DEC_COL_CB(26);
                else if (w.codebook_id == 8u)  LLAMINAR_DEC_COL_CB(8);
                else                           LLAMINAR_DEC_COL_CB(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB1)
            {
                if (w.codebook_id == 9u)       LLAMINAR_DEC_COL_CB(9);
                else if (w.codebook_id == 11u) LLAMINAR_DEC_COL_CB(11);
                else if (w.codebook_id == 12u) LLAMINAR_DEC_COL_CB(12);
                else if (w.codebook_id == 8u)  LLAMINAR_DEC_COL_CB(8);
                else                           LLAMINAR_DEC_COL_CB(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB2)
            {
                if (w.codebook_id == 13u)      LLAMINAR_DEC_COL_CB(13);
                else if (w.codebook_id == 14u) LLAMINAR_DEC_COL_CB(14);
                else if (w.codebook_id == 15u) LLAMINAR_DEC_COL_CB(15);
                else if (w.codebook_id == 8u)  LLAMINAR_DEC_COL_CB(8);
                else                           LLAMINAR_DEC_COL_CB(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ1)
            {
                if (w.codebook_id == 10u)      LLAMINAR_DEC_COL_CB(10);
                else if (w.codebook_id == 16u) LLAMINAR_DEC_COL_CB(16);
                else if (w.codebook_id == 17u) LLAMINAR_DEC_COL_CB(17);
                else if (w.codebook_id == 8u)  LLAMINAR_DEC_COL_CB(8);
                else                           LLAMINAR_DEC_COL_CB(19);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X)
            {
                if constexpr (!IsDown)
                {
                    if (w.codebook_id == 11u)      LLAMINAR_DEC_COL_CB(11);
                    else if (w.codebook_id == 24u) LLAMINAR_DEC_COL_CB(24);
                    else                           LLAMINAR_DEC_COL_CB(19);
                }
                else
                {
                    if (w.codebook_id == 5u)       LLAMINAR_DEC_COL_CB(5);
                    else                           LLAMINAR_DEC_COL_CB(19);
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
            {
                if constexpr (!IsDown)
                {
                    if (w.codebook_id == 12u)      LLAMINAR_DEC_COL_CB(12);
                    else if (w.codebook_id == 11u) LLAMINAR_DEC_COL_CB(11);
                    else if (w.codebook_id == 24u) LLAMINAR_DEC_COL_CB(24);
                    else if (w.codebook_id == 8u)  LLAMINAR_DEC_COL_CB(8);
                    else                           LLAMINAR_DEC_COL_CB(19);
                }
                else
                {
                    if (w.codebook_id == 11u)      LLAMINAR_DEC_COL_CB(11);
                    else if (w.codebook_id == 24u) LLAMINAR_DEC_COL_CB(24);
                    else if (w.codebook_id == 5u)  LLAMINAR_DEC_COL_CB(5);
                    else if (w.codebook_id == 8u)  LLAMINAR_DEC_COL_CB(8);
                    else                           LLAMINAR_DEC_COL_CB(19);
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ4All)
            {
                LLAMINAR_DEC_COL_CB(5);
            }
            else
            {
                switch (w.codebook_id)
                {
                case 19: LLAMINAR_DEC_COL_CB(19);
                case 8:  LLAMINAR_DEC_COL_CB(8);
                case 7:  LLAMINAR_DEC_COL_CB(7);
                case 5:  LLAMINAR_DEC_COL_CB(5);
                case 6:  LLAMINAR_DEC_COL_CB(6);
                case 0:  LLAMINAR_DEC_COL_CB(0);
                case 4:  LLAMINAR_DEC_COL_CB(4);
                case 24: LLAMINAR_DEC_COL_CB(24);
                case 25: LLAMINAR_DEC_COL_CB(25);
                case 26: LLAMINAR_DEC_COL_CB(26);
                case 9:  LLAMINAR_DEC_COL_CB(9);
                case 10: LLAMINAR_DEC_COL_CB(10);
                case 11: LLAMINAR_DEC_COL_CB(11);
                case 12: LLAMINAR_DEC_COL_CB(12);
                case 13: LLAMINAR_DEC_COL_CB(13);
                case 14: LLAMINAR_DEC_COL_CB(14);
                case 15: LLAMINAR_DEC_COL_CB(15);
                case 16: LLAMINAR_DEC_COL_CB(16);
                case 17: LLAMINAR_DEC_COL_CB(17);
                default: __trap();
                }
            }
#undef LLAMINAR_DEC_COL_CB
        }

        /** @brief Compact single-site 16-col x 16-half-warp Row8 DP4A fallback for secondary shard codebooks / non-primary metadata forms. */
        template <PrefillHCFFNCodebookShard Shard>
        __device__ __forceinline__ void verifierTile16Dp4aRow8Fallback(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned kb,
            unsigned bps,
            unsigned col_base16,
            int live_rows,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            grouped_verifier::VerifierProjectShared &sh,
            float *__restrict__ dst,
            unsigned dst_row_base,
            bool gather_input,
            const std::int32_t *__restrict__ packed_rows)
        {
            constexpr bool kAllowSums = shardNeedsActSums<Shard>();
            const unsigned tid = threadIdx.x;
            const unsigned hw = tid >> 4;
            const unsigned hl = tid & 15u;
            const unsigned n = static_cast<unsigned>(w.n);
            if (col_base16 >= n)
                return;
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            constexpr int kRowTile = 4;
#else
            constexpr int kRowTile = 8;
#endif
#pragma unroll 1
            for (int r0 = 0; r0 < live_rows; r0 += kRowTile)
            {
                const int rc = min(kRowTile, live_rows - r0);
                float out_acc = 0.0f;
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
                {
                    const unsigned chunk = min(16u, kb - p_base);
                    const bool active_hw = (hw < chunk);
                    const unsigned b_begin = (p_base + hw) * bps;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll 1
                    for (unsigned bi = 0u; bi < bps; ++bi)
                    {
                        const unsigned b = b_begin + bi;
                        const bool valid_b = active_hw && (b < blocks);
                        if (gather_input)
                            grouped_verifier::stageVerifierActBlock8Packed<kAllowSums>(
                                sh.dp16.act8[hw], packed_rows, act_codes, act_scales, r0, rc, b,
                                static_cast<int>(blocks * 32u), static_cast<int>(blocks), hl, valid_b);
                        else
                            grouped_verifier::stageVerifierActBlock8Contiguous<kAllowSums>(
                                sh.dp16.act8[hw], act_codes, act_scales, r0, rc, b,
                                static_cast<int>(blocks * 32u), static_cast<int>(blocks), hl, valid_b);
                        __syncwarp();
                        const unsigned col = col_base16 + hl;
                        if (valid_b && col < n)
                        {
                            int32_t ww[8];
                            grouped_verifier::DecodedVerifierBlockScale ws;
                            const uint8_t mode = dispatchDecodeSingleCol<Shard, false>(w, b, col, ww, ws);
                            const auto &st = sh.dp16.act8[hw];
                            const auto eval_st = [&](int ri) __attribute__((always_inline)) -> float {
                                const int4 al = st.lo[ri];
                                const int4 ah = st.hi[ri];
                                const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                                const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                                if constexpr (kAllowSums) { s0 = st.s0[ri]; s1 = st.s1[ri]; s2 = st.s2[ri]; s3 = st.s3[ri]; }
                                return grouped_verifier::evalReducedTermsByMode<kAllowSums>(mode, dl, dh, st.scale[ri], ws, s0, s1, s2, s3);
                            };
                            a0 = __fadd_rn(a0, eval_st(0));
                            if (rc > 1) a1 = __fadd_rn(a1, eval_st(1));
                            if (rc > 2) a2 = __fadd_rn(a2, eval_st(2));
                            if (rc > 3) a3 = __fadd_rn(a3, eval_st(3));
                            if constexpr (kRowTile > 4)
                            {
                                if (rc > 4) a4 = __fadd_rn(a4, eval_st(4));
                                if (rc > 5) a5 = __fadd_rn(a5, eval_st(5));
                                if (rc > 6) a6 = __fadd_rn(a6, eval_st(6));
                                if (rc > 7) a7 = __fadd_rn(a7, eval_st(7));
                            }
                        }
                        __syncwarp();
                    }
                    if (active_hw)
                    {
                        sh.dp16.partials[hw][0][hl] = a0;
                        if (rc > 1) sh.dp16.partials[hw][1][hl] = a1;
                        if (rc > 2) sh.dp16.partials[hw][2][hl] = a2;
                        if (rc > 3) sh.dp16.partials[hw][3][hl] = a3;
                        if constexpr (kRowTile > 4)
                        {
                            if (rc > 4) sh.dp16.partials[hw][4][hl] = a4;
                            if (rc > 5) sh.dp16.partials[hw][5][hl] = a5;
                            if (rc > 6) sh.dp16.partials[hw][6][hl] = a6;
                            if (rc > 7) sh.dp16.partials[hw][7][hl] = a7;
                        }
                    }
                    __syncthreads();
                    const unsigned out_gcol = col_base16 + hl;
                    if (static_cast<int>(hw) < rc && out_gcol < n)
                    {
#pragma unroll 1
                        for (unsigned po = 0u; po < chunk; ++po)
                            out_acc = __fadd_rn(out_acc, sh.dp16.partials[po][hw][hl]);
                    }
                    __syncthreads();
                }
                const unsigned out_gcol = col_base16 + hl;
                if (static_cast<int>(hw) < rc && out_gcol < n)
                {
                    const unsigned r = dst_row_base + static_cast<unsigned>(r0) + hw;
                    dst[static_cast<std::size_t>(r) * n + out_gcol] = out_acc;
                }
            }
        }

        /** @brief Roofline adaptive 16-col FastDp4a dispatcher for Shared & Routed Gate/Up (with SMEM IQ2/sign LUTs!). */
        template <PrefillHCFFNCodebookShard Shard, bool Gathered, bool EnableLargeQuantMma = false, bool EnableHomA1 = false, bool EnableIQdRaw = true>
        __device__ __forceinline__ void dispatchVerifierTile16Row8(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned kb,
            unsigned bps,
            unsigned col_base16,
            int r_cnt,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            grouped_verifier::VerifierProjectShared &sh,
            float *__restrict__ dst,
            unsigned dst_row_base,
            const std::int32_t *__restrict__ packed_rows)
        {
            if constexpr (!Gathered)
            {
                if (w.codebook_id == 19u)
                {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    // live_rows >= 2 && (shared_intermediate % 32 == 0) uses 32-col ldmatrix IMMA in P2a.
                    constexpr bool kShQ8Mma = false;
#else
                    constexpr bool kShQ8Mma = (Shard != PrefillHCFFNCodebookShard::ShardIQd);
#endif
                    grouped_verifier::verifierTile16BestRaw<19, false, false, true, kShQ8Mma, false, false>(
                        w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, nullptr);
                    return;
                }
                if constexpr (Shard != PrefillHCFFNCodebookShard::ShardQ45a &&
                              Shard != PrefillHCFFNCodebookShard::ShardQ45b &&
                              Shard != PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if (w.codebook_id == 8u && grouped_verifier::verifierUsesPrimaryMetadataForm<8>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<8, false, false, true, false, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, nullptr);
                        return;
                    }
                }
                verifierTile16Dp4aRow8Fallback<Shard>(
                    w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, false, nullptr);
            }
            else
            {
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
                {
                    if (w.codebook_id == 15u && grouped_verifier::verifierUsesPrimaryMetadataForm<15>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<15, false, true, true, true, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows,
                            nullptr, nullptr, 0, sh.iq2_tmma.lut_xxs);
                        return;
                    }
                    if (w.codebook_id == 14u && grouped_verifier::verifierUsesPrimaryMetadataForm<14>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<14, false, true, true, true, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows,
                            nullptr, nullptr, 0, sh.iq2_tmma.lut_xs);
                        return;
                    }
                    if (w.codebook_id == 13u && grouped_verifier::verifierUsesPrimaryMetadataForm<13>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<13, false, true, true, true, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows,
                            nullptr, nullptr, 0, sh.iq2_tmma.lut_s);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
                {
                    if (w.codebook_id == 13u && grouped_verifier::verifierUsesPrimaryMetadataForm<13>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<13, false, true, true, true, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows,
                            nullptr, nullptr, 0, sh.iq2_tmma.lut_s);
                        return;
                    }
                }
                else
#endif
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ1)
                {
                    if (w.codebook_id == 16u && grouped_verifier::verifierUsesPrimaryMetadataForm<16>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<16, false, true, true, true, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows);
                        return;
                    }
                    if (w.codebook_id == 17u && grouped_verifier::verifierUsesPrimaryMetadataForm<17>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<17, false, true, true, false, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
                {
                    if (w.codebook_id == 5u && grouped_verifier::verifierUsesPrimaryMetadataForm<5>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<5, false, true, true, EnableLargeQuantMma, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                {
                    if (w.codebook_id == 7u && grouped_verifier::verifierUsesPrimaryMetadataForm<7>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<7, false, true, true, false, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows);
                        return;
                    }
                    if (w.codebook_id == 19u)
                    {
                        grouped_verifier::verifierTile16BestRaw<19, false, true, true, EnableLargeQuantMma, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
                {
                    if (w.codebook_id == 12u && grouped_verifier::verifierUsesPrimaryMetadataForm<12>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<12, false, true, true, EnableLargeQuantMma, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows,
                            nullptr, nullptr, 0, EnableLargeQuantMma ? sh.dp16.iq2_lut : nullptr);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
                {
                    if (w.codebook_id == 24u)
                    {
                        grouped_verifier::verifierTile16BestRaw<24, false, true, true, EnableLargeQuantMma, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                {
                    if (w.codebook_id == 8u && grouped_verifier::verifierUsesPrimaryMetadataForm<8>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<8, false, true, true, EnableLargeQuantMma, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if (w.codebook_id == 13u && grouped_verifier::verifierUsesPrimaryMetadataForm<13>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<13, false, true, true, false, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows);
                        return;
                    }
                    if constexpr (EnableIQdRaw)
                    {
                        if (w.codebook_id == 12u && grouped_verifier::verifierUsesPrimaryMetadataForm<12>(w))
                        {
                            grouped_verifier::verifierTile16BestRaw<12, false, true, true, true, false, false>(
                                w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows,
                                nullptr, nullptr, 0, sh.dp16.iq2_lut);
                            return;
                        }
                        if (w.codebook_id == 4u)
                        {
                            grouped_verifier::verifierTile16BestRaw<4, false, true, true, true, false, false>(
                                w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows);
                            return;
                        }
                    }
                }
                else if constexpr (EnableHomA1 && Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                {
                    if (w.codebook_id == 0u)
                    {
                        grouped_verifier::verifierTile16BestRaw<0, false, true, true, EnableLargeQuantMma, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows);
                        return;
                    }
                    if (w.codebook_id == 5u && grouped_verifier::verifierUsesPrimaryMetadataForm<5>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<5, false, true, true, EnableLargeQuantMma, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows);
                        return;
                    }
                    if (w.codebook_id == 6u)
                    {
                        grouped_verifier::verifierTile16BestRaw<6, false, true, true, EnableLargeQuantMma, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ4All)
                {
                    if (w.codebook_id == 5u && grouped_verifier::verifierUsesPrimaryMetadataForm<5>(w))
                    {
                        grouped_verifier::verifierTile16BestRaw<5, false, true, true, EnableLargeQuantMma, false, false>(
                            w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, packed_rows);
                        return;
                    }
                }
                verifierTile16Dp4aRow8Fallback<Shard>(
                    w, kb, bps, col_base16, r_cnt, act_codes, act_scales, sh, dst, dst_row_base, true, packed_rows);
            }
        }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        /**
         * @brief General 32-col gathered projection returning `(o0, o1)` in warps `0..7` / `8..15` while leaving
         *        `sh.ldm_iq2.lut_*` intact (uses ONLY `sh.ldm_iq2.part[8][16][32]`). Preserves exact ascending
         *        partition/block `__fadd_rn` order across every codebook and metadata form in `Shard`.
         */
        template <PrefillHCFFNCodebookShard Shard>
        __device__ __forceinline__ void verifierTile32Dp4aRegsGeneral(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned kb,
            unsigned bps,
            unsigned col_base32,
            int r_cnt,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            grouped_verifier::VerifierProjectShared &sh,
            const std::int32_t *__restrict__ packed_rows,
            float &o0,
            float &o1)
        {
            constexpr bool kAllowSums = shardNeedsActSums<Shard>();
            const unsigned tf_g = grouped_verifier::verifierReadTidFresh();
            const unsigned warp = tf_g >> 5;
            const unsigned lane = tf_g & 31u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned K = blocks * 32u;
            const unsigned col = col_base32 + lane;
            const bool valid_col = (col < n);
            o0 = 0.0f;
            o1 = 0.0f;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
            {
                const unsigned chunk = min(8u, kb - p_base);
                if (warp < chunk)
                {
                    const unsigned b0 = (p_base + warp) * bps;
                    const unsigned b1 = min(blocks, b0 + bps);
#pragma unroll 1
                    for (int r0 = 0; r0 < r_cnt; r0 += 2)
                    {
                        const int rc = min(2, r_cnt - r0);
                        float a0 = 0.0f, a1 = 0.0f;
                        if (valid_col)
                        {
                            const unsigned sr0 = static_cast<unsigned>(__ldg(packed_rows + r0) >> 8);
                            const unsigned sr1 = (rc > 1) ? static_cast<unsigned>(__ldg(packed_rows + r0 + 1) >> 8) : 0u;
#pragma unroll 1
                            for (unsigned b = b0; b < b1; ++b)
                            {
                                int32_t ww[8];
                                grouped_verifier::DecodedVerifierBlockScale ws;
                                const uint8_t mode = dispatchDecodeSingleCol<Shard, false>(w, b, col, ww, ws);
                                a0 = __fadd_rn(a0, grouped_verifier::evalDirectBlockByMode<kAllowSums>(
                                    mode, ww,
                                    act_codes + static_cast<std::size_t>(sr0) * K + b * 32u,
                                    __ldg(act_scales + static_cast<std::size_t>(sr0) * blocks + b),
                                    ws));
                                if (rc > 1)
                                {
                                    a1 = __fadd_rn(a1, grouped_verifier::evalDirectBlockByMode<kAllowSums>(
                                        mode, ww,
                                        act_codes + static_cast<std::size_t>(sr1) * K + b * 32u,
                                        __ldg(act_scales + static_cast<std::size_t>(sr1) * blocks + b),
                                        ws));
                                }
                            }
                        }
                        sh.ldm_iq2.part[warp][r0 + 0][lane] = a0;
                        if (rc > 1) sh.ldm_iq2.part[warp][r0 + 1][lane] = a1;
                    }
                }
                __syncthreads();
                if (valid_col)
                {
                    if (static_cast<int>(warp) < r_cnt)
                    {
#pragma unroll
                        for (unsigned po = 0u; po < 8u; ++po)
                            if (po < chunk)
                                o0 = __fadd_rn(o0, sh.ldm_iq2.part[po][warp][lane]);
                    }
                    if (static_cast<int>(warp + 8u) < r_cnt)
                    {
#pragma unroll
                        for (unsigned po = 0u; po < 8u; ++po)
                            if (po < chunk)
                                o1 = __fadd_rn(o1, sh.ldm_iq2.part[po][warp + 8u][lane]);
                    }
                }
                __syncthreads();
            }
        }
#endif

        /** @brief Stage up to 4 rows of on-the-fly FP32 Gate+Up -> SwiGLU-Q8 straight into SMEM `sh.dn_f32` (0-ULP!). */
        template <bool NeedsSums>
        __device__ __forceinline__ void stageDnF32SwigluRows(
            grouped_verifier::VerifierProjectShared &sh,
            const float *__restrict__ g_f32,
            const float *__restrict__ u_f32,
            unsigned row_base,
            int r0,
            int rc,
            int inter_dim,
            unsigned blocks)
        {
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const unsigned total_blks = static_cast<unsigned>(rc) * blocks;
#pragma unroll 1
            for (unsigned bi = warp; bi < total_blks; bi += 8u)
            {
                const unsigned ri = bi / blocks;
                const unsigned b = bi - ri * blocks;
                const std::size_t off =
                    static_cast<std::size_t>(row_base + static_cast<unsigned>(r0) + ri) * static_cast<unsigned>(inter_dim) +
                    b * 32u + lane;
                const float g = __ldg(g_f32 + off);
                const float u = __ldg(u_f32 + off);
                const float y = (g / (1.0f + expf(-g))) * u;
                int8_t *dst_c = sh.dn_f32.codes[ri] + b * 32u;
                grouped_verifier::verifierQuantizeBlock32(y, dst_c, &sh.dn_f32.scales[ri][b], lane);
                if constexpr (NeedsSums)
                {
                    __syncwarp();
                    if (lane == 0u)
                    {
                        const int4 *a4 = reinterpret_cast<const int4 *>(dst_c);
                        const int4 lo = a4[0];
                        const int4 hi = a4[1];
                        sh.dn_f32.s0[ri][b] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                        sh.dn_f32.s1[ri][b] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                        sh.dn_f32.s2[ri][b] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                        sh.dn_f32.s3[ri][b] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                    }
                }
            }
            __syncthreads();
        }

        /** @brief 1-PASS M = 1..16 Down dispatcher (`bps == 1` or exact `PartitionedBps`, pre-Q8 or FP32 SwiGLU-Q8!). */
        template <PrefillHCFFNCodebookShard Shard, bool EnableLargeQuantMma = false, bool PartitionedBps = false, bool AlwaysPreQ8 = false>
        __device__ __forceinline__ void dispatchVerifierDirectDownFromF32(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base256,
            int r_cnt,
            const std::int32_t *__restrict__ packed_rows,
            const void *__restrict__ act_p0,
            const void *__restrict__ act_p1,
            bool act_is_pre_q8,
            unsigned row_base,
            int inter_dim,
            grouped_verifier::VerifierProjectShared &sh,
            float *__restrict__ dst_out,
            int dst_stride_n,
            bool scatter_route_partials,
            int top_k,
            unsigned bps = 1u)
        {
            constexpr bool kAllowSums = shardNeedsActSums<Shard>();
            const unsigned col = col_base256 + threadIdx.x;
            const bool valid_col = col < static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned bps_eff = PartitionedBps ? max(1u, bps) : 1u;
            (void)bps_eff;

            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                          Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                          Shard == PrefillHCFFNCodebookShard::ShardHomA2)
            {
                if (w.codebook_id == 26u)
                {
                    grouped_verifier::verifierDirectDownMma256FromF32<26, true, true, true, PartitionedBps, AlwaysPreQ8>(w, col_base256, r_cnt, packed_rows,
                        act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                    return;
                }
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                              Shard == PrefillHCFFNCodebookShard::ShardIQc)
                {
                    if (w.codebook_id == 4u)
                    {
                        grouped_verifier::verifierDirectDownMma256FromF32<4, true, true, true, PartitionedBps, AlwaysPreQ8>(w, col_base256, r_cnt, packed_rows,
                            act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                        return;
                    }
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ1)
            {
                if (w.codebook_id == 16u && grouped_verifier::verifierUsesPrimaryMetadataForm<16>(w))
                {
                    grouped_verifier::verifierDirectDownMma256FromF32<16, true, true, true, PartitionedBps, AlwaysPreQ8>(w, col_base256, r_cnt, packed_rows,
                        act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                    return;
                }
                if (w.codebook_id == 17u && grouped_verifier::verifierUsesPrimaryMetadataForm<17>(w))
                {
                    grouped_verifier::verifierDirectDownMma256FromF32<17, true, false, true, PartitionedBps, AlwaysPreQ8>(w, col_base256, r_cnt, packed_rows,
                        act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                    return;
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                               Shard == PrefillHCFFNCodebookShard::ShardQ45b)
            {
                constexpr bool kQ5PrimaryOnly = (!EnableLargeQuantMma) ||
                    (PartitionedBps && Shard == PrefillHCFFNCodebookShard::ShardQ45b);
                constexpr bool kQ5DownMma = EnableLargeQuantMma &&
                    !(PartitionedBps && Shard == PrefillHCFFNCodebookShard::ShardQ45b);
                if (w.codebook_id == 7u && ((!kQ5PrimaryOnly) || grouped_verifier::verifierUsesPrimaryMetadataForm<7>(w)))
                {
                    grouped_verifier::verifierDirectDownMma256FromF32<7, kQ5PrimaryOnly, kQ5DownMma, true, PartitionedBps, AlwaysPreQ8>(w, col_base256, r_cnt, packed_rows,
                        act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                    return;
                }
                if (w.codebook_id == 19u)
                {
                    grouped_verifier::verifierDirectDownMma256FromF32<19, true, EnableLargeQuantMma, true, PartitionedBps, AlwaysPreQ8>(w, col_base256, r_cnt, packed_rows,
                        act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                    return;
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                constexpr bool kIqDownMma = EnableLargeQuantMma &&
                    ((Shard != PrefillHCFFNCodebookShard::ShardIQd) || (!PartitionedBps));
                if (w.codebook_id == 4u)
                {
                    grouped_verifier::verifierDirectDownMma256FromF32<4, true, kIqDownMma, true, PartitionedBps, AlwaysPreQ8>(
                        w, col_base256, r_cnt, packed_rows,
                        act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                    return;
                }
                if (w.codebook_id == 6u)
                {
                    grouped_verifier::verifierDirectDownMma256FromF32<6, true, kIqDownMma, true, PartitionedBps, AlwaysPreQ8>(
                        w, col_base256, r_cnt, packed_rows,
                        act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                    return;
                }
                if constexpr (EnableLargeQuantMma &&
                              (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQb))
                {
                    if (w.codebook_id == 8u && grouped_verifier::verifierUsesPrimaryMetadataForm<8>(w))
                    {
                        grouped_verifier::verifierDirectDownMma256FromF32<8, true, true, true, PartitionedBps, AlwaysPreQ8>(
                            w, col_base256, r_cnt, packed_rows,
                            act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                        return;
                    }
                }
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if (w.codebook_id == 26u)
                    {
                        grouped_verifier::verifierDirectDownMma256FromF32<26, true, !PartitionedBps, true, PartitionedBps, AlwaysPreQ8>(
                            w, col_base256, r_cnt, packed_rows,
                            act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                        return;
                    }
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
            {
                if (w.codebook_id == 8u && grouped_verifier::verifierUsesPrimaryMetadataForm<8>(w))
                {
                    grouped_verifier::verifierDirectDownMma256FromF32<8, true, EnableLargeQuantMma, true, PartitionedBps, AlwaysPreQ8>(w, col_base256, r_cnt, packed_rows,
                        act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                    return;
                }
                if (w.codebook_id == 19u)
                {
                    grouped_verifier::verifierDirectDownMma256FromF32<19, true, EnableLargeQuantMma && !PartitionedBps, true, PartitionedBps, AlwaysPreQ8>(w, col_base256, r_cnt, packed_rows,
                        act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                    return;
                }
            }
            else if constexpr (!PartitionedBps && Shard == PrefillHCFFNCodebookShard::ShardHomA1)
            {
                if (w.codebook_id == 0u)
                {
                    grouped_verifier::verifierDirectDownMma256FromF32<0, true, EnableLargeQuantMma, true, PartitionedBps, AlwaysPreQ8>(w, col_base256, r_cnt, packed_rows,
                        act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                    return;
                }
                if (w.codebook_id == 5u && grouped_verifier::verifierUsesPrimaryMetadataForm<5>(w))
                {
                    grouped_verifier::verifierDirectDownMma256FromF32<5, true, EnableLargeQuantMma, true, PartitionedBps, AlwaysPreQ8>(w, col_base256, r_cnt, packed_rows,
                        act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                    return;
                }
                if (w.codebook_id == 6u)
                {
                    grouped_verifier::verifierDirectDownMma256FromF32<6, true, EnableLargeQuantMma, true, PartitionedBps, AlwaysPreQ8>(w, col_base256, r_cnt, packed_rows,
                        act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                    return;
                }
            }
            else if constexpr (!PartitionedBps && Shard == PrefillHCFFNCodebookShard::ShardQ4All)
            {
                if (w.codebook_id == 5u && grouped_verifier::verifierUsesPrimaryMetadataForm<5>(w))
                {
                    grouped_verifier::verifierDirectDownMma256FromF32<5, true, EnableLargeQuantMma, true, PartitionedBps, AlwaysPreQ8>(w, col_base256, r_cnt, packed_rows,
                        act_p0, act_p1, act_is_pre_q8, row_base, inter_dim, sh, dst_out, dst_stride_n, scatter_route_partials, top_k, bps);
                    return;
                }
            }

            // Fallback path for non-specialized Down codebooks (uses pre-quantized Q8 when available!)
#pragma unroll 1
            for (int r0 = 0; r0 < r_cnt; r0 += 4)
            {
                const int rc = min(4, r_cnt - r0);
                if (AlwaysPreQ8 || act_is_pre_q8)
                {
                    const auto *q8_c = static_cast<const int8_t *>(act_p0);
                    const auto *q8_s = static_cast<const float *>(act_p1);
                    const unsigned warp = threadIdx.x >> 5;
                    const unsigned lane = threadIdx.x & 31u;
                    const unsigned total_blks = static_cast<unsigned>(rc) * blocks;
#pragma unroll 1
                    for (unsigned bi = warp; bi < total_blks; bi += 8u)
                    {
                        const unsigned ri = bi / blocks;
                        const unsigned b = bi - ri * blocks;
                        const unsigned row_i = row_base + static_cast<unsigned>(r0) + ri;
                        int8_t *dst_c = sh.dn_f32.codes[ri] + b * 32u;
                        dst_c[lane] = __ldg(q8_c + static_cast<std::size_t>(row_i) * static_cast<unsigned>(inter_dim) + b * 32u + lane);
                        if (lane == 0u)
                            sh.dn_f32.scales[ri][b] = __ldg(q8_s + static_cast<std::size_t>(row_i) * blocks + b);
                        if constexpr (kAllowSums)
                        {
                            __syncwarp();
                            if (lane == 0u)
                            {
                                const int4 *a4 = reinterpret_cast<const int4 *>(dst_c);
                                const int4 lo = a4[0], hi = a4[1];
                                sh.dn_f32.s0[ri][b] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                                sh.dn_f32.s1[ri][b] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                                sh.dn_f32.s2[ri][b] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                                sh.dn_f32.s3[ri][b] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                            }
                        }
                    }
                    __syncthreads();
                }
                else if constexpr (!AlwaysPreQ8)
                {
                    stageDnF32SwigluRows<kAllowSums>(
                        sh, static_cast<const float *>(act_p0), static_cast<const float *>(act_p1),
                        row_base, r0, rc, inter_dim, blocks);
                }
                if (valid_col)
                {
                    if constexpr (PartitionedBps)
                    {
                        // Loop 1 row at a time over sh.dn_f32 (0 extra regs vs a0..a3+p0..p3!).
#pragma unroll 1
                        for (int ri = 0; ri < rc; ++ri)
                        {
                            float acc = 0.0f;
                            float part = 0.0f;
                            unsigned rem = bps_eff;
#pragma unroll 1
                            for (unsigned b = 0u; b < blocks; ++b)
                            {
                                int32_t ww[8];
                                grouped_verifier::DecodedVerifierBlockScale ws;
                                const uint8_t mode = dispatchDecodeSingleCol<Shard, true>(w, b, col, ww, ws);
                                part = __fadd_rn(part, grouped_verifier::evalDnF32BlockByMode<kAllowSums>(mode, ww, sh.dn_f32, ri, b, ws));
                                if (--rem == 0u || b + 1u == blocks)
                                {
                                    acc = __fadd_rn(acc, part);
                                    part = 0.0f;
                                    rem = bps_eff;
                                }
                            }
                            acc = __fadd_rn(acc, 0.0f);
                            grouped_verifier::storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + ri, acc, scatter_route_partials, packed_rows, top_k);
                        }
                    }
                    else
                    {
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            int32_t ww[8];
                            grouped_verifier::DecodedVerifierBlockScale ws;
                            const uint8_t mode = dispatchDecodeSingleCol<Shard, true>(w, b, col, ww, ws);
                            a0 = __fadd_rn(a0, grouped_verifier::evalDnF32BlockByMode<kAllowSums>(mode, ww, sh.dn_f32, 0, b, ws));
                            if (rc > 1) a1 = __fadd_rn(a1, grouped_verifier::evalDnF32BlockByMode<kAllowSums>(mode, ww, sh.dn_f32, 1, b, ws));
                            if (rc > 2) a2 = __fadd_rn(a2, grouped_verifier::evalDnF32BlockByMode<kAllowSums>(mode, ww, sh.dn_f32, 2, b, ws));
                            if (rc > 3) a3 = __fadd_rn(a3, grouped_verifier::evalDnF32BlockByMode<kAllowSums>(mode, ww, sh.dn_f32, 3, b, ws));
                        }
                        grouped_verifier::storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 0, a0, scatter_route_partials, packed_rows, top_k);
                        if (rc > 1) grouped_verifier::storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 1, a1, scatter_route_partials, packed_rows, top_k);
                        if (rc > 2) grouped_verifier::storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 2, a2, scatter_route_partials, packed_rows, top_k);
                        if (rc > 3) grouped_verifier::storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 3, a3, scatter_route_partials, packed_rows, top_k);
                    }
                }
                // Always sync before the next r0 chunk OR the next CTA task overwrites sh.dn_f32!
                __syncthreads();
            }
        }

        /** @brief GeneralCompat 32-col Fused Gate + Up + SwiGLU-Q8 fallback for arbitrary shapes/codebooks. */
        template <PrefillHCFFNCodebookShard Shard>
        __device__ __forceinline__ void dispatchVerifierFusedGateUpCompat(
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
            const GroupedVerifierHCFFNInvocation &inv,
            int live_rows)
        {
            const unsigned col_base32 = static_cast<unsigned>(loop_meta[6] << 5);
            const bool gather_input = (loop_meta[7] == 0);
            const unsigned blocks = static_cast<unsigned>(w_gate.blocks_per_row);
            const unsigned bps = (blocks + kb - 1u) / kb;
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            float g_lo = 0.0f, g_hi = 0.0f, u_lo = 0.0f, u_hi = 0.0f;
#pragma unroll 1
            for (int gu = 0; gu < 2; ++gu)
            {
                float t_lo = 0.0f, t_hi = 0.0f;
                dispatchVerifierReduceTile<Shard, false>(
                    (gu == 0) ? w_gate : w_up, col_base32, r_cnt, kb, bps, packed_rows, gather_input,
                    act_codes, act_scales, act_stride_k, act_stride_blocks, sh, t_lo, t_hi);
                if (gu == 0) { g_lo = t_lo; g_hi = t_hi; }
                else         { u_lo = t_lo; u_hi = t_hi; }
            }
            const bool is_sh_out = (loop_meta[7] != 0);
            int8_t *dst_codes = is_sh_out
                ? reinterpret_cast<int8_t *>(sb + inv.scratch_off[17])
                : reinterpret_cast<int8_t *>(sb + inv.scratch_off[15]);
            float *dst_scales = is_sh_out
                ? reinterpret_cast<float *>(sb + inv.scratch_off[17] + ((static_cast<unsigned>(live_rows) * static_cast<unsigned>(inv.shared_intermediate) + 63u) & ~63u))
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

        /** @brief GeneralCompat 256-col `bps == 1` Row4 Down fallback reading Q8 activations. */
        template <PrefillHCFFNCodebookShard Shard>
        __device__ __forceinline__ void dispatchVerifierDirectBps1Compat(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base256,
            int r_cnt,
            const std::int32_t *__restrict__ packed_rows,
            bool gather_input,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            int act_stride_k,
            int act_stride_blocks,
            float *__restrict__ dst_out,
            int dst_stride_n,
            bool scatter_route_partials,
            int top_k)
        {
            constexpr bool kAllowSums = shardNeedsActSums<Shard>();
            const unsigned col = col_base256 + threadIdx.x;
            if (col >= static_cast<unsigned>(w.n))
                return;
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
#pragma unroll 1
            for (int r0 = 0; r0 < r_cnt; r0 += 4)
            {
                const int rc = min(4, r_cnt - r0);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
                for (unsigned b = 0u; b < blocks; ++b)
                {
                    int32_t ww[8];
                    grouped_verifier::DecodedVerifierBlockScale ws;
                    const uint8_t mode = dispatchDecodeSingleCol<Shard, true>(w, b, col, ww, ws);
                    const auto eval_r = [&](int ri) __attribute__((always_inline)) -> float {
                        const int src = gather_input ? (packed_rows[r0 + ri] >> 8) : (r0 + ri);
                        return grouped_verifier::evalDirectBlockByMode<kAllowSums>(
                            mode, ww,
                            act_codes + static_cast<std::size_t>(src) * act_stride_k + b * 32u,
                            __ldg(act_scales + static_cast<std::size_t>(src) * act_stride_blocks + b),
                            ws);
                    };
                    a0 = __fadd_rn(a0, eval_r(0));
                    if (rc > 1) a1 = __fadd_rn(a1, eval_r(1));
                    if (rc > 2) a2 = __fadd_rn(a2, eval_r(2));
                    if (rc > 3) a3 = __fadd_rn(a3, eval_r(3));
                }
                grouped_verifier::storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 0, a0, scatter_route_partials, packed_rows, top_k);
                if (rc > 1) grouped_verifier::storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 1, a1, scatter_route_partials, packed_rows, top_k);
                if (rc > 2) grouped_verifier::storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 2, a2, scatter_route_partials, packed_rows, top_k);
                if (rc > 3) grouped_verifier::storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 3, a3, scatter_route_partials, packed_rows, top_k);
            }
        }
        __device__ __forceinline__ int readCtaIdFresh()
        {
            int x;
            asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(x));
            return x;
        }
        __device__ __forceinline__ unsigned readSmIdFresh()
        {
            unsigned x;
            asm volatile("mov.u32 %0, %%smid;" : "=r"(x));
            return x;
        }
        __device__ __forceinline__ std::uint32_t ldGlobalCgU32(const std::uint32_t *p)
        {
            std::uint32_t v;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
            return v;
        }
        __device__ __forceinline__ float ldGlobalCgF32(const float *p)
        {
            float v;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
            return v;
        }
        __device__ __forceinline__ int readLmFresh(const int *lm, int idx)
        {
            return *reinterpret_cast<const volatile int *>(lm + idx);
        }
    } // namespace detail

    /**
     * @brief Resident cooperative sm_86 M = 1..16 MTP Grouped Verifier HC+MoE FFN megakernel.
     *
     * Strictly 0-ULP serial-row byte equivalent to M1 `CUDARetainedHCFFN`, with 1 single launch
     * per layer across both 48L `main_decode`/`main_verifier` and `1L` `mtp_decode_sidecar`/`chained`!
     */
    template <PrefillHCFFNCodebookShard Shard, int HcUpSubMode = 0>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ >= 1200)
    __global__ __launch_bounds__(256, 1)
#else
    __global__ __launch_bounds__(256, Shard == PrefillHCFFNCodebookShard::GeneralCompat ? 1 : 2)
#endif
    void cudaGroupedVerifierHCFFNKernel(const __grid_constant__ GroupedVerifierHCFFNInvocation inv)
    {
        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ detail::VerifierHCFFNShared sh;
        static_assert(alignof(decltype(sh.proj)) >= 16u && sizeof(sh.proj) >= 23040u + 128u,
                      "gv_phase3_args overlay must fit in VerifierProjectShared tail [23040..23168)");
        auto *gv_phase3_args = reinterpret_cast<unsigned char *>(&sh.proj) + 23040u;
        (void)gv_phase3_args;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        auto *sb = static_cast<unsigned char *>(inv.scratch);

        constexpr bool kCompat = (Shard == PrefillHCFFNCodebookShard::GeneralCompat);
        constexpr bool kShardCanShQ6Imma =
            (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
             Shard == PrefillHCFFNCodebookShard::ShardIQb ||
             Shard == PrefillHCFFNCodebookShard::ShardQ6);
        auto shPreQ8Ok = [&](int lr_v) __attribute__((always_inline)) -> bool {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const bool gu_imma_ok =
                ((inv.shared_gate.weights.codebook_id == 19u) && (inv.shared_up.weights.codebook_id == 19u)) ||
                (kShardCanShQ6Imma &&
                 (inv.shared_gate.weights.codebook_id == 8u) &&
                 (inv.shared_up.weights.codebook_id == 8u) &&
                 grouped_verifier::verifierUsesPrimaryMetadataForm<8>(inv.shared_gate.weights) &&
                 grouped_verifier::verifierUsesPrimaryMetadataForm<8>(inv.shared_up.weights));
            return (!kCompat) && (Shard != PrefillHCFFNCodebookShard::ShardIQd) &&
                   (Shard != PrefillHCFFNCodebookShard::ShardIQ1) &&
                   (lr_v >= 2) &&
                   (inv.shared_intermediate > 0 && inv.shared_output != nullptr) &&
                   ((inv.shared_intermediate & 31) == 0) &&
                   ((inv.shared_intermediate >> 5) <= 64) &&
                   gu_imma_ok &&
                   (inv.shared_down.weights.codebook_id == 19u);
#else
            (void)lr_v;
            return false;
#endif
        };
        auto fusedQ20Ok = [&](int lr_v) __attribute__((always_inline)) -> bool {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const bool has_sh_v = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
            const bool need_non_q8_sh_v = has_sh_v && (inv.shared_down.weights.codebook_id != 19u);
            const std::size_t asum_bytes = static_cast<std::size_t>(lr_v) *
                static_cast<std::size_t>(inv.top_k) *
                static_cast<std::size_t>(inv.routed_intermediate >> 5) * sizeof(std::int16_t);
            const std::size_t off0_bytes = static_cast<std::size_t>(inv.row_capacity) *
                static_cast<std::size_t>(inv.hidden) * 4u;
            return (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                    Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                    Shard == PrefillHCFFNCodebookShard::ShardIQd) &&
                   (inv.routed_down_codebook_mask == (1ULL << 26)) &&
                   !need_non_q8_sh_v && ((inv.hidden & 15) == 0) &&
                   (inv.top_k <= 16) && (lr_v <= 16) && (asum_bytes <= off0_bytes);
#else
            (void)lr_v;
            return false;
#endif
        };
        auto rtAsumOk = [&](int lr_v) __attribute__((always_inline)) -> bool {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const bool has_sh_v = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
            const bool need_non_q8_sh_v = has_sh_v && (inv.shared_down.weights.codebook_id != 19u);
            const std::size_t asum_bytes = static_cast<std::size_t>(lr_v) *
                static_cast<std::size_t>(inv.top_k) *
                static_cast<std::size_t>(inv.routed_intermediate >> 5) * sizeof(std::int16_t);
            const std::size_t off0_bytes = static_cast<std::size_t>(inv.row_capacity) *
                static_cast<std::size_t>(inv.hidden) * 4u;
            return (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                    Shard == PrefillHCFFNCodebookShard::ShardQ45b) &&
                   (inv.routed_down_codebook_mask == (1ULL << 7)) &&
                   !need_non_q8_sh_v && ((inv.hidden & 31) == 0) &&
                   ((inv.routed_intermediate & 31) == 0) && (lr_v <= 16) &&
                   (asum_bytes <= off0_bytes);
#else
            (void)lr_v;
            return false;
#endif
        };

        constexpr bool kShardCanColDownFold =
            (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
             Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
             Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
             Shard == PrefillHCFFNCodebookShard::ShardIQa ||
             Shard == PrefillHCFFNCodebookShard::ShardIQb ||
             Shard == PrefillHCFFNCodebookShard::ShardIQc ||
             Shard == PrefillHCFFNCodebookShard::ShardIQd ||
             Shard == PrefillHCFFNCodebookShard::ShardHomA1);
        auto selectColDownFoldCb = [&](int lr_v) __attribute__((always_inline)) -> int {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const bool has_sh_v = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
            const bool need_non_q8_sh_v = has_sh_v && (inv.shared_down.weights.codebook_id != 19u);
            if (need_non_q8_sh_v || ((inv.hidden & 15) != 0) || ((inv.routed_intermediate & 31) != 0) ||
                (lr_v > 16) || (inv.top_k > 16))
                return -1;
            const std::uint64_t dm = inv.routed_down_codebook_mask;
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                          Shard == PrefillHCFFNCodebookShard::ShardQ45b)
            {
                if (dm == (1ULL << 7))  return rtAsumOk(lr_v) ? 7 : -1;
                if (dm == (1ULL << 19)) return 19;
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
            {
                if (dm == (1ULL << 19)) return 19;
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQb)
            {
                if (dm == (1ULL << 6))  return 6;
                if (dm == (1ULL << 4))  return 4;
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if (dm == (1ULL << 4))  return 4;
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
            {
                if (dm == (1ULL << 0))  return 0;
                if (dm == (1ULL << 6))  return 6;
            }
            return -1;
#else
            (void)lr_v;
            return -1;
#endif
        };

        {
            auto *expert_counts = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
            auto *counters      = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
            for (int e = cta_id * 256 + static_cast<int>(tid); e < inv.num_experts; e += num_ctas * 256)
                expert_counts[e] = 0u;
            if (cta_id == 0 && tid < 8u)
                counters[tid] = 0;
            if constexpr (!kCompat)
            {
                // Zero sh_done[0..sh_tiles-1] on idle tail CTA (0.0 us on P1a critical path!).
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
        // Phase 1: Roofline HC Prefix (Write+L2Prefetch -> Overlapped Inj+Down -> Up -> Read)
        // ---------------------------------------------------------------------
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
            auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
            grouped_verifier::verifierHCWriteNormQ8(
                sh.proj, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.hc_norm_gain, inv.hc_normalized_out,
                norm_codes, norm_scales,
                (kCompat && inv.hc_down.isFloating()) ? nullptr : &inv.hc_down.weights,
                cta_id, num_ctas);
            grid.sync();

            const bool has_float_inj = (inv.hc_injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::FP32 ||
                 inv.hc_injection.encoding == WeightEncoding::FP16 ||
                 inv.hc_injection.encoding == WeightEncoding::BF16);
            const bool has_quant_inj = (inv.hc_injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
            const unsigned inj_tasks = has_float_inj ? 4u : (has_quant_inj ? 1u : 0u);

            const unsigned hd_kb = inv.hc_down.isFloating() ? 0u : static_cast<unsigned>(inv.hc_down.k_partitions);
            const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots1 = (static_cast<unsigned>(inv.top_k) * static_cast<unsigned>(inv.hidden)) / static_cast<unsigned>(inv.low_rank);
            constexpr bool kAllowSlowHC = kCompat || (Shard == PrefillHCFFNCodebookShard::ShardIQd) ||
                (Shard == PrefillHCFFNCodebookShard::ShardQ4All);
            constexpr bool kOnlySlowHC = (Shard == PrefillHCFFNCodebookShard::ShardQ4All);
            const bool use_allwarp_hd = (!kOnlySlowHC) && ((!kAllowSlowHC) ||
                ((!inv.hc_down.isFloating()) && (inv.hc_down.weights.codebook_id == 19u) &&
                 (hd_kb >= 8u) && ((static_cast<unsigned>(inv.low_rank) & 15u) == 0u) &&
                 (hd_kb <= hd_slots0 + hd_slots1) && (num_ctas >= 1)));

            if constexpr (!kOnlySlowHC)
            {
                if (use_allwarp_hd)
                {
                    // Wave-balanced HCDown || HC_Inj: preserves HCDown's exact wave count while hiding HC_Inj 100% in P1b!
                    grouped_verifier::phaseVerifierHCDownAndInj<kCompat>(
                        inv.hc_down, live_rows, inv.hidden, inv.low_rank,
                        hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                        has_float_inj, has_quant_inj, inv.hc_normalized_out,
                        inv.hc_injection.floating_weights, static_cast<std::uint8_t>(inv.hc_injection.encoding),
                        inv.hc_injection_out, inv.hc_injection_quant, norm_codes, norm_scales,
                        sh.proj, cta_id, num_ctas);
                }
                else if constexpr (kAllowSlowHC)
                {
                    const bool down_float = kCompat && inv.hc_down.isFloating();
                    const bool down_q8 = (!down_float) && (inv.hc_down.weights.codebook_id == 19u);
                    if (down_float)
                    {
                        grouped_verifier::runVerifierFloatProjection(
                            inv.hc_normalized_out, inv.hc_down, inv.hc_down.output, nullptr,
                            live_rows, inv.low_rank, cta_id, num_ctas, sh.norm_256);
                    }
                    const unsigned down_tasks = down_float ? 0u
                        : (down_q8 ? ((static_cast<unsigned>(inv.low_rank) + 3u) >> 2)
                                   : ((static_cast<unsigned>(inv.low_rank) + 31u) >> 5));
#pragma unroll 1
                    for (unsigned task = static_cast<unsigned>(cta_id); task < inj_tasks + down_tasks; task += static_cast<unsigned>(num_ctas))
                    {
                        if (task < inj_tasks)
                        {
                            if (has_float_inj)
                                grouped_verifier::verifierFloatingRowProjection(
                                    inv.hc_normalized_out, inv.hc_injection.floating_weights,
                                    static_cast<std::uint8_t>(inv.hc_injection.encoding),
                                    inv.hc_injection_out, live_rows, 4, inv.hidden * 4, sh.proj,
                                    static_cast<int>(task), 4);
                            else if constexpr (kCompat)
                                grouped_verifier::verifierProjectTile32Dynamic(
                                    inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.proj);
                            else
                                grouped_verifier::verifierProjectTile32<19, false, false>(
                                    inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.proj);
                        }
                        else if (down_q8)
                        {
                            const unsigned tile4 = task - inj_tasks;
                            grouped_verifier::verifierHCDownQ8SubWarp4Col(
                                inv.hc_down, tile4 << 2, live_rows, norm_codes, norm_scales, sh.proj);
                        }
                        else
                        {
                            const unsigned tile = task - inj_tasks;
                            if constexpr (kCompat)
                                grouped_verifier::verifierProjectTile32Dynamic(
                                    inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.proj);
                            else
                                grouped_verifier::verifierProjectTile32<4, false, false>(
                                    inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.proj);
                        }
                    }
                }
            }
            else
            {
                const unsigned down_tasks = (static_cast<unsigned>(inv.low_rank) + 31u) >> 5;
#pragma unroll 1
                for (unsigned task = static_cast<unsigned>(cta_id); task < inj_tasks + down_tasks; task += static_cast<unsigned>(num_ctas))
                {
                    if (task < inj_tasks)
                    {
                        if (has_float_inj)
                            grouped_verifier::verifierFloatingRowProjection(
                                inv.hc_normalized_out, inv.hc_injection.floating_weights,
                                static_cast<std::uint8_t>(inv.hc_injection.encoding),
                                inv.hc_injection_out, live_rows, 4, inv.hidden * 4, sh.proj,
                                static_cast<int>(task), 4);
                        else
                            grouped_verifier::verifierProjectTile32<19, false, false>(
                                inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                    else
                    {
                        const unsigned tile = task - inj_tasks;
                        grouped_verifier::verifierProjectTile32<5, false, false>(
                            inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                }
            }
            grid.sync();

            auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
            auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
            auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
            auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
            if constexpr (kOnlySlowHC)
            {
                retained_prefill::phasePrefillHCDownSiluTwoTerm(
                    live_rows, inv.low_rank, inv.hc_down.output, inv.hc_activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            else if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    live_rows, inv.low_rank, hd_kb, hd_slots0, inv.hc_read_logits_out,
                    hd_slots1, inv.route_partials, inv.hc_down.output,
                    (kCompat && retained_prefill::isFloatingWeightEncoding(inv.hc_up_float.encoding) && inv.hc_activated_down_out == nullptr)
                        ? inv.hc_down.output : inv.hc_activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            else if (kCompat && retained_prefill::isFloatingWeightEncoding(inv.hc_up_float.encoding))
            {
                float *act_down = inv.hc_activated_down_out ? inv.hc_activated_down_out : inv.hc_down.output;
                retained_prefill::phasePrefillHCDownSiluFloatOnly(
                    live_rows, inv.low_rank, inv.hc_down.output, act_down, nullptr, 1, cta_id, num_ctas);
            }
            else if constexpr (kAllowSlowHC)
            {
                retained_prefill::phasePrefillHCDownSiluTwoTerm(
                    live_rows, inv.low_rank, inv.hc_down.output, inv.hc_activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            grid.sync();

            const int lr_up = kCompat ? live_rows : sh.loop_meta[7];
            const bool apply_ffn_norm_loc = (inv.ffn_norm_gain != nullptr);
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
            {
                const unsigned up_tiles = (static_cast<unsigned>(inv.hidden * 4) + 255u) >> 8;
                for (unsigned tile = static_cast<unsigned>(cta_id); tile < up_tiles; tile += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierTwoTermUpTile256<HcUpSubMode == 0 ? 8 : 19>(
                        inv.hc_up_weights, tile << 8, lr_up,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.hc_read_logits_out);
                grid.sync();
                grouped_verifier::verifierHCReadNormQ8(
                    sh.proj, lr_up, inv.hidden, inv.hc_normalized_out, inv.hc_read_logits_out, inv.hc_mixed_out,
                    apply_ffn_norm_loc, inv.ffn_norm_gain, inv.ffn_eps, inv.ffn_norm_subtract_one, inv.ffn_normalized_out,
                    reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]),
                    reinterpret_cast<float *>(sb + inv.scratch_off[7]),
                    inv.shared_gate_inp,
                    reinterpret_cast<float *>(sb + inv.scratch_off[9]),
                    cta_id, num_ctas, nullptr);
                grid.sync();
            }
            else if constexpr (!kAllowSlowHC && Shard != PrefillHCFFNCodebookShard::ShardIQ1 &&
                              Shard != PrefillHCFFNCodebookShard::ShardHomA1 &&
                              Shard != PrefillHCFFNCodebookShard::ShardHomB1 &&
                              Shard != PrefillHCFFNCodebookShard::ShardHomB2 &&
                              Shard != PrefillHCFFNCodebookShard::ShardIQ3S)
            {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if (!apply_ffn_norm_loc &&
                    (inv.hc_up_weights.codebook_id == 19u) &&
                    (lr_up >= 1) && (lr_up <= 16) &&
                    (inv.low_rank == 256 || inv.low_rank == 320) &&
                    (inv.hidden == 2048 || inv.hidden == 2560) &&
                    (inv.hc_up_weights.n == inv.hidden * 4) &&
                    (inv.hc_up_weights.blocks_per_row == (inv.low_rank >> 5)) &&
                    (num_ctas >= (inv.hidden >> 5)) &&
                    ((reinterpret_cast<std::uintptr_t>(inv.hc_up_weights.payload) & 15u) == 0u))
                {
                    roofline_detail::gvFastHCUpReadQ8Fused80(
                        sh.proj, inv.hc_up_weights, lr_up,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_normalized_out, inv.hc_read_logits_out, inv.hc_mixed_out,
                        reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]),
                        reinterpret_cast<float *>(sb + inv.scratch_off[7]),
                        static_cast<unsigned>(cta_id),
                        static_cast<unsigned>(num_ctas));
                    grid.sync();
                }
                else
#endif
                {
                    grouped_verifier::verifierTwoTermUpQ8Fast(
                        inv.hc_up_weights, lr_up,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_read_logits_out, sh.proj, cta_id, num_ctas);
                    grid.sync();

                    grouped_verifier::verifierHCReadNormQ8(
                        sh.proj, lr_up, inv.hidden, inv.hc_normalized_out, inv.hc_read_logits_out, inv.hc_mixed_out,
                        apply_ffn_norm_loc, inv.ffn_norm_gain, inv.ffn_eps, inv.ffn_norm_subtract_one, inv.ffn_normalized_out,
                        reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]),
                        reinterpret_cast<float *>(sb + inv.scratch_off[7]),
                        inv.shared_gate_inp,
                        reinterpret_cast<float *>(sb + inv.scratch_off[9]),
                        cta_id, num_ctas, nullptr);
                    grid.sync();
                }
            }
            else
            {
                if (kCompat && retained_prefill::isFloatingWeightEncoding(inv.hc_up_float.encoding))
                {
                    const float *act_down = inv.hc_activated_down_out ? inv.hc_activated_down_out : inv.hc_down.output;
                    grouped_verifier::runVerifierFloatOperand(
                        act_down, inv.hc_up_float, inv.hc_read_logits_out,
                        lr_up, cta_id, num_ctas, sh.norm_256);
                }
                else if constexpr (!kOnlySlowHC)
                {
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
                }
                else
                {
                    const unsigned up_tiles = (static_cast<unsigned>(inv.hidden * 4) + 255u) >> 8;
                    for (unsigned tile = static_cast<unsigned>(cta_id); tile < up_tiles; tile += static_cast<unsigned>(num_ctas))
                        grouped_verifier::verifierTwoTermUpTile256<5>(
                            inv.hc_up_weights, tile << 8, lr_up,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.hc_read_logits_out);
                }
                grid.sync();

                grouped_verifier::verifierHCReadNormQ8(
                    sh.proj, lr_up, inv.hidden, inv.hc_normalized_out, inv.hc_read_logits_out, inv.hc_mixed_out,
                    apply_ffn_norm_loc, inv.ffn_norm_gain, inv.ffn_eps, inv.ffn_norm_subtract_one, inv.ffn_normalized_out,
                    reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]),
                    reinterpret_cast<float *>(sb + inv.scratch_off[7]),
                    inv.shared_gate_inp,
                    reinterpret_cast<float *>(sb + inv.scratch_off[9]),
                    cta_id, num_ctas, nullptr);
                grid.sync();
            }
        }

        // Phase 2: Full-Grid Router (FP32 activations x FP16/BF16/FP32 weights) + Overlapped SharedGU -> Top-K/Compaction || SharedDown
        {
            {
                auto *router_logits = reinterpret_cast<float *>(sb + inv.scratch_off[10]);

                const bool apply_ffn_norm = (inv.ffn_norm_gain != nullptr);
                const float *ffn_in = apply_ffn_norm ? inv.ffn_normalized_out : inv.hc_mixed_out;

                constexpr bool kUse4ColRouter =
                    (!kCompat) &&
                    (Shard != PrefillHCFFNCodebookShard::ShardIQd) &&
                    (Shard != PrefillHCFFNCodebookShard::ShardQ4All);
                constexpr bool kRtrUnroll2 =
                    (Shard != PrefillHCFFNCodebookShard::ShardIQ1) &&
                    (Shard != PrefillHCFFNCodebookShard::ShardIQd) &&
                    (Shard != PrefillHCFFNCodebookShard::ShardQ4All);
                const int lr_p2 = kCompat ? live_rows : sh.loop_meta[7];
                const std::uint8_t rtr_enc = static_cast<std::uint8_t>(inv.router_weights_alt.encoding);
                const bool use_4col_rtr = kUse4ColRouter && (lr_p2 >= 4) &&
                    ((inv.num_experts & 3) == 0) && ((inv.hidden & 3) == 0) &&
                    (!kRtrUnroll2 || (rtr_enc == 3u) || (rtr_enc == 2u) || (((inv.hidden >> 2) & 63) == 0));
                const int rtr_tasks = use_4col_rtr ? (inv.num_experts >> 2) : ((inv.num_experts + 7) >> 3);
                const int gd_p2 = static_cast<int>(gridDim.x);
                const int rtr_ctas = (rtr_tasks < gd_p2) ? rtr_tasks : gd_p2;
                const int cta_p2 = detail::readCtaIdFresh();
                if (cta_p2 < rtr_ctas)
                {
                    if constexpr (kUse4ColRouter)
                    {
                        grouped_verifier::verifierFloatRouterProjection4Col<kRtrUnroll2, true, true>(
                            ffn_in, inv.router_weights_alt.floating_weights, rtr_enc,
                            router_logits, lr_p2, inv.num_experts, inv.hidden, cta_p2, rtr_ctas);
                    }
                    else
                    {
                        grouped_verifier::verifierFloatRouterProjectionWarp<8, true>(
                            ffn_in, inv.router_weights_alt.floating_weights, rtr_enc,
                            router_logits, lr_p2, inv.num_experts, inv.hidden, cta_p2, rtr_ctas);
                    }
                }
                if constexpr (!kCompat)
                {
                    // Overlap ALL Shared Gate+Up (-> off[0], dead since Phase 1!) on idle CTAs [rtr_ctas..num_ctas-1]
                    // concurrently with 128-CTA 4-col Router (0 extra grid.sync()).
                    // On sm_86 with live_rows >= 2 and Q8_0 (CB=19) or Q6_K (CB=8), 32-col ldmatrix IMMA collapses
                    // 40 -> 20 tasks so ALL Shared Gate+Up fits in 1.000 single wave on 20 CTAs [128..147]!
                    const bool has_shared_loc = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
                    if (has_shared_loc)
                    {
                        const int c_fresh = detail::readCtaIdFresh();
                        const int gd_fresh = static_cast<int>(gridDim.x);
                        const bool sep = (gd_fresh > rtr_ctas);
                        const int sh_base = sep ? (c_fresh - rtr_ctas) : c_fresh;
                        const int sh_stride = sep ? (gd_fresh - rtr_ctas) : gd_fresh;
                        if (sh_base >= 0)
                        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            if constexpr (Shard != PrefillHCFFNCodebookShard::ShardIQd)
                            {
                                const int lr_s = sh.loop_meta[7];
                                const bool sh_gu_imma_ok =
                                    ((inv.shared_gate.weights.codebook_id == 19u) && (inv.shared_up.weights.codebook_id == 19u)) ||
                                    (kShardCanShQ6Imma &&
                                     (inv.shared_gate.weights.codebook_id == 8u) &&
                                     (inv.shared_up.weights.codebook_id == 8u) &&
                                     grouped_verifier::verifierUsesPrimaryMetadataForm<8>(inv.shared_gate.weights) &&
                                     grouped_verifier::verifierUsesPrimaryMetadataForm<8>(inv.shared_up.weights));
                                if (lr_s >= 2 &&
                                    ((inv.shared_intermediate & 31) == 0) &&
                                    sh_gu_imma_ok)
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
                                        constexpr bool kUseLeanSharedTile =
                                            (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                                             Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                                             Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                                             Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                                             Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                                             Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                                             Shard == PrefillHCFFNCodebookShard::ShardHomA1 ||
                                             Shard == PrefillHCFFNCodebookShard::ShardHomA2);
                                        if constexpr (kUseLeanSharedTile)
                                        {
                                            if (threadIdx.x == 0u)
                                            {
                                                const int task = sh.loop_meta[0];
                                                const int sh_gu_half = inv.shared_intermediate >> 5;
                                                const bool is_up = (task >= sh_gu_half);
                                                const unsigned t = static_cast<unsigned>(is_up ? (task - sh_gu_half) : task);
                                                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                                                const int lr_cur = sh.loop_meta[7];
                                                const auto &sh_ref = is_up ? inv.shared_up : inv.shared_gate;
                                                auto &qa = *reinterpret_cast<roofline_detail::GvSharedTileArgs *>(
                                                    reinterpret_cast<unsigned char *>(&sh.proj) + 23040u);
                                                qa.w = sh_ref.weights;
                                                qa.act_codes = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]);
                                                qa.act_scales = reinterpret_cast<const float *>(sbp + inv.scratch_off[7]);
                                                qa.output = reinterpret_cast<float *>(sbp + inv.scratch_off[0]) +
                                                    (is_up ? (static_cast<unsigned>(lr_cur) * static_cast<unsigned>(inv.shared_intermediate)) : 0u);
                                                qa.kb = static_cast<unsigned>(sh_ref.k_partitions);
                                                qa.bps = static_cast<unsigned>(sh_ref.blocks_per_partition);
                                                qa.col_base32 = t << 5;
                                                qa.live_rows = lr_cur;
                                            }
                                            __syncthreads();
                                            if constexpr (kShardCanShQ6Imma)
                                            {
                                                if (inv.shared_gate.weights.codebook_id == 19u)
                                                    roofline_detail::gvSharedTile32LdmTmma<19>(&sh.proj);
                                                else
                                                    roofline_detail::gvSharedTile32LdmTmma<8>(&sh.proj);
                                            }
                                            else
                                            {
                                                roofline_detail::gvSharedTile32LdmTmma<19>(&sh.proj);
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
                                        if (shPreQ8Ok(detail::readLmFresh(sh.loop_meta, 7)))
                                        {
                                            // 2nd finisher of (Gate, Up) tile t_q quantizes 32 cols x lr rows into L2-hot
                                            // off[15]/off[16] using atom.acq_rel.gpu + ld.global.cg.f32 (0 extra grid.sync()!).
                                            const int tk_q = detail::readLmFresh(sh.loop_meta, 0);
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
                                            if (detail::readLmFresh(sh.loop_meta, 3) != 0)
                                            {
                                                const int lr_q = detail::readLmFresh(sh.loop_meta, 7);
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
                                                    const float gv = detail::ldGlobalCgF32(sh_g + fo);
                                                    const float uv = detail::ldGlobalCgF32(sh_u + fo);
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
                                else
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
                                        const int task = sh.loop_meta[0];
                                        const int sh_gu_half = inv.shared_intermediate >> 4;
                                        const bool is_up = (task >= sh_gu_half);
                                        const unsigned t = static_cast<unsigned>(is_up ? (task - sh_gu_half) : task);
                                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
                                        const int lr_cur = sh.loop_meta[7];
                                        const auto &p_desc = is_up ? inv.shared_up : inv.shared_gate;
                                        float *dst_f32 = reinterpret_cast<float *>(sbp + inv.scratch_off[0]) +
                                            (is_up ? (static_cast<unsigned>(lr_cur) * static_cast<unsigned>(inv.shared_intermediate)) : 0u);
                                        detail::dispatchVerifierTile16Row8<Shard, false>(
                                            p_desc.weights, static_cast<unsigned>(p_desc.k_partitions),
                                            static_cast<unsigned>(p_desc.blocks_per_partition),
                                            t << 4, lr_cur,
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
                            else
#endif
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
                                    detail::dispatchVerifierTile16Row8<Shard, false>(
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
                grid.sync();
            }

            // Multi-CTA (1 CTA per live row, 256T = 2 floats/thread, 0-ULP!) Top-K + device-fence last-CTA
            // compaction + 16-bucket descending r_cnt sort + all-XXS-tail probe, overlapped with SharedQ8Down!
            // Cuts TopK+Cmp from 11.6/18.3 us -> ~3.3 us for BOTH M=8 and M=16 with ZERO extra grid.sync()!
            const bool fuse_topk_compact = (!kCompat) && (inv.num_experts <= 512) && (inv.top_k <= 16);
            if (fuse_topk_compact)
            {
                if constexpr (!kCompat)
                {
                    const int lr = sh.loop_meta[7];
                    const int c_tk = detail::readCtaIdFresh();
                    const int gd_tk = static_cast<int>(gridDim.x);
                    const int tk_ctas = (lr < gd_tk) ? lr : gd_tk;
                    if (c_tk < tk_ctas)
                    {
                        const unsigned t_loc = threadIdx.x;
                        const unsigned w_loc = t_loc >> 5;
                        const unsigned l_loc = t_loc & 31u;
                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
                        const std::uint8_t *local_mask = inv.runtime_layer
                            ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                            : inv.direct_local_mask;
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
                            // 8-warp parallel register Top-K with double-buffered warp_max_db/warp_idx_db
                            // (1 __syncthreads()/k, 0 probs[512] SMEM round-trip, identical tie-break!).
                            float p0 = (e0 < E) ? (v0 * inv_sum) : -2.0f;
                            float p1 = (e1 < E) ? (v1 * inv_sum) : -2.0f;
#pragma unroll 1
                            for (int k = 0; k < inv.top_k; ++k)
                            {
                                const bool take1 = (p1 > p0); // tie -> e0 < e1 always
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
                                    inv.routing_indices_out[static_cast<std::size_t>(r) * inv.top_k + l_loc] = static_cast<float>(eid);
                                    inv.routing_weights_out[static_cast<std::size_t>(r) * inv.top_k + l_loc] = wv;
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
                                // L2-coherent acquire loads (`ld.global.cg`) so cross-CTA writes from CTAs 0..tk_ctas-1
                                // never hit a stale L1 line without needing a full grid.sync()!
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
                                // 16-bucket descending r_cnt histogram (bkt 0 = r_cnt>=16 .. bkt 13 = r_cnt==3,
                                // bkt 14 = r_cnt==2, bkt 15 = r_cnt==1) with warp-ballot aggregation on bkt 15
                                // (eliminates ~120-way SMEM atomicAdd bank conflict on c==1 singleton experts!).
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
                                    counters[4] = static_cast<std::int32_t>(sh.router.warp_act_sum[14]); // # experts with rc >= 3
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
            {
                const std::uint8_t *local_mask = inv.runtime_layer
                    ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                    : inv.direct_local_mask;
                auto *router_logits  = reinterpret_cast<float *>(sb + inv.scratch_off[10]);
                auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
                auto *expert_offsets = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[12]);
                auto *active_experts = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13]);
                auto *counters       = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
                auto *packed_src     = counters + 8;

                if (kCompat && inv.num_experts <= 512)
                {
                    // Roofline 256-thread register-direct (2 floats/thread!) softmax + top-K:
                    // 8x fewer expf/comparisons than 1-warp (12.3us -> ~3us!), ZERO global RMW, -14 regs, 0-ULP!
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
                        v0 = (e0 < inv.num_experts) ? (v0 * inv_sum) : -2.0f;
                        v1 = (e1 < inv.num_experts) ? (v1 * inv_sum) : -2.0f;

                        // Single-barrier Warp-0 register-resident top-K (0 CTA barriers across all top_k iters, 0-ULP exact!)
                        sh.router.probs[e0] = v0;
                        sh.router.probs[e1] = v1;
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
                                int32_t bi = static_cast<int32_t>(lane);
#pragma unroll
                                for (int i = 1; i < 16; ++i)
                                {
                                    const int32_t ei = static_cast<int32_t>(lane) + i * 32;
                                    if (p[i] > bv || (p[i] == bv && ei < bi)) { bv = p[i]; bi = ei; }
                                }
#pragma unroll
                                for (int m = 16; m > 0; m >>= 1)
                                {
                                    const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                                    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                                }
                                if (lane == 0u) { sh.router.top_val[k] = bv; sh.router.top_idx[k] = bi; }
                                if ((bi & 31) == static_cast<int32_t>(lane))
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
                            const int32_t eid = sh.router.top_idx[tid];
                            float w = sh.router.top_val[tid];
                            if (inv.norm_topk_prob)
                            {
                                float ts = 0.0f;
                                for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                                if (ts > 0.0f) w /= ts;
                            }
                            inv.routing_indices_out[static_cast<std::size_t>(r) * inv.top_k + tid] = static_cast<float>(eid);
                            inv.routing_weights_out[static_cast<std::size_t>(r) * inv.top_k + tid] = w;
                            if (live_rows > 1 && (local_mask == nullptr || local_mask[eid] != 0u))
                                atomicAdd(&expert_counts[eid], 1u);
                        }
                        __syncthreads();
                        if (live_rows == 1 && tid == 0u)
                        {
                            int n_active = 0;
                            for (int slot = 0; slot < inv.top_k; ++slot)
                            {
                                const int32_t eid = sh.router.top_idx[slot];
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
                            int32_t bi = inv.num_experts;
                            for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                            {
                                const float v = logits[e];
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
                                logits[gi] = -2.0f;
                            }
                            __syncthreads();
                        }

                        if (static_cast<int>(tid) < inv.top_k)
                        {
                            const int32_t eid = sh.router.top_idx[tid];
                            float w = sh.router.top_val[tid];
                            if (inv.norm_topk_prob)
                            {
                                float ts = 0.0f;
                                for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                                if (ts > 0.0f) w /= ts;
                            }
                            inv.routing_indices_out[static_cast<std::size_t>(r) * inv.top_k + tid] = static_cast<float>(eid);
                            inv.routing_weights_out[static_cast<std::size_t>(r) * inv.top_k + tid] = w;
                            if (lr_tk > 1 && (local_mask == nullptr || local_mask[eid] != 0u))
                                atomicAdd(&expert_counts[eid], 1u);
                        }
                        __syncthreads();

                        if (lr_tk == 1 && tid == 0u)
                        {
                            int n_active = 0;
                            for (int slot = 0; slot < inv.top_k; ++slot)
                            {
                                const int32_t eid = sh.router.top_idx[slot];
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
            } // end else (!fuse_topk_compact)
            if constexpr (!kCompat)
            {
                // Single call site for 40-CTA bank-conflict-free 64-col SharedQ8Down (2x fewer redundant SwiGLU-Q8
                // passes than 80x32; starts at CTA 2 when fused so CTA 0 gets dedicated SM 0 for TopK+Compaction!).
                if (inv.shared_intermediate > 0 && inv.shared_output != nullptr && inv.shared_down.weights.codebook_id == 19u)
                {
                    const int lr = sh.loop_meta[7];
                    const bool use_preq8 = shPreQ8Ok(lr);
                    const int c_fresh = detail::readCtaIdFresh();
                    const int gd_fresh = static_cast<int>(gridDim.x);
                    const int skip_ctas = (lr < gd_fresh) ? lr : gd_fresh;
                    const bool sep = (gd_fresh > skip_ctas);
                    if (!sep)
                        __syncthreads();
                    const int sh_base = sep ? (c_fresh - skip_ctas) : c_fresh;
                    const int sh_stride = sep ? (gd_fresh - skip_ctas) : gd_fresh;
                    if (sh_base >= 0)
                    {
                        const int sh_dn_tasks = static_cast<int>((static_cast<unsigned>(inv.hidden) + 63u) >> 6);
                        if (use_preq8)
                        {
                            // 40-CTA 64-col coalesced 128-bit SharedQ8Down consuming L2-hot pre-quantized off[15]/off[16].
                            auto *spq = static_cast<unsigned char *>(inv.scratch);
#pragma unroll 1
                            for (int task = sh_base; task < sh_dn_tasks; task += sh_stride)
                            {
                                grouped_verifier::verifierSharedQ8DownPreQ8<64u>(
                                    inv.shared_down.weights, static_cast<unsigned>(task) << 6, lr,
                                    reinterpret_cast<const int8_t *>(spq + inv.scratch_off[15]),
                                    reinterpret_cast<const float *>(spq + inv.scratch_off[16]),
                                    inv.shared_intermediate,
                                    inv.shared_output, inv.hidden, sh.proj,
                                    static_cast<unsigned>(inv.shared_down.blocks_per_partition));
                            }
                        }
                        else
                        {
                            const float *sh_g = reinterpret_cast<const float *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[0]);
                            const float *sh_u = sh_g + static_cast<unsigned>(lr) * static_cast<unsigned>(inv.shared_intermediate);
#pragma unroll 1
                            for (int task = sh_base; task < sh_dn_tasks; task += sh_stride)
                            {
                                grouped_verifier::verifierSharedQ8DownFromF32<64u>(
                                    inv.shared_down.weights, static_cast<unsigned>(task) << 6, lr,
                                    sh_g, sh_u, inv.shared_intermediate,
                                    inv.shared_output, inv.hidden, sh.proj,
                                    static_cast<unsigned>(inv.shared_down.blocks_per_partition));
                            }
                        }
                    }
                }
            }
            // Overlap 1-warp shared_gate_dot when !apply_ffn_norm on idle tail CTAs in P2bc
            // (100% disjoint from TopK [0..lr-1] and SharedQ8Down [lr..lr+39]; sh_gate_fac isn't read until P3b/P4!).
            if (inv.ffn_norm_gain == nullptr && inv.shared_gate_inp != nullptr && (threadIdx.x >> 5) == 0u)
            {
                const unsigned lr_sg = static_cast<unsigned>(kCompat ? live_rows : sh.loop_meta[7]);
                const unsigned gd_sg = gridDim.x;
                const unsigned sg_cta = (gd_sg - 1u) - static_cast<unsigned>(detail::readCtaIdFresh());
                auto *sh_gate_fac_p2 = reinterpret_cast<float *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[9]);
#pragma unroll 1
                for (unsigned ur = sg_cta; ur < lr_sg; ur += gd_sg)
                {
                    grouped_verifier::verifierSharedGateDotWarp(
                        inv.hc_mixed_out + static_cast<std::size_t>(ur) * static_cast<unsigned>(inv.hidden),
                        inv.shared_gate_inp, sh_gate_fac_p2 + ur, inv.hidden);
                }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            // Precompute L1-hot int16_t 32-element activation byte sums into dead scratch_off[1] on tail CTA
            // (completely hidden behind TopK + SharedQ8Down -> 0.0 us on critical path; eliminates all 8*r_cnt
            // __dp4a(0x01010101) per block in Phase 3a Q4_K/Q5_K Gate+Up!).
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                          Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                          Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                          Shard == PrefillHCFFNCodebookShard::ShardHomA1 ||
                          Shard == PrefillHCFFNCodebookShard::ShardQ4All)
            {
                if (detail::readCtaIdFresh() == static_cast<int>(gridDim.x) - 1 &&
                    ((inv.routed_gate_up_codebook_mask & ((1ULL << 5) | (1ULL << 7))) != 0u))
                {
                    auto *sba = static_cast<unsigned char *>(inv.scratch);
                    roofline_detail::precomputeVerifierActSums(
                        reinterpret_cast<const int8_t *>(sba + inv.scratch_off[6]),
                        reinterpret_cast<std::int16_t *>(sba + inv.scratch_off[1]),
                        detail::readLmFresh(sh.loop_meta, 7), inv.hidden);
                }
            }
#endif
            grid.sync();

        if ((kCompat || inv.num_experts > 512 || inv.top_k > 16) && (kCompat ? live_rows : sh.loop_meta[7]) > 1)
        {
            if (cta_id == 0)
            {
                const std::uint8_t *local_mask = inv.runtime_layer
                    ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                    : inv.direct_local_mask;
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
                            counters[0] = static_cast<int32_t>(ra);
                        }
                        __syncthreads();
                        if (static_cast<int>(tid) < E)
                        {
                            expert_offsets[tid] = sh.router.warp_cnt_sum[warp] + (sc0 - c0);
                            if (c0 > 0u)
                                active_experts[sh.router.warp_act_sum[warp] + (sa0 - a0)] = static_cast<int32_t>(tid);
                            expert_counts[tid] = 0u;
                        }
                        if (static_cast<int>(tid + 256u) < E)
                        {
                            expert_offsets[tid + 256u] = sh.router.warp_cnt_sum[warp + 8u] + (sc1 - c1);
                            if (c1 > 0u)
                                active_experts[sh.router.warp_act_sum[warp + 8u] + (sa1 - a1)] = static_cast<int32_t>(tid + 256u);
                            expert_counts[tid + 256u] = 0u;
                        }
                        __syncthreads();
                        const int total_pairs = (kCompat ? live_rows : sh.loop_meta[7]) * inv.top_k;
                        for (int p = static_cast<int>(tid); p < total_pairs; p += 256)
                        {
                            const int r = p / inv.top_k;
                            const int slot = p - r * inv.top_k;
                            const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[p]);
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
                                const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[r * inv.top_k + slot]);
                                if (local_mask == nullptr || local_mask[eid] != 0u)
                                {
                                    const std::uint32_t pos = expert_offsets[eid] + expert_counts[eid]++;
                                    packed_src[pos] = (r << 8) | slot;
                                }
                            }
                        }
                    }
                }
                grid.sync();
            }
        } // end Phase 2 scope

        // ---------------------------------------------------------------------
        // Phase 3a: Dynamic Work-Stealing Routed Gate + Up
        //   - Keep ZERO 64-bit pointers or loop scalars live across the inner projection
        //     (re-read from `__grid_constant__ inv` and `sh.loop_meta[0..5]`) to preserve 0B spills at 128 regs!
        //   - Double-buffered `sh.loop_meta[3 + (sh.loop_meta[5] & 1)]` guarantees race-free stealing with 1 sync/task.
        // ---------------------------------------------------------------------
        if constexpr (!kCompat)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            constexpr bool kShardHasFusedIq2 =
                (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQc);
            if constexpr (kShardHasFusedIq2)
            {
                // Host admission (`CUDAGroupedVerifierHCFFN.cu:67`) strictly enforces `(routed_intermediate % 32) == 0`.
                {
                    constexpr bool kAllowAll = (Shard == PrefillHCFFNCodebookShard::ShardIQ2);
                    if constexpr (kAllowAll)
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

                    // Double-buffered (task, mode) in loop_meta[3..4] and loop_meta[5..6] (side in [9]):
                    //   mode 0 = IQ2_XXS Dual Gate+Up DP4A (r_cnt<=4, bps==5)
                    //   mode 1 = IQ2_S   18xLDG.128 Dual Gate+Up DP4A (r_cnt<=4, bps<=8, 16B-aligned)
                    //   mode 3 = IQ2_XS  18xLDG.128 Dual Gate+Up DP4A (r_cnt<=4, bps<=8, 16B-aligned)
                    //   mode 2 = 18xLDG.128 ldm IMMA (r_cnt>=5) or general fallback!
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
                            const auto *rt_exp = inv.runtime_layer
                                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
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
                                    else if (wg.codebook_id == 14u && wu.codebook_id == 14u && bps_rt <= 8u &&
                                             grouped_verifier::verifierIq2FastPrimaryEligible<14>(wg) &&
                                             grouped_verifier::verifierIq2FastPrimaryEligible<14>(wu))
                                    {
                                        mode = 3;
                                    }
                                }
                                if (mode == 2 && wg.codebook_id == 13u && wu.codebook_id == 13u && bps_rt <= 8u &&
                                    grouped_verifier::verifierIq2FastPrimaryEligible<13>(wg) &&
                                    grouped_verifier::verifierIq2FastPrimaryEligible<13>(wu))
                                {
                                    mode = 1;
                                }
                            }
                            else if constexpr (kAllowAll)
                            {
                                if (rc <= 8 && bps_rt <= 8u && wg.codebook_id == 15u && wu.codebook_id == 15u &&
                                    grouped_verifier::verifierIq2FastPrimaryEligible<15>(wg) &&
                                    grouped_verifier::verifierIq2FastPrimaryEligible<15>(wu))
                                {
                                    mode = 4;
                                }
                            }
                            sh.loop_meta[5 + dst_slot] = mode;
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
                        sh.loop_meta[3] = (tot_iq2 > 0) ? -1 : 0;
                        sh.loop_meta[5] = -1;
                        sh.loop_meta[9] = 0;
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
                            auto *rt_q8_asum = reinterpret_cast<std::int16_t *>(sbp + inv.scratch_off[0]);
                            const bool trans_q20 = fusedQ20Ok(sh.loop_meta[7]);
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
                                    grouped_verifier::verifierQuantizeBlock32OptTransQ20(
                                        y, rt_q8_c + bi * 32u, rt_q8_s + bi, rt_q8_asum + bi, l_loc, trans_q20);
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
                                    const std::uint32_t st = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                                    const auto *rt_exp = inv.runtime_layer
                                        ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                                    grouped_verifier::verifierIq2XxsBps5DualGateUpDp4a32(
                                        rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid],
                                        rt_exp ? rt_exp[eid].up   : inv.direct_up_descs[eid],
                                        static_cast<unsigned>(inv.routed_gate_up_k_partitions),
                                        blk << 5, rc,
                                        reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + st,
                                        reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]),
                                        reinterpret_cast<const float *>(sbp + inv.scratch_off[7]),
                                        sh.proj, fg0, fu0);
                                    do_fast_q = true;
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
                                const auto *rt_exp = inv.runtime_layer
                                    ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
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
                                    const auto *rt_exp = inv.runtime_layer
                                        ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                                    grouped_verifier::verifierIq2NineByteDualGateUpDp4a32<14>(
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
                            }
                            else if (kAllowAll && cur_m == 4)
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
                                    const auto *rt_exp = inv.runtime_layer
                                        ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                                    roofline_detail::gvIq2XxsDualImma32(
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
                            }
                            if (do_fast_q)
                                quant_pair(fg0, fu0, false, 0.0f, 0.0f);
                        }
                        if (detail::readLmFresh(sh.loop_meta, 5) == 2)
                        {
                            if (threadIdx.x == 0u)
                                sh.loop_meta[9] = 0;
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
                                    const auto *rt_exp = inv.runtime_layer
                                        ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                                    const auto &w = (sh.loop_meta[9] == 0)
                                        ? (rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid])
                                        : (rt_exp ? rt_exp[eid].up   : inv.direct_up_descs[eid]);
                                    const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                                    const unsigned bps_rt = static_cast<unsigned>(sh.loop_meta[1]);
                                    const auto *pk = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + st;
                                    const auto *ac = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]);
                                    const auto *as = reinterpret_cast<const float *>(sbp + inv.scratch_off[7]);
                                    const bool aligned16_w = ((inv.routed_intermediate & 31) == 0) &&
                                        ((reinterpret_cast<uintptr_t>(w.payload) & 15u) == 0u);
                                    const bool imma_ok = (rc >= 5) &&
                                        ((w.codebook_id == 15u) || aligned16_w) &&
                                        grouped_verifier::verifierIq2FastEligibleDyn<kAllowAll>(w);
                                    if (imma_ok)
                                    {
                                        roofline_detail::gvIq2NineByte18Ldg128LdmTmma32Dyn<kAllowAll>(
                                            w, kb_rt, bps_rt, blk << 5, rc, pk, ac, as, sh.proj, o0, o1);
                                    }
                                    else
                                    {
                                        detail::verifierTile32Dp4aRegsGeneral<Shard>(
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
                                if (threadIdx.x == 0u)
                                    sh.loop_meta[9] += 1;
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
                        }
                        __syncthreads();
                    }
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                               Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                               Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQd ||
                               Shard == PrefillHCFFNCodebookShard::ShardHomA1 ||
                               Shard == PrefillHCFFNCodebookShard::ShardQ3X ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQ3S ||
                               Shard == PrefillHCFFNCodebookShard::ShardQ4All)
            {
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                              Shard == PrefillHCFFNCodebookShard::ShardIQd ||
                              Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
                {
                    sh.proj.dp16.iq2_lut[threadIdx.x] =
                        __ldg(::llaminar2::cuda_native_quantised::d_iq3xxs_grid + threadIdx.x);
                }
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X ||
                              Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
                {
                    auto *iq3s_lut = reinterpret_cast<uint32_t *>(
                        reinterpret_cast<unsigned char *>(&sh.proj) + 19968u);
                    iq3s_lut[threadIdx.x] =
                        __ldg(::llaminar2::cuda_native_quantised::d_iq3s_grid + threadIdx.x);
                    iq3s_lut[threadIdx.x + 256u] =
                        __ldg(::llaminar2::cuda_native_quantised::d_iq3s_grid + threadIdx.x + 256u);
                }
                if (threadIdx.x == 0u)
                {
                    auto *ctrs = reinterpret_cast<std::int32_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                    const int rt_tiles32 = inv.routed_intermediate >> 5;
                    sh.loop_meta[0] = rt_tiles32;
                    sh.loop_meta[2] = ctrs[0] * rt_tiles32;
                }
#pragma unroll 1
                while (true)
                {
                    if (threadIdx.x == 0u)
                    {
                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
                        auto *ctrs = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]);
                        const int tot_t32 = sh.loop_meta[2];
                        const int task = (tot_t32 > 0) ? atomicAdd(&ctrs[1], 1) : 0;
                        sh.loop_meta[3] = task;
                        sh.loop_meta[6] = 0;
                        if (task < tot_t32)
                        {
                            const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                            const unsigned bps_rt = (static_cast<unsigned>(inv.hidden >> 5) + kb_rt - 1u) / kb_rt;
                            const int rt_tiles32 = sh.loop_meta[0];
                            const int ae = task / rt_tiles32;
                            const unsigned blk = static_cast<unsigned>(task - ae * rt_tiles32);
                            const std::int32_t eid = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                            const int r_cnt_gu = static_cast<int>(reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                            const auto *rt_exp = inv.runtime_layer
                                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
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
                                    else if (wg->codebook_id == 5u &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wg) &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wu))
                                        kind = (r_cnt_gu <= 4) ? 5 : 105;
                                    else if (wg->codebook_id == 7u &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<7>(*wg) &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<7>(*wu))
                                        kind = (r_cnt_gu <= 4) ? 7 : 107;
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
                                    if (wg->codebook_id == 4u && r_cnt_gu <= 4 &&
                                        !fusedQ20Ok(detail::readLmFresh(sh.loop_meta, 7)))
                                        kind = 4;
                                    else if (wg->codebook_id == 12u && r_cnt_gu <= 4 &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<12>(*wg) &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<12>(*wu))
                                        kind = 12;
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                                {
                                    if (wg->codebook_id == 0u)
                                        kind = (r_cnt_gu <= 4) ? 0x100 : 100;
                                    else if (wg->codebook_id == 5u &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wg) &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wu))
                                        kind = (r_cnt_gu <= 4) ? 5 : 105;
                                    else if (wg->codebook_id == 6u)
                                        kind = (r_cnt_gu <= 4) ? 6 : 106;
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X)
                                {
                                    if (wg->codebook_id == 11u && r_cnt_gu <= 4 &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<11>(*wg) &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<11>(*wu))
                                        kind = 11;
                                    else if (wg->codebook_id == 24u &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<24>(*wg) &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<24>(*wu))
                                        kind = (r_cnt_gu <= 4) ? 24 : 124;
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
                                {
                                    if (wg->codebook_id == 12u &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<12>(*wg) &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<12>(*wu))
                                        kind = (r_cnt_gu <= 4) ? 12 : 112;
                                    else if (wg->codebook_id == 11u && r_cnt_gu <= 4 &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<11>(*wg) &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<11>(*wu))
                                        kind = 11;
                                    else if (wg->codebook_id == 24u &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<24>(*wg) &&
                                             grouped_verifier::verifierUsesPrimaryMetadataForm<24>(*wu))
                                        kind = (r_cnt_gu <= 4) ? 24 : 124;
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ4All)
                                {
                                    if (wg->codebook_id == 5u &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wg) &&
                                        grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*wu))
                                        kind = (r_cnt_gu <= 4) ? 5 : 105;
                                }
                                if (kind != 0)
                                {
                                    const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                                    auto &a = *reinterpret_cast<roofline_detail::GvDualGuArgs *>(gv_phase3_args);
                                    constexpr bool kShardHasPrecompSums =
                                        (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                                         Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                                         Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                                         Shard == PrefillHCFFNCodebookShard::ShardHomA1 ||
                                         Shard == PrefillHCFFNCodebookShard::ShardQ4All);
                                    a.wg = wg;
                                    a.wu = wu;
                                    a.packed_rows = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                                    a.act_codes = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]);
                                    a.act_scales = reinterpret_cast<const float *>(sbp + inv.scratch_off[7]);
                                    a.act_sums = kShardHasPrecompSums
                                        ? reinterpret_cast<const std::int16_t *>(sbp + inv.scratch_off[1]) : nullptr;
                                    a.rt_q8_c = reinterpret_cast<int8_t *>(sbp + inv.scratch_off[15]);
                                    a.rt_q8_s = reinterpret_cast<float *>(sbp + inv.scratch_off[16]);
                                    const int lr_a = detail::readLmFresh(sh.loop_meta, 7);
                                    a.rt_q8_asum = (rtAsumOk(lr_a) || fusedQ20Ok(lr_a))
                                        ? reinterpret_cast<std::int16_t *>(sbp + inv.scratch_off[0]) : nullptr;
                                    a.smem_iq3_lut = (kind == 11)
                                        ? reinterpret_cast<const uint32_t *>(reinterpret_cast<const unsigned char *>(&sh.proj) + 19968u)
                                        : ((kind == 12) ? sh.proj.dp16.iq2_lut : nullptr);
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
                    if (detail::readLmFresh(sh.loop_meta, 3) >= detail::readLmFresh(sh.loop_meta, 2))
                        break;
                    const int kind = detail::readLmFresh(sh.loop_meta, 6);
                    if (kind != 0)
                    {
                        if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
                        {
                            if (kind == 5) roofline_detail::gvLargeQuantDualGateUpDp4a32<5, true, true, true>(&sh.proj);
                            else roofline_detail::gvDual32LdmTmmaSwiGLU<5>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                        {
                            if (kind == 19) roofline_detail::gvLargeQuantDualGateUpDp4a32<19, true, false, true>(&sh.proj);
                            else if (kind == 119) roofline_detail::gvDual32LdmTmmaSwiGLU<19>(&sh.proj);
                            else if (kind == 7) roofline_detail::gvLargeQuantDualGateUpDp4a32<7, true, true, true>(&sh.proj);
                            else roofline_detail::gvDual32LdmTmmaSwiGLU<7>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                        {
                            if (kind == 8) roofline_detail::gvLargeQuantDualGateUpDp4a32<8, true>(&sh.proj);
                            else if (kind == 108) roofline_detail::gvDual32LdmTmmaSwiGLU<8>(&sh.proj);
                            else if (kind == 5) roofline_detail::gvLargeQuantDualGateUpDp4a32<5, true, true>(&sh.proj);
                            else if (kind == 105) roofline_detail::gvDual32LdmTmmaSwiGLU<5>(&sh.proj);
                            else if (kind == 7) roofline_detail::gvLargeQuantDualGateUpDp4a32<7, true, true>(&sh.proj);
                            else roofline_detail::gvDual32LdmTmmaSwiGLU<7>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
                        {
                            if (kind == 12) roofline_detail::gvLargeQuantDualGateUpDp4a32<12, true>(&sh.proj);
                            else roofline_detail::gvDual32LdmTmmaSwiGLU<12>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
                        {
                            if (kind == 24) roofline_detail::gvLargeQuantDualGateUpDp4a32<24, true>(&sh.proj);
                            else roofline_detail::gvDual32LdmTmmaSwiGLU<24>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X)
                        {
                            if (kind == 11) roofline_detail::gvLargeQuantDualGateUpDp4a32<11, true>(&sh.proj);
                            else if (kind == 24) roofline_detail::gvLargeQuantDualGateUpDp4a32<24, true>(&sh.proj);
                            else roofline_detail::gvDual32LdmTmmaSwiGLU<24>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
                        {
                            if (kind == 12) roofline_detail::gvLargeQuantDualGateUpDp4a32<12, true>(&sh.proj);
                            else if (kind == 112) roofline_detail::gvDual32LdmTmmaSwiGLU<12>(&sh.proj);
                            else if (kind == 11) roofline_detail::gvLargeQuantDualGateUpDp4a32<11, true>(&sh.proj);
                            else if (kind == 24) roofline_detail::gvLargeQuantDualGateUpDp4a32<24, true>(&sh.proj);
                            else roofline_detail::gvDual32LdmTmmaSwiGLU<24>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                        {
                            if (kind == 4) roofline_detail::gvLargeQuantDualGateUpDp4a32<4, true>(&sh.proj);
                            else roofline_detail::gvLargeQuantDualGateUpDp4a32<12, true, false, true, true>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                        {
                            if (kind == 0x100) roofline_detail::gvLargeQuantDualGateUpDp4a32<0, true>(&sh.proj);
                            else if (kind == 100) roofline_detail::gvDual32LdmTmmaSwiGLU<0>(&sh.proj);
                            else if (kind == 5) roofline_detail::gvLargeQuantDualGateUpDp4a32<5, true, true>(&sh.proj);
                            else if (kind == 105) roofline_detail::gvDual32LdmTmmaSwiGLU<5>(&sh.proj);
                            else if (kind == 6) roofline_detail::gvLargeQuantDualGateUpDp4a32<6, true>(&sh.proj);
                            else roofline_detail::gvDual32LdmTmmaSwiGLU<6>(&sh.proj);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ4All)
                        {
                            if (kind == 5) roofline_detail::gvLargeQuantDualGateUpDp4a32<5, true, true>(&sh.proj);
                            else roofline_detail::gvDual32LdmTmmaSwiGLU<5>(&sh.proj);
                        }
                    }
                    else
                    {
                        if (threadIdx.x == 0u) sh.loop_meta[5] = 0;
                        __syncthreads();
#pragma unroll 1
                        while (detail::readLmFresh(sh.loop_meta, 5) < 4)
                        {
                            auto *sbp = static_cast<unsigned char *>(inv.scratch);
                            const int sub = detail::readLmFresh(sh.loop_meta, 5);
                            const int task = detail::readLmFresh(sh.loop_meta, 3);
                            const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                            const unsigned bps_rt = (static_cast<unsigned>(inv.hidden >> 5) + kb_rt - 1u) / kb_rt;
                            const int rt_tiles32 = detail::readLmFresh(sh.loop_meta, 0);
                            const int ae = task / rt_tiles32;
                            const unsigned blk = static_cast<unsigned>(task - ae * rt_tiles32);
                            const std::int32_t eid = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                            const int r_cnt_gu = static_cast<int>(reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                            const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                            const auto *rt_exp = inv.runtime_layer
                                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                            const bool is_up_s = (sub >= 2);
                            const DeviceNativeQuantisedMatrixDesc &w_s = is_up_s
                                ? (rt_exp ? rt_exp[eid].up : inv.direct_up_descs[eid])
                                : (rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid]);
                            const std::size_t rt_half_floats = is_up_s
                                ? (static_cast<std::size_t>(detail::readLmFresh(sh.loop_meta, 7)) *
                                   static_cast<std::size_t>(inv.top_k) *
                                   static_cast<std::size_t>(inv.routed_intermediate))
                                : 0u;
                            float *dst_s = reinterpret_cast<float *>(sbp + inv.scratch_off[17]) + rt_half_floats;
                            detail::dispatchVerifierTile16Row8<Shard, true, false, true, false>(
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
                            const int lr_fb = detail::readLmFresh(sh.loop_meta, 7);
                            auto *rt_q8_asum = (rtAsumOk(lr_fb) || fusedQ20Ok(lr_fb))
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
                                roofline_detail::quantBlock32OptAsum<Shard == PrefillHCFFNCodebookShard::ShardIQd>(
                                    yv, rt_q8_c + bi * 32u, rt_q8_s + bi,
                                    rt_q8_asum ? (rt_q8_asum + bi) : nullptr, l_q);
                            }
                            __syncthreads();
                        }
                    }
                    if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X ||
                                  Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
                    {
                        if (detail::readLmFresh(sh.loop_meta, 6) == 0 ||
                            detail::readLmFresh(sh.loop_meta, 6) >= 100)
                        {
                            const unsigned t_rl = grouped_verifier::verifierReadTidFresh();
                            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
                            {
                                sh.proj.dp16.iq2_lut[t_rl] =
                                    __ldg(::llaminar2::cuda_native_quantised::d_iq3xxs_grid + t_rl);
                            }
                            auto *iq3s_lut = reinterpret_cast<uint32_t *>(
                                reinterpret_cast<unsigned char *>(&sh.proj) + 19968u);
                            iq3s_lut[t_rl] =
                                __ldg(::llaminar2::cuda_native_quantised::d_iq3s_grid + t_rl);
                            iq3s_lut[t_rl + 256u] =
                                __ldg(::llaminar2::cuda_native_quantised::d_iq3s_grid + t_rl + 256u);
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
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                              Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    sh.proj.dp16.iq2_lut[threadIdx.x] =
                        __ldg(::llaminar2::cuda_native_quantised::d_iq3xxs_grid + threadIdx.x);
                }
#endif
                if (threadIdx.x == 0u)
                {
                    auto *ctrs = reinterpret_cast<std::int32_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                    const int rt_tiles16 = inv.routed_intermediate >> 4;
                    sh.loop_meta[0] = rt_tiles16 * 2;
                    sh.loop_meta[1] = rt_tiles16;
                    sh.loop_meta[2] = ctrs[0] * rt_tiles16 * 2;
                    sh.loop_meta[3] = atomicAdd(&ctrs[1], 1);
                }
                __syncthreads();
#pragma unroll 1
                while (sh.loop_meta[3] < sh.loop_meta[2])
                {
                    auto *sbp = static_cast<unsigned char *>(inv.scratch);
                    const int task = sh.loop_meta[3];
                    const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                    const unsigned bps_rt = (static_cast<unsigned>(inv.hidden >> 5) + kb_rt - 1u) / kb_rt;
                    const int per_exp = sh.loop_meta[0];
                    const int rt_tiles16 = sh.loop_meta[1];
                    const int ae = task / per_exp;
                    const int rem = task - ae * per_exp;
                    const bool is_up = (rem >= rt_tiles16);
                    const unsigned t16 = static_cast<unsigned>(is_up ? (rem - rt_tiles16) : rem);
                    const int32_t eid = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                    const int r_cnt_gu = static_cast<int>(reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                    const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                    const auto *rt_exp = inv.runtime_layer
                        ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                    const DeviceNativeQuantisedMatrixDesc &w_cur = is_up
                        ? (rt_exp ? rt_exp[eid].up : inv.direct_up_descs[eid])
                        : (rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid]);
                    const std::int32_t *pk_gu = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                    const std::size_t rt_half_floats = is_up
                        ? (static_cast<std::size_t>(sh.loop_meta[7]) * static_cast<std::size_t>(inv.top_k) *
                           static_cast<std::size_t>(inv.routed_intermediate))
                        : 0u;
                    float *dst_f32 = reinterpret_cast<float *>(sbp + inv.scratch_off[17]) + rt_half_floats;
                    detail::dispatchVerifierTile16Row8<Shard, true, true>(
                        w_cur, kb_rt, bps_rt, t16 << 4, r_cnt_gu,
                        reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]),
                        reinterpret_cast<const float *>(sbp + inv.scratch_off[7]),
                        sh.proj, dst_f32, start, pk_gu);
                    __syncthreads();
                    if (threadIdx.x == 0u)
                    {
                        auto *ctrs = reinterpret_cast<std::int32_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14]);
                        sh.loop_meta[3] = atomicAdd(&ctrs[1], 1);
                    }
                    __syncthreads();
                }
            }

            const bool will_fuse_fold = fusedQ20Ok(sh.loop_meta[7]) ||
                (kShardCanColDownFold && (selectColDownFoldCb(sh.loop_meta[7]) >= 0));
            const std::uint8_t *local_mask = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                : inv.direct_local_mask;
            if (local_mask != nullptr && !will_fuse_fold)
            {
                const int total_pairs = sh.loop_meta[7] * inv.top_k;
                for (int p = detail::readCtaIdFresh(); p < total_pairs; p += static_cast<int>(gridDim.x))
                {
                    const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[p]);
                    if (local_mask[eid] == 0u)
                    {
                        float *dst = inv.route_partials + static_cast<std::size_t>(p) * inv.hidden;
                        for (int c = static_cast<int>(threadIdx.x); c < inv.hidden; c += 256)
                            dst[c] = 0.0f;
                    }
                }
            }
        }
        else
        {
            const bool has_shared_loc = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
            const bool sh_has_float = has_shared_loc &&
                (inv.shared_gate.isFloating() || inv.shared_up.isFloating() || inv.shared_down.isFloating());
            const bool run_sh_first = has_shared_loc && (sh_has_float || inv.routed_has_floating);

            if (run_sh_first)
            {
                const int Fs = inv.shared_intermediate;
                const float *ffn_in = (inv.ffn_norm_gain != nullptr) ? inv.ffn_normalized_out : inv.hc_mixed_out;
                auto *sh_g = reinterpret_cast<float *>(sb + inv.scratch_off[17]);
                auto *sh_u = sh_g + static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(Fs);
                const bool both_sh_gu_float = inv.shared_gate.isFloating() && inv.shared_up.isFloating();
                if (both_sh_gu_float)
                {
                    grouped_verifier::verifierFloatFusedGateUpSwiGLUBody(
                        ffn_in, inv.shared_gate.floating_weights, inv.shared_up.floating_weights,
                        static_cast<std::uint8_t>(inv.shared_gate.encoding),
                        static_cast<std::uint8_t>(inv.shared_up.encoding),
                        nullptr, false, sh_g, live_rows, Fs, inv.hidden, cta_id, num_ctas, sh.norm_256);
                    grid.sync();
                }
#pragma unroll 1
                for (int step = both_sh_gu_float ? 2 : 0; step < 3; ++step)
                {
                    if (step == 2 && !both_sh_gu_float)
                    {
                        grid.sync();
                        retained_prefill::phasePrefillSwiGLUFloat(
                            sh_g, sh_u, sh_g, static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(Fs),
                            cta_id, num_ctas);
                        grid.sync();
                    }
                    const auto &proj = (step == 0) ? inv.shared_gate
                        : ((step == 1) ? inv.shared_up : inv.shared_down);
                    const float *in_f32 = (step == 2) ? sh_g : ffn_in;
                    float *out_f32 = (step == 0) ? sh_g : ((step == 1) ? sh_u : inv.shared_output);
                    const int out_n = (step == 2) ? inv.hidden : Fs;
                    if (proj.isFloating())
                    {
                        grouped_verifier::runVerifierFloatProjection(
                            in_f32, proj, out_f32, nullptr, live_rows, out_n, cta_id, num_ctas, sh.norm_256);
                        __syncthreads();
                    }
                    else
                    {
                        const int8_t *qc = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[6]);
                        const float *qs = reinterpret_cast<const float *>(sb + inv.scratch_off[7]);
                        int in_k = inv.hidden;
                        if (step == 2)
                        {
                            auto *sh_qc = reinterpret_cast<int8_t *>(sb + inv.scratch_off[15]);
                            auto *sh_qs = reinterpret_cast<float *>(sb + inv.scratch_off[16]);
                            const unsigned total_blks = static_cast<unsigned>(live_rows) * static_cast<unsigned>(Fs >> 5);
                            const unsigned g_warp = static_cast<unsigned>(cta_id) * 8u + (tid >> 5);
                            const unsigned g_warps = static_cast<unsigned>(num_ctas) * 8u;
                            const unsigned ln = tid & 31u;
                            for (unsigned bi = g_warp; bi < total_blks; bi += g_warps)
                            {
                                const float y = sh_g[static_cast<std::size_t>(bi) * 32u + ln];
                                grouped_verifier::verifierQuantizeBlock32(y, sh_qc + static_cast<std::size_t>(bi) * 32u, sh_qs + bi, ln);
                            }
                            grid.sync();
                            qc = sh_qc;
                            qs = sh_qs;
                            in_k = Fs;
                        }
                        const unsigned tiles64 = (static_cast<unsigned>(out_n) + 63u) >> 6;
                        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
                        const unsigned bps = (static_cast<unsigned>(proj.weights.blocks_per_row) + kb - 1u) / kb;
                        for (unsigned t = static_cast<unsigned>(cta_id); t < tiles64; t += static_cast<unsigned>(num_ctas))
                        {
                            float d0 = 0.0f, d1 = 0.0f;
                            detail::dispatchVerifierReduceTile<Shard, true>(
                                proj.weights, t << 6, live_rows, kb, bps, nullptr, false,
                                qc, qs, in_k, in_k >> 5, sh.proj, d0, d1, out_f32, out_n, false, 0);
                        }
                        __syncthreads();
                    }
                }
                grid.sync();
            }

            if (tid == 0u)
            {
                const int n_act = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[0];
                const int sh_gu_tiles32 = (has_shared_loc && !run_sh_first)
                    ? static_cast<int>((static_cast<unsigned>(inv.shared_intermediate) + 31u) >> 5) : 0;
                const int rt_gu_tiles = static_cast<int>((static_cast<unsigned>(inv.routed_intermediate) + 31u) >> 5);
                sh.loop_meta[0] = sh_gu_tiles32;
                sh.loop_meta[1] = rt_gu_tiles;
                sh.loop_meta[2] = sh_gu_tiles32 + n_act * rt_gu_tiles;
            }
            __syncthreads();
            const int gd = static_cast<int>(gridDim.x);
#pragma unroll 1
            for (int task = detail::readCtaIdFresh(); task < sh.loop_meta[2]; task += gd)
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
                bool skip_q_gu = false;
                if (!is_sh)
                {
                    const auto *rt_exp = inv.runtime_layer
                        ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                    const int rt_gu_tiles = sh.loop_meta[1];
                    const int rt_task = task - sh_gu_tasks;
                    const int ae = rt_task / rt_gu_tiles;
                    blk_in_row = rt_task - ae * rt_gu_tiles;
                    const int32_t eid = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13])[ae];
                    if (inv.routed_has_floating &&
                        deviceMoEWeightFormatIsFloating(rt_exp ? rt_exp[eid].weight_format : inv.direct_floating_format))
                    {
                        skip_q_gu = true;
                    }
                    else
                    {
                        r_cnt_gu = static_cast<int>(reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11])[eid]);
                        const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[12])[eid];
                        wg_p = rt_exp ? &rt_exp[eid].gate : &inv.direct_gate_descs[eid];
                        wu_p = rt_exp ? &rt_exp[eid].up   : &inv.direct_up_descs[eid];
                        kb_gu = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                        pk_gu = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]) + 8 + start;
                        row_base_gu = static_cast<int>(start);
                        bpr_gu = inv.routed_intermediate >> 5;
                    }
                }
                if (skip_q_gu)
                    continue;
                if (tid == 0u) { sh.loop_meta[4] = row_base_gu; sh.loop_meta[5] = bpr_gu; sh.loop_meta[6] = blk_in_row; sh.loop_meta[7] = is_sh ? 1 : 0; }
                __syncthreads();
                detail::dispatchVerifierFusedGateUpCompat<Shard>(
                    *wg_p, *wu_p, r_cnt_gu, kb_gu, pk_gu,
                    reinterpret_cast<const int8_t *>(sb + inv.scratch_off[6]),
                    reinterpret_cast<const float *>(sb + inv.scratch_off[7]),
                    inv.hidden, inv.hidden >> 5, sh.proj, sh.loop_meta, sb, inv, live_rows);
            }

            if (inv.routed_has_floating)
            {
                const int n_act = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[14])[0];
                const auto *rt_exp = inv.runtime_layer
                    ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                const float *ffn_in = (inv.ffn_norm_gain != nullptr) ? inv.ffn_normalized_out : inv.hc_mixed_out;
                auto *rt_sw_f32 = reinterpret_cast<float *>(sb + inv.scratch_off[17]);
                const int Fr = inv.routed_intermediate;
                for (int ae = 0; ae < n_act; ++ae)
                {
                    const int32_t eid = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[13])[ae];
                    const DeviceMoEWeightFormat e_fmt = rt_exp ? rt_exp[eid].weight_format : inv.direct_floating_format;
                    if (!deviceMoEWeightFormatIsFloating(e_fmt))
                        continue;
                    const int r_cnt = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sb + inv.scratch_off[11])[eid]);
                    const std::uint32_t start = reinterpret_cast<const std::uint32_t *>(sb + inv.scratch_off[12])[eid];
                    const auto *pk = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[14]) + 8 + start;
                    const auto enc = static_cast<std::uint8_t>(retained_prefill::moeWeightFormatToEncoding(e_fmt));
                    const auto &fg = rt_exp ? rt_exp[eid].floating_gate : inv.direct_floating_gate_descs[eid];
                    const auto &fu = rt_exp ? rt_exp[eid].floating_up   : inv.direct_floating_up_descs[eid];
                    grouped_verifier::verifierFloatFusedGateUpSwiGLUBody(
                        ffn_in, fg.data, fu.data, enc, enc, pk, true,
                        rt_sw_f32 + static_cast<std::size_t>(start) * Fr,
                        r_cnt, Fr, inv.hidden, cta_id, num_ctas, sh.norm_256);
                    __syncthreads();
                }
            }

            const std::uint8_t *local_mask = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                : inv.direct_local_mask;
            if (local_mask != nullptr)
            {
                const int total_pairs = live_rows * inv.top_k;
                for (int p = detail::readCtaIdFresh(); p < total_pairs; p += static_cast<int>(gridDim.x))
                {
                    const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[p]);
                    if (local_mask[eid] == 0u)
                    {
                        float *dst = inv.route_partials + static_cast<std::size_t>(p) * inv.hidden;
                        for (int c = static_cast<int>(tid); c < inv.hidden; c += 256)
                            dst[c] = 0.0f;
                    }
                }
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 3b: 1-Pass L2-Hot Routed SwiGLU-Q8 Pre-Pass (eliminates 10x redundant expf!) + Routed Down
        // ---------------------------------------------------------------------
        if constexpr (!kCompat)
        {
            constexpr bool kUsePreQ8 = true;
            if constexpr (kUsePreQ8)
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
                     Shard == PrefillHCFFNCodebookShard::ShardHomA1 ||
                     Shard == PrefillHCFFNCodebookShard::ShardQ3X ||
                     Shard == PrefillHCFFNCodebookShard::ShardIQ3S ||
                     Shard == PrefillHCFFNCodebookShard::ShardQ4All);
#else
                constexpr bool kSkippedPreQ8 = false;
#endif
                // Already quantized inline during Phase 3a when kSkippedPreQ8 is true (skip pass + grid.sync()!).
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
                    const unsigned g_warp = static_cast<unsigned>(detail::readCtaIdFresh()) * 8u + (threadIdx.x >> 5);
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
                    grid.sync();
                }
            }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                          Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                          Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if (fusedQ20Ok(sh.loop_meta[7]))
                {
                    if (threadIdx.x == 0u)
                    {
                        sh.loop_meta[0] = detail::readCtaIdFresh() * 16;
                        sh.loop_meta[1] = static_cast<int>(gridDim.x) * 16;
                        sh.loop_meta[2] = reinterpret_cast<const std::int32_t *>(
                            static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[14])[0];
                    }
                    __syncthreads();
#pragma unroll 1
                    while (sh.loop_meta[0] < inv.hidden)
                    {
                        {
                            auto *sbp = static_cast<unsigned char *>(inv.scratch);
                            const auto *ctrs = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]);
                            const bool has_lm_f =
                                (inv.runtime_layer
                                     ? (inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask != nullptr)
                                     : (inv.direct_local_mask != nullptr)) ||
                                (sh.loop_meta[2] == 0);
                            grouped_verifier::verifierColOwnedQ20DownSlice16(
                                &sh.loop_meta[0],
                                &sh.loop_meta[2], &sh.loop_meta[7], inv.top_k, inv.routed_intermediate,
                                reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13]),
                                reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11]),
                                reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12]),
                                ctrs + 8,
                                [&](std::int32_t eid) __attribute__((always_inline)) -> const DeviceNativeQuantisedMatrixDesc & {
                                    const auto *rl = inv.runtime_layer;
                                    return rl ? rl->banks[rl->active_bank & 1u].experts[eid].down
                                              : inv.direct_down_descs[eid];
                                },
                                has_lm_f,
                                (inv.num_experts <= 512 && inv.top_k <= 16),
                                reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[15]),
                                reinterpret_cast<const float *>(sbp + inv.scratch_off[16]),
                                reinterpret_cast<const std::int16_t *>(sbp + inv.scratch_off[0]),
                                sh.proj);
                        }
                        {
                            const unsigned tf_ep = grouped_verifier::verifierReadTidFresh();
                            const unsigned hw_id = tf_ep >> 4;
                            const unsigned c16 = tf_ep & 15u;
                            const unsigned col = static_cast<unsigned>(sh.loop_meta[0]) + c16;
                            const int r = static_cast<int>(hw_id);
                            if (r < sh.loop_meta[7] && col < static_cast<unsigned>(inv.hidden))
                            {
                                float sum = 0.0f;
                                const float *rw_r = inv.routing_weights_out + static_cast<std::size_t>(r) * inv.top_k;
                                for (int sl = 0; sl < inv.top_k; ++sl)
                                    sum = __fadd_rn(sum, __fmul_rn(rw_r[sl], sh.proj.q20_fold.partials[r][sl][c16]));
                                const std::size_t oidx = static_cast<std::size_t>(r) * static_cast<unsigned>(inv.hidden) + col;
                                if (inv.routed_out != nullptr)
                                    inv.routed_out[oidx] = sum;
                                if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
                                {
                                    const auto *sf = reinterpret_cast<const float *>(
                                        static_cast<const unsigned char *>(inv.scratch) + inv.scratch_off[9]);
                                    sum = __fadd_rn(sum, __fmul_rn(sf[r], inv.shared_output[oidx]));
                                }
                                inv.combined_out[oidx] = sum;
                            }
                        }
                        if (sh.loop_meta[0] + sh.loop_meta[1] >= inv.hidden)
                            break;
                        __syncthreads();
                        if (threadIdx.x == 0u)
                            sh.loop_meta[0] += sh.loop_meta[1];
                        __syncthreads();
                    }
                    return; // FUSED_Q20_FOLD_EXIT
                }
            }
#endif
            constexpr bool kAllowNonQ8SharedDown =
                (Shard != PrefillHCFFNCodebookShard::ShardQ45a) &&
                (Shard != PrefillHCFFNCodebookShard::ShardQ45b) &&
                (Shard != PrefillHCFFNCodebookShard::ShardIQa) &&
                (Shard != PrefillHCFFNCodebookShard::ShardIQb) &&
                (Shard != PrefillHCFFNCodebookShard::ShardIQc);
            constexpr bool kAlwaysPreQ8Down = !kAllowNonQ8SharedDown;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            // Column-Owned 16-col Fused Routed Down + SMEM RouteFold + Combine (CB in {0, 4, 6, 7, 19}):
            // Eliminates route_partials DRAM traffic (-3.28 MB/L) AND grid.sync() #9 across all 8 shards!
            constexpr bool kShardCan128 =
                (Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                 Shard == PrefillHCFFNCodebookShard::ShardHomA2 ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ3X ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ4All);
            if (kShardCanColDownFold && (selectColDownFoldCb(detail::readLmFresh(sh.loop_meta, 7)) >= 0))
            {
                if (roofline_detail::readTidFresh() == 0u)
                {
                    const int col_dn_cb = selectColDownFoldCb(sh.loop_meta[7]);
                    sh.loop_meta[6] = col_dn_cb;
                    auto *sbp_i = static_cast<unsigned char *>(inv.scratch);
                    const auto *rt_exp = inv.runtime_layer
                        ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                    const bool has_sh_i = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
                    auto &ctx = *reinterpret_cast<roofline_detail::GvColDownFoldCtx *>(gv_phase3_args);
                    ctx.down_desc_base = rt_exp
                        ? reinterpret_cast<const unsigned char *>(&rt_exp[0].down)
                        : reinterpret_cast<const unsigned char *>(inv.direct_down_descs);
                    ctx.down_desc_stride = rt_exp
                        ? static_cast<std::uint32_t>(sizeof(*rt_exp))
                        : static_cast<std::uint32_t>(sizeof(DeviceNativeQuantisedMatrixDesc));
                    ctx.ctrs = reinterpret_cast<const std::int32_t *>(sbp_i + inv.scratch_off[14]);
                    ctx.active_experts = reinterpret_cast<const std::int32_t *>(sbp_i + inv.scratch_off[13]);
                    ctx.expert_counts = reinterpret_cast<const std::uint32_t *>(sbp_i + inv.scratch_off[11]);
                    ctx.expert_offsets = reinterpret_cast<const std::uint32_t *>(sbp_i + inv.scratch_off[12]);
                    ctx.rt_q8_c = reinterpret_cast<const int8_t *>(sbp_i + inv.scratch_off[15]);
                    ctx.rt_q8_s = reinterpret_cast<const float *>(sbp_i + inv.scratch_off[16]);
                    ctx.rt_q8_asum = (col_dn_cb == 7)
                        ? reinterpret_cast<const std::int16_t *>(sbp_i + inv.scratch_off[0]) : nullptr;
                    ctx.routing_weights = inv.routing_weights_out;
                    ctx.shared_output = has_sh_i ? inv.shared_output : nullptr;
                    ctx.sh_gate = has_sh_i ? reinterpret_cast<const float *>(sbp_i + inv.scratch_off[9]) : nullptr;
                    ctx.routed_out = inv.routed_out;
                    ctx.combined_out = inv.combined_out;
                    ctx.hidden = inv.hidden;
                    ctx.live_rows = sh.loop_meta[7];
                    ctx.top_k = inv.top_k;
                    *reinterpret_cast<volatile unsigned *>(reinterpret_cast<unsigned char *>(&sh.proj) + 21520u) =
                        static_cast<unsigned>(blockIdx.x) << 4;
                }
                __syncthreads();
                auto *col_base_sm = reinterpret_cast<volatile unsigned *>(
                    reinterpret_cast<unsigned char *>(&sh.proj) + 21520u);
#pragma unroll 1
                while (*col_base_sm < static_cast<unsigned>(inv.hidden))
                {
                    {
                        const unsigned tf0 = roofline_detail::readTidFresh();
                        const unsigned hw0 = tf0 >> 4;
                        const unsigned c0 = tf0 & 15u;
                        if (static_cast<int>(hw0) < detail::readLmFresh(sh.loop_meta, 7))
                        {
                            const int tk0 = inv.top_k;
#pragma unroll 1
                            for (int sl = 0; sl < tk0; ++sl)
                                sh.proj.q20_fold.partials[hw0][sl][c0] = 0.0f;
                        }
                        if (tf0 == 0u)
                            sh.proj.q20_fold.next_ae = 16u;
                    }
                    __syncthreads();
                    const int col_dn_cb = detail::readLmFresh(sh.loop_meta, 6);
                    if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                                  Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                    {
                        if (col_dn_cb == 7) roofline_detail::gvColOwnedDownSlice16Body<7>(&sh.proj);
                        else roofline_detail::gvColOwnedDownSlice16Body<19>(&sh.proj);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                    {
                        roofline_detail::gvColOwnedDownSlice16Body<19>(&sh.proj);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                                       Shard == PrefillHCFFNCodebookShard::ShardIQb)
                    {
                        if (col_dn_cb == 6) roofline_detail::gvColOwnedDownSlice16Body<6>(&sh.proj);
                        else roofline_detail::gvColOwnedDownSlice16Body<4>(&sh.proj);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                                       Shard == PrefillHCFFNCodebookShard::ShardIQd)
                    {
                        roofline_detail::gvColOwnedDownSlice16Body<4>(&sh.proj);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                    {
                        if (col_dn_cb == 0) roofline_detail::gvColOwnedDownSlice16Body<0>(&sh.proj);
                        else roofline_detail::gvColOwnedDownSlice16Body<6>(&sh.proj);
                    }
                    __syncthreads();
                    {
                        const auto *ctx = reinterpret_cast<const roofline_detail::GvColDownFoldCtx *>(gv_phase3_args);
                        const unsigned tf2 = roofline_detail::readTidFresh();
                        const unsigned hw_id = tf2 >> 4;
                        const unsigned c16 = tf2 & 15u;
                        const unsigned hidden = static_cast<unsigned>(ctx->hidden);
                        const unsigned col = (*col_base_sm) + c16;
                        if (static_cast<int>(hw_id) < ctx->live_rows && col < hidden)
                        {
                            const int top_k = ctx->top_k;
                            float sum = 0.0f;
                            const float *rw_r = ctx->routing_weights + static_cast<std::size_t>(hw_id) * static_cast<unsigned>(top_k);
#pragma unroll 1
                            for (int sl = 0; sl < top_k; ++sl)
                                sum = __fadd_rn(sum, __fmul_rn(rw_r[sl], sh.proj.q20_fold.partials[hw_id][sl][c16]));
                            const std::size_t oidx = static_cast<std::size_t>(hw_id) * hidden + col;
                            if (ctx->routed_out != nullptr)
                                ctx->routed_out[oidx] = sum;
                            if (ctx->shared_output != nullptr && ctx->sh_gate != nullptr)
                                sum = __fadd_rn(sum, __fmul_rn(ctx->sh_gate[hw_id], ctx->shared_output[oidx]));
                            ctx->combined_out[oidx] = sum;
                        }
                    }
                    __syncthreads();
                    if (roofline_detail::readTidFresh() == 0u)
                        *col_base_sm = (*col_base_sm) + (static_cast<unsigned>(gridDim.x) << 4);
                    __syncthreads();
                }
                return; // FUSED_COL_DOWN_FOLD_EXIT
            }
            else
            {
#else
            constexpr bool kShardCan128 = false;
            {
#endif
            if (roofline_detail::readTidFresh() == 0u)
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
                const int tot_dn = sh_tasks + ctrs[0] * rt_dn_tiles;
                sh.loop_meta[0] = rt_dn_tiles;
                sh.loop_meta[1] = sh_tasks;
                sh.loop_meta[2] = tot_dn;
                sh.loop_meta[3] = (tot_dn > 0) ? atomicAdd(&ctrs[2], 1) : 0;
            }
            __syncthreads();
#pragma unroll 1
            while (detail::readLmFresh(sh.loop_meta, 3) < detail::readLmFresh(sh.loop_meta, 2))
            {
                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                const int task = detail::readLmFresh(sh.loop_meta, 3);
                const bool is_sh = kAllowNonQ8SharedDown && (task < detail::readLmFresh(sh.loop_meta, 1));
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
                                const auto *rt_exp = inv.runtime_layer
                                    ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                                const int rt_dn_tiles = sh.loop_meta[0];
                                const int rt_task = kAllowNonQ8SharedDown ? (sh.loop_meta[3] - sh.loop_meta[1]) : sh.loop_meta[3];
                                const int ae = rt_task / rt_dn_tiles;
                                const int col_tile = rt_task - ae * rt_dn_tiles;
                                const std::int32_t eid = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                                const int r_cnt = static_cast<int>(reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                                const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                                const DeviceNativeQuantisedMatrixDesc *w_dn = rt_exp ? &rt_exp[eid].down : &inv.direct_down_descs[eid];
                                const std::uint32_t cb = w_dn->codebook_id;
                                int kind = 0;
                                if (r_cnt <= 4)
                                {
                                    if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                                    {
                                        if (cb == 8u) kind = 8;
                                    }
                                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
                                    {
                                        if (cb == 26u) kind = 26;
                                    }
                                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X ||
                                                       Shard == PrefillHCFFNCodebookShard::ShardQ4All)
                                    {
                                        if (cb == 5u && grouped_verifier::verifierUsesPrimaryMetadataForm<5>(*w_dn)) kind = 5;
                                    }
                                }
                                if (kind != 0)
                                {
                                    auto &a = *reinterpret_cast<roofline_detail::GvDown128Args *>(gv_phase3_args);
                                    a.w = w_dn;
                                    a.packed_rows = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                                    a.rt_q8_c = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[15]);
                                    a.rt_q8_s = reinterpret_cast<const float *>(sbp + inv.scratch_off[16]);
                                    a.dst_out = inv.route_partials;
                                    a.col_base128 = static_cast<unsigned>(col_tile) << 7;
                                    a.row_base = start;
                                    a.r_cnt = r_cnt;
                                    a.dst_stride_n = inv.hidden;
                                    a.top_k = inv.top_k;
                                    sh.loop_meta[6] = kind;
                                    sh.loop_meta[5] = 1;
                                }
                            }
                            __syncthreads();
                            const int kind = detail::readLmFresh(sh.loop_meta, 6);
                            if (kind != 0)
                            {
                                const auto *a_ptr = reinterpret_cast<const roofline_detail::GvDown128Args *>(gv_phase3_args);
                                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                                {
                                    roofline_detail::gvDirectDownCoalesced128PreQ8<8, false>(a_ptr, &sh.proj);
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
                                {
                                    roofline_detail::gvDirectDownCoalesced128PreQ8<26, true>(a_ptr, &sh.proj);
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X ||
                                                   Shard == PrefillHCFFNCodebookShard::ShardQ4All)
                                {
                                    roofline_detail::gvDirectDownCoalesced128PreQ8<5, true>(a_ptr, &sh.proj);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                if (detail::readLmFresh(sh.loop_meta, 5) == 0)
                {
                    const int cur_task = detail::readLmFresh(sh.loop_meta, 3);
                    const bool is_sh_cur = kAllowNonQ8SharedDown && (cur_task < detail::readLmFresh(sh.loop_meta, 1));
                    bool run_256 = true;
                    const int lr_b = detail::readLmFresh(sh.loop_meta, 7);
                    unsigned col_b = 0u;
                    int r_cnt = lr_b;
                    const DeviceNativeQuantisedMatrixDesc *d_ptr = &inv.shared_down.weights;
                    const std::int32_t *pk_v = nullptr;
                    const void *act_p0 = nullptr;
                    const void *act_p1 = nullptr;
                    unsigned row_base = 0u;
                    int inter_dim = inv.shared_intermediate;
                    float *out_v = inv.shared_output;
                    if constexpr (kAllowNonQ8SharedDown)
                    {
                        if (is_sh_cur)
                        {
                            col_b = static_cast<unsigned>(cur_task * 256);
                            const float *sh_g = reinterpret_cast<const float *>(sbp + inv.scratch_off[0]);
                            act_p0 = sh_g;
                            act_p1 = sh_g + static_cast<std::size_t>(lr_b) * static_cast<unsigned>(inv.shared_intermediate);
                        }
                    }
                    if (!is_sh_cur)
                    {
                        const int rt_dn_tiles = detail::readLmFresh(sh.loop_meta, 0);
                        const int rt_task = kAllowNonQ8SharedDown ? (cur_task - detail::readLmFresh(sh.loop_meta, 1)) : cur_task;
                        const int ae = rt_task / rt_dn_tiles;
                        const int col_tile = rt_task - ae * rt_dn_tiles;
                        const bool use_128_rt = kShardCan128 && ((inv.hidden & 127) == 0);
                        run_256 = (!use_128_rt) || ((col_tile & 1) == 0);
                        if (run_256)
                        {
                            const auto *rt_exp = inv.runtime_layer
                                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                            const int32_t eid = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                            r_cnt = static_cast<int>(reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                            const std::uint32_t start = reinterpret_cast<std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                            d_ptr = rt_exp ? &rt_exp[eid].down : &inv.direct_down_descs[eid];
                            pk_v = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                            act_p0 = sbp + inv.scratch_off[15];
                            act_p1 = sbp + inv.scratch_off[16];
                            row_base = start;
                            inter_dim = inv.routed_intermediate;
                            out_v = inv.route_partials;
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
                            (Shard != PrefillHCFFNCodebookShard::ShardIQa) &&
                            (Shard != PrefillHCFFNCodebookShard::ShardIQb) &&
                            (Shard != PrefillHCFFNCodebookShard::ShardIQd) &&
                            (Shard != PrefillHCFFNCodebookShard::ShardHomA1) &&
                            (Shard != PrefillHCFFNCodebookShard::ShardQ4All);
                        constexpr bool kDownPartBps =
                            (Shard == PrefillHCFFNCodebookShard::ShardIQ3S);
                        const unsigned down_bps_arg = is_sh_cur
                            ? static_cast<unsigned>(inv.shared_down.blocks_per_partition)
                            : 1u;
                        detail::dispatchVerifierDirectDownFromF32<Shard, kDownFallbackMma, kDownPartBps, kAlwaysPreQ8Down>(
                            *d_ptr, col_b, r_cnt, is_sh_cur ? nullptr : pk_v,
                            act_p0, act_p1, kAlwaysPreQ8Down || (!is_sh_cur), row_base, inter_dim, sh.proj,
                            out_v, inv.hidden, !is_sh_cur, inv.top_k, down_bps_arg);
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
            } // end if (!ran_warp_down)
        }
        else
        {
            // Unified 64-col K-parallel Down for GeneralCompat (4x more CTA parallelism & 4x K-parallelism
            // than legacy 256-col bps==1 serial path; exact 0-ULP ascending block/partition order!).
            const bool has_shared_c = (inv.shared_intermediate > 0 && inv.shared_output != nullptr) &&
                !(inv.shared_gate.isFloating() || inv.shared_up.isFloating() || inv.shared_down.isFloating() ||
                  inv.routed_has_floating);
            if (tid == 0u)
            {
                const int n_act = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[0];
                const int d64 = (inv.hidden + 63) / 64;
                const int sh_tasks = has_shared_c ? d64 : 0;
                sh.loop_meta[0] = d64;
                sh.loop_meta[1] = sh_tasks;
                sh.loop_meta[2] = sh_tasks + n_act * d64;
            }
            __syncthreads();
#pragma unroll 1
            for (int task = detail::readCtaIdFresh(); task < sh.loop_meta[2]; task += static_cast<int>(gridDim.x))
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
                bool skip_q_dn = false;
                if (is_sh)
                {
                    col_b = static_cast<unsigned>(task * 64);
                    kb_v = static_cast<unsigned>(inv.shared_down.k_partitions);
                    ac_v = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[17]);
                    as_v = reinterpret_cast<const float *>(
                        sb + inv.scratch_off[17] + ((static_cast<unsigned>(live_rows) * static_cast<unsigned>(inv.shared_intermediate) + 63u) & ~63u));
                }
                else
                {
                    const auto *rt_exp = inv.runtime_layer
                        ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                    const int d64 = sh.loop_meta[0];
                    const int rt_task = task - sh.loop_meta[1];
                    const int ae = rt_task / d64;
                    col_b = static_cast<unsigned>((rt_task - ae * d64) * 64);
                    const int32_t eid = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13])[ae];
                    if (inv.routed_has_floating &&
                        deviceMoEWeightFormatIsFloating(rt_exp ? rt_exp[eid].weight_format : inv.direct_floating_format))
                    {
                        skip_q_dn = true;
                    }
                    else
                    {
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
                }
                if (skip_q_dn)
                    continue;
                const unsigned blocks_v = static_cast<unsigned>(d_ptr->blocks_per_row);
                const unsigned bps_v = (blocks_v + kb_v - 1u) / kb_v;
                float dummy_lo = 0.0f, dummy_hi = 0.0f;
                detail::dispatchVerifierReduceTile<Shard, true>(
                    *d_ptr, col_b, r_cnt, kb_v, bps_v, pk_v, false,
                    ac_v, as_v, stride_k, stride_b, sh.proj,
                    dummy_lo, dummy_hi, out_v, inv.hidden, !is_sh, inv.top_k);
            }

            if (inv.routed_has_floating)
            {
                const int n_act = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[14])[0];
                const auto *rt_exp = inv.runtime_layer
                    ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                const auto *rt_sw_f32 = reinterpret_cast<const float *>(sb + inv.scratch_off[17]);
                const int Fr = inv.routed_intermediate;
                for (int ae = 0; ae < n_act; ++ae)
                {
                    const int32_t eid = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[13])[ae];
                    const DeviceMoEWeightFormat e_fmt = rt_exp ? rt_exp[eid].weight_format : inv.direct_floating_format;
                    if (!deviceMoEWeightFormatIsFloating(e_fmt))
                        continue;
                    const int r_cnt = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sb + inv.scratch_off[11])[eid]);
                    const std::uint32_t start = reinterpret_cast<const std::uint32_t *>(sb + inv.scratch_off[12])[eid];
                    const auto *pk = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[14]) + 8 + start;
                    const auto &fd = rt_exp ? rt_exp[eid].floating_down : inv.direct_floating_down_descs[eid];
                    grouped_verifier::VerifierFloatGemmArgs fa{};
                    fa.x = rt_sw_f32 + static_cast<std::size_t>(start) * Fr;
                    fa.w = fd.data;
                    fa.out0 = inv.route_partials;
                    fa.out1 = nullptr;
                    fa.packed_rows = pk;
                    fa.live_rows = r_cnt;
                    fa.N = inv.hidden;
                    fa.K = Fr;
                    fa.out_ld = inv.hidden;
                    fa.top_k = inv.top_k;
                    fa.cta_id = cta_id;
                    fa.num_ctas = num_ctas;
                    fa.encoding = static_cast<std::uint8_t>(retained_prefill::moeWeightFormatToEncoding(e_fmt));
                    fa.epilogue = static_cast<std::uint8_t>(grouped_verifier::VerifierFloatEpilogue::RoutedDownScatter);
                    fa.gather_input = 0u;
                    grouped_verifier::verifierFloatGemmBody(fa, sh.norm_256);
                    __syncthreads();
                }
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 4: Exact deterministic RouteFold (slot 0..top_k-1) + SharedGateAdd
        // (Scalar 1 thread/elem keeps 80/160 CTAs active at M=8/16 -> faster than float4 20/40 CTAs!)
        // ---------------------------------------------------------------------
        {
            const int lr4 = kCompat ? live_rows : sh.loop_meta[7];
            const unsigned t4 = threadIdx.x;
            const auto *sh_gate_fac = reinterpret_cast<const float *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[9]);
            const int total_elems = lr4 * inv.hidden;
            for (int idx = detail::readCtaIdFresh() * 256 + static_cast<int>(t4); idx < total_elems; idx += static_cast<int>(gridDim.x) * 256)
            {
                const int r = idx / inv.hidden;
                const int col = idx - r * inv.hidden;
                float sum = 0.0f;
                for (int slot = 0; slot < inv.top_k; ++slot)
                {
                    const float w = inv.routing_weights_out[static_cast<std::size_t>(r) * inv.top_k + slot];
                    const float p = inv.route_partials[(static_cast<std::size_t>(r) * inv.top_k + slot) * inv.hidden + col];
                    sum = __fadd_rn(sum, __fmul_rn(w, p));
                }
                if (inv.routed_out != nullptr)
                    inv.routed_out[idx] = sum;
                if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
                    sum = __fadd_rn(sum, __fmul_rn(sh_gate_fac[r], inv.shared_output[idx]));
                inv.combined_out[idx] = sum;
            }
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn
