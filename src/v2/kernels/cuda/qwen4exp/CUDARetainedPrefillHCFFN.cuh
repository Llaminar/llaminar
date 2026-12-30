/**
 * @file CUDARetainedPrefillHCFFN.cuh
 * @brief Persistent cooperative per-layer CUDA Post-Attention HC+Router+Shared+Routed MoE Prefill megakernel.
 *
 * Mirrors ROCmRetainedPrefillHCFFN.h for full backend symmetry on sm_86+:
 * collapses the entire participant-local post-attention FFN prefill region
 * (HC attention residual write, BranchRMSNorm, injection, HC Down /4-SiLU + Two-Term Q8,
 * HC Up, fused ResidualRead + FFN RMSNorm + SingleQ8 + SharedGateDot, Router + Top-K Softmax
 * + compact active-expert directory, token scatter + Shared Expert FFN, dynamic-claimed
 * Routed MoE Gate/Up [supporting mixed gate_cb != up_cb such as UD-IQ1_S L18] + SwiGLU-Q8 +
 * Routed Down, and deterministic RouteFold + SharedGateAdd) into ONE resident cooperative
 * sm_86 Tensor-Core (`mma.sync.m16n8k32` + `cp.async`) megakernel launch!
 *
 * Covers all 14 Unsloth QFN mixes + all 19 homogeneous codebooks across 13 specialized
 * zero-spill shards plus a guarded `GeneralCompat` all-19-codebook shard.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.h"
#include "kernels/cuda/qwen4exp/CUDAMappedOverlayDeviceHelpers.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCUp.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillMoeKernels.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillLargeQuantMoe.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillRouter.cuh"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_prefill_hc_ffn
{
    using retained_prefill::PrefillImmaShared;
    using retained_prefill::PrefillTwoTermImmaShared;

    namespace detail
    {
        union PrefillHCFFNShared
        {
            float norm_256[256];
            struct
            {
                float red[256];
                float row[2560];
            } norm_work;
            PrefillImmaShared imma;
            PrefillTwoTermImmaShared two_term;
            retained_prefill::PrefillMoeShared moe;
            struct
            {
                float top_val[16];
                int32_t top_idx[16];
                float warp_max[8];
                int32_t warp_idx[8];
                float w_top_val[8][16];
                int32_t w_top_idx[8][16];
            } router;
        };
        static_assert(sizeof(PrefillHCFFNShared) <= 25600u);

        /** @brief Narrow Shared-Expert BM=16 dispatcher (only codebooks admitted for shared_gate/up/down!). */
        template <PrefillHCFFNCodebookShard Shard, int NT, retained_prefill::PrefillEpilogueKind kEp>
        __device__ __forceinline__ void invokeSharedBM16(PrefillImmaShared &sh, uint8_t cb)
        {
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                          Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                          Shard == PrefillHCFFNCodebookShard::ShardQ3X)
            {
                retained_prefill::persistentImmaRegBM16Body<19, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if (cb == 4u)      retained_prefill::persistentImmaRegBM16Body<4,  NT, kEp>(sh);
                else if (cb == 8u) retained_prefill::persistentImmaRegBM16Body<8,  NT, kEp>(sh);
                else               retained_prefill::persistentImmaRegBM16Body<19, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
            {
                if (cb == 5u)      retained_prefill::persistentImmaRegBM16Body<5,  NT, kEp>(sh);
                else if (cb == 7u) retained_prefill::persistentImmaRegBM16Body<7,  NT, kEp>(sh);
                else if (cb == 8u) retained_prefill::persistentImmaRegBM16Body<8,  NT, kEp>(sh);
                else               retained_prefill::persistentImmaRegBM16Body<19, NT, kEp>(sh);
            }
            else
            {
                if (cb == 8u) retained_prefill::persistentImmaRegBM16Body<8,  NT, kEp>(sh);
                else          retained_prefill::persistentImmaRegBM16Body<19, NT, kEp>(sh);
            }
        }

        /** @brief Narrow Routed Gate+Up BM=16 dispatcher (only exact routed gate/up codebooks per shard!). */
        template <PrefillHCFFNCodebookShard Shard, int NT, retained_prefill::PrefillEpilogueKind kEp>
        __device__ __forceinline__ void invokeRoutedGateUpBM16(PrefillImmaShared &sh, uint8_t cb)
        {
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
            {
                retained_prefill::persistentImmaRegBM16Body<5, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
            {
                if (cb == 7u) retained_prefill::persistentImmaRegBM16Body<7,  NT, kEp>(sh);
                else          retained_prefill::persistentImmaRegBM16Body<19, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
            {
                retained_prefill::persistentImmaRegBM16Body<12, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
            {
                retained_prefill::persistentImmaRegBM16Body<24, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
            {
                retained_prefill::persistentImmaRegBM16Body<13, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
            {
                if (cb == 8u)      retained_prefill::persistentImmaRegBM16Body<8, NT, kEp>(sh);
                else if (cb == 5u) retained_prefill::persistentImmaRegBM16Body<5, NT, kEp>(sh);
                else               retained_prefill::persistentImmaRegBM16Body<7, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                // Coded IQ2_S, IQ3_XXS, and IQ4_NL run zero-copy BM=64 fast paths; only non-coded IQ2_S falls here.
                retained_prefill::persistentImmaRegBM16Body<13, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
            {
                if (cb == 15u)      retained_prefill::persistentImmaRegBM16Body<15, NT, kEp>(sh);
                else if (cb == 14u) retained_prefill::persistentImmaRegBM16Body<14, NT, kEp>(sh);
                else                retained_prefill::persistentImmaRegBM16Body<13, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
            {
                if (cb == 0u)      retained_prefill::persistentImmaRegBM16Body<0, NT, kEp>(sh);
                else if (cb == 5u) retained_prefill::persistentImmaRegBM16Body<5, NT, kEp>(sh);
                else               retained_prefill::persistentImmaRegBM16Body<6, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
            {
                if (cb == 24u)      retained_prefill::persistentImmaRegBM16Body<24, NT, kEp>(sh);
                else if (cb == 25u) retained_prefill::persistentImmaRegBM16Body<25, NT, kEp>(sh);
                else                retained_prefill::persistentImmaRegBM16Body<26, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB1)
            {
                if (cb == 9u)       retained_prefill::persistentImmaRegBM16Body<9,  NT, kEp>(sh);
                else if (cb == 11u) retained_prefill::persistentImmaRegBM16Body<11, NT, kEp>(sh);
                else                retained_prefill::persistentImmaRegBM16Body<12, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB2)
            {
                if (cb == 13u)      retained_prefill::persistentImmaRegBM16Body<13, NT, kEp>(sh);
                else if (cb == 14u) retained_prefill::persistentImmaRegBM16Body<14, NT, kEp>(sh);
                else                retained_prefill::persistentImmaRegBM16Body<15, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ1)
            {
                if (cb == 10u)      retained_prefill::persistentImmaRegBM16Body<10, NT, kEp>(sh);
                else if (cb == 16u) retained_prefill::persistentImmaRegBM16Body<16, NT, kEp>(sh);
                else                retained_prefill::persistentImmaRegBM16Body<17, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X)
            {
                if (cb == 11u)      retained_prefill::persistentImmaRegBM16Body<11, NT, kEp>(sh);
                else                retained_prefill::persistentImmaRegBM16Body<24, NT, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
            {
                if (cb == 12u)      retained_prefill::persistentImmaRegBM16Body<12, NT, kEp>(sh);
                else if (cb == 11u) retained_prefill::persistentImmaRegBM16Body<11, NT, kEp>(sh);
                else                retained_prefill::persistentImmaRegBM16Body<24, NT, kEp>(sh);
            }
        }

        /** @brief Narrow Routed Down dispatcher (BM=32/64 Q2_0 & LargeQuant fast paths + BM=16 exact codebooks). */
        template <PrefillHCFFNCodebookShard Shard, int NT, retained_prefill::PrefillEpilogueKind kEp, int SubMode = 0>
        __device__ __forceinline__ void invokeRoutedDownBM16(PrefillHCFFNShared &sh_all, uint8_t cb, bool bm32_dn)
        {
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                          Shard == PrefillHCFFNCodebookShard::ShardQ45b)
            {
                if (cb == 7u) retained_prefill::persistentRoutedDownLargeQuant<7,  kEp>(sh_all.moe);
                else          retained_prefill::persistentRoutedDownLargeQuant<19, kEp>(sh_all.moe);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQb)
            {
                if (cb == 6u) retained_prefill::persistentRoutedDownLargeQuant<6, kEp>(sh_all.moe);
                else          retained_prefill::persistentRoutedDownLargeQuant<4, kEp>(sh_all.moe);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQ2)
            {
                if (cb == 26u)
                {
                    constexpr bool kUseW32Q20 =
                        (Shard == PrefillHCFFNCodebookShard::ShardIQc) ||
                        ((Shard == PrefillHCFFNCodebookShard::ShardIQ2) && (SubMode == 0));
                    if (sh_all.moe.args.M > 32 || sh_all.moe.args.w_blocks_per_row > 20u)
                        retained_prefill::persistentRoutedDownQ20FastBM64<kEp>(sh_all.moe, true);
                    else if (!kUseW32Q20 && sh_all.moe.args.M <= 4)
                        retained_prefill::persistentRoutedDownQ20Dp4a<kEp, 4>(sh_all.moe, true);
                    else if (sh_all.moe.args.M <= 16)
                        retained_prefill::persistentRoutedDownQ20Grouped<kEp, false>(sh_all.moe, true);
                    else
                        retained_prefill::persistentRoutedDownQ20Grouped<kEp, true>(sh_all.moe, true);
                }
                else
                {
                    retained_prefill::persistentRoutedDownLargeQuant<4, kEp>(sh_all.moe);
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
            {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
                constexpr bool kQ6DnUnroll = false;
#else
                constexpr bool kQ6DnUnroll = true;
#endif
                if (cb == 8u) retained_prefill::persistentRoutedDownLargeQuant<8,  kEp, kQ6DnUnroll>(sh_all.moe);
                else          retained_prefill::persistentRoutedDownLargeQuant<19, kEp, kQ6DnUnroll>(sh_all.moe);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if constexpr (SubMode == 0)
                {
                    retained_prefill::persistentRoutedDownLargeQuant<4, kEp>(sh_all.moe);
                }
                else
                {
                    if (cb == 6u) retained_prefill::persistentRoutedDownLargeQuant<6, kEp>(sh_all.moe);
                    else          retained_prefill::persistentRoutedDownQ20FastBM64<kEp>(sh_all.moe, true);
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
            {
                if (cb == 0u)      retained_prefill::persistentImmaRegBM16Body<0, NT, kEp>(sh_all.imma);
                else if (cb == 5u) retained_prefill::persistentImmaRegBM16Body<5, NT, kEp>(sh_all.imma);
                else               retained_prefill::persistentImmaRegBM16Body<6, NT, kEp>(sh_all.imma);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
            {
                if (cb == 24u)      retained_prefill::persistentImmaRegBM16Body<24, NT, kEp>(sh_all.imma);
                else if (cb == 25u) retained_prefill::persistentImmaRegBM16Body<25, NT, kEp>(sh_all.imma);
                else                retained_prefill::persistentRoutedDownQ20FastBM64<kEp>(sh_all.moe, true);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB1)
            {
                if (cb == 9u)       retained_prefill::persistentImmaRegBM16Body<9,  NT, kEp>(sh_all.imma);
                else if (cb == 11u) retained_prefill::persistentImmaRegBM16Body<11, NT, kEp>(sh_all.imma);
                else                retained_prefill::persistentImmaRegBM16Body<12, NT, kEp>(sh_all.imma);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB2)
            {
                if (cb == 13u)      retained_prefill::persistentImmaRegBM16Body<13, NT, kEp>(sh_all.imma);
                else if (cb == 14u) retained_prefill::persistentImmaRegBM16Body<14, NT, kEp>(sh_all.imma);
                else                retained_prefill::persistentImmaRegBM16Body<15, NT, kEp>(sh_all.imma);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ1)
            {
                if (cb == 10u)      retained_prefill::persistentImmaRegBM16Body<10, NT, kEp>(sh_all.imma);
                else if (cb == 16u) retained_prefill::persistentImmaRegBM16Body<16, NT, kEp>(sh_all.imma);
                else                retained_prefill::persistentImmaRegBM16Body<17, NT, kEp>(sh_all.imma);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X)
            {
                retained_prefill::persistentRoutedDownLargeQuant<5, kEp>(sh_all.moe);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
            {
                if (cb == 11u)      retained_prefill::persistentRoutedDownLargeQuant<11, kEp, false>(sh_all.moe);
                else if (cb == 24u) retained_prefill::persistentRoutedDownLargeQuant<24, kEp, false>(sh_all.moe);
                else                retained_prefill::persistentRoutedDownLargeQuant<5,  kEp, false>(sh_all.moe);
            }
        }

        /** @brief Shared-Expert Fused Gate+Up+SwiGLU-Q8 dispatcher (same-codebook guaranteed by shard selector). */
        template <PrefillHCFFNCodebookShard Shard, int SubMode = 0>
        __device__ __forceinline__ void dispatchSharedFusedGateUpSwiGLUQ8(
            PrefillHCFFNShared &sh_all,
            const int8_t *__restrict__ A_codes,
            const float *__restrict__ A_scales,
            const int16_t *__restrict__ A_sums,
            const DeviceNativeQuantisedMatrixDesc &w_gate,
            const DeviceNativeQuantisedMatrixDesc &w_up,
            int M,
            int tile_start,
            int tile_stride,
            int8_t *__restrict__ sw_codes,
            float *__restrict__ sw_scales,
            int16_t *__restrict__ sw_sums)
        {
            if (M <= 0 || w_gate.n <= 0)
                return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            constexpr bool kAllowSharedQ6Fast =
                (Shard == PrefillHCFFNCodebookShard::ShardIQa) ||
                (Shard == PrefillHCFFNCodebookShard::ShardIQb) ||
                (Shard == PrefillHCFFNCodebookShard::ShardIQd && SubMode == 1) ||
                (Shard == PrefillHCFFNCodebookShard::ShardQ6);
#else
            constexpr bool kAllowSharedQ6Fast =
                (Shard == PrefillHCFFNCodebookShard::ShardIQa) ||
                (Shard == PrefillHCFFNCodebookShard::ShardIQb) ||
                (Shard == PrefillHCFFNCodebookShard::ShardIQd && SubMode == 1) ||
                (Shard == PrefillHCFFNCodebookShard::ShardQ6) ||
                (Shard == PrefillHCFFNCodebookShard::ShardIQ3S && SubMode == 0);
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            // Hopper SASS is ~3-5% larger than Ampere; keep specialized shards within
            // the 624 KB L1I budget by routing M>=256 shared Q8_0 through the exact BM=32 IMMA path.
            constexpr bool kAllowSharedQ8BM64 = false;
#else
            constexpr bool kAllowSharedQ8BM64 =
                (Shard != PrefillHCFFNCodebookShard::ShardQ6) &&
                (Shard != PrefillHCFFNCodebookShard::ShardIQ3S) &&
                !(Shard == PrefillHCFFNCodebookShard::ShardIQ2 && SubMode == 1);
#endif
            const bool use_q6_fast = kAllowSharedQ6Fast && (M >= 32) &&
                (w_gate.codebook_id == 8u) && (w_up.codebook_id == 8u) && ((w_gate.n & 31) == 0);
            const bool use_q8_bm64 = kAllowSharedQ8BM64 && (M >= 256) &&
                (w_gate.codebook_id == 19u) && (w_up.codebook_id == 19u);
            if (retained_prefill::localTid() == 0)
            {
                auto &args = (use_q6_fast || use_q8_bm64) ? sh_all.moe.args : sh_all.imma.args;
                args.A_codes = A_codes;
                args.A_scales = A_scales;
                args.A_sub_sums = A_sums;
                args.setWeight(w_gate);
                args.setWeight2(w_up);
                args.M = M;
                args.tile_start = tile_start;
                args.tile_stride = tile_stride;
                args.tile_end = 0x3fffffff;
                args.ep_q8_codes = sw_codes;
                args.ep_ptr0 = sw_scales;
                args.ep_q8_sums = sw_sums;
                args.ep_idx = nullptr;
            }
            __syncthreads();
            if constexpr (kAllowSharedQ8BM64)
            {
                if (use_q8_bm64)
                {
                    retained_prefill::persistentSharedGateUpSwiGLUQ8BM64<
                        Shard == PrefillHCFFNCodebookShard::ShardIQc || Shard == PrefillHCFFNCodebookShard::ShardIQ2>(sh_all.moe);
                    return;
                }
            }
            if (M >= 32 && w_gate.codebook_id == 19u && w_up.codebook_id == 19u)
            {
                retained_prefill::persistentSharedGateUpSwiGLUQ8BM32<
                    Shard == PrefillHCFFNCodebookShard::ShardIQc || Shard == PrefillHCFFNCodebookShard::ShardIQ2>(sh_all.imma);
            }
            else if constexpr (kAllowSharedQ6Fast)
            {
                if (use_q6_fast)
                {
                    if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                        retained_prefill::persistentRoutedGateUpLargeQuantV3<8, false>(sh_all.moe, false);
                    else
                        retained_prefill::persistentRoutedGateUpLargeQuantBN64<8, false>(sh_all.moe, false);
                    return;
                }
                invokeSharedBM16<Shard, 2, retained_prefill::PrefillEpilogueKind::FusedGateUpSwiGLUQ8>(
                    sh_all.imma, sh_all.imma.args.w_codebook_id);
            }
            else
            {
                invokeSharedBM16<Shard, 2, retained_prefill::PrefillEpilogueKind::FusedGateUpSwiGLUQ8>(
                    sh_all.imma, sh_all.imma.args.w_codebook_id);
            }
        }

        /** @brief Shared Down dispatcher (BM=64 double-buffered Q8_0 / Q6_K fast paths + BM=16 exact codebooks). */
        template <PrefillHCFFNCodebookShard Shard, class Epilogue>
        __device__ __forceinline__ void dispatchSharedDownGemm(
            PrefillHCFFNShared &sh_all,
            const int8_t *__restrict__ A_codes,
            const float *__restrict__ A_scales,
            const int16_t *__restrict__ A_sums,
            const DeviceNativeQuantisedMatrixDesc &w,
            int M,
            int tile_start,
            int tile_stride,
            const Epilogue &epilogue)
        {
            if constexpr (Epilogue::kKind == retained_prefill::PrefillEpilogueKind::DirectStore)
            {
                if (M >= 32 && w.codebook_id == 19u && epilogue.ld == w.n)
                {
                    retained_prefill::persistentHCDownImmaGemm<19, true>(
                        sh_all.imma, A_codes, A_scales, w, M, epilogue.dst, nullptr, 0, tile_start, tile_stride,
                        nullptr, reinterpret_cast<uint8_t *>(&sh_all.imma));
                    return;
                }
            }
            if (retained_prefill::localTid() == 0)
            {
                sh_all.imma.args.A_codes = A_codes;
                sh_all.imma.args.A_scales = A_scales;
                sh_all.imma.args.A_sub_sums = A_sums;
                sh_all.imma.args.setWeight(w);
                sh_all.imma.args.M = M;
                sh_all.imma.args.tile_start = tile_start;
                sh_all.imma.args.tile_stride = tile_stride;
                sh_all.imma.args.tile_end = 0x3fffffff;
                epilogue.fillArgs(sh_all.imma.args);
            }
            __syncthreads();
            invokeSharedBM16<Shard, 1, Epilogue::kKind>(sh_all.imma, sh_all.imma.args.w_codebook_id);
        }

        /** @brief Epilogue storing routed expert Down output directly into route_partials[row, slot, col]. */
        struct RoutedDownScatterEpilogue
        {
            static constexpr retained_prefill::PrefillEpilogueKind kKind =
                retained_prefill::PrefillEpilogueKind::RoutedDownScatter;
            float *__restrict__ route_partials;
            const std::int32_t *__restrict__ packed_row_slot;
            int top_k;
            int hidden;
            const float *__restrict__ routing_weights = nullptr;
            __device__ __forceinline__ void fillArgs(retained_prefill::PrefillImmaArgs &a) const
            {
                a.ep_ptr0 = route_partials;
                a.ep_ptr1 = const_cast<float *>(routing_weights);
                a.ep_idx = packed_row_slot;
                a.ep_i0 = top_k;
                a.ep_i1 = hidden;
            }
        };

        /** @brief Fused SwiGLU(gate, up) + SingleQ8 over [rows, width]. */
        __device__ __forceinline__ void phaseSwiGLUQ8(
            const float *__restrict__ gate_buf,
            const float *__restrict__ up_buf,
            int8_t *__restrict__ q8_codes,
            float *__restrict__ q8_scales,
            int16_t *__restrict__ q8_sums,
            int rows,
            int width,
            int cta_id,
            int num_ctas)
        {
            const int blocks = rows * (width / 32);
            const int total_warps = num_ctas * 8;
            const int g_warp = cta_id * 8 + (retained_prefill::localTid() >> 5);
            const unsigned lane = (static_cast<unsigned>(retained_prefill::localTid()) & 31u);
            for (int blk = g_warp; blk < blocks; blk += total_warps)
            {
                const std::size_t off = static_cast<std::size_t>(blk) * 32u + lane;
                const float gv = gate_buf[off];
                const float uv = up_buf[off];
                const float y = (gv / (1.0f + expf(-gv))) * uv;
                retained_prefill::quantizeWarp32BlockQ8(
                    y, q8_codes + static_cast<std::size_t>(blk) * 32u,
                    q8_scales + blk, q8_sums + static_cast<std::size_t>(blk) * 4u, lane);
            }
        }
    } // namespace detail

    /**
     * @brief Resident cooperative sm_86 Post-Attention HC+Router+Shared+Routed MoE Prefill megakernel.
     *
     * 1 single resident launch per layer across all 48 layers; supports all 14 Unsloth mixes +
     * mixed gate!=up layers + arbitrary positive TP/EP topologies with 0B register spills!
     */
    template <PrefillHCFFNCodebookShard Shard, int IQ2SubMode = 0>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ >= 1200)
    __global__ __launch_bounds__(256, 1)
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    __global__ __launch_bounds__(256, 2)
#else
    __global__ __launch_bounds__(256, Shard == PrefillHCFFNCodebookShard::GeneralCompat ? 1 : 2)
#endif
    void cudaRetainedPrefillHCFFNKernel(const __grid_constant__ PrefillHCFFNInvocation inv)
    {
        constexpr bool kCompat = (Shard == PrefillHCFFNCodebookShard::GeneralCompat);
        const int live_rows_init = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows_init <= 0)
            return;

        __shared__ detail::PrefillHCFFNShared sh;
        __shared__ unsigned char *s_scratch_base;
        __shared__ unsigned char *s_rp_base;
        __shared__ volatile int s_ctx[4];
        __shared__ volatile int s_work_st;
        if (retained_prefill::localTid() == 0)
        {
            s_scratch_base = static_cast<unsigned char *>(inv.scratch);
            s_rp_base = inv.overlay_routed_in_partials
                ? reinterpret_cast<unsigned char *>(inv.route_partials)
                : static_cast<unsigned char *>(inv.scratch);
            s_ctx[0] = live_rows_init;
            s_ctx[1] = static_cast<int>(blockIdx.x);
            s_ctx[2] = static_cast<int>(gridDim.x);
            s_ctx[3] = 1;
        }
        __syncthreads();
        const volatile int &live_rows = s_ctx[0];
        const volatile int &cta_id    = s_ctx[1];
        const volatile int &num_ctas  = s_ctx[2];
        auto grid_sync = []() __attribute__((always_inline)) { cooperative_groups::this_grid().sync(); };

        // Read base from SMEM so ptxas cannot global-CSE sptr(15) across grid.sync() barriers into a spill!
        auto sptr = [&](int idx) -> unsigned char * {
            return ((idx >= 17 && idx <= 21) ? s_rp_base : s_scratch_base) + inv.scratch_off[idx];
        };

        // Zero expert_counts & counters before Phase 1 sync
        {
            const int tid0 = retained_prefill::localTid();
            auto *expert_counts = reinterpret_cast<std::uint32_t *>(sptr(12));
            auto *counters      = reinterpret_cast<std::uint32_t *>(sptr(15));
#pragma unroll 1
            for (int e = cta_id * 256 + tid0; e < inv.num_experts; e += num_ctas * 256)
                expert_counts[e] = 0u;
            if (cta_id == 0 && tid0 < 8)
                counters[tid0] = 0u;
        }

        // Phase 1 + 2a: Optional HC attention write + HC FFN BranchRMSNorm + SingleQ8 + Injection + HC Down
        const bool use_fused_hc_up =
            !kCompat &&
            (inv.hc_up.quantised.codebook_id == 19u ||
             (Shard == PrefillHCFFNCodebookShard::ShardIQd && IQ2SubMode == 0 && inv.hc_up.quantised.codebook_id == 4u) ||
             (Shard == PrefillHCFFNCodebookShard::ShardIQ3S && IQ2SubMode == 0 && inv.hc_up.quantised.codebook_id == 8u)) &&
            (inv.ffn_norm_gain == nullptr) && ((inv.hidden & 31) == 0);
        if (!inv.skip_hc_prefix)
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sptr(0));
            auto *norm_scales = reinterpret_cast<float *>(sptr(1));
            auto *norm_sums   = kCompat ? reinterpret_cast<int16_t *>(sptr(2)) : nullptr;
            auto *inj_parts   = (inv.low_rank >= 64) ? reinterpret_cast<float *>(sptr(3)) : nullptr;
            retained_prefill::phasePrefillHCWriteNormQ8(
                sh.norm_work.red, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.hc_norm_gain,
                use_fused_hc_up ? nullptr : inv.hc_normalized_out,
                norm_codes, norm_scales, norm_sums, inv.hc_injection, inv.hc_injection_out, cta_id, num_ctas,
                sh.norm_work.row, inj_parts,
                use_fused_hc_up ? reinterpret_cast<float *>(sptr(2)) : nullptr);
            grid_sync();
            retained_prefill::phasePrefillHCFoldInjection(
                inv.hc_injection, inj_parts, inv.hc_injection_out, live_rows, cta_id, num_ctas);

            int hc_dn_sk = 1;
            if constexpr (kCompat)
            {
                if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised && inv.hc_injection_out != nullptr)
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, norm_codes, norm_scales, norm_sums, inv.hc_injection.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.hc_injection_out, 4});
                if (retained_prefill::isFloatingWeightEncoding(inv.hc_down.encoding))
                    (void)retained_prefill::runPrefillFloatGemm(
                        sh.moe.raw, inv.hc_normalized_out, inv.hc_down.floating_weights, inv.hc_down.encoding,
                        inv.hc_raw_down_out, nullptr, nullptr, nullptr,
                        live_rows, inv.low_rank, 4 * inv.hidden, inv.low_rank, 0, 1, cta_id, num_ctas);
                else
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, norm_codes, norm_scales, norm_sums, inv.hc_down.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.hc_raw_down_out, inv.low_rank});
            }
            else
            {
                if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised && inv.hc_injection_out != nullptr)
                {
                    if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd && IQ2SubMode == 0)
                    {
                        if (inv.hc_injection.quantised.codebook_id == 4u)
                            retained_prefill::persistentHCInjectionQuant<4u>(
                                norm_codes, norm_scales, inv.hc_injection.quantised, live_rows,
                                inv.hc_injection_out, cta_id, num_ctas);
                        else if (inv.hc_injection.quantised.codebook_id == 19u)
                            retained_prefill::persistentHCInjectionQuant<19u>(
                                norm_codes, norm_scales, inv.hc_injection.quantised, live_rows,
                                inv.hc_injection_out, cta_id, num_ctas);
                        else
                            __trap();
                    }
                    else if (inv.hc_injection.quantised.codebook_id == 19u)
                    {
                        retained_prefill::persistentHCInjectionQuant<19u>(
                            norm_codes, norm_scales, inv.hc_injection.quantised, live_rows,
                            inv.hc_injection_out, cta_id, num_ctas);
                    }
                    else
                    {
                        __trap();
                    }
                }
                static_assert(sizeof(sh.two_term) >= 20480u, "BK=64 HCDown requires >= 20 KB overlaid SMEM");
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd && IQ2SubMode == 0)
                {
                    if (inv.hc_down.quantised.codebook_id == 4u)
                        hc_dn_sk = retained_prefill::persistentHCDownImmaBM16Exact<4>(
                            sh.imma, norm_codes, norm_scales, inv.hc_down.quantised, live_rows,
                            inv.hc_raw_down_out, cta_id, num_ctas);
                    else
                        hc_dn_sk = retained_prefill::persistentHCDownImmaGemm<19, true>(
                            sh.imma, norm_codes, norm_scales, inv.hc_down.quantised, live_rows,
                            inv.hc_raw_down_out, inv.hc_read_logits_out, inv.hidden * 4, cta_id, num_ctas,
                            nullptr, reinterpret_cast<uint8_t *>(&sh.two_term));
                }
                else
                {
                    hc_dn_sk = retained_prefill::persistentHCDownImmaGemm<19, true>(
                        sh.imma, norm_codes, norm_scales, inv.hc_down.quantised, live_rows,
                        inv.hc_raw_down_out, inv.hc_read_logits_out, inv.hidden * 4, cta_id, num_ctas,
                        nullptr, reinterpret_cast<uint8_t *>(&sh.two_term));
                }
            }
            if (retained_prefill::localTid() == 0) sh.moe.loop_state[7] = hc_dn_sk;
            __syncthreads();
            grid_sync();
        }

        // Shards whose admitted Gate/Up/Shared/Router/Down paths either are strictly symmetric or compute
        // `r0_f`/`r1_f` in registers directly from `af[0..3]` (Wave-6 `V3`, `warp32 DP4A`, `Down V2` on
        // `ShardQ45a`/`ShardQ45b`/`ShardQ6`) never read `ffn_sums`/`scat_sums`/`sw_sums` -> skip completely!
        constexpr bool kShardNeedsFfnSums =
            kCompat ||
            (Shard == PrefillHCFFNCodebookShard::ShardIQ1) ||
            (Shard == PrefillHCFFNCodebookShard::ShardHomA1);
        constexpr bool kShardNeedsSwSums =
            kCompat ||
            (Shard == PrefillHCFFNCodebookShard::ShardIQ1) ||
            (Shard == PrefillHCFFNCodebookShard::ShardHomA1);
        constexpr std::uint64_t kAsymSumCbMask =
            (std::uint64_t{1} << 5) | (std::uint64_t{1} << 7) | (std::uint64_t{1} << 10) |
            (std::uint64_t{1} << 11) | (std::uint64_t{1} << 17);
        auto inv_needs_ffn_sums = [&]() __attribute__((always_inline)) -> bool {
            if constexpr (!kShardNeedsFfnSums) return false;
            if constexpr (kCompat) return true;
            std::uint64_t m = inv.routed_gate_up_codebook_mask;
            if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
                m |= (std::uint64_t{1} << inv.shared_gate.quantised.codebook_id) |
                     (std::uint64_t{1} << inv.shared_up.quantised.codebook_id);
            return (m & kAsymSumCbMask) != 0u;
        };
        auto inv_needs_sw_sums = [&]() __attribute__((always_inline)) -> bool {
            if constexpr (!kShardNeedsSwSums) return false;
            if constexpr (kCompat) return true;
            std::uint64_t m = inv.routed_down_codebook_mask;
            if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
                m |= (std::uint64_t{1} << inv.shared_down.quantised.codebook_id);
            return (m & kAsymSumCbMask) != 0u;
        };

        // Phase 2b + 3a + 3b + 4a: Fused Split-K fold + /4-SiLU + Two-Term Q8 -> Fused HC Up + ResidualRead + Q8 -> SharedGateDot + Router
        {
            // Keep sptr(7..11) scoped tightly per sub-phase so ptxas never carries 10 pointer registers across
            // persistentFusedHCUpReadQ8 (preserves 0B spills across all shards under -rdc=true).
            if (!inv.skip_hc_prefix)
            {
                const int hc_dn_sk = static_cast<volatile int *>(sh.moe.loop_state)[7];
                if (kCompat && retained_prefill::isFloatingWeightEncoding(inv.hc_up.encoding))
                {
                    float *act_down = inv.hc_activated_down_out ? inv.hc_activated_down_out : inv.hc_raw_down_out;
                    retained_prefill::phasePrefillHCDownSiluFloatOnly(
                        live_rows, inv.low_rank, inv.hc_raw_down_out, act_down, nullptr, 1, cta_id, num_ctas);
                }
                else
                {
                    retained_prefill::phasePrefillHCDownSiluTwoTerm(
                        live_rows, inv.low_rank, inv.hc_raw_down_out, inv.hc_activated_down_out,
                        reinterpret_cast<int8_t *>(sptr(3)), reinterpret_cast<float *>(sptr(4)),
                        reinterpret_cast<int8_t *>(sptr(5)), reinterpret_cast<float *>(sptr(6)),
                        cta_id, num_ctas,
                        (!kCompat && hc_dn_sk > 1) ? inv.hc_read_logits_out : nullptr, hc_dn_sk);
                }
                grid_sync();
            }

            if (!inv.skip_hc_prefix && use_fused_hc_up)
            {
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd && IQ2SubMode == 0)
                {
                    if (inv.hc_up.quantised.codebook_id == 4u)
                        retained_prefill::persistentFusedHCUpReadQ8<4u>(
                            sh.two_term,
                            reinterpret_cast<int8_t *>(sptr(3)), reinterpret_cast<float *>(sptr(4)),
                            reinterpret_cast<int8_t *>(sptr(5)), reinterpret_cast<float *>(sptr(6)),
                            inv.hc_up.quantised, live_rows, inv.hidden,
                            inv.trunk_out, inv.hc_norm_gain, reinterpret_cast<const float *>(sptr(2)),
                            inv.hc_mixed_out,
                            reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                            inv_needs_ffn_sums() ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                            cta_id, num_ctas);
                    else
                        retained_prefill::persistentFusedHCUpReadQ8<19u>(
                            sh.two_term,
                            reinterpret_cast<int8_t *>(sptr(3)), reinterpret_cast<float *>(sptr(4)),
                            reinterpret_cast<int8_t *>(sptr(5)), reinterpret_cast<float *>(sptr(6)),
                            inv.hc_up.quantised, live_rows, inv.hidden,
                            inv.trunk_out, inv.hc_norm_gain, reinterpret_cast<const float *>(sptr(2)),
                            inv.hc_mixed_out,
                            reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                            inv_needs_ffn_sums() ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                            cta_id, num_ctas);
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S && IQ2SubMode == 0)
                {
                    retained_prefill::persistentFusedHCUpReadQ8<8u>(
                        sh.two_term,
                        reinterpret_cast<int8_t *>(sptr(3)), reinterpret_cast<float *>(sptr(4)),
                        reinterpret_cast<int8_t *>(sptr(5)), reinterpret_cast<float *>(sptr(6)),
                        inv.hc_up.quantised, live_rows, inv.hidden,
                        inv.trunk_out, inv.hc_norm_gain, reinterpret_cast<const float *>(sptr(2)),
                        inv.hc_mixed_out,
                        reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                        inv_needs_ffn_sums() ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                        cta_id, num_ctas);
                }
                else
                {
                    retained_prefill::persistentFusedHCUpReadQ8<19u>(
                        sh.two_term,
                        reinterpret_cast<int8_t *>(sptr(3)), reinterpret_cast<float *>(sptr(4)),
                        reinterpret_cast<int8_t *>(sptr(5)), reinterpret_cast<float *>(sptr(6)),
                        inv.hc_up.quantised, live_rows, inv.hidden,
                        inv.trunk_out, inv.hc_norm_gain, reinterpret_cast<const float *>(sptr(2)),
                        inv.hc_mixed_out,
                        reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                        inv_needs_ffn_sums() ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                        cta_id, num_ctas);
                }
                grid_sync();
                if (inv.shared_gate_inp != nullptr)
                {
                    // Overlap SharedGateDotOnly on idle trailing CTAs behind FP16/BF16/FP32 Router (128 active CTAs @ M=512)!
                    const bool overlap_sg = !kCompat &&
                        (inv.router_weights.encoding == WeightEncoding::FP16 ||
                         inv.router_weights.encoding == WeightEncoding::BF16 ||
                         inv.router_weights.encoding == WeightEncoding::FP32) &&
                        live_rows >= 256 && live_rows <= 512 && inv.num_experts >= 32 && inv.num_experts <= 512 &&
                        ((inv.hidden & 31) == 0) && num_ctas >= 160 &&
                        ((reinterpret_cast<std::uintptr_t>(inv.hc_mixed_out) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(inv.router_weights.floating_weights) & 15u) == 0u);
                    if (overlap_sg)
                    {
                        if (cta_id >= 128)
                            retained_prefill::phasePrefillSharedGateDotOnly(
                                live_rows, inv.hidden, inv.hc_mixed_out, inv.shared_gate_inp,
                                reinterpret_cast<float *>(sptr(10)), cta_id - 128, num_ctas - 128);
                    }
                    else
                    {
                        retained_prefill::phasePrefillSharedGateDotOnly(
                            live_rows, inv.hidden, inv.hc_mixed_out, inv.shared_gate_inp,
                            reinterpret_cast<float *>(sptr(10)), cta_id, num_ctas);
                    }
                }
            }
            else
            {
                if (!inv.skip_hc_prefix)
                {
                    auto *down_p_codes = reinterpret_cast<int8_t *>(sptr(3));
                    auto *down_p_sc    = reinterpret_cast<float *>(sptr(4));
                    auto *down_r_codes = reinterpret_cast<int8_t *>(sptr(5));
                    auto *down_r_sc    = reinterpret_cast<float *>(sptr(6));
                    if constexpr (kCompat)
                    {
                        if (retained_prefill::isFloatingWeightEncoding(inv.hc_up.encoding))
                        {
                            const float *act_down = inv.hc_activated_down_out ? inv.hc_activated_down_out : inv.hc_raw_down_out;
                            (void)retained_prefill::runPrefillFloatGemm(
                                sh.moe.raw, act_down, inv.hc_up.floating_weights, inv.hc_up.encoding,
                                inv.hc_read_logits_out, nullptr, nullptr, nullptr,
                                live_rows, 4 * inv.hidden, inv.low_rank, 4 * inv.hidden, 0, 1, cta_id, num_ctas);
                        }
                        else
                        {
                            retained_prefill::dispatchTwoTermImmaGemmAll19(
                                sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                                inv.hc_up.quantised, live_rows, inv.hc_read_logits_out, cta_id, num_ctas);
                        }
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd && IQ2SubMode == 0)
                    {
                        if (inv.hc_up.quantised.codebook_id == 4u)
                            retained_prefill::persistentTwoTermImmaGemm<4>(
                                sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                                inv.hc_up.quantised, live_rows, inv.hc_read_logits_out, cta_id, num_ctas);
                        else
                            retained_prefill::persistentTwoTermImmaGemm<19>(
                                sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                                inv.hc_up.quantised, live_rows, inv.hc_read_logits_out, cta_id, num_ctas);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S && IQ2SubMode == 0)
                    {
                        retained_prefill::persistentTwoTermImmaGemm<8>(
                            sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                            inv.hc_up.quantised, live_rows, inv.hc_read_logits_out, cta_id, num_ctas);
                    }
                    else
                    {
                        retained_prefill::persistentTwoTermImmaGemm<19>(
                            sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                            inv.hc_up.quantised, live_rows, inv.hc_read_logits_out, cta_id, num_ctas);
                    }
                    grid_sync();
                }
                retained_prefill::phasePrefillHCReadNormQ8(
                    sh.norm_work.red, live_rows, inv.hidden, inv.hc_normalized_out, inv.hc_read_logits_out, inv.hc_mixed_out,
                    inv.ffn_norm_gain != nullptr, inv.ffn_norm_gain, inv.ffn_eps, inv.ffn_norm_subtract_one, inv.ffn_normalized_out,
                    reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                    inv_needs_ffn_sums() ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                    inv.shared_gate_inp, reinterpret_cast<float *>(sptr(10)), cta_id, num_ctas,
                    sh.norm_work.row, inv.skip_hc_prefix);
                grid_sync();
            }

            auto *ffn_codes     = reinterpret_cast<int8_t *>(sptr(7));
            auto *ffn_scales    = reinterpret_cast<float *>(sptr(8));
            auto *ffn_sums      = inv_needs_ffn_sums() ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr;
            auto *router_logits = reinterpret_cast<float *>(sptr(11));
            const float *ffn_in = (inv.ffn_norm_gain != nullptr) ? inv.ffn_normalized_out : inv.hc_mixed_out;

            int r_sk_out = 1;
            if (inv.router_weights.encoding == WeightEncoding::NativeQuantised)
            {
                if constexpr (kCompat)
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, ffn_codes, ffn_scales, ffn_sums, inv.router_weights.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{router_logits, inv.num_experts});
                else if (inv.router_weights.quantised.codebook_id == 19u)
                    retained_prefill::persistentImmaGemmTileLoop<19>(
                        sh.imma, ffn_codes, ffn_scales, nullptr, inv.router_weights.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{router_logits, inv.num_experts});
                else
                    __trap();
            }
            else if (!kCompat &&
                     (inv.router_weights.encoding == WeightEncoding::FP16 ||
                      inv.router_weights.encoding == WeightEncoding::BF16) &&
                     live_rows >= 16 && inv.num_experts >= 32 && ((inv.hidden & 31) == 0) &&
                     ((reinterpret_cast<std::uintptr_t>(ffn_in) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(inv.router_weights.floating_weights) & 15u) == 0u))
            {
                const int r_max_sk = (inv.top_k * inv.hidden) / max(1, inv.num_experts);
                const int r_sk = retained_prefill::persistentF32x16TC(
                    sh.moe.raw, ffn_in, static_cast<const uint16_t *>(inv.router_weights.floating_weights),
                    router_logits, inv.route_partials, r_max_sk,
                    live_rows, inv.num_experts, inv.hidden, cta_id, num_ctas,
                    inv.router_weights.encoding == WeightEncoding::BF16);
                if (r_sk > 1)
                {
                    if (inv.num_experts <= 512 && inv.top_k <= 16)
                    {
                        r_sk_out = r_sk;
                    }
                    else
                    {
                        grid_sync();
                        retained_prefill::foldHCDownSplitK(
                            inv.route_partials, router_logits, live_rows, inv.num_experts, r_sk, cta_id, num_ctas);
                    }
                }
            }
            else if (!kCompat &&
                     inv.router_weights.encoding == WeightEncoding::FP32 &&
                     live_rows >= 16 && inv.num_experts >= 32 && ((inv.hidden & 31) == 0) &&
                     ((reinterpret_cast<std::uintptr_t>(ffn_in) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(inv.router_weights.floating_weights) & 15u) == 0u))
            {
                const int r_max_sk = (inv.top_k * inv.hidden) / max(1, inv.num_experts);
                const int r_sk = retained_prefill::persistentF32xF32Router64x64TC(
                    sh.moe.raw, ffn_in, static_cast<const float *>(inv.router_weights.floating_weights),
                    router_logits, inv.route_partials, r_max_sk,
                    live_rows, inv.num_experts, inv.hidden, cta_id, num_ctas);
                if (r_sk > 1)
                {
                    if (inv.num_experts <= 512 && inv.top_k <= 16)
                    {
                        r_sk_out = r_sk;
                    }
                    else
                    {
                        grid_sync();
                        retained_prefill::foldHCDownSplitK(
                            inv.route_partials, router_logits, live_rows, inv.num_experts, r_sk, cta_id, num_ctas);
                    }
                }
            }
            else
            {
                retained_prefill::persistentFloatingProjection(
                    ffn_in, inv.router_weights, router_logits, live_rows, cta_id, num_ctas, &sh.imma);
            }
            if (retained_prefill::localTid() == 0)
                s_ctx[3] = r_sk_out;
            __syncthreads();
            grid_sync();
        }

        // Phase 4b (+ overlapped Phase 5b-1 Shared Gate+Up+SwiGLU-Q8 on specialized shards):
        // Exact Softmax + Top-K + local expert histogram (fuses Router Split-K fold with 0 extra grid_sync!).
        // SharedGU only reads sptr(7..9) and writes sptr(22..23), 100% disjoint from TopK/Router/Overlay!
        {
            __shared__ volatile int s_ov[3]; // [0]=topk_ctas, [1]=free_ctas, [2]=ov_sh_gu (0 live regs across TopK!)
            if (retained_prefill::localTid() == 0)
            {
                const int lr = live_rows;
                const int nc = num_ctas;
                const bool has_sh = !kCompat && (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
                const bool fast_tk = (inv.num_experts <= 512 && inv.top_k <= 16);
                const int tk_c = (!kCompat && fast_tk && (lr <= nc)) ? lr : ((lr + 7) >> 3);
                const int fr_c = nc - tk_c;
                const bool sh_uses_bn64 =
                    (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                     Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                     Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                     Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                     Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                     Shard == PrefillHCFFNCodebookShard::ShardQ3X ||
                     Shard == PrefillHCFFNCodebookShard::ShardIQ3S);
                const int sh_t = has_sh
                    ? (((lr >= 256) ? ((lr + 63) >> 6) : ((lr + 31) >> 5)) *
                       (sh_uses_bn64 ? ((inv.shared_intermediate + 63) >> 6)
                                     : ((inv.shared_intermediate + 31) >> 5)))
                    : 0;
                const int ov = (has_sh && fast_tk && (fr_c >= 32) && (sh_t <= fr_c)) ? 1 : 0;
                s_ov[0] = ov ? tk_c : nc;
                s_ov[1] = ov ? fr_c : nc;
                s_ov[2] = ov;
            }
            __syncthreads();

            if (s_ov[2] == 0 || cta_id < s_ov[0])
            {
            const int tid = retained_prefill::localTid();
            const int warp = tid >> 5;
            const unsigned lane = static_cast<unsigned>(tid & 31);
            auto *router_logits  = reinterpret_cast<float *>(sptr(11));
            auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sptr(12));
            const std::uint8_t *local_mask = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                : inv.direct_local_mask;

            if (inv.num_experts <= 512 && inv.top_k <= 16)
            {
                const int n_exp = inv.num_experts;
                const int top_k = inv.top_k;
                const int r_sk  = s_ctx[3];
                const int topk_ncta = s_ov[0];
                const std::size_t split_stride = static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(n_exp);
                if (!kCompat && live_rows <= num_ctas)
                {
                    // 8-warp-per-row 0-ULP CTA TopK + Split-K fold (2 experts/thread -> -14.3 us/L @ M=83 r_sk=8!)
                    auto *s_v    = reinterpret_cast<float *>(sh.moe.raw);
                    auto *s_wmax = reinterpret_cast<float (*)[16]>(sh.moe.raw + 2048u);
                    auto *s_widx = reinterpret_cast<int32_t (*)[16]>(sh.moe.raw + 2240u);
                    for (int row = cta_id; row < live_rows; row += topk_ncta)
                    {
                        const float *logits = (r_sk > 1)
                            ? (inv.route_partials + static_cast<std::size_t>(row) * n_exp)
                            : (router_logits + static_cast<std::size_t>(row) * n_exp);
                        const int e0 = tid;
                        const int e1 = tid + 256;
                        float v0 = (e0 < n_exp) ? logits[e0] : -INFINITY;
                        float v1 = (e1 < n_exp) ? logits[e1] : -INFINITY;
                        if (r_sk > 1)
                        {
                            for (int ks = 1; ks < r_sk; ++ks)
                            {
                                const std::size_t ko = static_cast<std::size_t>(ks) * split_stride;
                                if (e0 < n_exp) v0 += logits[ko + e0];
                                if (e1 < n_exp) v1 += logits[ko + e1];
                            }
                        }
                        float rmax = fmaxf(v0, v1);
#pragma unroll 1
                        for (int m = 16; m > 0; m >>= 1)
                            rmax = fmaxf(rmax, retained_prefill::ptxShflBflyF32(rmax, m));
                        if (lane == 0u) s_wmax[0][warp] = rmax;
                        __syncthreads();
                        float gmax = s_wmax[0][0];
#pragma unroll 1
                        for (int w = 1; w < 8; ++w) gmax = fmaxf(gmax, s_wmax[0][w]);
                        v0 = (e0 < n_exp) ? expf(v0 - gmax) : 0.0f;
                        v1 = (e1 < n_exp) ? expf(v1 - gmax) : 0.0f;
                        s_v[e0] = v0;
                        s_v[e1] = v1;
                        __syncthreads();
                        if (warp == 0)
                        {
                            float rs = 0.0f;
#pragma unroll 1
                            for (int i = 0; i < 16; ++i)
                                rs += s_v[i * 32 + static_cast<int>(lane)];
#pragma unroll 1
                            for (int m = 16; m > 0; m >>= 1)
                                rs += retained_prefill::ptxShflBflyF32(rs, m);
                            if (lane == 0u)
                                s_wmax[0][0] = (rs > 0.0f) ? (1.0f / rs) : 0.0f;
                        }
                        __syncthreads();
                        const float inv_sum = s_wmax[0][0];
                        v0 = (e0 < n_exp) ? (v0 * inv_sum) : -2.0f;
                        v1 = (e1 < n_exp) ? (v1 * inv_sum) : -2.0f;
                        float top_sum = 0.0f;
#pragma unroll 1
                        for (int k = 0; k < top_k; ++k)
                        {
                            float bv = -1.0f;
                            int32_t bi = n_exp;
                            if (v0 > bv || (v0 == bv && e0 < bi)) { bv = v0; bi = e0; }
                            if (v1 > bv || (v1 == bv && e1 < bi)) { bv = v1; bi = e1; }
#pragma unroll 1
                            for (int m = 16; m > 0; m >>= 1)
                            {
                                const float ov = retained_prefill::ptxShflBflyF32(bv, m);
                                const int32_t oi = static_cast<int32_t>(retained_prefill::ptxShflBfly32(static_cast<uint32_t>(bi), m));
                                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                            }
                            if (lane == 0u) { s_wmax[1][warp] = bv; s_widx[1][warp] = bi; }
                            __syncthreads();
                            float gv = s_wmax[1][0];
                            int32_t gi = s_widx[1][0];
#pragma unroll 1
                            for (int w = 1; w < 8; ++w)
                            {
                                const float ov = s_wmax[1][w];
                                const int32_t oi = s_widx[1][w];
                                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
                            }
                            if (tid == 0) { s_wmax[2][k] = gv; s_widx[2][k] = gi; }
                            top_sum += gv;
                            if (gi == e0) v0 = -2.0f;
                            else if (gi == e1) v1 = -2.0f;
                            __syncthreads();
                        }
                        if (tid < top_k)
                        {
                            const int32_t eid = s_widx[2][tid];
                            float w = s_wmax[2][tid];
                            if (inv.norm_topk_prob && top_sum > 0.0f)
                                w /= top_sum;
                            const std::size_t flat_slot = static_cast<std::size_t>(row) * top_k + tid;
                            inv.routing_indices_out[flat_slot] = static_cast<float>(eid);
                            inv.routing_weights_out[flat_slot] = w;
                            const bool is_local = (local_mask == nullptr) || (local_mask[eid] != 0u);
                            if (is_local)
                                atomicAdd(&expert_counts[eid], 1u);
                            if (inv.record_prefill_demand && inv.runtime_layer != nullptr)
                            {
                                atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_histogram[eid]), 1ULL);
                                if (is_local)
                                    atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_local_histogram[eid]), 1ULL);
                            }
                        }
                        __syncthreads();
                    }
                }
                else
                {
                // 1-warp-per-row register TopK spread across active TopK CTAs (0 __syncthreads(), 16 coalesced experts/lane)
                const int wpr   = min(8, max(1, (live_rows + topk_ncta - 1) / topk_ncta));
                if (warp < wpr)
#pragma unroll 1
                for (int row = cta_id * wpr + warp; row < live_rows; row += topk_ncta * wpr)
                {
                    const float *logits = (r_sk > 1)
                        ? (inv.route_partials + static_cast<std::size_t>(row) * n_exp)
                        : (router_logits + static_cast<std::size_t>(row) * n_exp);
                    float v[16];
                    float rmax = -INFINITY;
#pragma unroll
                    for (int i = 0; i < 16; ++i)
                    {
                        const int e = i * 32 + static_cast<int>(lane);
                        float val = -INFINITY;
                        if (e < n_exp)
                        {
                            val = logits[e];
                            if (r_sk > 1)
                            {
                                for (int ks = 1; ks < r_sk; ++ks)
                                    val += logits[static_cast<std::size_t>(ks) * split_stride + e];
                            }
                        }
                        v[i] = val;
                        rmax = fmaxf(rmax, val);
                    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                    for (int m = 16; m > 0; m >>= 1)
                        rmax = fmaxf(rmax, retained_prefill::ptxShflBflyF32(rmax, m));
                    float rsum = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i)
                    {
                        const int e = i * 32 + static_cast<int>(lane);
                        v[i] = (e < n_exp) ? expf(v[i] - rmax) : 0.0f;
                        rsum += v[i];
                    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                    for (int m = 16; m > 0; m >>= 1)
                        rsum += retained_prefill::ptxShflBflyF32(rsum, m);
                    const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i)
                    {
                        const int e = i * 32 + static_cast<int>(lane);
                        v[i] = (e < n_exp) ? (v[i] * inv_sum) : -2.0f;
                    }
                    float top_sum = 0.0f;
#pragma unroll 1
                    for (int k = 0; k < top_k; ++k)
                    {
                        float bv = -1.0f;
                        int32_t bi = n_exp;
#pragma unroll
                        for (int i = 0; i < 16; ++i)
                        {
                            const int e = i * 32 + static_cast<int>(lane);
                            if (v[i] > bv || (v[i] == bv && e < bi))
                            {
                                bv = v[i];
                                bi = e;
                            }
                        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                        for (int m = 16; m > 0; m >>= 1)
                        {
                            const float ov = retained_prefill::ptxShflBflyF32(bv, m);
                            const int32_t oi = static_cast<int32_t>(retained_prefill::ptxShflBfly32(static_cast<uint32_t>(bi), m));
                            if (ov > bv || (ov == bv && oi < bi))
                            {
                                bv = ov;
                                bi = oi;
                            }
                        }
                        if (lane == 0u)
                        {
                            sh.router.w_top_val[warp][k] = bv;
                            sh.router.w_top_idx[warp][k] = bi;
                        }
                        top_sum += bv;
                        if ((bi & 31) == static_cast<int>(lane))
                        {
                            const int idx_i = bi >> 5;
#pragma unroll
                            for (int i = 0; i < 16; ++i)
                                if (i == idx_i) v[i] = -2.0f;
                        }
                    }
                    retained_prefill::ptxWarpSync();
                    if (static_cast<int>(lane) < top_k)
                    {
                        const int32_t eid = sh.router.w_top_idx[warp][lane];
                        float w = sh.router.w_top_val[warp][lane];
                        if (inv.norm_topk_prob && top_sum > 0.0f)
                            w /= top_sum;
                        const std::size_t flat_slot = static_cast<std::size_t>(row) * top_k + lane;
                        inv.routing_indices_out[flat_slot] = static_cast<float>(eid);
                        inv.routing_weights_out[flat_slot] = w;
                        const bool is_local = (local_mask == nullptr) || (local_mask[eid] != 0u);
                        if (is_local)
                            atomicAdd(&expert_counts[eid], 1u);
                        if (inv.record_prefill_demand && inv.runtime_layer != nullptr)
                        {
                            atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_histogram[eid]), 1ULL);
                            if (is_local)
                                atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_local_histogram[eid]), 1ULL);
                        }
                    }
                    retained_prefill::ptxWarpSync();
                }
                }
            }
            else
            for (int row = cta_id; row < live_rows; row += num_ctas)
            {
                float *logits = router_logits + static_cast<std::size_t>(row) * inv.num_experts;
                {
                    float rmax = -INFINITY;
                    for (int e = tid; e < inv.num_experts; e += 256)
                        rmax = fmaxf(rmax, logits[e]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                    for (int m = 16; m > 0; m >>= 1)
                        rmax = fmaxf(rmax, retained_prefill::ptxShflBflyF32(rmax, m));
                    if (lane == 0u) sh.router.warp_max[warp] = rmax;
                    __syncthreads();
                    float max_val = sh.router.warp_max[0];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                    for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                    __syncthreads();

                    float rsum = 0.0f;
                    for (int e = tid; e < inv.num_experts; e += 256)
                    {
                        const float p = expf(logits[e] - max_val);
                        logits[e] = p;
                        rsum += p;
                    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                    for (int m = 16; m > 0; m >>= 1)
                        rsum += retained_prefill::ptxShflBflyF32(rsum, m);
                    if (lane == 0u) sh.router.warp_max[warp] = rsum;
                    __syncthreads();
                    float gs = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                    for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                    const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                    for (int e = tid; e < inv.num_experts; e += 256)
                        logits[e] *= inv_sum;
                    __syncthreads();

                    for (int k = 0; k < inv.top_k; ++k)
                    {
                        float bv = -1.0f;
                        int32_t bi = inv.num_experts;
                        for (int e = tid; e < inv.num_experts; e += 256)
                        {
                            const float v = logits[e];
                            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                        for (int m = 16; m > 0; m >>= 1)
                        {
                            const float ov = retained_prefill::ptxShflBflyF32(bv, m);
                            const int32_t oi = static_cast<int32_t>(retained_prefill::ptxShflBfly32(static_cast<uint32_t>(bi), m));
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) { sh.router.warp_max[warp] = bv; sh.router.warp_idx[warp] = bi; }
                        __syncthreads();
                        if (tid == 0)
                        {
                            float gv = -1.0f; int32_t gi = inv.num_experts;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#endif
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
                }
                if (tid < inv.top_k)
                {
                    const int32_t eid = sh.router.top_idx[tid];
                    float w = sh.router.top_val[tid];
                    if (inv.norm_topk_prob)
                    {
                        float ts = 0.0f;
                        for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                        if (ts > 0.0f) w /= ts;
                    }
                    const std::size_t flat_slot = static_cast<std::size_t>(row) * inv.top_k + tid;
                    inv.routing_indices_out[flat_slot] = static_cast<float>(eid);
                    inv.routing_weights_out[flat_slot] = w;
                    const bool is_local = (local_mask == nullptr) || (local_mask[eid] != 0u);
                    if (is_local)
                        atomicAdd(&expert_counts[eid], 1u);
                    if (inv.record_prefill_demand && inv.runtime_layer != nullptr)
                    {
                        atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_histogram[eid]), 1ULL);
                        if (is_local)
                            atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_local_histogram[eid]), 1ULL);
                    }
                }
                __syncthreads();
            }
            }
            if constexpr (!kCompat)
            {
                if (inv.shared_intermediate > 0 && inv.shared_output != nullptr &&
                    (s_ov[2] == 0 || cta_id >= s_ov[0]))
                {
                    if (s_ov[2] == 0)
                        __syncthreads();
                    const std::size_t max_sw_blocks = max(
                        static_cast<std::size_t>(live_rows) * (inv.shared_intermediate / 32),
                        static_cast<std::size_t>(live_rows) * inv.top_k * (inv.routed_intermediate / 32));
                    auto *swiglu_scales = reinterpret_cast<float *>(sptr(23));
                    detail::dispatchSharedFusedGateUpSwiGLUQ8<Shard, IQ2SubMode>(
                        sh,
                        reinterpret_cast<int8_t *>(sptr(7)),
                        reinterpret_cast<float *>(sptr(8)),
                        inv_needs_ffn_sums() ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                        inv.shared_gate.quantised, inv.shared_up.quantised, live_rows,
                        (s_ov[2] != 0) ? (cta_id - s_ov[0]) : cta_id,
                        s_ov[1],
                        reinterpret_cast<int8_t *>(sptr(22)), swiglu_scales,
                        inv_needs_sw_sums() ? reinterpret_cast<int16_t *>(swiglu_scales + max_sw_blocks) : nullptr);
                }
            }
        }
        // Overlap peer sparse epoch acquire (`produced == consumed`) with Phase 4b Router so
        // Phase 5b SharedDown can write directly into `lane.shared_payload` over P2P!
        if (inv.overlay != nullptr && inv.overlay->peer_route_publish != nullptr)
            mapped_overlay::phasePeerRouteBeginEarly(inv.overlay);
        grid_sync();

        // Phase 4c: Optional runtime route ledger + fused TieredOverlay mapped remote dispatch + CPU ticket publish
        if (inv.overlay != nullptr)
        {
            const std::uint32_t dispatch_st =
                mapped_overlay::phasePostRouterLedgerAndMeta(inv.overlay, live_rows);
            const bool has_remote = (inv.overlay->mapped_dispatch_lane_count > 0u);
            const bool has_ticket = inv.overlay->ticket_publish.valid();
            if (has_remote)
            {
                if (dispatch_st == 2u)
                {
                    mapped_overlay::phaseMappedDispatchHidden(
                        inv.overlay, live_rows, inv.overlay->mapped_dispatch_lane_count);
                }
                else if (dispatch_st == 0u)
                {
                    grid_sync();
                    mapped_overlay::phaseMappedDispatchHidden(inv.overlay, live_rows, 0u);
                }
            }
            if (has_ticket)
            {
                mapped_overlay::phaseMappedTicketPublishPayload(inv.overlay, live_rows);
            }
            if (has_remote || has_ticket)
            {
                grid_sync();
                if (has_remote)
                    mapped_overlay::phaseMappedDispatchRelease(inv.overlay);
                if (has_ticket)
                    mapped_overlay::phaseMappedTicketPublishRelease(inv.overlay);
            }
        }

        // Wave C + LargeQuant shard dispatch geometry (shared identically by Phase 5a-prefix, Phase 6, and Phase 8!)
        constexpr bool kShardUseBN160 =
            (Shard == PrefillHCFFNCodebookShard::ShardIQ2) ||
            (Shard == PrefillHCFFNCodebookShard::ShardIQc);
        constexpr bool kShardHasLargeQuantMoe =
            (Shard == PrefillHCFFNCodebookShard::ShardQ45a) ||
            (Shard == PrefillHCFFNCodebookShard::ShardQ45b) ||
            (Shard == PrefillHCFFNCodebookShard::ShardQ6) ||
            (Shard == PrefillHCFFNCodebookShard::ShardIQa) ||
            (Shard == PrefillHCFFNCodebookShard::ShardIQb) ||
            (Shard == PrefillHCFFNCodebookShard::ShardQ3X) ||
            (Shard == PrefillHCFFNCodebookShard::ShardIQ3S);
        constexpr bool kShardZeroCopyScatter = kShardUseBN160 || kShardHasLargeQuantMoe;
        constexpr bool kShardHasQ20Down =
            (Shard == PrefillHCFFNCodebookShard::ShardIQ2) ||
            (Shard == PrefillHCFFNCodebookShard::ShardIQc) ||
            (Shard == PrefillHCFFNCodebookShard::ShardIQd && IQ2SubMode == 1) ||
            (Shard == PrefillHCFFNCodebookShard::ShardHomA2);
        auto iqd_use_lq_gu = [&]() __attribute__((always_inline)) -> bool {
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if constexpr (IQ2SubMode == 0)
                    return true;
                else
                    return (inv.routed_gate_up_codebook_mask == (std::uint64_t{1} << 12));
            }
            else
            {
                return false;
            }
        };
        auto use_zero_copy_scatter = [&]() __attribute__((always_inline)) -> bool {
            if constexpr (kShardZeroCopyScatter)
                return true;
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                return iqd_use_lq_gu();
            else
                return false;
        };
        auto use_bm64_lq_dn = [&]() __attribute__((always_inline)) -> bool {
            if constexpr (kCompat)
                return false;
            else if constexpr (kShardHasLargeQuantMoe || Shard == PrefillHCFFNCodebookShard::ShardIQd)
                return true;
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQ2)
                return (inv.routed_down_codebook_mask == (std::uint64_t{1} << 4));
            else
                return false;
        };
        constexpr bool kShardUseW32Q20Dn =
            !kCompat && kShardHasQ20Down &&
            (((Shard == PrefillHCFFNCodebookShard::ShardIQ2) && (IQ2SubMode == 0)) ||
             (Shard == PrefillHCFFNCodebookShard::ShardIQc));
        auto use_w32_q20_dn = [&]() __attribute__((always_inline)) -> bool {
            if constexpr (!kShardUseW32Q20Dn)
                return false;
            else
                return (inv.routed_down_codebook_mask == (std::uint64_t{1} << 26)) &&
                       (inv.routed_intermediate > 0) &&
                       (inv.routed_intermediate <= 320) &&
                       ((inv.routed_intermediate & 31) == 0) &&
                       (Shard != PrefillHCFFNCodebookShard::ShardIQc || inv.routed_gate_up_all_coded);
        };

        // Phase 5a-prefix: 256-thread CTA-0 parallel active-expert directory & tile prefix sum (< 2 us vs 93.5 us!)
        if (cta_id == 0)
        {
            const int tid = retained_prefill::localTid();
            const int warp = tid >> 5;
            const int lane = tid & 31;
            auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sptr(12));
            auto *expert_offsets = reinterpret_cast<std::uint32_t *>(sptr(13));
            auto *active_experts = reinterpret_cast<std::int32_t *>(sptr(14));
            auto *counters       = reinterpret_cast<std::uint32_t *>(sptr(15));
            auto *gu_tile_off    = counters + 8u;
            auto *dn_tile_off    = gu_tile_off + (inv.num_experts + 1);
            const std::uint32_t gu_tn = kShardUseBN160
                ? static_cast<std::uint32_t>((inv.routed_intermediate + 159) / 160)
                : (kShardHasLargeQuantMoe
                    ? static_cast<std::uint32_t>((inv.routed_intermediate + 31) / 32)
                    : static_cast<std::uint32_t>((inv.routed_intermediate + 63) / 64));
            const std::uint32_t dn_tn = kCompat
                ? static_cast<std::uint32_t>((inv.hidden + 63) / 64)
                : (kShardHasLargeQuantMoe
                    ? static_cast<std::uint32_t>((inv.hidden + 127) / 128)
                    : static_cast<std::uint32_t>((inv.hidden + 255) / 256));
            const std::uint32_t gu_grp = kCompat ? ((live_rows >= 32) ? 2u : 1u) : 1u;
            const std::uint32_t dn_grp = kCompat
                ? ((live_rows >= 32) ? 4u : 1u)
                : (kShardHasLargeQuantMoe
                    ? ((live_rows >= 32) ? 4u : 1u)
                    : (kShardHasQ20Down
                        ? ((live_rows >= 16) ? (((dn_tn % 5u) == 0u) ? 5u : 2u) : 1u)
                        : ((live_rows >= 32) ? 2u : 1u)));

            auto *warp_tot = reinterpret_cast<std::uint32_t *>(sh.imma.smem_a);
            auto scan_u32 = [&](std::uint32_t val, int ch, std::uint32_t &chunk_total) -> std::uint32_t {
                std::uint32_t inc = val;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int off = 1; off < 32; off <<= 1)
                {
                    const std::uint32_t up = retained_prefill::ptxShflUp32(inc, off);
                    if (lane >= off) inc += up;
                }
                if (lane == 31) warp_tot[ch * 8 + warp] = inc;
                __syncthreads();
                std::uint32_t w_base = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int w = 0; w < 8; ++w)
                    if (w < warp) w_base += warp_tot[ch * 8 + w];
                std::uint32_t tot = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int w = 0; w < 8; ++w) tot += warp_tot[ch * 8 + w];
                chunk_total = tot;
                __syncthreads();
                return w_base + inc - val;
            };

            // Pass 0: Ascending expert_offsets[0..E] for contiguous scatter ranges (preserves expert_counts[e])
            std::uint32_t run_rows = 0u;
            for (int e_base = 0; e_base < inv.num_experts; e_base += 256)
            {
                const int e = e_base + tid;
                const bool valid = (e < inv.num_experts);
                const std::uint32_t cnt = valid ? expert_counts[e] : 0u;
                std::uint32_t t_rows;
                const std::uint32_t p_rows = run_rows + scan_u32(cnt, 0, t_rows);
                if (valid)
                    expert_offsets[e] = p_rows;
                run_rows += t_rows;
            }

            // Pass 1: 4-bucket LPT hot-expert-first ordering (cnt > 32 -> 17..32 -> dp4a+1..16 -> 1..dp4a)
            //         eliminating Phase 6 & Phase 8 tail stragglers + routing small experts to Warp32 DP4A!
            std::uint32_t run_act = 0u, run_gu = 0u, run_dn = 0u;
            const bool use_bm32_dn = !kCompat && kShardHasQ20Down &&
                (inv.routed_down_codebook_mask == (std::uint64_t{1} << 26));
            const bool layer_pure_iq2_gu = !kCompat && kShardUseBN160 && inv.routed_gate_up_all_coded &&
                ((inv.routed_gate_up_codebook_mask == (std::uint64_t{1} << 13)) ||
                 (inv.routed_gate_up_codebook_mask == (std::uint64_t{1} << 14)) ||
                 (inv.routed_gate_up_codebook_mask == (std::uint64_t{1} << 15)));
            constexpr bool kQ20AlwaysBM64 =
                (Shard == PrefillHCFFNCodebookShard::ShardIQd) ||
                (Shard == PrefillHCFFNCodebookShard::ShardHomA2);
            constexpr bool kShardUseW32IQ =
                ((Shard == PrefillHCFFNCodebookShard::ShardIQ2) && (IQ2SubMode == 0)) ||
                (Shard == PrefillHCFFNCodebookShard::ShardIQc);
            constexpr bool kShardUseW32LQ =
                kShardHasLargeQuantMoe || (Shard == PrefillHCFFNCodebookShard::ShardIQd);
            constexpr bool kShardUseW32 = kShardUseW32IQ || kShardUseW32LQ;
            const std::uint32_t w32_dp4a_max =
                (!kCompat && Shard == PrefillHCFFNCodebookShard::ShardIQ2 && IQ2SubMode == 0) ? 4u :
                ((!kCompat && Shard == PrefillHCFFNCodebookShard::ShardIQc &&
                  inv.routed_gate_up_all_coded && ((inv.routed_intermediate & 31) == 0)) ? 4u :
                ((!kCompat && (kShardHasLargeQuantMoe || iqd_use_lq_gu()) &&
                  ((inv.routed_intermediate & 31) == 0)) ? 4u : 0u));
            const std::uint32_t gu_tn64 = static_cast<std::uint32_t>((inv.routed_intermediate + 63) / 64);
            const std::uint32_t dn_tn128 = static_cast<std::uint32_t>((inv.hidden + 127) / 128);
            const std::uint32_t dn_grp_hot = (live_rows >= 32) ? ((dn_tn128 % 5u == 0u) ? 5u : 4u) : 1u;
            const auto *rt_exp_p = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
#pragma unroll 1
            for (int bkt = 0; bkt < 4; ++bkt)
            {
                for (int e_base = 0; e_base < inv.num_experts; e_base += 256)
                {
                    const int e = e_base + tid;
                    const bool valid = (e < inv.num_experts);
                    const std::uint32_t cnt = valid ? expert_counts[e] : 0u;
                    bool is_w32_e = (w32_dp4a_max > 0u) && (cnt > 0u) && (cnt <= w32_dp4a_max);
                    if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
                    {
                        if (is_w32_e && valid)
                        {
                            const auto &gd = rt_exp_p ? rt_exp_p[e].gate : inv.direct_gate_descs[e];
                            const auto &ud = rt_exp_p ? rt_exp_p[e].up   : inv.direct_up_descs[e];
                            is_w32_e = (((reinterpret_cast<std::uintptr_t>(gd.payload) |
                                          reinterpret_cast<std::uintptr_t>(ud.payload)) & 3u) == 0u);
                        }
                    }
                    else if constexpr (kShardUseW32LQ)
                    {
                        if (is_w32_e && valid)
                        {
                            const auto &gd = rt_exp_p ? rt_exp_p[e].gate : inv.direct_gate_descs[e];
                            const auto &ud = rt_exp_p ? rt_exp_p[e].up   : inv.direct_up_descs[e];
                            is_w32_e = (((reinterpret_cast<std::uintptr_t>(gd.payload) |
                                          reinterpret_cast<std::uintptr_t>(ud.payload)) & 15u) == 0u);
                        }
                    }
                    const bool in_b =
                        (bkt == 0) ? (cnt > 32u) :
                        (bkt == 1) ? (cnt > 16u && cnt <= 32u) :
                        (bkt == 2) ? (cnt > 0u && cnt <= 16u && !is_w32_e) :
                                     is_w32_e;
                    const std::uint32_t is_act = in_b ? 1u : 0u;
                    std::uint32_t gu_w = 0u, dn_w = 0u;
                    if (in_b)
                    {
                        bool hot_gu = false;
                        if (bkt == 0 && layer_pure_iq2_gu)
                        {
                            const uint8_t gl = rt_exp_p ? rt_exp_p[e].gate.metadata_layout : inv.direct_gate_descs[e].metadata_layout;
                            const uint8_t ul = rt_exp_p ? rt_exp_p[e].up.metadata_layout   : inv.direct_up_descs[e].metadata_layout;
                            hot_gu = ((gl & ul & 0x80u) != 0u);
                        }
                        if (hot_gu)
                        {
                            gu_w = ((cnt + 63u) / 64u) * gu_tn64;
                        }
                        else if (kShardUseW32 && bkt == 3)
                        {
                            // Handled by zero-barrier warp-autonomous 32-col DP4A loop after CTA bkt 0..2!
                            gu_w = 0u;
                        }
                        else if (kShardHasLargeQuantMoe || iqd_use_lq_gu())
                        {
                            // Unified BM=64 BN=64 V3 (and BN64 BM=32 for M<=32, identical tile count 1*gu_tn64!)
                            gu_w = ((cnt + 63u) / 64u) * gu_tn64;
                        }
                        else
                        {
                            constexpr bool kUseM16Tiles =
                                (Shard == PrefillHCFFNCodebookShard::ShardIQ2) && (IQ2SubMode == 2);
                            const bool compat_e_float = kCompat && inv.routed_has_floating &&
                                deviceMoEWeightFormatIsFloating(
                                    rt_exp_p ? rt_exp_p[e].weight_format : inv.direct_floating_format);
                            const std::uint32_t tm_gu = kCompat
                                ? (compat_e_float ? ((cnt + 31u) / 32u) : ((cnt + 63u) / 64u))
                                : ((kShardUseBN160 && !kUseM16Tiles) ? ((cnt + 31u) / 32u) : ((cnt + 15u) / 16u));
                            gu_w = (tm_gu * gu_tn + gu_grp - 1u) / gu_grp;
                        }
                        if (use_w32_q20_dn() && bkt == 3)
                        {
                            // Handled by zero-CTA-barrier warp-autonomous Q2_0 Down DP4A (Phase 8b) after CTA bkt 0..2!
                            dn_w = 0u;
                        }
                        else if (use_bm64_lq_dn())
                        {
                            const std::uint32_t tm_dn = (cnt + 63u) / 64u;
                            dn_w = (tm_dn * dn_tn128 + dn_grp_hot - 1u) / dn_grp_hot;
                        }
                        else if (use_bm32_dn && (kQ20AlwaysBM64 || bkt == 0 || inv.routed_intermediate > 640))
                        {
                            const std::uint32_t tm_dn = (cnt + 63u) / 64u;
                            dn_w = (tm_dn * dn_tn128 + dn_grp_hot - 1u) / dn_grp_hot;
                        }
                        else
                        {
                            const bool compat_e_float_dn = kCompat && inv.routed_has_floating &&
                                deviceMoEWeightFormatIsFloating(
                                    rt_exp_p ? rt_exp_p[e].weight_format : inv.direct_floating_format);
                            const std::uint32_t tm_dn = kCompat
                                ? (compat_e_float_dn ? ((cnt + 31u) / 32u) : ((cnt + 63u) / 64u))
                                : (use_bm32_dn ? ((cnt + 31u) / 32u) : ((cnt + 15u) / 16u));
                            dn_w = (tm_dn * dn_tn + dn_grp - 1u) / dn_grp;
                        }
                    }
                    std::uint32_t t_act, t_gu, t_dn;
                    const std::uint32_t p_act = run_act + scan_u32(is_act, 1, t_act);
                    const std::uint32_t p_gu  = run_gu  + scan_u32(gu_w,   2, t_gu);
                    const std::uint32_t p_dn  = run_dn  + scan_u32(dn_w,   3, t_dn);
                    if (valid)
                    {
                        if (in_b)
                        {
                            active_experts[p_act] = e;
                            gu_tile_off[p_act] = p_gu;
                            dn_tile_off[p_act] = p_dn;
                        }
                        if (bkt == 3)
                            expert_counts[e] = 0u;
                    }
                    run_act += t_act;
                    run_gu  += t_gu;
                    run_dn  += t_dn;
                }
                if (bkt == 2 && tid == 0)
                    counters[3] = run_act;
            }
            if (tid == 0)
            {
                expert_offsets[inv.num_experts] = run_rows;
                gu_tile_off[run_act] = run_gu;
                dn_tile_off[run_act] = run_dn;
                counters[0] = run_act;
                counters[1] = 0u;
                counters[2] = 0u;
                counters[4] = 0u;
                counters[5] = 0u;
            }
        }
        if constexpr (!kCompat)
        {
            // Phase 5b-2: Overlap Shared Expert Down on idle CTAs (1..num_ctas-1) directly behind CTA-0 Prefix!
            if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
            {
                const bool ov_sh_dn = (num_ctas >= 2);
                if (!ov_sh_dn || cta_id >= 1)
                {
                    if (!ov_sh_dn)
                        __syncthreads();
                    float *const shared_dst =
                        (inv.overlay != nullptr &&
                         inv.overlay->direct_peer_shared_down != 0u &&
                         inv.overlay->peer_route_publish != nullptr &&
                         inv.overlay->epoch_slot != nullptr &&
                         *inv.overlay->epoch_slot != 0u &&
                         inv.overlay->peer_route_publish->lane.shared_payload != nullptr)
                            ? inv.overlay->peer_route_publish->lane.shared_payload
                            : inv.shared_output;
                    const std::size_t max_sw_blocks = max(
                        static_cast<std::size_t>(live_rows) * (inv.shared_intermediate / 32),
                        static_cast<std::size_t>(live_rows) * inv.top_k * (inv.routed_intermediate / 32));
                    auto *swiglu_scales = reinterpret_cast<float *>(sptr(23));
                    detail::dispatchSharedDownGemm<Shard>(
                        sh,
                        reinterpret_cast<int8_t *>(sptr(22)), swiglu_scales,
                        reinterpret_cast<int16_t *>(swiglu_scales + max_sw_blocks),
                        inv.shared_down.quantised, live_rows,
                        ov_sh_dn ? (cta_id - 1) : cta_id,
                        ov_sh_dn ? (num_ctas - 1) : num_ctas,
                        retained_prefill::DirectStoreEpilogue{shared_dst, inv.hidden});
                }
            }
        }
        grid_sync();

        // Phase 5a-scatter: Zero-copy packed_src for kShardZeroCopyScatter (skips 14.7–18.0 MB/L scatter copy!)
        {
            const int tid = retained_prefill::localTid();
            auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sptr(12));
            auto *expert_offsets = reinterpret_cast<std::uint32_t *>(sptr(13));
            auto *packed_src     = reinterpret_cast<std::int32_t *>(sptr(16));
            const std::uint8_t *local_mask = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                : inv.direct_local_mask;
            const int total_pairs = live_rows * inv.top_k;
            if (!kCompat && use_zero_copy_scatter())
            {
                const int total_threads = num_ctas * 256;
                for (int p = cta_id * 256 + tid; p < total_pairs; p += total_threads)
                {
                    const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[p]);
                    if (local_mask == nullptr || local_mask[eid] != 0u)
                    {
                        const int row = p / inv.top_k;
                        const int slot = p - row * inv.top_k;
                        const std::uint32_t pos = expert_offsets[eid] + atomicAdd(&expert_counts[eid], 1u);
                        packed_src[pos] = (row << 8) | slot;
                    }
                }
            }
            else
            {
                auto *ffn_codes   = reinterpret_cast<int8_t *>(sptr(7));
                auto *ffn_scales  = reinterpret_cast<float *>(sptr(8));
                auto *ffn_sums    = reinterpret_cast<int16_t *>(sptr(9));
                auto *scat_codes  = reinterpret_cast<int8_t *>(sptr(17));
                auto *scat_scales = reinterpret_cast<float *>(sptr(18));
                auto *scat_sums   = reinterpret_cast<int16_t *>(sptr(19));
                const int blocks_h = inv.hidden / 32;
                for (int p = cta_id; p < total_pairs; p += num_ctas)
                {
                    const int row = p / inv.top_k;
                    const int slot = p - row * inv.top_k;
                    const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[p]);
                    const bool is_local = (local_mask == nullptr) || (local_mask[eid] != 0u);
                    if (is_local)
                    {
                        if (tid == 0)
                        {
                            const std::uint32_t pos = expert_offsets[eid] + atomicAdd(&expert_counts[eid], 1u);
                            packed_src[pos] = (row << 8) | slot;
                            sh.norm_256[0] = __uint_as_float(pos);
                        }
                        __syncthreads();
                        const std::uint32_t dst_row = __float_as_uint(sh.norm_256[0]);
                        const int4 *src_c = reinterpret_cast<const int4 *>(ffn_codes + static_cast<std::size_t>(row) * inv.hidden);
                        int4 *dst_c = reinterpret_cast<int4 *>(scat_codes + static_cast<std::size_t>(dst_row) * inv.hidden);
                        for (int v = tid; v < inv.hidden / 16; v += 256)
                            dst_c[v] = src_c[v];
                        for (int b = tid; b < blocks_h; b += 256)
                        {
                            scat_scales[static_cast<std::size_t>(dst_row) * blocks_h + b] =
                                ffn_scales[static_cast<std::size_t>(row) * blocks_h + b];
                            if constexpr (kShardNeedsFfnSums)
                            {
                                const std::size_t s_src = (static_cast<std::size_t>(row) * blocks_h + b);
                                const std::size_t s_dst = (static_cast<std::size_t>(dst_row) * blocks_h + b);
                                reinterpret_cast<uint2 *>(scat_sums)[s_dst] = reinterpret_cast<const uint2 *>(ffn_sums)[s_src];
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // Phase 5b (GeneralCompat only; specialized shards already overlapped SharedGU w/ TopK and SharedDown w/ Prefix!)
        if constexpr (kCompat)
        {
            if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
            {
                float *const shared_dst =
                    (inv.overlay != nullptr &&
                     inv.overlay->direct_peer_shared_down != 0u &&
                     inv.overlay->peer_route_publish != nullptr &&
                     inv.overlay->epoch_slot != nullptr &&
                     *inv.overlay->epoch_slot != 0u &&
                     inv.overlay->peer_route_publish->lane.shared_payload != nullptr)
                        ? inv.overlay->peer_route_publish->lane.shared_payload
                        : inv.shared_output;
                const std::size_t max_sw_elems = max(
                    static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(inv.shared_intermediate),
                    static_cast<std::size_t>(live_rows) * inv.top_k * static_cast<std::size_t>(inv.routed_intermediate));
                const std::size_t max_sw_blocks = max(
                    static_cast<std::size_t>(live_rows) * (inv.shared_intermediate / 32),
                    static_cast<std::size_t>(live_rows) * inv.top_k * (inv.routed_intermediate / 32));
                auto *swiglu_codes = inv.routed_has_floating
                    ? reinterpret_cast<int8_t *>(sptr(23))
                    : reinterpret_cast<int8_t *>(sptr(22));
                auto *swiglu_scales = inv.routed_has_floating
                    ? reinterpret_cast<float *>(sptr(23) + ((max_sw_elems + 63u) & ~std::size_t{63}))
                    : reinterpret_cast<float *>(sptr(23));
                auto *swiglu_sums   = reinterpret_cast<int16_t *>(swiglu_scales + max_sw_blocks);
                auto *ffn_codes  = reinterpret_cast<int8_t *>(sptr(7));
                auto *ffn_scales = reinterpret_cast<float *>(sptr(8));
                auto *ffn_sums   = reinterpret_cast<int16_t *>(sptr(9));
                const float *ffn_in = (inv.ffn_norm_gain != nullptr) ? inv.ffn_normalized_out : inv.hc_mixed_out;
                auto *gate_buf   = reinterpret_cast<float *>(sptr(20));
                auto *up_buf     = reinterpret_cast<float *>(sptr(21));
                if (retained_prefill::isFloatingWeightEncoding(inv.shared_gate.encoding))
                    (void)retained_prefill::runPrefillFloatGemm(
                        sh.moe.raw, ffn_in, inv.shared_gate.floating_weights, inv.shared_gate.encoding,
                        gate_buf, nullptr, nullptr, nullptr,
                        live_rows, inv.shared_intermediate, inv.hidden, inv.shared_intermediate, 0, 1, cta_id, num_ctas);
                else
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, ffn_codes, ffn_scales, ffn_sums, inv.shared_gate.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{gate_buf, inv.shared_intermediate});
                if (retained_prefill::isFloatingWeightEncoding(inv.shared_up.encoding))
                    (void)retained_prefill::runPrefillFloatGemm(
                        sh.moe.raw, ffn_in, inv.shared_up.floating_weights, inv.shared_up.encoding,
                        up_buf, nullptr, nullptr, nullptr,
                        live_rows, inv.shared_intermediate, inv.hidden, inv.shared_intermediate, 0, 1, cta_id, num_ctas);
                else
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, ffn_codes, ffn_scales, ffn_sums, inv.shared_up.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{up_buf, inv.shared_intermediate});
                grid_sync();
                if (retained_prefill::isFloatingWeightEncoding(inv.shared_down.encoding))
                {
                    retained_prefill::phasePrefillSwiGLUFloat(
                        gate_buf, up_buf, gate_buf,
                        static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(inv.shared_intermediate),
                        cta_id, num_ctas);
                    grid_sync();
                    (void)retained_prefill::runPrefillFloatGemm(
                        sh.moe.raw, gate_buf, inv.shared_down.floating_weights, inv.shared_down.encoding,
                        shared_dst, nullptr, nullptr, nullptr,
                        live_rows, inv.hidden, inv.shared_intermediate, inv.hidden, 0, 1, cta_id, num_ctas);
                }
                else
                {
                    detail::phaseSwiGLUQ8(
                        gate_buf, up_buf, swiglu_codes, swiglu_scales, swiglu_sums,
                        live_rows, inv.shared_intermediate, cta_id, num_ctas);
                    grid_sync();
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, swiglu_codes, swiglu_scales, swiglu_sums, inv.shared_down.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{shared_dst, inv.hidden});
                }
            }
        }
        grid_sync();

        auto find_active_expert = [](const std::uint32_t *offs, int n_act, std::uint32_t tile_idx) -> int {
            int lo = 0, hi = n_act - 1;
            while (lo < hi)
            {
                const int mid = (lo + hi + 1) >> 1;
                if (offs[mid] <= tile_idx) lo = mid;
                else hi = mid - 1;
            }
            return lo;
        };

        // Preload resident IQ2 / IQ3_XXS SMEM LUT ONCE per CTA before Phase 6 work-stealing loop (0 per-tile re-init!)
        if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
        {
            retained_prefill::initRoutedGateUpLut<1>(sh.moe);
        }
        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
        {
            if constexpr (IQ2SubMode == 0)
                retained_prefill::initRoutedGateUpLut<0>(sh.moe);
            else if constexpr (IQ2SubMode == 1)
                retained_prefill::initRoutedGateUpLut<2>(sh.moe);
            else if constexpr (IQ2SubMode == 2)
                retained_prefill::initRoutedGateUpLut<3>(sh.moe);
        }
        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
        {
            retained_prefill::initRoutedGateUpIq3XxsLut(sh.moe);
        }
        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X)
        {
            retained_prefill::initRoutedGateUpIq3SLut(sh.moe);
        }
        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
        {
            retained_prefill::initRoutedGateUpIq3XxsLut(sh.moe);
            retained_prefill::initRoutedGateUpIq3SLut(sh.moe);
        }
        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd && IQ2SubMode == 1)
        {
            if (inv.routed_gate_up_codebook_mask == (std::uint64_t{1} << 12))
                retained_prefill::initRoutedGateUpIq3XxsLut(sh.moe);
        }

        // Phase 6: Dynamic work-stealing Routed MoE Fused Gate+Up+SwiGLU-Q8 (thread-0 setup -> 0 LICM regs!)
        for (;;)
        {
            if constexpr (kCompat)
            {
                auto *counters = reinterpret_cast<std::uint32_t *>(sptr(15));
                const int num_active = static_cast<int>(counters[0]);
                auto *gu_tile_off = counters + 8u;
                const std::uint32_t total_gu_work = ((num_active > 0) ? gu_tile_off[num_active] : 0u) * 2u;
                if (total_gu_work == 0u)
                    break;
                if (retained_prefill::localTid() == 0)
                    sh.moe.loop_state[7] = static_cast<int>(atomicAdd(&counters[1], 1u));
                __syncthreads();
                const std::uint32_t work = static_cast<std::uint32_t>(sh.moe.loop_state[7]);
                __syncthreads();
                if (work >= total_gu_work)
                    break;
                const int blocks_h = inv.hidden / 32;
                const int Fr = inv.routed_intermediate;
                const bool is_up = (work & 1u) != 0u;
                const std::uint32_t flat_chunk = work >> 1;
                const int ae = find_active_expert(gu_tile_off, num_active, flat_chunk);
                const int gu_grp = (live_rows >= 32) ? 2 : 1;
                const int local_tile_start = static_cast<int>(flat_chunk - gu_tile_off[ae]) * gu_grp;
                const int32_t eid = reinterpret_cast<std::int32_t *>(sptr(14))[ae];
                const auto *e_off = reinterpret_cast<std::uint32_t *>(sptr(13));
                const std::uint32_t start_row = e_off[eid];
                const int cnt = static_cast<int>(e_off[eid + 1] - start_row);
                const auto *rt_experts = inv.runtime_layer
                    ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                const DeviceMoEWeightFormat e_fmt = rt_experts ? rt_experts[eid].weight_format : inv.direct_floating_format;
                if (inv.routed_has_floating && deviceMoEWeightFormatIsFloating(e_fmt))
                {
                    const auto enc = retained_prefill::moeWeightFormatToEncoding(e_fmt);
                    const auto &fd = is_up
                        ? (rt_experts ? rt_experts[eid].floating_up   : inv.direct_floating_up_descs[eid])
                        : (rt_experts ? rt_experts[eid].floating_gate : inv.direct_floating_gate_descs[eid]);
                    const float *ffn_in = (inv.ffn_norm_gain != nullptr) ? inv.ffn_normalized_out : inv.hc_mixed_out;
                    const auto *pk_src = reinterpret_cast<const std::int32_t *>(sptr(16)) + start_row;
                    const int tot_t = ((cnt + 31) / 32) * ((Fr + 63) / 64);
                    const int t_end = min(local_tile_start + gu_grp, tot_t);
                    (void)retained_prefill::runPrefillFloatGemm(
                        sh.moe.raw, ffn_in, fd.data, enc,
                        reinterpret_cast<float *>(sptr(is_up ? 21 : 20)) + static_cast<std::size_t>(start_row) * Fr,
                        nullptr, nullptr, pk_src, cnt, Fr, inv.hidden, Fr, 0, 1, 0, 1,
                        retained_prefill::FloatGemmEpilogue::DirectStore, true, local_tile_start, t_end);
                }
                else
                {
                    const DeviceNativeQuantisedMatrixDesc desc = is_up
                        ? (rt_experts ? rt_experts[eid].up   : inv.direct_up_descs[eid])
                        : (rt_experts ? rt_experts[eid].gate : inv.direct_gate_descs[eid]);
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma,
                        reinterpret_cast<int8_t *>(sptr(17))  + static_cast<std::size_t>(start_row) * inv.hidden,
                        reinterpret_cast<float *>(sptr(18))   + static_cast<std::size_t>(start_row) * blocks_h,
                        reinterpret_cast<int16_t *>(sptr(19)) + static_cast<std::size_t>(start_row) * blocks_h * 4u,
                        desc, cnt, local_tile_start, 1,
                        retained_prefill::DirectStoreEpilogue{
                            reinterpret_cast<float *>(sptr(is_up ? 21 : 20)) + static_cast<std::size_t>(start_row) * Fr, Fr},
                        local_tile_start + gu_grp);
                }
            }
            else
            {
                constexpr bool kShardUseW32 =
                    ((Shard == PrefillHCFFNCodebookShard::ShardIQ2) && (IQ2SubMode == 0)) ||
                    (Shard == PrefillHCFFNCodebookShard::ShardIQc) ||
                    kShardHasLargeQuantMoe ||
                    (Shard == PrefillHCFFNCodebookShard::ShardIQd);
                if (retained_prefill::localTid() == 0)
                {
                    auto *counters = reinterpret_cast<std::uint32_t *>(sptr(15));
                    const int num_active = static_cast<int>(kShardUseW32 ? counters[3] : counters[0]);
                    auto *gu_tile_off = counters + 8u;
                    const std::uint32_t total_gu_work = (num_active > 0) ? gu_tile_off[num_active] : 0u;
                    int status = 0;
                    if (total_gu_work > 0u)
                    {
                        const std::uint32_t work = atomicAdd(&counters[1], 1u);
                        if (work < total_gu_work)
                        {
                            const int ae = find_active_expert(gu_tile_off, num_active, work);
                            const int local_tile_start = static_cast<int>(work - gu_tile_off[ae]);
                            const int32_t eid = reinterpret_cast<std::int32_t *>(sptr(14))[ae];
                            const auto *e_off = reinterpret_cast<std::uint32_t *>(sptr(13));
                            const std::uint32_t start_row = e_off[eid];
                            const int cnt = static_cast<int>(e_off[eid + 1] - start_row);
                            const auto *rt_experts = inv.runtime_layer
                                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                            const DeviceNativeQuantisedMatrixDesc g_desc = rt_experts ? rt_experts[eid].gate : inv.direct_gate_descs[eid];
                            const DeviceNativeQuantisedMatrixDesc u_desc = rt_experts ? rt_experts[eid].up   : inv.direct_up_descs[eid];
                            const int blocks_h = inv.hidden / 32;
                            const int Fr = inv.routed_intermediate;
                            const int blocks_fr = Fr / 32;
                            const std::size_t max_sw_blocks = max(
                                static_cast<std::size_t>(live_rows) * (inv.shared_intermediate / 32),
                                static_cast<std::size_t>(live_rows) * inv.top_k * blocks_fr);
                            auto *sw_scales = reinterpret_cast<float *>(sptr(23));
                            auto *sw_sums   = reinterpret_cast<int16_t *>(sw_scales + max_sw_blocks);
                            auto &dst_args = use_zero_copy_scatter() ? sh.moe.args : sh.imma.args;
                            if (use_zero_copy_scatter())
                            {
                                // Zero-copy L2-hot gather directly from ffn_codes/ffn_scales/ffn_sums via packed_src!
                                dst_args.A_codes    = reinterpret_cast<int8_t *>(sptr(7));
                                dst_args.A_scales   = reinterpret_cast<float *>(sptr(8));
                                dst_args.A_sub_sums = inv_needs_ffn_sums() ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr;
                                dst_args.ep_idx     = reinterpret_cast<std::int32_t *>(sptr(16)) + start_row;
                            }
                            else
                            {
                                dst_args.A_codes    = reinterpret_cast<int8_t *>(sptr(17))  + static_cast<std::size_t>(start_row) * inv.hidden;
                                dst_args.A_scales   = reinterpret_cast<float *>(sptr(18))   + static_cast<std::size_t>(start_row) * blocks_h;
                                dst_args.A_sub_sums = inv_needs_ffn_sums()
                                    ? (reinterpret_cast<int16_t *>(sptr(19)) + static_cast<std::size_t>(start_row) * blocks_h * 4u) : nullptr;
                                dst_args.ep_idx     = nullptr;
                            }
                            dst_args.setWeight(g_desc);
                            dst_args.setWeight2(u_desc);
                            dst_args.M = cnt;
                            dst_args.tile_start  = local_tile_start;
                            dst_args.tile_stride = 1;
                            dst_args.tile_end    = local_tile_start + 1;
                            dst_args.ep_q8_codes = reinterpret_cast<int8_t *>(sptr(22)) + static_cast<std::size_t>(start_row) * Fr;
                            dst_args.ep_ptr0     = sw_scales + static_cast<std::size_t>(start_row) * blocks_fr;
                            dst_args.ep_q8_sums  = inv_needs_sw_sums() ? (sw_sums + static_cast<std::size_t>(start_row) * blocks_fr * 4u) : nullptr;
                            status = (cnt > 0 && g_desc.n > 0) ? 1 : 2;
                        }
                    }
                    s_work_st = status;
                }
                __syncthreads();
                const int st = s_work_st;
                __syncthreads();
                if (st == 0)
                    break;
                if (st == 1)
                {
                    if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
                    {
                        const bool both_coded = ((sh.moe.args.w_metadata_layout & sh.moe.args.w2_metadata_layout & 0x80u) != 0u);
                        if constexpr (IQ2SubMode == 0)
                        {
                            if (!both_coded || sh.moe.args.w_codebook_id != 15u || sh.moe.args.w2_codebook_id != 15u)
                                __trap();
                            if (sh.moe.args.M > 32)
                                retained_prefill::persistentRoutedGateUpBM64BN64<0>(sh.moe, true);
                            else if (sh.moe.args.M <= 16)
                                retained_prefill::persistentRoutedGateUpNoBpIQ15<false>(sh.moe, true);
                            else
                                retained_prefill::persistentRoutedGateUpNoBpIQ15<true>(sh.moe, true);
                        }
                        else if constexpr (IQ2SubMode == 1)
                        {
                            if (!both_coded || sh.moe.args.w_codebook_id != 14u || sh.moe.args.w2_codebook_id != 14u)
                                __trap();
                            if (sh.moe.args.M > 32)
                                retained_prefill::persistentRoutedGateUpBM64BN64<2>(sh.moe, true);
                            else if (sh.moe.args.M <= 16)
                                retained_prefill::persistentRoutedGateUpNoBpIQ9B<14, false>(sh.moe, true);
                            else
                                retained_prefill::persistentRoutedGateUpNoBpIQ9B<14, true>(sh.moe, true);
                        }
                        else if constexpr (IQ2SubMode == 2)
                        {
                            if (!both_coded ||
                                (sh.moe.args.w_codebook_id != 13u && sh.moe.args.w_codebook_id != 15u) ||
                                (sh.moe.args.w2_codebook_id != 13u && sh.moe.args.w2_codebook_id != 15u))
                                __trap();
                            retained_prefill::persistentRoutedGateUpNoBpIQ9B<1315, false>(sh.moe, true);
                        }
                        else
                        {
                            retained_prefill::persistentRoutedGateUpBM32BN160<2>(sh.moe, false);
                        }
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
                    {
                        if (((sh.moe.args.w_metadata_layout & sh.moe.args.w2_metadata_layout & 0x80u) == 0u))
                            __trap();
                        if (sh.moe.args.M > 32)
                            retained_prefill::persistentRoutedGateUpBM64BN64<1>(sh.moe, true);
                        else if (sh.moe.args.M <= 16)
                            retained_prefill::persistentRoutedGateUpNoBpIQ9B<13, false>(sh.moe, true);
                        else
                            retained_prefill::persistentRoutedGateUpNoBpIQ9B<13, true>(sh.moe, true);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
                    {
                        if (sh.moe.args.M <= 32)
                            retained_prefill::persistentRoutedGateUpLargeQuantBN64<5, false>(sh.moe, false);
                        else
                            retained_prefill::persistentRoutedGateUpLargeQuantV3<5, false>(sh.moe, false);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                    {
                        if (sh.moe.args.w_codebook_id == 7u)
                        {
                            if (sh.moe.args.M <= 32)
                                retained_prefill::persistentRoutedGateUpLargeQuantBN64<7, false>(sh.moe, false);
                            else
                                retained_prefill::persistentRoutedGateUpLargeQuantV3<7, false>(sh.moe, false);
                        }
                        else
                        {
                            if (sh.moe.args.M <= 32)
                                retained_prefill::persistentRoutedGateUpLargeQuantBN64<19, false>(sh.moe, false);
                            else
                                retained_prefill::persistentRoutedGateUpLargeQuantV3<19, false>(sh.moe, false);
                        }
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                    {
                        if (sh.moe.args.w_codebook_id == 8u)
                        {
                            if (sh.moe.args.M <= 32)
                                retained_prefill::persistentRoutedGateUpLargeQuantBN64<8, false, true>(sh.moe, false);
                            else
                                retained_prefill::persistentRoutedGateUpLargeQuantV3<8, false, false>(sh.moe, false);
                        }
                        else if (sh.moe.args.w_codebook_id == 5u)
                        {
                            if (sh.moe.args.M <= 32)
                                retained_prefill::persistentRoutedGateUpLargeQuantBN64<5, false, true>(sh.moe, false);
                            else
                                retained_prefill::persistentRoutedGateUpLargeQuantV3<5, false, false>(sh.moe, false);
                        }
                        else
                        {
                            if (sh.moe.args.M <= 32)
                                retained_prefill::persistentRoutedGateUpLargeQuantBN64<7, false, true>(sh.moe, false);
                            else
                                retained_prefill::persistentRoutedGateUpLargeQuantV3<7, false, false>(sh.moe, false);
                        }
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
                    {
                        retained_prefill::persistentRoutedGateUpLargeQuantV3<12, false>(sh.moe, true);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
                    {
                        retained_prefill::persistentRoutedGateUpLargeQuantV3<24, false>(sh.moe, false);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X)
                    {
                        if (sh.moe.args.w_codebook_id == 11u)
                        {
                            if (sh.moe.args.M <= 32)
                                retained_prefill::persistentRoutedGateUpLargeQuantBN64<11, false>(sh.moe, true);
                            else
                                retained_prefill::persistentRoutedGateUpLargeQuantV3<11, false>(sh.moe, true);
                        }
                        else
                        {
                            if (sh.moe.args.M <= 32)
                                retained_prefill::persistentRoutedGateUpLargeQuantBN64<24, false>(sh.moe, false);
                            else
                                retained_prefill::persistentRoutedGateUpLargeQuantV3<24, false>(sh.moe, false);
                        }
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
                    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
                        constexpr bool kIq3GuUnroll = false;
#else
                        constexpr bool kIq3GuUnroll = true;
#endif
                        if (sh.moe.args.w_codebook_id == 12u)
                        {
                            if (sh.moe.args.M <= 32)
                                retained_prefill::persistentRoutedGateUpLargeQuantBN64<12, false, false>(sh.moe, true);
                            else
                                retained_prefill::persistentRoutedGateUpLargeQuantV3<12, false, false>(sh.moe, true);
                        }
                        else if (sh.moe.args.w_codebook_id == 11u)
                        {
                            if (sh.moe.args.M <= 32)
                                retained_prefill::persistentRoutedGateUpLargeQuantBN64<11, false, kIq3GuUnroll>(sh.moe, true);
                            else
                                retained_prefill::persistentRoutedGateUpLargeQuantV3<11, false, false>(sh.moe, true);
                        }
                        else
                        {
                            if (sh.moe.args.M <= 32)
                                retained_prefill::persistentRoutedGateUpLargeQuantBN64<24, false, kIq3GuUnroll>(sh.moe, false);
                            else
                                retained_prefill::persistentRoutedGateUpLargeQuantV3<24, false, false>(sh.moe, false);
                        }
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                    {
                        if constexpr (IQ2SubMode == 0)
                        {
                            retained_prefill::persistentRoutedGateUpLargeQuantV3<4, false, false>(sh.moe, false);
                        }
                        else
                        {
                            if (iqd_use_lq_gu())
                                retained_prefill::persistentRoutedGateUpLargeQuantV3<12, false, false>(sh.moe, true);
                            else
                                detail::invokeRoutedGateUpBM16<Shard, 2, retained_prefill::PrefillEpilogueKind::FusedGateUpSwiGLUQ8>(
                                    sh.imma, sh.imma.args.w_codebook_id);
                        }
                    }
                    else
                    {
                        detail::invokeRoutedGateUpBM16<Shard, 2, retained_prefill::PrefillEpilogueKind::FusedGateUpSwiGLUQ8>(
                            sh.imma, sh.imma.args.w_codebook_id);
                    }
                    __syncthreads();
                }
            }
        }
        if constexpr (((Shard == PrefillHCFFNCodebookShard::ShardIQ2) && (IQ2SubMode == 0)) ||
                      (Shard == PrefillHCFFNCodebookShard::ShardIQc) ||
                      kShardHasLargeQuantMoe ||
                      (Shard == PrefillHCFFNCodebookShard::ShardIQd))
        {
            // Phase 6b: Zero-barrier warp-autonomous 32-col DP4A (M<=4) + IMMA (5<=M<=16) for bkt 2 experts!
            // Thread-0 caches ALL loop-invariant pointers/scalars into volatile SMEM Phase6bCtx [16,384..16,512)
            // (disjoint from wsh/Warp32TaskArgs/s_src/aux/epilogue [0..15,616) and LUTs >= 17,664) so ptxas
            // hoists ZERO LICM registers across the warp work-stealing loop -> guaranteed 0B spills!
            using RtExpertPtr = const DeviceMoEExpertDescriptor *;
            struct alignas(16) Phase6bCtx
            {
                std::uint32_t *counters;
                const std::int32_t *active_experts;
                const std::uint32_t *e_off;
                RtExpertPtr rt_experts;
                const DeviceNativeQuantisedMatrixDesc *direct_gate;
                const DeviceNativeQuantisedMatrixDesc *direct_up;
                const int8_t *A_codes_base;
                const float *A_scales_base;
                const std::int32_t *ep_idx_base;
                int8_t *sw_c_base;
                float *sw_s_base;
                int16_t *sw_sums_base;
                int n_cta_act;
                int strips_per_exp;
                int total_w_tasks;
                int hidden;
                int blocks_h;
                int Fr;
                int zc_scat;
                int pad;
            };
            static_assert(16384u + sizeof(Phase6bCtx) <= 17664u);
            __syncthreads();
            if (retained_prefill::localTid() == 0)
            {
                auto *counters = reinterpret_cast<std::uint32_t *>(sptr(15));
                const int num_active = static_cast<int>(counters[0]);
                const int n_cta_act  = static_cast<int>(counters[3]);
                const int n_w32_exp  = num_active - n_cta_act;
                const int Fr         = inv.routed_intermediate;
                const int strips_per_exp = Fr >> 5;
                const bool zc_scat   = use_zero_copy_scatter();
                const std::size_t max_sw_blocks = max(
                    static_cast<std::size_t>(live_rows) * (inv.shared_intermediate / 32),
                    static_cast<std::size_t>(live_rows) * inv.top_k * strips_per_exp);
                auto *sw_scales_base = reinterpret_cast<float *>(sptr(23));
                auto &ctx = *reinterpret_cast<Phase6bCtx *>(sh.moe.raw + 16384u);
                ctx.counters       = counters;
                ctx.active_experts = reinterpret_cast<const std::int32_t *>(sptr(14));
                ctx.e_off          = reinterpret_cast<const std::uint32_t *>(sptr(13));
                ctx.rt_experts     = inv.runtime_layer
                    ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                ctx.direct_gate    = inv.direct_gate_descs;
                ctx.direct_up      = inv.direct_up_descs;
                ctx.A_codes_base   = reinterpret_cast<const int8_t *>(sptr(zc_scat ? 7 : 17));
                ctx.A_scales_base  = reinterpret_cast<const float *>(sptr(zc_scat ? 8 : 18));
                ctx.ep_idx_base    = zc_scat ? reinterpret_cast<const std::int32_t *>(sptr(16)) : nullptr;
                ctx.sw_c_base      = reinterpret_cast<int8_t *>(sptr(22));
                ctx.sw_s_base      = sw_scales_base;
                ctx.sw_sums_base   = inv_needs_sw_sums()
                    ? reinterpret_cast<int16_t *>(sw_scales_base + max_sw_blocks) : nullptr;
                ctx.n_cta_act      = n_cta_act;
                ctx.strips_per_exp = strips_per_exp;
                ctx.total_w_tasks  = (n_w32_exp > 0 && strips_per_exp > 0) ? (n_w32_exp * strips_per_exp) : 0;
                ctx.hidden         = inv.hidden;
                ctx.blocks_h       = inv.hidden / 32;
                ctx.Fr             = Fr;
                ctx.zc_scat        = zc_scat ? 1 : 0;
            }
            __syncthreads();
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                          Shard == PrefillHCFFNCodebookShard::ShardIQd ||
                          Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
            {
                const int tid_l = retained_prefill::localTid();
                reinterpret_cast<uint32_t *>(sh.moe.raw + 21760u)[tid_l] =
                    __ldg(::llaminar2::cuda_native_quantised::d_iq3xxs_grid + tid_l);
                __syncthreads();
            }
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X ||
                          Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
            {
                retained_prefill::initRoutedGateUpIq3SLut(sh.moe);
            }
            if (reinterpret_cast<const volatile Phase6bCtx *>(sh.moe.raw + 16384u)->total_w_tasks > 0)
            {
#pragma unroll 1
                for (;;)
                {
                    const int tid  = retained_prefill::localTid();
                    const int warp = tid >> 5;
                    const int lane = tid & 31;
                    int task_st = 0; // 0=done, 1=skip, 2=dp4a(<=4), 3=imma(5..8), 4=imma(9..16)
                    if (lane == 0)
                    {
                        const auto &ctx = *reinterpret_cast<const volatile Phase6bCtx *>(sh.moe.raw + 16384u);
                        const int total_w_tasks = ctx.total_w_tasks;
                        auto *counters_p = reinterpret_cast<std::uint32_t *>(
                            retained_prefill::rdWarpPtr(reinterpret_cast<const void *const volatile &>(ctx.counters)));
                        const std::uint32_t w_task = atomicAdd(&counters_p[4], 1u);
                        if (w_task < static_cast<std::uint32_t>(total_w_tasks))
                        {
                            const int strips_per_exp = ctx.strips_per_exp;
                            const int local_e = static_cast<int>(w_task) / strips_per_exp;
                            const int strip   = static_cast<int>(w_task) - local_e * strips_per_exp;
                            const auto *act_p = reinterpret_cast<const std::int32_t *>(
                                retained_prefill::rdWarpPtr(reinterpret_cast<const void *const volatile &>(ctx.active_experts)));
                            const auto *e_off = reinterpret_cast<const std::uint32_t *>(
                                retained_prefill::rdWarpPtr(reinterpret_cast<const void *const volatile &>(ctx.e_off)));
                            const int32_t eid = act_p[ctx.n_cta_act + local_e];
                            const std::uint32_t start_row = e_off[eid];
                            const int cnt = static_cast<int>(e_off[eid + 1] - start_row);
                            const auto *rt_experts = reinterpret_cast<RtExpertPtr>(
                                retained_prefill::rdWarpPtr(reinterpret_cast<const void *const volatile &>(ctx.rt_experts)));
                            const auto *dg_arr = reinterpret_cast<const DeviceNativeQuantisedMatrixDesc *>(
                                retained_prefill::rdWarpPtr(reinterpret_cast<const void *const volatile &>(ctx.direct_gate)));
                            const auto *du_arr = reinterpret_cast<const DeviceNativeQuantisedMatrixDesc *>(
                                retained_prefill::rdWarpPtr(reinterpret_cast<const void *const volatile &>(ctx.direct_up)));
                            const DeviceNativeQuantisedMatrixDesc g_desc = rt_experts ? rt_experts[eid].gate : dg_arr[eid];
                            const DeviceNativeQuantisedMatrixDesc u_desc = rt_experts ? rt_experts[eid].up   : du_arr[eid];
                            if (cnt <= 0 || g_desc.n <= 0)
                            {
                                task_st = 1;
                            }
                            else
                            {
                                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
                                {
                                    if (((g_desc.metadata_layout & u_desc.metadata_layout & 0x80u) == 0u) ||
                                        g_desc.codebook_id != 15u || u_desc.codebook_id != 15u)
                                        __trap();
                                }
                                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
                                {
                                    if (((g_desc.metadata_layout & u_desc.metadata_layout & 0x80u) == 0u))
                                        __trap();
                                }
                                const bool zc_scat = (ctx.zc_scat != 0);
                                const auto *ac_b = reinterpret_cast<const int8_t *>(
                                    retained_prefill::rdWarpPtr(reinterpret_cast<const void *const volatile &>(ctx.A_codes_base)));
                                const auto *as_b = reinterpret_cast<const float *>(
                                    retained_prefill::rdWarpPtr(reinterpret_cast<const void *const volatile &>(ctx.A_scales_base)));
                                const auto *ep_b = reinterpret_cast<const std::int32_t *>(
                                    retained_prefill::rdWarpPtr(reinterpret_cast<const void *const volatile &>(ctx.ep_idx_base)));
                                auto *swc_b = reinterpret_cast<int8_t *>(
                                    retained_prefill::rdWarpPtr(reinterpret_cast<const void *const volatile &>(ctx.sw_c_base)));
                                auto *sws_b = reinterpret_cast<float *>(
                                    retained_prefill::rdWarpPtr(reinterpret_cast<const void *const volatile &>(ctx.sw_s_base)));
                                auto *swm_b = reinterpret_cast<int16_t *>(
                                    retained_prefill::rdWarpPtr(reinterpret_cast<const void *const volatile &>(ctx.sw_sums_base)));
                                auto &wt = retained_prefill::warp32TaskArgsSlot(sh.moe, warp);
                                wt.g_pay    = g_desc.payload;
                                wt.u_pay    = u_desc.payload;
                                wt.g_sc     = g_desc.scales;
                                wt.u_sc     = u_desc.scales;
                                wt.g_mn     = g_desc.mins;
                                wt.u_mn     = u_desc.mins;
                                wt.A_codes  = zc_scat ? ac_b : (ac_b + static_cast<std::size_t>(start_row) * ctx.hidden);
                                wt.A_scales = zc_scat ? as_b : (as_b + static_cast<std::size_t>(start_row) * ctx.blocks_h);
                                wt.ep_idx   = zc_scat ? (ep_b + start_row) : nullptr;
                                wt.sw_c     = swc_b + static_cast<std::size_t>(start_row) * ctx.Fr;
                                wt.sw_s     = sws_b + static_cast<std::size_t>(start_row) * strips_per_exp;
                                wt.sw_sums  = swm_b ? (swm_b + static_cast<std::size_t>(start_row) * strips_per_exp * 4u) : nullptr;
                                wt.M              = cnt;
                                wt.strip          = strip;
                                wt.strips_per_exp = strips_per_exp;
                                wt.l_N            = static_cast<int>(g_desc.n);
                                wt.blocks         = static_cast<int>(g_desc.blocks_per_row);
                                wt.pad            = static_cast<int>(
                                    static_cast<std::uint32_t>(g_desc.metadata_layout) |
                                    (static_cast<std::uint32_t>(u_desc.metadata_layout) << 8) |
                                    (static_cast<std::uint32_t>(g_desc.codebook_id) << 16));
                                task_st = 2;
                            }
                        }
                    }
                    task_st = static_cast<int>(retained_prefill::ptxShflIdx32(static_cast<uint32_t>(task_st), 0));
                    retained_prefill::ptxWarpSync();
                    if (task_st == 0)
                        break;
                    if (task_st == 1)
                        continue;
                    if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
                    {
                        retained_prefill::warp32RoutedGateUpIQ15Dp4aV2<4>(sh.moe);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
                    {
                        retained_prefill::warp32RoutedGateUpIQ13Dp4a3Word<4>(sh.moe);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
                    {
                        retained_prefill::warp32RoutedGateUpLargeQuantDp4a<5, 4>(sh.moe);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                    {
                        const std::uint32_t w_cb =
                            (static_cast<std::uint32_t>(retained_prefill::warp32TaskArgsSlot(sh.moe, warp).pad) >> 16) & 0xFFu;
                        if (w_cb == 7u)
                            retained_prefill::warp32RoutedGateUpLargeQuantDp4a<7, 4>(sh.moe);
                        else
                            retained_prefill::warp32RoutedGateUpLargeQuantDp4a<19, 4>(sh.moe);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                    {
                        const std::uint32_t w_cb =
                            (static_cast<std::uint32_t>(retained_prefill::warp32TaskArgsSlot(sh.moe, warp).pad) >> 16) & 0xFFu;
                        if (w_cb == 8u)
                            retained_prefill::warp32RoutedGateUpLargeQuantDp4a<8, 4>(sh.moe);
                        else if (w_cb == 5u)
                            retained_prefill::warp32RoutedGateUpLargeQuantDp4a<5, 4>(sh.moe);
                        else
                            retained_prefill::warp32RoutedGateUpLargeQuantDp4a<7, 4>(sh.moe);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
                    {
                        retained_prefill::warp32RoutedGateUpLargeQuantDp4a<12, 4>(sh.moe);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
                    {
                        retained_prefill::warp32RoutedGateUpLargeQuantDp4a<24, 4>(sh.moe);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ3X)
                    {
                        const std::uint32_t w_cb =
                            (static_cast<std::uint32_t>(retained_prefill::warp32TaskArgsSlot(sh.moe, warp).pad) >> 16) & 0xFFu;
                        if (w_cb == 11u)
                            retained_prefill::warp32RoutedGateUpLargeQuantDp4a<11, 4>(sh.moe);
                        else
                            retained_prefill::warp32RoutedGateUpLargeQuantDp4a<24, 4>(sh.moe);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ3S)
                    {
                        const std::uint32_t w_cb =
                            (static_cast<std::uint32_t>(retained_prefill::warp32TaskArgsSlot(sh.moe, warp).pad) >> 16) & 0xFFu;
                        if (w_cb == 12u)
                            retained_prefill::warp32RoutedGateUpLargeQuantDp4a<12, 4>(sh.moe);
                        else if (w_cb == 11u)
                            retained_prefill::warp32RoutedGateUpLargeQuantDp4a<11, 4>(sh.moe);
                        else
                            retained_prefill::warp32RoutedGateUpLargeQuantDp4a<24, 4>(sh.moe);
                    }
                    else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                    {
                        if constexpr (IQ2SubMode == 0)
                            retained_prefill::warp32RoutedGateUpLargeQuantDp4a<4, 4>(sh.moe);
                        else
                            retained_prefill::warp32RoutedGateUpLargeQuantDp4a<12, 4>(sh.moe);
                    }
                }
            }
            __syncthreads();
        }
        grid_sync();

        // Phase 7: GeneralCompat-only SwiGLU + SingleQ8 (specialized shards fuse SwiGLU-Q8 directly inside Phase 6!)
        if constexpr (kCompat)
        {
            const int total_scattered = static_cast<int>(reinterpret_cast<std::uint32_t *>(sptr(13))[inv.num_experts]);
            if (total_scattered > 0)
            {
                const std::size_t max_sw_elems = max(
                    static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(inv.shared_intermediate),
                    static_cast<std::size_t>(live_rows) * inv.top_k * static_cast<std::size_t>(inv.routed_intermediate));
                const std::size_t max_sw_blocks = max(
                    static_cast<std::size_t>(live_rows) * (inv.shared_intermediate / 32),
                    static_cast<std::size_t>(live_rows) * inv.top_k * (inv.routed_intermediate / 32));
                if (inv.routed_has_floating)
                {
                    retained_prefill::phasePrefillSwiGLUFloat(
                        reinterpret_cast<const float *>(sptr(20)),
                        reinterpret_cast<const float *>(sptr(21)),
                        reinterpret_cast<float *>(sptr(22)),
                        static_cast<std::size_t>(total_scattered) * static_cast<std::size_t>(inv.routed_intermediate),
                        cta_id, num_ctas);
                    auto *q8_c = reinterpret_cast<int8_t *>(sptr(23));
                    auto *q8_s = reinterpret_cast<float *>(sptr(23) + ((max_sw_elems + 63u) & ~std::size_t{63}));
                    detail::phaseSwiGLUQ8(
                        reinterpret_cast<float *>(sptr(20)), reinterpret_cast<float *>(sptr(21)),
                        q8_c, q8_s, reinterpret_cast<int16_t *>(q8_s + max_sw_blocks),
                        total_scattered, inv.routed_intermediate, cta_id, num_ctas);
                }
                else
                {
                    auto *swiglu_scales = reinterpret_cast<float *>(sptr(23));
                    detail::phaseSwiGLUQ8(
                        reinterpret_cast<float *>(sptr(20)), reinterpret_cast<float *>(sptr(21)),
                        reinterpret_cast<int8_t *>(sptr(22)), swiglu_scales,
                        reinterpret_cast<int16_t *>(swiglu_scales + max_sw_blocks),
                        total_scattered, inv.routed_intermediate, cta_id, num_ctas);
                }
            }
            grid_sync();
        }

        // Phase 8: Dynamic work-stealing Routed Down IMMA (resident Q2_0 LUT + BM64 hot experts -> 0 LICM regs!)
        {
            if constexpr (!kCompat && kShardHasQ20Down)
            {
                if ((inv.routed_down_codebook_mask & (std::uint64_t{1} << 26)) != 0u)
                    retained_prefill::initRoutedDownQ20Lut(sh.moe);
            }
            for (;;)
            {
                if constexpr (kCompat)
                {
                    auto *counters = reinterpret_cast<std::uint32_t *>(sptr(15));
                    const int num_active = static_cast<int>(counters[0]);
                    auto *dn_tile_off = counters + 8u + (inv.num_experts + 1);
                    const std::uint32_t total_dn_tiles = (num_active > 0) ? dn_tile_off[num_active] : 0u;
                    if (total_dn_tiles == 0u)
                        break;
                    if (retained_prefill::localTid() == 0)
                        sh.moe.loop_state[7] = static_cast<int>(atomicAdd(&counters[2], 1u));
                    __syncthreads();
                    const std::uint32_t flat_tile = static_cast<std::uint32_t>(sh.moe.loop_state[7]);
                    __syncthreads();
                    if (flat_tile >= total_dn_tiles)
                        break;
                    const int ae = find_active_expert(dn_tile_off, num_active, flat_tile);
                    const int dn_grp = (live_rows >= 32) ? 4 : 1;
                    const int local_tile_start = static_cast<int>(flat_tile - dn_tile_off[ae]) * dn_grp;
                    const int32_t eid = reinterpret_cast<std::int32_t *>(sptr(14))[ae];
                    const auto *e_off = reinterpret_cast<std::uint32_t *>(sptr(13));
                    const std::uint32_t start_row = e_off[eid];
                    const int cnt = static_cast<int>(e_off[eid + 1] - start_row);
                    const auto *rt_experts = inv.runtime_layer
                        ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                    const int Fr = inv.routed_intermediate;
                    const int blocks_fr = Fr / 32;
                    const DeviceMoEWeightFormat e_fmt = rt_experts ? rt_experts[eid].weight_format : inv.direct_floating_format;
                    if (inv.routed_has_floating && deviceMoEWeightFormatIsFloating(e_fmt))
                    {
                        const auto enc = retained_prefill::moeWeightFormatToEncoding(e_fmt);
                        const auto &fd = rt_experts ? rt_experts[eid].floating_down : inv.direct_floating_down_descs[eid];
                        const auto *sw_f32 = reinterpret_cast<const float *>(sptr(22)) + static_cast<std::size_t>(start_row) * Fr;
                        float *pw_ptr = (inv.overlay != nullptr && inv.overlay->preweight_route_slots != 0u)
                            ? const_cast<float *>(inv.routing_weights_out) : nullptr;
                        const int tot_t = ((cnt + 31) / 32) * ((inv.hidden + 63) / 64);
                        const int t_end = min(local_tile_start + dn_grp, tot_t);
                        (void)retained_prefill::runPrefillFloatGemm(
                            sh.moe.raw, sw_f32, fd.data, enc, inv.route_partials, pw_ptr, nullptr,
                            reinterpret_cast<std::int32_t *>(sptr(16)) + start_row,
                            cnt, inv.hidden, Fr, inv.hidden, inv.top_k, 1, 0, 1,
                            retained_prefill::FloatGemmEpilogue::RoutedDownScatter, false, local_tile_start, t_end);
                    }
                    else
                    {
                        const DeviceNativeQuantisedMatrixDesc d_desc = rt_experts ? rt_experts[eid].down : inv.direct_down_descs[eid];
                        const std::size_t max_sw_elems = max(
                            static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(inv.shared_intermediate),
                            static_cast<std::size_t>(live_rows) * inv.top_k * static_cast<std::size_t>(Fr));
                        const std::size_t max_sw_blocks = max(
                            static_cast<std::size_t>(live_rows) * (inv.shared_intermediate / 32),
                            static_cast<std::size_t>(live_rows) * inv.top_k * blocks_fr);
                        auto *sw_codes  = inv.routed_has_floating
                            ? reinterpret_cast<int8_t *>(sptr(23))
                            : reinterpret_cast<int8_t *>(sptr(22));
                        auto *sw_scales = inv.routed_has_floating
                            ? reinterpret_cast<float *>(sptr(23) + ((max_sw_elems + 63u) & ~std::size_t{63}))
                            : reinterpret_cast<float *>(sptr(23));
                        auto *sw_sums   = reinterpret_cast<int16_t *>(sw_scales + max_sw_blocks);
                        const detail::RoutedDownScatterEpilogue ep{
                            inv.route_partials,
                            reinterpret_cast<std::int32_t *>(sptr(16)) + start_row,
                            inv.top_k, inv.hidden,
                            (inv.overlay != nullptr && inv.overlay->preweight_route_slots != 0u)
                                ? inv.routing_weights_out
                                : nullptr};
                        retained_prefill::dispatchImmaGemmAll19(
                            sh.imma,
                            sw_codes  + static_cast<std::size_t>(start_row) * Fr,
                            sw_scales + static_cast<std::size_t>(start_row) * blocks_fr,
                            sw_sums   + static_cast<std::size_t>(start_row) * blocks_fr * 4u,
                            d_desc, cnt, local_tile_start, 1, ep, local_tile_start + dn_grp);
                    }
                }
                else
                {
                    if (retained_prefill::localTid() == 0)
                    {
                        auto *counters = reinterpret_cast<std::uint32_t *>(sptr(15));
                        const int num_active = static_cast<int>(use_w32_q20_dn() ? counters[3] : counters[0]);
                        auto *dn_tile_off = counters + 8u + (inv.num_experts + 1);
                        const std::uint32_t total_dn_tiles = (num_active > 0) ? dn_tile_off[num_active] : 0u;
                        int status = 0;
                        if (total_dn_tiles > 0u)
                        {
                            const std::uint32_t flat_tile = atomicAdd(&counters[2], 1u);
                            if (flat_tile < total_dn_tiles)
                            {
                                const int ae = find_active_expert(dn_tile_off, num_active, flat_tile);
                                const int32_t eid = reinterpret_cast<std::int32_t *>(sptr(14))[ae];
                                const auto *e_off = reinterpret_cast<std::uint32_t *>(sptr(13));
                                const std::uint32_t start_row = e_off[eid];
                                const int cnt = static_cast<int>(e_off[eid + 1] - start_row);
                                const bool use_bm32_dn_l = kShardHasQ20Down &&
                                    (inv.routed_down_codebook_mask == (std::uint64_t{1} << 26));
                                constexpr bool kQ20AlwaysBM64 =
                                    (Shard == PrefillHCFFNCodebookShard::ShardIQd) ||
                                    (Shard == PrefillHCFFNCodebookShard::ShardHomA2);
                                const bool hot_dn = use_bm32_dn_l && (kQ20AlwaysBM64 || cnt > 32 ||
                                    inv.routed_intermediate > 640);
                                const bool use_bm64_dn_l = use_bm64_lq_dn();
                                const int dn_tn128_l = (inv.hidden + 127) / 128;
                                const int dn_tn256_l = (inv.hidden + 255) / 256;
                                const int dn_grp = (use_bm64_dn_l || hot_dn)
                                    ? ((live_rows >= 32) ? ((dn_tn128_l % 5 == 0) ? 5 : 4) : 1)
                                    : (kShardHasQ20Down
                                        ? ((live_rows >= 16) ? (((dn_tn256_l % 5) == 0) ? 5 : 2) : 1)
                                        : ((live_rows >= 32) ? 2 : 1));
                                const int local_tile_start = static_cast<int>(flat_tile - dn_tile_off[ae]) * dn_grp;
                                const auto *rt_experts = inv.runtime_layer
                                    ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                                const DeviceNativeQuantisedMatrixDesc d_desc = rt_experts ? rt_experts[eid].down : inv.direct_down_descs[eid];
                                const int Fr = inv.routed_intermediate;
                                const int blocks_fr = Fr / 32;
                                const std::size_t max_sw_blocks = max(
                                    static_cast<std::size_t>(live_rows) * (inv.shared_intermediate / 32),
                                    static_cast<std::size_t>(live_rows) * inv.top_k * blocks_fr);
                                auto *sw_scales = reinterpret_cast<float *>(sptr(23));
                                auto *sw_sums   = reinterpret_cast<int16_t *>(sw_scales + max_sw_blocks);
                                const bool use_moe_sh = use_bm64_dn_l || (kShardHasQ20Down && (d_desc.codebook_id == 26u));
                                auto &dst_args = use_moe_sh ? sh.moe.args : sh.imma.args;
                                dst_args.A_codes    = reinterpret_cast<int8_t *>(sptr(22)) + static_cast<std::size_t>(start_row) * Fr;
                                dst_args.A_scales   = sw_scales + static_cast<std::size_t>(start_row) * blocks_fr;
                                dst_args.A_sub_sums = inv_needs_sw_sums()
                                    ? (sw_sums + static_cast<std::size_t>(start_row) * blocks_fr * 4u) : nullptr;
                                dst_args.setWeight(d_desc);
                                dst_args.M = cnt;
                                dst_args.tile_start  = local_tile_start;
                                dst_args.tile_stride = 1;
                                dst_args.tile_end    = local_tile_start + dn_grp;
                                dst_args.ep_ptr0 = inv.route_partials;
                                dst_args.ep_ptr1 =
                                    (inv.overlay != nullptr && inv.overlay->preweight_route_slots != 0u)
                                        ? const_cast<float *>(inv.routing_weights_out)
                                        : nullptr;
                                dst_args.ep_idx  = reinterpret_cast<std::int32_t *>(sptr(16)) + start_row;
                                dst_args.ep_i0   = inv.top_k;
                                dst_args.ep_i1   = inv.hidden;
                                status = static_cast<int>(d_desc.codebook_id) + 1;
                            }
                        }
                        s_work_st = status;
                    }
                    __syncthreads();
                    const int st = s_work_st;
                    __syncthreads();
                    if (st == 0)
                        break;
                    const bool use_bm32_dn = kShardHasQ20Down && (inv.routed_down_codebook_mask == (std::uint64_t{1} << 26));
                    detail::invokeRoutedDownBM16<Shard, 4, retained_prefill::PrefillEpilogueKind::RoutedDownScatter, IQ2SubMode>(
                        sh, static_cast<uint8_t>(st - 1), use_bm32_dn);
                    __syncthreads();
                }
            }
            // Phase 8b: Zero-CTA-barrier warp-autonomous Q2_0 Down DP4A for bkt 3 (1 <= cnt <= 4) experts!
            if constexpr (kShardUseW32Q20Dn)
            {
                if (use_w32_q20_dn())
                {
                    struct alignas(16) Phase8bCtx
                    {
                        int n_cta_act;
                        int strips_per_exp;
                        int total_w_tasks;
                        int pad;
                    };
                    static_assert(16384u + sizeof(Phase8bCtx) <= 21760u,
                        "Phase8bCtx must fit strictly between per-warp SMEM [0..12288) and Q2_0 s_lut [21760..)");
                    __syncthreads();
                    if (retained_prefill::localTid() == 0)
                    {
                        const auto *counters = reinterpret_cast<const std::uint32_t *>(sptr(15));
                        const int n_cta_act  = static_cast<int>(counters[3]);
                        const int n_w32_exp  = static_cast<int>(counters[0]) - n_cta_act;
                        const int strips_per_exp = (inv.hidden + 63) >> 6;
                        auto &ctx = *reinterpret_cast<Phase8bCtx *>(sh.moe.raw + 16384u);
                        ctx.n_cta_act      = n_cta_act;
                        ctx.strips_per_exp = strips_per_exp;
                        ctx.total_w_tasks  = (n_w32_exp > 0 && strips_per_exp > 0) ? (n_w32_exp * strips_per_exp) : 0;
                    }
                    __syncthreads();
                    if (reinterpret_cast<const volatile Phase8bCtx *>(sh.moe.raw + 16384u)->total_w_tasks > 0)
                    {
                        const auto *rt_experts = inv.runtime_layer
                            ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                        const float *pw_b = (inv.overlay != nullptr && inv.overlay->preweight_route_slots != 0u)
                            ? inv.routing_weights_out : nullptr;
#pragma unroll 1
                        for (;;)
                        {
                            const int lane = retained_prefill::localTid() & 31;
                            const auto &ctx = *reinterpret_cast<const volatile Phase8bCtx *>(sh.moe.raw + 16384u);
                            std::uint32_t w_task = 0u;
                            if (lane == 0)
                                w_task = atomicAdd(&reinterpret_cast<std::uint32_t *>(sptr(15))[5], 1u);
                            w_task = retained_prefill::ptxShflIdx32(w_task, 0);
                            if (w_task >= static_cast<std::uint32_t>(ctx.total_w_tasks))
                                break;
                            const int strips_per_exp = ctx.strips_per_exp;
                            const int local_e = static_cast<int>(w_task) / strips_per_exp;
                            const int strip   = static_cast<int>(w_task) - local_e * strips_per_exp;
                            const int32_t eid = reinterpret_cast<const std::int32_t *>(sptr(14))[ctx.n_cta_act + local_e];
                            const auto *e_off = reinterpret_cast<const std::uint32_t *>(sptr(13));
                            const std::uint32_t start_row = e_off[eid];
                            const int cnt = static_cast<int>(e_off[eid + 1] - start_row);
                            const DeviceNativeQuantisedMatrixDesc d_desc = rt_experts ? rt_experts[eid].down : inv.direct_down_descs[eid];
                            const int Fr = inv.routed_intermediate;
                            const int blocks = Fr >> 5;
                            retained_prefill::warp32RoutedDownQ20Dp4a<4, 64>(
                                sh.moe,
                                reinterpret_cast<const uint64_t *>(d_desc.payload),
                                static_cast<const uint16_t *>(d_desc.scales),
                                reinterpret_cast<const int8_t *>(sptr(22)) + static_cast<std::size_t>(start_row) * Fr,
                                reinterpret_cast<const float *>(sptr(23)) + static_cast<std::size_t>(start_row) * blocks,
                                reinterpret_cast<const std::int32_t *>(sptr(16)) + start_row,
                                inv.route_partials,
                                pw_b,
                                cnt,
                                strip * 64,
                                inv.top_k,
                                inv.hidden,
                                blocks);
                        }
                    }
                    __syncthreads();
                }
            }
        }
        grid_sync();

        // Phase 9: Deterministic RouteFold + SharedGateAdd (FoldAndCombine) OR TieredOverlay RouteSlots publication
        // (Phase 8 RoutedDownScatter already fused `preweight_route_slots`, and Phase 4b already ran `phasePeerRouteBeginEarly`!)
        if (inv.overlay != nullptr)
        {
            if (inv.overlay->skip_nonlocal_zero == 0u)
                mapped_overlay::phasePublishRouteSlotsAndPeerBegin(inv.overlay, live_rows);
            if (inv.overlay->peer_route_publish != nullptr)
            {
                if (inv.overlay->skip_nonlocal_zero == 0u)
                    grid_sync();
                mapped_overlay::phasePeerRoutePublishPayload(inv.overlay);
                grid_sync();
                mapped_overlay::phasePeerRoutePublishFinish(inv.overlay);
            }
        }
        else
        {
            const int tid = retained_prefill::localTid();
            auto *sh_gate_fac = reinterpret_cast<float *>(sptr(10));
            const std::uint8_t *local_mask = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                : inv.direct_local_mask;
            const int hidden4 = inv.hidden >> 2;
            const int total_v4 = live_rows * hidden4;
            const int total_threads = num_ctas * 256;
            const bool has_shared = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
#pragma unroll 1
            for (int vidx = cta_id * 256 + tid; vidx < total_v4; vidx += total_threads)
            {
                const int row = vidx / hidden4;
                const int col4 = vidx - row * hidden4;
                const int col = col4 << 2;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                const std::size_t r_slot_base = static_cast<std::size_t>(row) * inv.top_k;
                if constexpr (!kCompat)
                {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
                    if (false)
#else
                    if (inv.top_k == 8 || inv.top_k == 10)
#endif
                    {
                        // 4/5-way MLP prefetching in 2 exact half-waves (0..half-1 then half..top_k-1), preserving exact ascending FP32 fold order!
                        const int half_k = inv.top_k >> 1;
#pragma unroll 1
                        for (int base = 0; base < inv.top_k; base += half_k)
                        {
                            float w[5], p0[5], p1[5], p2[5], p3[5];
                            bool ok[5];
#pragma unroll
                            for (int j = 0; j < 5; ++j)
                            {
                                const int sl = base + j;
                                ok[j] = (j < half_k);
                                if (ok[j] && local_mask != nullptr)
                                {
                                    // Coherent direct read (never __ldg): routing_indices_out written in Phase 4b!
                                    const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[r_slot_base + sl]);
                                    ok[j] = (__ldg(local_mask + eid) != 0u);
                                }
                                if (ok[j])
                                {
                                    w[j] = inv.routing_weights_out[r_slot_base + sl];
                                    const float *pp = inv.route_partials + (r_slot_base + sl) * inv.hidden + col;
                                    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                                        : "=f"(p0[j]), "=f"(p1[j]), "=f"(p2[j]), "=f"(p3[j]) : "l"(pp));
                                }
                            }
#pragma unroll
                            for (int j = 0; j < 5; ++j)
                            {
                                if (ok[j])
                                {
                                    s0 = __fadd_rn(s0, __fmul_rn(w[j], p0[j]));
                                    s1 = __fadd_rn(s1, __fmul_rn(w[j], p1[j]));
                                    s2 = __fadd_rn(s2, __fmul_rn(w[j], p2[j]));
                                    s3 = __fadd_rn(s3, __fmul_rn(w[j], p3[j]));
                                }
                            }
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int slot = 0; slot < inv.top_k; ++slot)
                        {
                            if (local_mask != nullptr)
                            {
                                const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[r_slot_base + slot]);
                                if (local_mask[eid] == 0u)
                                    continue;
                            }
                            const float w = inv.routing_weights_out[r_slot_base + slot];
                            const float *pp = inv.route_partials + (r_slot_base + slot) * inv.hidden + col;
                            float p0, p1, p2, p3;
                            asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                                : "=f"(p0), "=f"(p1), "=f"(p2), "=f"(p3) : "l"(pp));
                            s0 = __fadd_rn(s0, __fmul_rn(w, p0));
                            s1 = __fadd_rn(s1, __fmul_rn(w, p1));
                            s2 = __fadd_rn(s2, __fmul_rn(w, p2));
                            s3 = __fadd_rn(s3, __fmul_rn(w, p3));
                        }
                    }
                }
                else
                {
#pragma unroll 1
                    for (int slot = 0; slot < inv.top_k; ++slot)
                    {
                        if (local_mask != nullptr)
                        {
                            const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[r_slot_base + slot]);
                            if (local_mask[eid] == 0u)
                                continue;
                        }
                        const float w = inv.routing_weights_out[r_slot_base + slot];
                        const float *pp = inv.route_partials + (r_slot_base + slot) * inv.hidden + col;
                        float p0, p1, p2, p3;
                        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                            : "=f"(p0), "=f"(p1), "=f"(p2), "=f"(p3) : "l"(pp));
                        s0 = __fadd_rn(s0, __fmul_rn(w, p0));
                        s1 = __fadd_rn(s1, __fmul_rn(w, p1));
                        s2 = __fadd_rn(s2, __fmul_rn(w, p2));
                        s3 = __fadd_rn(s3, __fmul_rn(w, p3));
                    }
                }
                const std::size_t out_off = static_cast<std::size_t>(row) * inv.hidden + col;
                // Skip unread internal `routed_out` DRAM store on specialized shards when `combined_out` is populated
                // (mirrors ROCm `MoEIntermediateShardROCmPrefillHCFFNStage.inc:491`, saving 5.24 MB/L at M=512).
                if (inv.routed_out != nullptr && (kCompat || inv.combined_out == nullptr))
                {
                    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                        :: "l"(inv.routed_out + out_off), "f"(s0), "f"(s1), "f"(s2), "f"(s3));
                }
                if (has_shared)
                {
                    const float sg = sh_gate_fac[row];
                    const float4 shv = *reinterpret_cast<const float4 *>(inv.shared_output + out_off);
                    s0 = __fadd_rn(s0, __fmul_rn(sg, shv.x));
                    s1 = __fadd_rn(s1, __fmul_rn(sg, shv.y));
                    s2 = __fadd_rn(s2, __fmul_rn(sg, shv.z));
                    s3 = __fadd_rn(s3, __fmul_rn(sg, shv.w));
                }
                asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                    :: "l"(inv.combined_out + out_off), "f"(s0), "f"(s1), "f"(s2), "f"(s3));
            }
        }
    }
} // namespace llaminar2::cuda::retained_prefill_hc_ffn
