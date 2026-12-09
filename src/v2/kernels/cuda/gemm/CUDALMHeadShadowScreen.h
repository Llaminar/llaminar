/**
 * @file CUDALMHeadShadowScreen.h
 * @brief CUDA sm_86 kernels for Track 70 Certified Q4_0_L2opt M=1 LMHead Shadow Screening.
 *
 * Implements the backend-symmetric CUDA execution half of
 * `LMHeadShadowScreenContract.h`:
 *   1. Cold startup builder (`cudaLMHeadShadow_buildWeights`): transposes native
 *      block-major Q8_0 / Q6_K weights to row-major Pass 2 storage, fits 5-iteration
 *      L2-optimal Q4_0_L2opt block-major shadow weights, and computes FP64 outward-rounded
 *      FP16 Cauchy-Schwarz + IEEE-754 rounding radii (`shadow_radii`).
 *   2. Hot Pass 1 + Seed 1 (`cudaLMHeadShadow_pass1AndSeed1`): coalesced streaming
 *      Q4_0_L2opt upper-bound sweep + matched blk32-Q8 activation norm + exact 0-ULP
 *      Seed 1 native row evaluation -> `(seed_val, __int_as_float(vocab_offset + seed_idx))`.
 *   3. Hot Compact + Pass 2 (`cudaLMHeadShadow_compactAndRefine`): warp-aggregated
 *      survivor compaction against global gathered seed `tau*` + bounded persistent
 *      row-major native Q8_0 / Q6_K exact 0-ULP evaluation + shard-local argmax.
 *
 * All hot-path launches are 100% CUDA Graph capture-safe (exact non-null streams,
 * zero host syncs/readbacks, zero dynamic allocations, self-resetting retire counters,
 * zero register spills on sm_86).
 */

#pragma once

#include <cstdint>
#include <optional>

#include "kernels/common/LMHeadShadowScreenContract.h"
#include "kernels/common/NativeQuantisedScaleLoad.h"

namespace llaminar2::cuda
{
    /**
     * @brief Build Q4_0_L2opt shadow weights, outward FP16 radii, and row-major native Pass 2 planes.
     *
     * Runs cold at model startup on @p raw_stream (never during graph capture).
     *
     * @param src_payload Block-major native Q8_0 (`[bpr, N, 32]`) or Q6_K (`[bpr, N, 24]`) payload.
     * @param src_meta    Block-major native metadata planes (Q8_0 FP16 scales, Q6_K coded or per-block).
     * @param dst         Mutable view into the PMA-admitted 256B-aligned shadow slab.
     * @param cuda_device_id Owning CUDA device ordinal.
     * @param raw_stream  Exact non-null, non-legacy, non-per-thread CUDA stream.
     * @return true on successful async submission; false on invalid arguments or CUDA error.
     */
    bool cudaLMHeadShadow_buildWeights(
        const std::uint8_t *src_payload,
        const ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes &src_meta,
        const ::llaminar2::LMHeadShadowMutableDeviceView &dst,
        int cuda_device_id,
        void *raw_stream);

    /**
     * @brief Execute Pass 1 (Q4_0_L2opt upper bounds + argmax) and Seed 1 (exact native evaluation).
     *
     * Writes `[1, 2]` `(seed_val, __int_as_float(vocab_offset + seed_local_idx))` to @p d_seed_pair_out
     * and resets `d_control[kLMHeadShadowCtrlSurvivorCount] = 0` inside Seed 1 (no cudaMemsetAsync).
     *
     * @param d_A_int8    Blockwise-32 Q8 activation (`[K]`, identical to canonical 1-pass LMHead).
     * @param d_scales_A  Blockwise-32 FP32 activation scales (`[K/32]`).
     * @param shadow      Immutable device view of materialized shadow + row-major native slab.
     * @param ws          Pre-bound workspace pointers (`d_ub`, `d_survivor_ids`, `d_control`, partials).
     * @param vocab_offset Global vocabulary offset for this shard.
     * @param d_seed_pair_out Output `[2]` FP32 `(seed_val, __int_as_float(global_id))`.
     * @param cuda_device_id Owning CUDA device ordinal.
     * @param raw_stream  Exact non-null CUDA stream.
     * @return 1 if launched, 0 if canonical schedule unsupported, -1 on contract or CUDA error.
     */
    int cudaLMHeadShadow_pass1AndSeed1(
        const std::int8_t *d_A_int8,
        const float *d_scales_A,
        const ::llaminar2::LMHeadShadowDeviceView &shadow,
        const ::llaminar2::LMHeadShadowLaunchWorkspace &ws,
        int vocab_offset,
        float *d_seed_pair_out,
        int cuda_device_id,
        void *raw_stream);

    /**
     * @brief Execute Compact (against global gathered seed `tau*`) and Pass 2 (exact 0-ULP native refine).
     *
     * Writes `[1, 2]` `(best_val, __int_as_float(best_global_id))` to @p d_final_pair_out.
     * Guaranteed bit-identical (`0-ULP`, `memcmp == 0`) to canonical 1-pass M=1 LMHead + shard-local argmax.
     *
     * @param d_A_int8              Blockwise-32 Q8 activation (`[K]`).
     * @param d_scales_A            Blockwise-32 FP32 activation scales (`[K/32]`).
     * @param d_gathered_seed_pairs FP32 buffer containing `seed_participants` gathered `(val, gid)` pairs
     *                              starting at float offset @p gather_offset_floats.
     * @param seed_participants     Number of TP shards contributing seed pairs (`>= 1`).
     * @param gather_offset_floats  Float offset into @p d_gathered_seed_pairs (`0` for TP=1).
     * @param shadow                Immutable device view of materialized shadow + row-major native slab.
     * @param ws                    Pre-bound workspace pointers.
     * @param vocab_offset          Global vocabulary offset for this shard.
     * @param d_final_pair_out      Output `[2]` FP32 `(best_val, __int_as_float(best_global_id))`.
     * @param cuda_device_id        Owning CUDA device ordinal.
     * @param raw_stream            Exact non-null CUDA stream.
     * @return 1 if launched, 0 if canonical schedule unsupported, -1 on contract or CUDA error.
     */
    int cudaLMHeadShadow_compactAndRefine(
        const std::int8_t *d_A_int8,
        const float *d_scales_A,
        const float *d_gathered_seed_pairs,
        int seed_participants,
        int gather_offset_floats,
        const ::llaminar2::LMHeadShadowDeviceView &shadow,
        const ::llaminar2::LMHeadShadowLaunchWorkspace &ws,
        int vocab_offset,
        float *d_final_pair_out,
        int cuda_device_id,
        void *raw_stream);

} // namespace llaminar2::cuda
