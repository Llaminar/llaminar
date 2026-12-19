/**
 * @file CUDAGroupedSwiGLUEpilogue.cuh
 * @brief Original CTA-local SwiGLU/Q8 epilogue for grouped expert Gate/Up tiles.
 *
 * The projection producer joins the two FP32 banks before handing the tile to
 * the caller. Keeping nonlinear publication in the launching kernel avoids
 * mixing the format-dependent MMA and nonlinear lifetimes in a linked leaf.
 */
#pragma once

#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "CUDAMoEGroupedPrefillKernels.h"
#include <cuda_runtime.h>

namespace llaminar2::cuda::moe
{
    /** @brief Number of values materialized per canonical Q8 activation scale. */
    inline constexpr int kGroupedSwiGLUBlockValues = 32;

    /**
     * @brief Publish the grouped clamped SwiGLU K32 bytes from joined Gate/Up projections.
     * @tparam ColumnsPerBlock Output stripe width of the exact selected tile.
     * @tparam Warps CTA warp count, retaining one warp per K32 nonlinear task.
     * @param shared_projections Completed CTA-owned FP32 Gate/Up banks.
     * @param column_tile Exact original output stripe.
     * @param grouped_row_base First compact route coordinate of the tile.
     * @param active_rows Actual positive rows owned by this tile, excluding its tail.
     * @param N Original projection output width.
     * @param swiglu_limit Original model-authored clamping operand.
     * @param swiglu_int8,swiglu_scales Original canonical activation outputs.
     */
    template<int ColumnsPerBlock, int Warps>
    __device__ __forceinline__ void publishGroupedParallelGateUpActivation(const float *shared_projections,
        int column_tile, int grouped_row_base, int active_rows, int N, float swiglu_limit,
        int8_t *swiglu_int8, float *swiglu_scales)
    {
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        constexpr int kQuantBlocksPerCta = ColumnsPerBlock / kGroupedSwiGLUBlockValues;
        const int output_blocks_per_row =
            (N + kGroupedSwiGLUBlockValues - 1) / kGroupedSwiGLUBlockValues;
        const int quantization_tasks = active_rows * kQuantBlocksPerCta;
        for (int task = warp; task < quantization_tasks;
             task += Warps)
        {
            const int local_row = task / kQuantBlocksPerCta;
            const int local_quant_block = task % kQuantBlocksPerCta;
            const int quant_column =
                column_tile * ColumnsPerBlock +
                local_quant_block * kGroupedSwiGLUBlockValues + lane;
            const bool quant_column_active = quant_column < N;
            const int fragment_index =
                local_row * ColumnsPerBlock +
                local_quant_block * kGroupedSwiGLUBlockValues + lane;
            const float gate = quant_column_active
                                   ? shared_projections[fragment_index]
                                   : 0.0f;
            const float up = quant_column_active
                                 ? shared_projections[
                                       kGroupedImmaTileRows * ColumnsPerBlock + fragment_index]
                                 : 0.0f;
            // Grouping and the weight codebook must not select a different
            // activation program. Reuse the serial decode contract so every
            // supported weight format publishes the same SwiGLU FP32 word.
            const float value = quant_column_active
                                    ? llaminar2::device_swiglu_contract::
                                          swigluValue(gate, up, swiglu_limit)
                                    : 0.0f;

            float abs_value = llaminar2::device_q8_activation_contract::maximumAbsoluteValue(value, 0.0f);
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
            {
                abs_value = llaminar2::device_q8_activation_contract::maximumAbsoluteValue(
                    abs_value,
                    __shfl_xor_sync(0xffffffffu, abs_value, mask));
            }

            const float scale =
                llaminar2::device_q8_activation_contract::scale(abs_value);
            if (quant_column_active)
            {
                const int grouped_row = grouped_row_base + local_row;
                if (lane == 0)
                {
                    swiglu_scales[
                        static_cast<size_t>(grouped_row) *
                            output_blocks_per_row +
                        column_tile * kQuantBlocksPerCta +
                        local_quant_block] = scale;
                }
                swiglu_int8[
                    static_cast<size_t>(grouped_row) * N + quant_column] =
                    static_cast<int8_t>(
                        llaminar2::device_q8_activation_contract::quantize(
                            value,
                            scale));
            }
        }
    }

} // namespace llaminar2::cuda::moe
