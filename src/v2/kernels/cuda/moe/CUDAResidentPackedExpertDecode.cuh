/**
 * @file CUDAResidentPackedExpertDecode.cuh
 * @brief Participant-local M1 Gate/Up and Down roles for a resident CUDA expert program.
 *
 * The decoder reads the same admitted original descriptors as standalone MoE.
 * Each tile processes one live local or shared expert and one output-column
 * stripe. The caller owns materialized K32 input and output slots and orders
 * the roles with its own grid barriers. These leaves never submit kernels or
 * select work from the capacity of an arena.
 */
#pragma once

#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "CUDAExpertDecodeSwiGLUK32.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace llaminar2::cuda::moe
{
    /** @brief The resident CUDA M1 tile has eight independent K-partition warps. */
    inline constexpr unsigned kResidentExpertDecodeThreads = 256u;
    /** @brief Each warp traverses the same live 32-column interval for its own K partition. */
    inline constexpr unsigned kResidentExpertDecodeColumns = 32u;
    /** @brief Exchange exact completed expert values or preweighted original top-k contributions. */
    enum class ResidentExpertDecodeDownPublication : std::uint8_t
    {
        UnweightedPartial, ///< Raw shared projection or a routed F shard before the cohort fold.
        PreweightedRoute,
        PreweightedTile, ///< CTA-local 32 columns for direct ordered folding; never materialize a route bank.
        PreweightedOrderedGroupedRoute, ///< Preserve ordered split-K even when the ordinary singleton uses a single K32 chain.
    };

    /** @brief CTA-owned operands and one ascending window of the existing ordered K partitions. */
    struct ResidentExpertDecodeScratch
    {
        const std::int8_t *inputCodes;
        const float *inputScales;
        struct DownOutput { float *values; ResidentExpertDecodeDownPublication kind; } output;
        int column;
        float scalar; ///< Original Down route coefficient.
        float first[kResidentExpertDecodeThreads / 32u][kResidentExpertDecodeColumns];
        float second[kResidentExpertDecodeThreads / 32u][kResidentExpertDecodeColumns];
    };

    /**
     * @brief Publish the two original ordered projections into warp zero's CTA scratch rows.
     * @param gate, up Exact original compatible packed operand pair.
     * @param scratch Joined input binding and temporary K partitions.
     * @details Each owner lane retains its own final Gate/Up pair. The parent
     * performs the complete nonlinear warp collective without a device-call ABI.
     */
    __device__ void executeResidentExpertDecodeGateUpTile(const DeviceNativeQuantisedMatrixDesc &gate,
        const DeviceNativeQuantisedMatrixDesc &up, ResidentExpertDecodeScratch &scratch);

    /** @brief Device-link leaf reads only its own CTA's ready Down operands and partition scratch. */
    __device__ void executeResidentExpertDecodeDownTile(const DeviceNativeQuantisedMatrixDesc &down,
        ResidentExpertDecodeScratch &scratch);

    /**
     * @brief Publish the original clamp-aware SwiGLU Q8 packet for one live M1 expert stripe.
     * @param gate, up Original source descriptors acquired in the current placement epoch.
     * @param inputCodes, inputScales Exact K32 hidden row and its original FP32 scales.
     * @param firstColumn Aligned first intermediate column of this live stripe.
     * @param operandLimit Original expert SwiGLU policy (zero if unclamped).
     * @param outputCodes, outputScales Original slot's complete SwiGLU bank; not a compact-tile base.
     * @param scratch CTA-exclusive scratch through the role's final join.
     * @pre Exactly @ref kResidentExpertDecodeThreads threads enter uniformly with the same descriptors.
     * @details Inter-partition arithmetic matches the original ordered decode split-K
     * producer and reducer. No descriptor or K-partial is copied to global memory.
     */
    __device__ __forceinline__ void publishResidentPackedExpertDecodeGateUpTile(
        const DeviceNativeQuantisedMatrixDesc &gate, const DeviceNativeQuantisedMatrixDesc &up,
        const std::int8_t *inputCodes, const float *inputScales, int firstColumn, float operandLimit,
        std::int8_t *outputCodes, float *outputScales, ResidentExpertDecodeScratch &scratch)
    {
        // A separate device-link call cannot pass the full tile descriptor
        // in registers. Use already CTA-owned shared backing, never a private
        // argument frame or a new persistent pointer array.
        if (threadIdx.x == 0u)
        {
            scratch.inputCodes = inputCodes;
            scratch.inputScales = inputScales;
            if (!outputCodes || reinterpret_cast<std::uintptr_t>(outputCodes) % 16u ||
                !outputScales || !isfinite(operandLimit) || operandLimit < 0.f) __trap();
            scratch.column = firstColumn;
        }
        __syncthreads();
        executeResidentExpertDecodeGateUpTile(gate, up, scratch);
        if (threadIdx.x < kResidentExpertDecodeColumns)
        {
            const auto lane = threadIdx.x;
            // Each lane reads its own completed word; no cross-lane handoff
            // precedes the original full-warp epilogue's synchronization.
            publishExpertDecodeSwiGLUK32(scratch.first[0][lane], scratch.second[0][lane],
                outputCodes + firstColumn, outputScales + firstColumn / 32, lane, operandLimit);
        }
        __syncthreads();
    }

    /**
     * @brief Materialize one complete live M1 Down stripe in the original slot.
     * @param down Original prepared Down descriptor for this exact expert.
     * @param inputCodes, inputScales SwiGLU packet bank after its grid-wide producer frontier.
     * @param firstColumn Aligned first model column in this live stripe.
     * @param publication Original unweighted shared or preweighted routed publication contract.
     * @param routeWeight Original router product factor (not used by the shared contract).
     * @param output Original FP32 slot base, or a CTA-local 32-column tile for PreweightedTile.
     * @param scratch CTA-exclusive storage reused only after all readers join.
     * @pre Exactly @ref kResidentExpertDecodeThreads threads enter uniformly for one live expert.
     */
    __device__ __forceinline__ void publishResidentPackedExpertDecodeDownTile(
        const DeviceNativeQuantisedMatrixDesc &down, const std::int8_t *inputCodes, const float *inputScales,
        int firstColumn, ResidentExpertDecodeDownPublication publication, float routeWeight,
        float *output, ResidentExpertDecodeScratch &scratch)
    {
        if (threadIdx.x == 0u)
        {
            scratch.inputCodes = inputCodes;
            scratch.inputScales = inputScales;
            scratch.output = {output, publication};
            scratch.column = firstColumn;
            scratch.scalar = routeWeight;
        }
        __syncthreads();
        executeResidentExpertDecodeDownTile(down, scratch);
    }
}
