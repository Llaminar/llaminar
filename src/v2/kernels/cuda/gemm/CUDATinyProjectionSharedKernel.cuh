/**
 * @file CUDATinyProjectionSharedKernel.cuh
 * @brief Shared-operand floating projection with the canonical 256-part FP32 tree.
 *
 * A CTA stages eight native weight rows and a small tile of FP32 activation
 * rows. Eight column-owning warps reuse those operands without changing any
 * multiply-add, partial accumulator, or reduction edge from serial projection.
 * The kernel owns only CTA-local storage: model weights, activations and
 * outputs remain in their existing persistent allocations.
 * This header defines physical candidates, not their dispatch/economy policy.
 */
#pragma once

#include "kernels/common/FloatingProjectionRows.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <type_traits>

namespace llaminar2::cuda::detail
{
/**
 * @brief Device addresses of the matrices of up to eight projections, passed by value.
 *
 * The addresses are fixed when a graph is recorded, so they travel in the launch
 * arguments. A table in device memory would need a kernel of its own to fill it.
 */
struct TinyProjectionPointers
{
    static constexpr int kMaxBatch = 8;
    const float *A[kMaxBatch]; ///< Activations [M,K].
    const float *B[kMaxBatch]; ///< Weights [N,K] in their native type.
    float *C[kMaxBatch];       ///< Disjoint FP32 outputs [M,N].
};

/**
 * @brief Expand a persistent native floating weight without changing its bits.
 * @tparam Weight Native FP32, FP16 or BF16 storage type.
 * @param value One element loaded from the unchanged model weight allocation.
 * @return The exact FP32 expansion of a finite native weight.
 */
template<class Weight>
__device__ __forceinline__ float tinyProjectionWeight(Weight value)
{
    static_assert(std::is_same_v<Weight, float> || std::is_same_v<Weight, __half> ||
                  std::is_same_v<Weight, __nv_bfloat16>);
    if constexpr (std::is_same_v<Weight, float>)
        return value;
    else if constexpr (std::is_same_v<Weight, __half>)
        return __half2float(value);
    else
        // BF16 is the high half of an FP32 bit pattern. Keep this expression
        // visible to the compiler when scheduling tile loads. CUDA's BF16
        // helper uses inline PTX (a mov on Ampere); that opaque form was exact
        // but materially slower in the captured shared-operand tournament.
        return __uint_as_float(static_cast<unsigned int>(__bfloat16_as_ushort(value)) << 16);
}

/**
 * @brief Complete generic interval observation before the shared numeric body.
 * @tparam Width Unchanged compiled physical row tile.
 * @tparam Rows Immutable compact prefix/request or original interval argument.
 * @param rows Borrowed original publication and geometry descriptor.
 * @param first Original physical tile origin. @param physical Original matrix M.
 * @return One compact tile bound/mask; tensor and scratch strides are unchanged.
 * @details Compact legacy arguments retain their existing direct resolver. For
 * full interval work, thread zero alone validates the original publications and
 * derives one CTA-local mask. Its publication barrier completes that metadata
 * phase before any operand or accumulator lifetime. The mask is a temporary
 * projection of original state, never another live-count owner or GPU transfer.
 * Empty CTAs return together after this boundary without tensor/scratch writes.
 */
template<int Width,class Rows>
__device__ __forceinline__ auto resolveTinyProjectionRows(
    const Rows& rows,int first,int physical)
{
    if constexpr (std::is_same_v<Rows,FloatingProjectionRows>)
    {
        __shared__ unsigned int interval_mask;
        if (threadIdx.x == 0)
            interval_mask = rows.template nativeTile<Width>(first,physical).mask;
        __syncthreads();
        return FloatingProjectionMaskTile{interval_mask};
    }
    else
        return rows.template nativeTile<Width>(first,physical);
}

/**
 * @brief Project a row/column tile while preserving every serial FP32 operation.
 *
 * Lane L owns eight independent partials, corresponding to the original block
 * threads L, L+32, ..., L+224. Each partial visits K with stride 256. Staging
 * changes which threads fetch operands, never their arithmetic ownership.
 * Register reductions reproduce strides 128/64/32; warp shuffles reproduce
 * strides 16/8/4/2/1. This is consequently byte-compatible with both the serial
 * block projection and the one-output-per-warp projection.
 *
 * All threads participate in both barriers, even for ragged M/N tiles. The
 * first publishes the freshly loaded operands; the second prevents a fast
 * warp from overwriting the tile while a neighbor is still computing. A K
 * tail skips the absent multiply-add instead of introducing padded arithmetic.
 *
 * @tparam Weight Native persistent weight element type, not activation precision.
 * @tparam RowsPerCTA Compiled physical row tile: 2, 4 or 8.
 * @tparam Activation Physical FP32 or FP16 activation element, widened before arithmetic.
 * @tparam Rows Compact prefix/request or original interval argument selected at recording.
 * @param operands Device addresses of each projection; weights are native Weight matrices.
 * @param m Positive activation row count.
 * @param n Positive projection column count.
 * @param k Positive reduction width, including unaligned tails.
 * @pre Launch exactly 256 threads on an explicit non-null stream, with grid
 *      (ceil(N/8),ceil(M/RowsPerCTA),batch_count). The matrices
 *      must be prepared, admitted, and alive for the complete captured replay.
 */
template<class Weight, int RowsPerCTA, class Activation = float,
         class Rows = FloatingProjectionPrefixRows>
__global__ __launch_bounds__(256, 2) void sharedTinyProjectionKernel(
    const __grid_constant__ TinyProjectionPointers operands, int m, int n, int k, const __grid_constant__ Rows row_range)
{
    static_assert(RowsPerCTA == 2 || RowsPerCTA == 4 || RowsPerCTA == 8);
    constexpr int warp_width = 32;
    constexpr int columns_per_cta = 8;
    constexpr int arithmetic_parts = 256;
    constexpr int parts_per_lane = arithmetic_parts / warp_width;

    __shared__ float activation_tile[RowsPerCTA][arithmetic_parts];
    __shared__ float weight_tile[columns_per_cta][arithmetic_parts];
    const int lane = static_cast<int>(threadIdx.x) % warp_width;
    const int column = static_cast<int>(threadIdx.x) / warp_width;
    const int first_row = static_cast<int>(blockIdx.y) * RowsPerCTA;
    // Whole inactive CTAs retire before operand loads or barriers. Partial
    // tiles retain neutral lanes and the exact established reduction tree.
    // Only this compact bound/mask survives into arithmetic. Legacy prefixes
    // retain their original unconditional neutral-tail multiply/reduction body;
    // explicit request/interval holes are retired with their original offsets.
    const auto authored = resolveTinyProjectionRows<RowsPerCTA>(row_range, first_row, m);
    if (authored.empty()) return;
    const int first_column = static_cast<int>(blockIdx.x) * columns_per_cta;
    const Activation *a = reinterpret_cast<const Activation *>(operands.A[blockIdx.z]);
    const Weight *b = reinterpret_cast<const Weight *>(operands.B[blockIdx.z]);
    float *c = operands.C[blockIdx.z];
    float partials[RowsPerCTA][parts_per_lane] = {};

    // The public width is a positive signed int. An unsigned induction value
    // can advance beyond its final partial tile without overflowing at INT_MAX;
    // the last valid address and every arithmetic guard still use the exact K.
    for (unsigned int start = 0; start < static_cast<unsigned int>(k); start += arithmetic_parts)
    {
        const unsigned int load_k = start + threadIdx.x;
        // Each operand element is fetched once per tile. Inactive output tails
        // still stage neutral storage so every warp can obey the same barriers.
        #pragma unroll
        for (int row = 0; row < RowsPerCTA; ++row)
            activation_tile[row][threadIdx.x] = authored.contains(row) && load_k < static_cast<unsigned int>(k)
                ? tinyProjectionWeight(a[static_cast<size_t>(first_row + row) * k + load_k]) : 0.0f;
        #pragma unroll
        for (int col = 0; col < columns_per_cta; ++col)
            weight_tile[col][threadIdx.x] = first_column + col < n && load_k < static_cast<unsigned int>(k)
                ? tinyProjectionWeight(b[static_cast<size_t>(first_column + col) * k + load_k])
                : 0.0f;
        __syncthreads();

        // On sm_120/121 the original full unroll is one register over the
        // two-block budget, because the masked form keeps the authored-row
        // mask live across the loop. There, every row executes the unmasked
        // expression. Rows outside the authored set were staged as 0.0f above,
        // and the final reduction skips their partials, so they never reach an
        // output. Authored rows execute exactly the original unmasked
        // multiply-add, and so keep the same contraction and bytes as every
        // other architecture. Other architectures keep the original schedule.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        #pragma unroll
        for (int part = 0; part < parts_per_lane; ++part)
        {
            const int tile_k = lane + part * warp_width;
            if (start + tile_k < static_cast<unsigned int>(k))
            {
                const float weight = weight_tile[column][tile_k];
                #pragma unroll
                for (int row = 0; row < RowsPerCTA; ++row)
                    partials[row][part] += activation_tile[row][tile_k] * weight;
            }
        }
#else
        #pragma unroll
        for (int part = 0; part < parts_per_lane; ++part)
        {
            const int tile_k = lane + part * warp_width;
            if (start + tile_k < static_cast<unsigned int>(k))
            {
                const float weight = weight_tile[column][tile_k];
                #pragma unroll
                for (int row = 0; row < RowsPerCTA; ++row)
                {
                    if constexpr (Rows::masksTileArithmetic)
                    {
                        if (authored.contains(row))
                            partials[row][part] += activation_tile[row][tile_k] * weight;
                    }
                    else
                        partials[row][part] += activation_tile[row][tile_k] * weight;
                }
            }
        }
#endif
        __syncthreads();
    }

    #pragma unroll
    for (int row = 0; row < RowsPerCTA; ++row)
    {
        if constexpr (Rows::masksTileArithmetic)
            if (!authored.contains(row)) continue;
        // Keep the same partial pairings as the legacy block reduction. Do not
        // collapse the eight accumulators or use an order-dependent atomic sum.
        #pragma unroll
        for (int stride = parts_per_lane / 2; stride > 0; stride >>= 1)
        {
            #pragma unroll
            for (int part = 0; part < stride; ++part)
                partials[row][part] += partials[row][part + stride];
        }
        float result = partials[row][0];
        #pragma unroll
        for (int stride = warp_width / 2; stride > 0; stride >>= 1)
            result += __shfl_down_sync(0xffffffffu, result, stride);
        if (lane == 0 && authored.contains(row) && first_column + column < n)
            c[static_cast<size_t>(first_row + row) * n + first_column + column] = result;
    }
}
} // namespace llaminar2::cuda::detail
