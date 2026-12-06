/**
 * @file CUDAResidentFixedKDoubleTile.cuh
 * @brief Resident BF16-weight/FP32-activation fixed-K FP64 matrix leaf.
 * Uses eight shared fixed-K partitions in FP64, then rounds each partition
 * and folds in FP32 order. This is not the original FP32 chain or half-RNE
 * arithmetic. The caller must bind the corresponding prefix-cache identity.
 */
#pragma once

#include "kernels/common/FixedKProjectionContract.h"
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::resident_fixed_k_double
{
namespace contract = llaminar2::fixed_k_projection;
constexpr unsigned rows = 16, columns = 32, kBlock = contract::kHalfMMABlockWidth;
static_assert(kBlock == 64);

/** @brief CTA-exclusive typed K64 bank, laid out for eight independent 8×8 fragments. */
struct Scratch
{
    float a[rows][kBlock];
    std::uint16_t b[columns][kBlock];
};
static_assert(sizeof(Scratch) == 8192);

/** @brief One warp's original (A row, B column) in a 256-thread tile. */
__device__ __forceinline__ void mma(double &d0, double &d1, double a, double b)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Lane i owns A[i/4][i%4], B[i%4][i/4], and C[i/4][2*(i%4)+{0,1}].
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+d"(d0), "+d"(d1) : "d"(a), "d"(b));
#else
    __trap(); // The host never admits this policy on a target without native MMA.
#endif
}

/** @brief One original participant-local matrix view, optionally a strided group. */
struct Projection
{
    const float *activation;
    const void *weight;
    float *output;
    unsigned columns, reduction, activation_stride, output_stride;
};

/** @brief Same application FP32 inputs, native BF16 weights and no wider persistent state. */
__device__ __forceinline__ void bf16Tile(const Projection &p,
    unsigned firstRow, unsigned liveRows, unsigned firstColumn, Scratch &bank)
{
    const auto *weights = static_cast<const std::uint16_t *>(p.weight);
    const unsigned n = p.columns, k = p.reduction;
    const unsigned tid = threadIdx.x, warp = tid / 32u, lane = tid % 32u;
    const unsigned row = warp / 4u * 8u + lane / 4u;
    const unsigned bCol = warp % 4u * 8u + lane / 4u;
    const unsigned cCol = warp % 4u * 8u + (lane % 4u) * 2u;
    const unsigned kLane = lane % 4u;
    const auto blocks = contract::halfMMABlocks(static_cast<int>(k));
    float f0 = 0.0f, f1 = 0.0f;
    for (int partition = 0; partition < contract::kPartitions; ++partition)
    {
        double d0 = 0.0, d1 = 0.0;
        for (int kb = contract::partitionBegin(partition, blocks);
             kb < contract::partitionBegin(partition + 1, blocks); ++kb)
        {
            for (unsigned i = tid; i < rows * kBlock; i += 256u)
            {
                const unsigned r = i / kBlock, x = i % kBlock;
                const unsigned d = static_cast<unsigned>(kb) * kBlock + x;
                bank.a[r][x ^ ((r & 7u) * 4u)] = r < liveRows && d < k
                    ? p.activation[static_cast<std::size_t>(firstRow + r) * p.activation_stride + d] : 0.0f;
            }
            for (unsigned i = tid; i < columns * kBlock; i += 256u)
            {
                const unsigned c = i / kBlock, x = i % kBlock;
                const unsigned d = static_cast<unsigned>(kb) * kBlock + x;
                const unsigned col = firstColumn + c;
                bank.b[c][x ^ ((c & 7u) * 8u)] = col < n && d < k
                    ? weights[static_cast<std::size_t>(col) * k + d] : std::uint16_t{0};
            }
            __syncthreads();
#pragma unroll
            for (unsigned unit = 0; unit < kBlock / 4u; ++unit)
            {
                const unsigned x = unit * 4u + kLane;
                const float fA = bank.a[row][x ^ ((row & 7u) * 4u)];
                const float fB = __uint_as_float(static_cast<std::uint32_t>(bank.b[bCol][x ^ ((bCol & 7u) * 8u)]) << 16);
                double a, b;
                asm("cvt.f64.f32 %0, %1;" : "=d"(a) : "f"(fA));
                asm("cvt.f64.f32 %0, %1;" : "=d"(b) : "f"(fB));
                mma(d0, d1, a, b);
            }
            __syncthreads();
        }
        const float u0 = __double2float_rn(d0), u1 = __double2float_rn(d1);
        f0 = partition == 0 ? u0 : __fadd_rn(f0, u0);
        f1 = partition == 0 ? u1 : __fadd_rn(f1, u1);
    }
    if (row < liveRows)
    {
        const auto base = static_cast<std::size_t>(firstRow + row) * p.output_stride + firstColumn;
        if (firstColumn + cCol < n) p.output[base + cCol] = f0;
        if (firstColumn + cCol + 1 < n) p.output[base + cCol + 1] = f1;
    }
}
}
