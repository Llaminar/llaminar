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

namespace llaminar2::cuda::resident_fixed_k_double::wide
{
/**
 * @brief Register-blocked form of bf16Tile: 32 rows x 64 columns per 256-thread CTA.
 *
 * Every output element performs exactly the same arithmetic as bf16Tile: the
 * same eight fixed K64 partitions, the same aligned k4 groups issued to the
 * same m8n8k4 FP64 instruction in ascending K order from a zero accumulator,
 * one FP32 rounding per partition and the same FP32 partition fold. Only the
 * schedule changes: each warp owns a 2x2 block of 8x8 fragments, so every
 * converted A operand feeds two MMAs and every converted B operand feeds two,
 * and each staged weight serves 32 rows instead of 16. K64 blocks are staged
 * in two K32 halves so the CTA scratch stays 8192 bytes.
 */
constexpr unsigned rows = 32, columns = 64, kStage = 32;

/** @brief CTA-exclusive staged K32 operands; same footprint as Scratch. */
struct alignas(16) Scratch
{
    float a[rows][kStage];
    std::uint16_t b[columns][kStage];
};
static_assert(sizeof(Scratch) == 8192);

/** @brief One thread's share of one staged K32 slice: 4 activations and 8 weights. */
struct Stage
{
    float a[4];
    std::uint16_t b[8];
};

/** @brief Fetch stage @p s (K32 slice) into registers; exact zeros for absent rows/columns/K. */
__device__ __forceinline__ void fetch(Stage &st, const Projection &p, const std::uint16_t *weights, unsigned s,
    unsigned firstRow, unsigned liveRows, unsigned firstColumn, bool vector)
{
    const unsigned tid = threadIdx.x, n = p.columns, k = p.reduction, base = s * kStage;
    const unsigned r = tid / 8u, x4 = tid % 8u * 4u, c = tid / 4u, x8 = tid % 4u * 8u;
    const float *a = p.activation + static_cast<std::size_t>(firstRow + r) * p.activation_stride + base + x4;
    const auto *b = weights + static_cast<std::size_t>(firstColumn + c) * k + base + x8;
    const bool rowLive = r < liveRows, colLive = firstColumn + c < n;
    if (vector)
    {
        // k % 8 == 0 and 16-byte aligned bases: a stage is either fully inside K or fully outside.
        const bool inK = base + x4 < k;
        const float4 va = rowLive && inK ? *reinterpret_cast<const float4 *>(a) : make_float4(0.f, 0.f, 0.f, 0.f);
        st.a[0] = va.x; st.a[1] = va.y; st.a[2] = va.z; st.a[3] = va.w;
        const uint4 vb = colLive && base + x8 < k ? *reinterpret_cast<const uint4 *>(b) : make_uint4(0u, 0u, 0u, 0u);
        const std::uint32_t w[4] = {vb.x, vb.y, vb.z, vb.w};
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i)
        {
            st.b[2 * i] = static_cast<std::uint16_t>(w[i] & 0xffffu);
            st.b[2 * i + 1] = static_cast<std::uint16_t>(w[i] >> 16);
        }
        return;
    }
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i)
        st.a[i] = rowLive && base + x4 + i < k ? a[i] : 0.0f;
#pragma unroll
    for (unsigned i = 0; i < 8u; ++i)
        st.b[i] = colLive && base + x8 + i < k ? b[i] : std::uint16_t{0};
}

/** @brief Publish a fetched stage into the swizzled bank (same layout as the scalar staging). */
__device__ __forceinline__ void store(const Stage &st, Scratch &bank)
{
    const unsigned tid = threadIdx.x;
    const unsigned r = tid / 8u, x4 = tid % 8u * 4u, c = tid / 4u, x8 = tid % 4u * 8u;
    // XOR with a multiple of four keeps each aligned group of four contiguous.
    *reinterpret_cast<float4 *>(&bank.a[r][x4 ^ ((r & 7u) * 4u)]) = make_float4(st.a[0], st.a[1], st.a[2], st.a[3]);
#pragma unroll
    for (unsigned h = 0; h < 2u; ++h)
    {
        const unsigned x = (x8 + 4u * h) ^ ((c & 7u) * 4u);
        *reinterpret_cast<uint2 *>(&bank.b[c][x]) = make_uint2(
            static_cast<std::uint32_t>(st.b[4 * h]) | (static_cast<std::uint32_t>(st.b[4 * h + 1]) << 16),
            static_cast<std::uint32_t>(st.b[4 * h + 2]) | (static_cast<std::uint32_t>(st.b[4 * h + 3]) << 16));
    }
}

__device__ __forceinline__ void bf16Tile(const Projection &p,
    unsigned firstRow, unsigned liveRows, unsigned firstColumn, Scratch &bank)
{
    const auto *weights = static_cast<const std::uint16_t *>(p.weight);
    const unsigned k = p.reduction;
    const unsigned tid = threadIdx.x, warp = tid / 32u, lane = tid % 32u;
    const unsigned rowBase = warp / 4u * 16u, colBase = warp % 4u * 16u;
    const unsigned kLane = lane % 4u, quad = lane / 4u;
    const auto blocks = contract::halfMMABlocks(static_cast<int>(k));
    const bool vector = k % 8u == 0u && p.activation_stride % 4u == 0u &&
        reinterpret_cast<std::uintptr_t>(p.activation) % 16u == 0u && reinterpret_cast<std::uintptr_t>(weights) % 16u == 0u;
    const unsigned stages = static_cast<unsigned>(blocks) * (kBlock / kStage);
    Stage next;
    if (stages) fetch(next, p, weights, 0u, firstRow, liveRows, firstColumn, vector);
    unsigned s = 0;
    float f[2][2][2] = {};
    for (int partition = 0; partition < contract::kPartitions; ++partition)
    {
        double d[2][2][2] = {};
        const unsigned end = static_cast<unsigned>(contract::partitionBegin(partition + 1, blocks)) * (kBlock / kStage);
        for (; s < end; ++s)
        {
            __syncthreads(); // every reader of the previous stage is done
            store(next, bank);
            __syncthreads();
            if (s + 1u < stages) fetch(next, p, weights, s + 1u, firstRow, liveRows, firstColumn, vector);
#pragma unroll
            for (unsigned unit = 0; unit < kStage / 4u; ++unit)
            {
                const unsigned x = unit * 4u + kLane;
                double a[2], b[2];
#pragma unroll
                for (unsigned i = 0; i < 2u; ++i)
                {
                    const unsigned r = rowBase + i * 8u + quad, c = colBase + i * 8u + quad;
                    const float fA = bank.a[r][x ^ ((r & 7u) * 4u)];
                    const float fB = __uint_as_float(static_cast<std::uint32_t>(bank.b[c][x ^ ((c & 7u) * 4u)]) << 16);
                    asm("cvt.f64.f32 %0, %1;" : "=d"(a[i]) : "f"(fA));
                    asm("cvt.f64.f32 %0, %1;" : "=d"(b[i]) : "f"(fB));
                }
#pragma unroll
                for (unsigned i = 0; i < 2u; ++i)
#pragma unroll
                    for (unsigned j = 0; j < 2u; ++j)
                        mma(d[i][j][0], d[i][j][1], a[i], b[j]);
            }
        }
#pragma unroll
        for (unsigned i = 0; i < 2u; ++i)
#pragma unroll
            for (unsigned j = 0; j < 2u; ++j)
#pragma unroll
                for (unsigned e = 0; e < 2u; ++e)
                {
                    const float u = __double2float_rn(d[i][j][e]);
                    f[i][j][e] = partition == 0 ? u : __fadd_rn(f[i][j][e], u);
                }
    }
    // The caller may reuse the bank for its next task only after all readers finish.
    __syncthreads();
    const unsigned n = p.columns;
#pragma unroll
    for (unsigned i = 0; i < 2u; ++i)
    {
        const unsigned row = rowBase + i * 8u + quad;
        if (row >= liveRows) continue;
        const auto out = static_cast<std::size_t>(firstRow + row) * p.output_stride;
#pragma unroll
        for (unsigned j = 0; j < 2u; ++j)
        {
            const unsigned col = firstColumn + colBase + j * 8u + kLane * 2u;
            if (col < n) p.output[out + col] = f[i][j][0];
            if (col + 1u < n) p.output[out + col + 1u] = f[i][j][1];
        }
    }
}
}
