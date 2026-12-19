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

/// cp.async pipeline depth of the aligned (vector) path.
constexpr unsigned kAsyncStages = 3;
/** @brief CTA-exclusive staged K32 operands: kAsyncStages ring slots; the scalar path uses slot 0. */
struct alignas(16) Scratch
{
    float a[kAsyncStages][rows][kStage];
    std::uint16_t b[kAsyncStages][columns][kStage];
};
static_assert(sizeof(Scratch) == kAsyncStages * 8192);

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
    *reinterpret_cast<float4 *>(&bank.a[0][r][x4 ^ ((r & 7u) * 4u)]) = make_float4(st.a[0], st.a[1], st.a[2], st.a[3]);
#pragma unroll
    for (unsigned h = 0; h < 2u; ++h)
    {
        const unsigned x = (x8 + 4u * h) ^ ((c & 7u) * 4u);
        *reinterpret_cast<uint2 *>(&bank.b[0][c][x]) = make_uint2(
            static_cast<std::uint32_t>(st.b[4 * h]) | (static_cast<std::uint32_t>(st.b[4 * h + 1]) << 16),
            static_cast<std::uint32_t>(st.b[4 * h + 2]) | (static_cast<std::uint32_t>(st.b[4 * h + 3]) << 16));
    }
}

/** @brief Register-prefetched single-slot schedule (any K, any alignment). */
__device__ __forceinline__ void registerTile(const Projection &p,
    unsigned firstRow, unsigned liveRows, unsigned firstColumn, Scratch &bank, bool vector)
{
    const auto *weights = static_cast<const std::uint16_t *>(p.weight);
    const unsigned k = p.reduction;
    const unsigned tid = threadIdx.x, warp = tid / 32u, lane = tid % 32u;
    const unsigned rowBase = warp / 4u * 16u, colBase = warp % 4u * 16u;
    const unsigned kLane = lane % 4u, quad = lane / 4u;
    const auto blocks = contract::halfMMABlocks(static_cast<int>(k));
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
                    const float fA = bank.a[0][r][x ^ ((r & 7u) * 4u)];
                    const float fB = __uint_as_float(static_cast<std::uint32_t>(bank.b[0][c][x ^ ((c & 7u) * 4u)]) << 16);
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


/**
 * @brief FP64 m16n8k8: D(16x8) += A(16x8) B(8x8). Equal, bit for bit, to two ascending k4 m8n8k4 steps
 * on each 8-row half (receipts/dmma-shape-probe), at twice the sm_90 issue rate of m8n8k4.
 * Lane (g = lane/4, t = lane%4): a = {A[g][t], A[g+8][t], A[g][t+4], A[g+8][t+4]}, b = {B[t][g], B[t+4][g]},
 * d = {C[g][2t], C[g][2t+1], C[g+8][2t], C[g+8][2t+1]}.
 */
__device__ __forceinline__ void mma16x8x8(double (&d)[4], const double (&a)[4], const double (&b)[2])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+d"(d[0]), "+d"(d[1]), "+d"(d[2]), "+d"(d[3])
        : "d"(a[0]), "d"(a[1]), "d"(a[2]), "d"(a[3]), "d"(b[0]), "d"(b[1]));
#else
    __trap(); // The FP64 fixed-K policy is admitted only on counted Hopper.
#endif
}

/** @brief 16-byte cp.async with zero fill when @p valid is false (the source is then never read). */
__device__ __forceinline__ void copyAsync16(void *smem, const void *gmem, bool valid)
{
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(address), "l"(gmem), "r"(valid ? 16 : 0));
}

/** @brief Swizzled 16-byte chunk of an A row (8 chunks) or a B row (4 chunks). */
__device__ __forceinline__ unsigned aChunk(unsigned r, unsigned chunk) { return chunk ^ (r & 7u); }
__device__ __forceinline__ unsigned bChunk(unsigned c, unsigned chunk) { return chunk ^ ((c >> 1) & 3u); }

/** @brief Issue the K32 stage @p stage into ring slot @p slot; one A and one B chunk per thread. */
__device__ __forceinline__ void issueStage(Scratch &bank, unsigned slot, const Projection &p, const std::uint16_t *w,
    unsigned stage, unsigned firstRow, unsigned liveRows, unsigned firstColumn)
{
    const unsigned tid = threadIdx.x, k = p.reduction, n = p.columns, base = stage * kStage;
    {
        const unsigned r = tid / 8u, chunk = tid % 8u;
        const bool valid = r < liveRows && base + chunk * 4u < k;
        const float *src = valid ? p.activation + static_cast<std::size_t>(firstRow + r) * p.activation_stride + base + chunk * 4u
                                 : p.activation;
        copyAsync16(&bank.a[slot][r][aChunk(r, chunk) * 4u], src, valid);
    }
    {
        const unsigned c = tid / 4u, chunk = tid % 4u;
        const bool valid = firstColumn + c < n && base + chunk * 8u < k;
        const auto *src = valid ? w + static_cast<std::size_t>(firstColumn + c) * k + base + chunk * 8u : w;
        copyAsync16(&bank.b[slot][c][bChunk(c, chunk) * 8u], src, valid);
    }
}

/**
 * @brief kAsyncStages-deep cp.async schedule of the same per-output arithmetic (aligned operands, K % 8 == 0).
 * @details Identical operand values, k4 MMA order, partition rounding and fold as registerTile; only the
 * staging transport and ring depth differ. Every thread commits one group per stage (empty groups keep the
 * count uniform); a stage is consumed after wait_group(kAsyncStages - 2) and a CTA join, which also retires
 * every reader of the slot the next issue overwrites.
 */
__device__ __forceinline__ void asyncTile(const Projection &p,
    unsigned firstRow, unsigned liveRows, unsigned firstColumn, Scratch &bank)
{
    const auto *weights = static_cast<const std::uint16_t *>(p.weight);
    const unsigned k = p.reduction, n = p.columns;
    const unsigned tid = threadIdx.x, warp = tid / 32u, lane = tid % 32u;
    const unsigned rowBase = warp / 4u * 16u, colBase = warp % 4u * 16u;
    const unsigned kLane = lane % 4u, quad = lane / 4u;
    const auto blocks = contract::halfMMABlocks(static_cast<int>(k));
    const unsigned stages = static_cast<unsigned>(blocks) * (kBlock / kStage);
    // The previous task's final readers retire before this task's first issue.
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i + 1u < kAsyncStages; ++i)
    {
        if (i < stages) issueStage(bank, i, p, weights, i, firstRow, liveRows, firstColumn);
        asm volatile("cp.async.commit_group;");
    }
    // f[j][e]: cell (rowBase + quad + (e / 2) * 8, colBase + j * 8 + kLane * 2 + e % 2).
    float f[2][4] = {};
    unsigned s = 0;
    for (int partition = 0; partition < contract::kPartitions; ++partition)
    {
        double d[2][4] = {};
        const unsigned end = static_cast<unsigned>(contract::partitionBegin(partition + 1, blocks)) * (kBlock / kStage);
        for (; s < end; ++s)
        {
            asm volatile("cp.async.wait_group %0;" :: "n"(kAsyncStages - 2u));
            __syncthreads();
            const unsigned next = s + kAsyncStages - 1u;
            if (next < stages) issueStage(bank, next % kAsyncStages, p, weights, next, firstRow, liveRows, firstColumn);
            asm volatile("cp.async.commit_group;");
            const unsigned slot = s % kAsyncStages;
#pragma unroll
            for (unsigned unit = 0; unit < kStage / 8u; ++unit)
            {
                // Two ascending k4 units per k8 step: x and x + 4.
                double a[4], b[2][2];
#pragma unroll
                for (unsigned i = 0; i < 4u; ++i)
                {
                    const unsigned r = rowBase + quad + (i & 1u) * 8u, x = unit * 8u + kLane + (i / 2u) * 4u;
                    asm("cvt.f64.f32 %0, %1;" : "=d"(a[i]) : "f"(bank.a[slot][r][aChunk(r, x / 4u) * 4u + x % 4u]));
                }
#pragma unroll
                for (unsigned j = 0; j < 2u; ++j)
#pragma unroll
                    for (unsigned h = 0; h < 2u; ++h)
                    {
                        const unsigned c = colBase + j * 8u + quad, x = unit * 8u + kLane + h * 4u;
                        const float fB = __uint_as_float(
                            static_cast<std::uint32_t>(bank.b[slot][c][bChunk(c, x / 8u) * 8u + x % 8u]) << 16);
                        asm("cvt.f64.f32 %0, %1;" : "=d"(b[j][h]) : "f"(fB));
                    }
#pragma unroll
                for (unsigned j = 0; j < 2u; ++j) mma16x8x8(d[j], a, b[j]);
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 2u; ++j)
#pragma unroll
            for (unsigned e = 0; e < 4u; ++e)
            {
                const float u = __double2float_rn(d[j][e]);
                f[j][e] = partition == 0 ? u : __fadd_rn(f[j][e], u);
            }
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads(); // the caller may reuse the ring for its next task
#pragma unroll
    for (unsigned h = 0; h < 2u; ++h)
    {
        const unsigned row = rowBase + quad + h * 8u;
        if (row >= liveRows) continue;
        const auto out = static_cast<std::size_t>(firstRow + row) * p.output_stride;
#pragma unroll
        for (unsigned j = 0; j < 2u; ++j)
        {
            const unsigned col = firstColumn + colBase + j * 8u + kLane * 2u;
            if (col < n) p.output[out + col] = f[j][h * 2u];
            if (col + 1u < n) p.output[out + col + 1u] = f[j][h * 2u + 1u];
        }
    }
}

/** @brief Wide FP64 fixed-K tile: cp.async ring when operands are 16-byte aligned, else register staging. */
__device__ __forceinline__ void bf16Tile(const Projection &p,
    unsigned firstRow, unsigned liveRows, unsigned firstColumn, Scratch &bank)
{
    const auto *weights = static_cast<const std::uint16_t *>(p.weight);
    const bool vector = p.reduction % 8u == 0u && p.activation_stride % 4u == 0u &&
        reinterpret_cast<std::uintptr_t>(p.activation) % 16u == 0u && reinterpret_cast<std::uintptr_t>(weights) % 16u == 0u;
    if (vector) asyncTile(p, firstRow, liveRows, firstColumn, bank);
    else registerTile(p, firstRow, liveRows, firstColumn, bank, false);
}
}
