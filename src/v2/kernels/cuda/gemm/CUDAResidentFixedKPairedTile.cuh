/** @file CUDAResidentFixedKPairedTile.cuh
 * @brief Participant-local fixed-K FP64 tile sharing A across two N64 panels.
 * Each panel retains its independent ascending K chain and ordered FP32 fold.
 */
#pragma once
#include "CUDAResidentFixedKDoubleTile.cuh"

namespace llaminar2::cuda::resident_fixed_k_double::wide {
struct alignas(16) PairedScratch
{
    float a[2][rows][kStage];
    std::uint16_t b[2][2][columns][kStage];
};
static_assert(sizeof(PairedScratch) == sizeof(Scratch));
static_assert(alignof(PairedScratch) == alignof(Scratch));
__device__ __forceinline__ void issuePairedStage(PairedScratch &bank, unsigned slot, const Projection &p, const Projection &q,
    unsigned stage, unsigned firstRow, unsigned liveRows, unsigned firstColumn, unsigned secondColumn)
{
    const unsigned tid = threadIdx.x, k = p.reduction, base = stage * kStage;
    {
        const unsigned r = tid / 8u, chunk = tid % 8u;
        const bool valid = r < liveRows && base + chunk * 4u < k;
        const float *src = valid ? p.activation + static_cast<std::size_t>(firstRow + r) * p.activation_stride + base + chunk * 4u
                                 : p.activation;
        copyAsync16(&bank.a[slot][r][aChunk(r, chunk) * 4u], src, valid);
    }
    const unsigned c = tid / 4u, chunk = tid % 4u;
#pragma unroll
    for (unsigned panel = 0; panel < 2; ++panel)
    {
        const auto &proj = panel == 0 ? p : q;
        const unsigned col = (panel == 0 ? firstColumn : secondColumn) + c;
        const auto *w = static_cast<const std::uint16_t *>(proj.weight);
        const bool valid = col < proj.columns && base + chunk * 8u < k;
        const auto *src = valid ? w + static_cast<std::size_t>(col) * k + base + chunk * 8u : w;
        copyAsync16(&bank.b[slot][panel][c][bChunk(c, chunk) * 8u], src, valid);
    }
}
__device__ __forceinline__ void pairedBF16Tile(const Projection &p, const Projection &q,
    unsigned firstRow, unsigned liveRows, unsigned firstColumn, unsigned secondColumn, PairedScratch &bank)
{
    constexpr unsigned depth = 2;
    // Same aligned, full-K operand contract as the original async leaf.
    if (p.activation != q.activation || p.reduction != q.reduction || p.reduction % 32 ||
        p.activation_stride != q.activation_stride || p.activation_stride % 4 ||
        (reinterpret_cast<std::uintptr_t>(p.activation) | reinterpret_cast<std::uintptr_t>(p.weight) |
         reinterpret_cast<std::uintptr_t>(q.weight)) % 16) __trap();
    const unsigned k = p.reduction;
    const unsigned tid = threadIdx.x, warp = tid / 32u, lane = tid % 32u;
    const unsigned rowBase = warp / 4u * 16u, colBase = warp % 4u * 16u;
    const unsigned kLane = lane % 4u, quad = lane / 4u;
    const auto blocks = contract::halfMMABlocks(static_cast<int>(k));
    const unsigned stages = static_cast<unsigned>(blocks) * (kBlock / kStage);
    // The previous task's final readers retire before this task's first issue.
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i + 1u < depth; ++i)
    {
        if (i < stages) issuePairedStage(bank, i, p, q, i, firstRow, liveRows, firstColumn, secondColumn);
        asm volatile("cp.async.commit_group;");
    }
    // j/2 selects the independent N64 panel; j%2 is the original warp fragment.
    float f[4][4] = {};
    unsigned s = 0;
    for (int partition = 0; partition < contract::kPartitions; ++partition)
    {
        double d[4][4] = {};
        const unsigned end = static_cast<unsigned>(contract::partitionBegin(partition + 1, blocks)) * (kBlock / kStage);
        for (; s < end; ++s)
        {
            asm volatile("cp.async.wait_group %0;" :: "n"(depth - 2u));
            __syncthreads();
            const unsigned next = s + depth - 1u;
            if (next < stages) issuePairedStage(bank, next % depth, p, q, next, firstRow, liveRows, firstColumn, secondColumn);
            asm volatile("cp.async.commit_group;");
            const unsigned slot = s % depth;
#pragma unroll
            for (unsigned unit = 0; unit < kStage / 8u; ++unit)
            {
                // Two ascending k4 units per k8 step: x and x + 4.
                double a[4], b[4][2];
#pragma unroll
                for (unsigned i = 0; i < 4u; ++i)
                {
                    const unsigned r = rowBase + quad + (i & 1u) * 8u, x = unit * 8u + kLane + (i / 2u) * 4u;
                    asm("cvt.f64.f32 %0, %1;" : "=d"(a[i]) : "f"(bank.a[slot][r][aChunk(r, x / 4u) * 4u + x % 4u]));
                }
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j)
#pragma unroll
                    for (unsigned h = 0; h < 2u; ++h)
                    {
                        const unsigned c = colBase + (j % 2u) * 8u + quad, x = unit * 8u + kLane + h * 4u;
                        const float fB = __uint_as_float(
                            static_cast<std::uint32_t>(bank.b[slot][j / 2u][c][bChunk(c, x / 8u) * 8u + x % 8u]) << 16);
                        asm("cvt.f64.f32 %0, %1;" : "=d"(b[j][h]) : "f"(fB));
                    }
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) mma16x8x8(d[j], a, b[j]);
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j)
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
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j)
        {
            const auto &proj = j < 2u ? p : q;
            const auto out = static_cast<std::size_t>(firstRow + row) * proj.output_stride;
            const unsigned col = (j < 2u ? firstColumn : secondColumn) + colBase + (j % 2u) * 8u + kLane * 2u;
            if (col < proj.columns) proj.output[out + col] = f[j][h * 2u];
            if (col + 1u < proj.columns) proj.output[out + col + 1u] = f[j][h * 2u + 1u];
        }
    }
}
}
