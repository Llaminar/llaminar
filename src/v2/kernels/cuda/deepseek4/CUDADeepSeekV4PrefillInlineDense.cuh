/**
 * @file CUDADeepSeekV4PrefillInlineDense.cuh
 * @brief Participant-local RN-BF16 post projection, with one FP32 accumulator per output.
 *
 * One CTA owns a 32x64 output rectangle, stages one swizzled K64 slab, and
 * issues ascending K16 instructions. The stage borrows its scratch at a phase
 * boundary; no activation plane escapes the CTA.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4PrefillPostWorkspace.h"
#include <cooperative_groups.h>
#include <cstddef>
#include <cstdint>

namespace llaminar2::deepseek4::cuda::post_attention::inline_dense
{
    inline constexpr unsigned Rows = 32, Columns = 64, K = 64, Threads = 256;

    /** @brief K-contiguous original BF16 weight rows and FP32 outputs. */
    struct Projection
    {
        const std::uint16_t *weights;
        float *output;
        unsigned columns, reduction;
    };

    struct alignas(16) Scratch
    {
        std::uint16_t a[Rows * K];
        std::uint16_t b[Columns * K];
    };
    static_assert(sizeof(Scratch) == 12288);

    [[nodiscard]] __host__ __device__ constexpr unsigned ceilTiles(unsigned n, unsigned tile)
    { return n / tile + (n % tile != 0u); }

    [[nodiscard]] __host__ __device__ constexpr unsigned tasks(unsigned rows, unsigned columns)
    { return ceilTiles(rows, Rows) * ceilTiles(columns, Columns); }

    /** @brief XOR complete 16-byte chunks without reordering K within a fragment. */
    __device__ __forceinline__ unsigned word(unsigned row, unsigned k)
    { return row * K + (k ^ ((row & 7u) << 3u)); }

    /** @brief Pack two router inputs using RN-even BF16 conversion. */
    __device__ __forceinline__ std::uint32_t pairRN(float lo, float hi)
    {
        std::uint32_t pair;
        asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(pair) : "f"(hi), "f"(lo));
        return pair;
    }

    /** @brief Publish the once-rounded live rectangular plane before router projection. */
    __device__ __forceinline__ void publishRounded(const float *input, std::uint16_t *plane,
        unsigned width, unsigned rows, cooperative_groups::grid_group grid)
    {
        const unsigned pairs = (width + 1u) / 2u;
        const auto stride = prefillPostRoundedStride(width);
        const auto first = static_cast<std::size_t>(blockIdx.x) * Threads + threadIdx.x;
        for (auto v = first; v < static_cast<std::size_t>(rows) * pairs; v += gridDim.x * Threads)
        {
            const auto row = v / pairs;
            const auto k = 2u * (v % pairs);
            const auto *const from = input + row * width + k;
            auto *const to = plane + row * stride + k;
            *reinterpret_cast<std::uint32_t *>(to) = pairRN(from[0], k + 1u < width ? from[1] : 0.f);
        }
        grid.sync();
    }

    /** @brief Stage native BF16 without conversion, including complete zero-filled edge fragments. */
    __device__ __forceinline__ void stageB(const Projection &p, Scratch &s,
        unsigned column, unsigned k0)
    {
        if ((reinterpret_cast<std::uintptr_t>(p.weights) & 15u) == 0u && p.reduction % 8u == 0u)
        {
            for (auto v = 8u * threadIdx.x; v < Columns * K; v += 8u * Threads)
            {
                const auto n = column + v / K, k = k0 + v % K;
                uint4 value{};
                if (n < p.columns && k < p.reduction)
                    value = *reinterpret_cast<const uint4 *>(p.weights + static_cast<std::size_t>(n) * p.reduction + k);
                *reinterpret_cast<uint4 *>(s.b + word(v / K, v % K)) = value;
            }
        }
        else
        {
            for (auto v = 2u * threadIdx.x; v < Columns * K; v += 2u * Threads)
            {
                const auto n = column + v / K, k = k0 + v % K;
                const auto off = static_cast<std::size_t>(n) * p.reduction + k;
                const std::uint32_t lo = n < p.columns && k < p.reduction ? p.weights[off] : 0u;
                const std::uint32_t hi = n < p.columns && k + 1u < p.reduction ? p.weights[off + 1u] : 0u;
                *reinterpret_cast<std::uint32_t *>(s.b + word(v / K, v % K)) = lo | (hi << 16u);
            }
        }
    }

    __device__ __forceinline__ unsigned address(const std::uint16_t *p)
    { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }

    /** @brief Issue aligned async copies of live A words; HW zero-fills all consumed edges. */
    __device__ __forceinline__ void issueRoundedA(const Projection &p, Scratch &s,
        const std::uint16_t *plane, unsigned row, unsigned k0, unsigned liveRows)
    {
        const auto pitch = prefillPostRoundedStride(p.reduction);
        static_assert(Rows * K == Threads * 8u);
        const auto v = 8u * threadIdx.x;
        const auto r = row + v / K, k = k0 + v % K;
        const unsigned words = r < liveRows && k < p.reduction ? min(8u, p.reduction - k) : 0u;
        const auto *const src = words ? plane + r * pitch + k : plane;
        const auto dst = address(s.a + word(v / K, v % K));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
            :: "r"(dst), "l"(src), "r"(2u * words) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    /** @brief Consume the PTX m16n8k16 row.col fragment order using K-contiguous operands. */
    __device__ __forceinline__ void step(const std::uint16_t *a, unsigned row, unsigned k,
        unsigned lane, unsigned b0, unsigned b1, float (&c)[4])
    {
        unsigned ar[4];
        const auto src = address(a + word(row + (lane & 15u), k + (lane >> 4u) * 8u));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
            : "=r"(ar[0]), "=r"(ar[1]), "=r"(ar[2]), "=r"(ar[3]) : "r"(src) : "memory");
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(ar[0]), "r"(ar[1]), "r"(ar[2]), "r"(ar[3]), "r"(b0), "r"(b1));
    }

    /** @brief Each lane owns its eight FP32 output words from K=0 to publication. */
    __device__ __forceinline__ void project(const Projection &p, Scratch &s, unsigned id, unsigned liveRows,
        const std::uint16_t *plane)
    {
        const auto stride = ceilTiles(p.columns, Columns);
        const auto row = id / stride * Rows, column = id % stride * Columns;
        const auto lane = threadIdx.x & 31u, warpColumn = (threadIdx.x >> 5u) * 8u;
        float c[2][4]{};
        for (unsigned k0 = 0; k0 < p.reduction; k0 += K)
        {
            issueRoundedA(p, s, plane, row, k0, liveRows);
            stageB(p, s, column, k0);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
#pragma unroll 1
            for (unsigned k = 0; k < K; k += 16u)
            {
                unsigned b0, b1;
                const auto src = address(s.b + word(warpColumn + (lane & 7u), k + ((lane >> 3u) & 1u) * 8u));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b0), "=r"(b1) : "r"(src) : "memory");
#pragma unroll
                for (unsigned m = 0; m < 2u; ++m) step(s.a, m * 16u, k, lane, b0, b1, c[m]);
            }
            __syncthreads(); // Both operands are dead before this bank can be overwritten.
        }
#pragma unroll
        for (unsigned m = 0; m < 2u; ++m)
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j)
            {
                const auto r = row + m * 16u + (lane >> 2u) + (j >> 1u) * 8u;
                const auto n = column + warpColumn + (lane & 3u) * 2u + (j & 1u);
                if (r < liveRows && n < p.columns)
                    p.output[static_cast<std::size_t>(r) * p.columns + n] = c[m][j];
            }
    }
} // namespace llaminar2::deepseek4::cuda::post_attention::inline_dense
