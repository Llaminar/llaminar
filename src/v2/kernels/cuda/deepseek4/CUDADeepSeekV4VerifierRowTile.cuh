/**
 * @file CUDADeepSeekV4VerifierRowTile.cuh
 * @brief Project a few verified rows through BF16 matrices without a block barrier inside the K loop.
 *
 * The general floating tile stages 256 activations per step in shared memory and joins the block twice per step. With
 * the two to six rows of a verifier, that latency dominates. Here one warp owns one column for up to four rows. It reads
 * weights and activations directly and keeps up to two K steps in flight instead of joining the block after each.
 *
 * The arithmetic is unchanged: 256 chains over ascending K with one fused multiply-add per term, folded with strides
 * 128, 64, ... 1. A lane holds the leaves 2L+64j and 2L+64j+1. So strides 128 and 64 are private to the lane, strides
 * 32 to 2 are warp shuffles, and stride 1 is the last sum in lane zero.
 */
#pragma once

#include "kernels/cuda/gemm/CUDAResidentProjectionWave.cuh"

namespace llaminar2::deepseek4::cuda::verifier_rows
{
    namespace wave = ::llaminar2::cuda::resident_projection;

    inline constexpr unsigned kRows = 4;   ///< Rows that share one read of a weight column.
    inline constexpr unsigned kLeaves = 256;
    inline constexpr unsigned kWarps = 8;
    inline constexpr unsigned kAhead = 2;  ///< K steps in flight.

    /** @return Whether a BF16 matrix and its rows have the K extent and the alignment that @ref projectColumn reads. */
    [[nodiscard]] __host__ __device__ inline bool fits(const float *x, const void *w, unsigned reduction)
    {
        return reduction && reduction % (2u * kLeaves) == 0u && reinterpret_cast<std::uintptr_t>(x) % 8u == 0u &&
            reinterpret_cast<std::uintptr_t>(w) % 4u == 0u;
    }

    /** @return Whether every projection of a wave has the operands of @ref projectColumn. */
    template<class Wave>
    [[nodiscard]] inline bool admits(const Wave &w)
    {
        if (!w.count || !w.input || w.packs || w.fixedKDouble) return false;
        for (unsigned i = 0; i < w.count; ++i)
        {
            const auto &p = w.projections[i];
            if (p.kind != wave::ResidentProjectionEncoding::BF16 || !p.floating || !p.output || !p.columns ||
                !fits(w.input, p.floating, w.reduction)) return false;
        }
        return true;
    }

    /**
     * @brief One warp computes one output column of up to four consecutive rows.
     * @param x First activation row, 8-byte aligned; rows are K values apart.
     * @param w Weight column, 4-byte aligned.
     * @param live Rows in [1, 4]. The others are neither read nor emitted.
     * @param emit Called in lane zero as emit(row, value).
     */
    template<class Emit>
    __device__ __forceinline__ void projectColumn(const float *x, const std::uint16_t *w, unsigned reduction,
        unsigned live, Emit emit)
    {
        constexpr unsigned kPairs = 4;
        const unsigned lane = threadIdx.x & 31u;
        float even[kRows][kPairs] = {}, odd[kRows][kPairs] = {};
#pragma unroll 1
        for (unsigned base = 2u * lane; base < reduction; base += kAhead * kLeaves)
        {
            unsigned word[kAhead][kPairs];
            float a[kAhead][kRows][kPairs], b[kAhead][kRows][kPairs];
#pragma unroll
            for (unsigned s = 0; s < kAhead; ++s)
#pragma unroll
                for (unsigned j = 0; j < kPairs; ++j)
                {
                    const unsigned k = base + s * kLeaves + 64u * j;
                    asm volatile("ld.global.u32 %0,[%1];" : "=r"(word[s][j]) : "l"(w + k));
#pragma unroll
                    for (unsigned r = 0; r < kRows; ++r)
                    {
                        a[s][r][j] = b[s][r][j] = 0.0f;
                        if (r < live)
                            asm volatile("ld.global.v2.f32 {%0,%1},[%2];" : "=f"(a[s][r][j]), "=f"(b[s][r][j])
                                : "l"(x + static_cast<std::size_t>(r) * reduction + k));
                    }
                }
#pragma unroll
            for (unsigned s = 0; s < kAhead; ++s)
#pragma unroll
                for (unsigned j = 0; j < kPairs; ++j)
                {
                    const float lo = __uint_as_float(word[s][j] << 16u), hi = __uint_as_float(word[s][j] & 0xffff0000u);
#pragma unroll
                    for (unsigned r = 0; r < kRows; ++r)
                    {
                        even[r][j] = fmaf(a[s][r][j], lo, even[r][j]);
                        odd[r][j] = fmaf(b[s][r][j], hi, odd[r][j]);
                    }
                }
        }
#pragma unroll
        for (unsigned r = 0; r < kRows; ++r)
        {
            if (r >= live) break;
            float lo = (even[r][0] + even[r][2]) + (even[r][1] + even[r][3]);
            float hi = (odd[r][0] + odd[r][2]) + (odd[r][1] + odd[r][3]);
#pragma unroll
            for (int d = 16; d; d >>= 1)
            {
                lo += __shfl_down_sync(0xffffffffu, lo, d);
                hi += __shfl_down_sync(0xffffffffu, hi, d);
            }
            if (!lane) emit(r, lo + hi);
        }
    }

    /**
     * @brief Publish all columns of a wave for @p rows live rows. The caller joins the grid.
     * @details Columns of all projections form one task list that the warps of the grid deal out round-robin, so a narrow
     * projection leaves no block idle. Inline: under the call ABI the tile and its caller both spill.
     */
    template<class Wave>
    __device__ __forceinline__ void publish(const Wave &w, unsigned rows)
    {
        const unsigned mine = blockIdx.x * kWarps + (threadIdx.x >> 5u), stride = gridDim.x * kWarps;
        unsigned base = 0;
#pragma unroll 1
        for (unsigned i = 0; i < w.count; ++i)
        {
            const auto &p = w.projections[i];
            const unsigned passes = (rows + kRows - 1u) / kRows, tasks = p.columns * passes, lead = base % stride;
#pragma unroll 1
            for (unsigned task = mine >= lead ? mine - lead : mine + stride - lead; task < tasks; task += stride)
            {
                const unsigned column = task / passes, first = task % passes * kRows, left = rows - first;
                float *const out = p.output + static_cast<std::size_t>(first) * p.columns + column;
                projectColumn(w.input + static_cast<std::size_t>(first) * w.reduction,
                    static_cast<const std::uint16_t *>(p.floating) + static_cast<std::size_t>(column) * w.reduction, w.reduction,
                    left < kRows ? left : kRows, [&](unsigned r, float v) { out[static_cast<std::size_t>(r) * p.columns] = v; });
            }
            base += tasks;
        }
    }
} // namespace llaminar2::deepseek4::cuda::verifier_rows
