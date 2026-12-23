/** @file CUDADeepSeekV4FlowColumns.cuh
 * @brief FP32 projections of BF16 matrices whose weights wait in shared memory when their input arrives.
 *
 * Between two projections a few blocks run short dependent phases while all others wait and HBM is idle. The waiting blocks copy their
 * next weights into shared memory meanwhile: cp.async needs no data registers. A slot is refilled as soon as its column has been used, so
 * the stream never stops for one column. Each thread keeps its input values in registers over all of its columns; re-reading an FP32 row
 * per column would move twice the bytes of the weights.
 *
 * Chains and folds are those of twinColumn(), so results are bit-identical. Matrices that the checkpoint stores as FP8 are multiplied in
 * CUDADeepSeekV4FlowPanel.cuh.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4DecodeFlow.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace llaminar2::deepseek4::cuda::held_columns
{
    using decode_flow::ColumnRange;
    using decode_flow::ownColumns;
    using decode_flow::TeamEntry;

    /** @brief Issue one word now. The compiler neither moves nor sinks it to its use. */
    __device__ __forceinline__ unsigned issueWord(const void *p)
    {
        unsigned v;
        asm volatile("ld.global.u32 %0,[%1];" : "=r"(v) : "l"(p));
        return v;
    }
    __device__ __forceinline__ void copy16(void *to, const void *from)
    {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(to))), "l"(from) : "memory");
    }
    __device__ __forceinline__ void closeGroup() { asm volatile("cp.async.commit_group;" ::: "memory"); }
    /** @brief Wait until at most @p Pending of this thread's latest groups are still in flight. */
    template <unsigned Pending> __device__ __forceinline__ void awaitAllBut()
    {
        asm volatile("cp.async.wait_group %0;" :: "n"(Pending) : "memory");
    }
    /** @brief The same for a number that is known only now. It may wait for one or two younger groups, too. */
    __device__ __forceinline__ void awaitAllBut(unsigned pending)
    {
        if (pending >= 4u) awaitAllBut<4>();
        else if (pending >= 2u) awaitAllBut<2>();
        else if (pending == 1u) awaitAllBut<1>();
        else awaitAllBut<0>();
    }
    __device__ __forceinline__ float lower(unsigned pair) { return __uint_as_float(pair << 16); }
    __device__ __forceinline__ float upper(unsigned pair) { return __uint_as_float(pair & 0xffff0000u); }
    /** @brief Two E4M3 codes (bits 0 to 15) as FP32 values, without the factor of their block. FP16 holds every E4M3 value exactly. */
    __device__ __forceinline__ float2 decodeCodes(unsigned codes)
    {
        unsigned halves;
        float2 v;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(static_cast<unsigned short>(codes)));
        asm("cvt.f32.f16 %0, %1;" : "=f"(v.x) : "h"(static_cast<unsigned short>(halves)));
        asm("cvt.f32.f16 %0, %1;" : "=f"(v.y) : "h"(static_cast<unsigned short>(halves >> 16)));
        return v;
    }

    /** @brief Thread index, read again. One value for the whole kernel would occupy a register from beginning to end. */
    __device__ __forceinline__ unsigned thread()
    {
        unsigned t;
        asm volatile("mov.u32 %0,%%tid.x;" : "=r"(t));
        return t;
    }

    // ---------------------------------------------------------------------------------------------- teams
    // Matrices that exist as BF16 only. K = 4096, two teams of 128 threads per block. A team projects one column at a time in FP32: chains 2t and 2t + 1 of
    // thread t, sixteen steps.

    /** @brief One matrix of a team's list. */
    struct Matrix
    {
        const std::uint8_t *weights = nullptr; ///< 4096 BF16 values per column.
        float *output = nullptr;
    };
    struct TeamScratch
    {
        static constexpr unsigned kUnits = 8; ///< Units of 4 KB that wait per team, see TeamEntry.
        static constexpr unsigned kRound = 4; ///< Columns per team between two folds.
        unsigned char ring[2][kUnits][4096];
        float parts[2 * kRound][256];
        unsigned unit[2][TeamEntry::kMaxUnits], column[2][TeamEntry::kMaxColumns], end[2][TeamEntry::kGroups];
    };
    constexpr unsigned kAhead = 2; ///< Units that travel while a ring is streaming. More add no bandwidth, but every other request would wait behind them.

    /** @brief Write down what both teams of this block project. */
    template <class Matrices>
    __device__ __forceinline__ void planTeams(const Matrices &all, TeamScratch &s, unsigned worker, unsigned workers)
    {
        const unsigned t = thread() & 127u, team = thread() >> 7;
        const TeamEntry e = TeamEntry::of(all, 2u * worker + team, 2u * workers, t);
        if (!e.fits) __trap();
        if (t < TeamEntry::kMaxUnits) s.unit[team][t] = e.unit;
        if (t < TeamEntry::kMaxColumns) s.column[team][t] = e.column;
        if (t < TeamEntry::kGroups) s.end[team][t] = e.end;
        __syncthreads();
    }
    template <class Matrices>
    __device__ __forceinline__ void issueUnit(const Matrices &all, TeamScratch &s, unsigned unit)
    {
        const unsigned t = thread() & 127u, team = thread() >> 7, entry = unit < TeamEntry::kMaxUnits ? s.unit[team][unit] : TeamEntry::kNone;
        if (entry != TeamEntry::kNone)
        {
            const Matrix m = all(entry & 15u);
            const std::uint8_t *from = m.weights + std::size_t(entry >> 8) * 8192u + (entry >> 4 & 1u) * 4096u + t * 16u;
#pragma unroll
            for (unsigned q = 0; q < 2; ++q) copy16(s.ring[team][unit % TeamScratch::kUnits] + q * 2048u + t * 16u, from + q * 2048u);
        }
        closeGroup(); // An empty group keeps the number of open groups constant at the end of the stream.
    }
    /**
     * @brief Fill the rings of this block.
     * @tparam InFlight Units per team that may travel at the same time. A full memory queue would delay the short dependent phases that run meanwhile.
     */
    template <unsigned InFlight, class Matrices> __device__ __forceinline__ void preloadTeams(const Matrices &all, TeamScratch &s)
    {
#pragma unroll 1
        for (unsigned n = 0; n < TeamScratch::kUnits; ++n)
        {
            issueUnit(all, s, n);
            awaitAllBut<InFlight - 1u>();
        }
    }
    /** @brief Read this thread's values of the hidden row and normalize them: chains 2t and 2t + 1, sixteen steps. */
    __device__ __forceinline__ void readTeamInput(const float *row, const float *gain, float inverse, float2 (&x)[16])
    {
        const unsigned t = thread() & 127u;
#pragma unroll
        for (unsigned k = 0; k < 16; ++k) x[k] = reinterpret_cast<const float2 *>(row)[t + 128u * k];
#pragma unroll
        for (unsigned half = 0; half < 16; half += 8)
        {
            float2 g[8]; // Not all sixteen at once: they would not fit beside the row.
#pragma unroll
            for (unsigned k = 0; k < 8; ++k) g[k] = reinterpret_cast<const float2 *>(gain)[t + 128u * (half + k)];
#pragma unroll
            for (unsigned k = 0; k < 8; ++k) x[half + k] = make_float2(x[half + k].x * inverse * g[k].x, x[half + k].y * inverse * g[k].y);
        }
    }
    struct NoGroup { __device__ __forceinline__ void operator()(unsigned) const {} };
    /**
     * @brief Project the columns of this block in order and report each group as soon as it is complete.
     * @param publish publish(matrix | number << 16, sum) stores one finished column.
     * @param x Input values of this thread: chains 2t and 2t + 1, sixteen steps.
     * @param done done(g) runs behind the last fold of group g.
     */
    template <unsigned Groups, class Matrices, class Publish, class Done = NoGroup>
    __device__ __forceinline__ void projectTeams(const Matrices &all, const Publish &publish, const float2 (&x)[16], TeamScratch &s, const Done &done = {})
    {
        static_assert(Groups <= TeamEntry::kGroups);
        const unsigned t = thread() & 127u, team = thread() >> 7;
        const auto join = [&] { asm volatile("bar.sync %0,128;" :: "r"(team + 1u) : "memory"); };
#pragma unroll 1
        for (unsigned g = 0; g < Groups; ++g)
        {
            const auto before = [&](unsigned who) { return g ? s.end[who][g - 1u] : 0u; };
            const unsigned most = max(s.end[0][g] - before(0u), s.end[1][g] - before(1u));
#pragma unroll 1
            for (unsigned base = 0; base < most; base += TeamScratch::kRound)
            {
                const unsigned from = before(team) + base, to = min(from + TeamScratch::kRound, s.end[team][g]);
#pragma unroll 1
                for (unsigned n = from; n < to; ++n)
                {
                    const unsigned issued = max(TeamScratch::kUnits, 2u * n + kAhead); // units that have left before this column
                    float even = 0.f, odd = 0.f;
#pragma unroll
                    for (unsigned h = 0; h < 2; ++h)
                    {
                        awaitAllBut(issued - 1u - 2u * n - h);
                        join();
                        const unsigned *pairs = reinterpret_cast<const unsigned *>(s.ring[team][(2u * n + h) % TeamScratch::kUnits]) + t;
#pragma unroll
                        for (unsigned k = 0; k < 8; ++k)
                        {
                            const unsigned pair = pairs[k * 128u];
                            even = fmaf(x[8u * h + k].x, lower(pair), even);
                            odd = fmaf(x[8u * h + k].y, upper(pair), odd);
                        }
                    }
                    join(); // Everybody has read these units.
#pragma unroll 1
                    for (unsigned unit = issued; unit < 2u * n + 2u + kAhead; ++unit) issueUnit(all, s, unit);
                    *reinterpret_cast<float2 *>(&s.parts[2u * (n - from) + team][2u * t]) = make_float2(even, odd);
                }
                __syncthreads();
                const unsigned lane = thread() & 31u, c = thread() >> 5, who = c & 1u, own = before(who) + base + (c >> 1);
                if (own < s.end[who][g])
                {
                    const float *p = s.parts[c] + lane;
                    float sum = ((p[0] + p[128]) + (p[64] + p[192])) + ((p[32] + p[160]) + (p[96] + p[224]));
#pragma unroll
                    for (int stride = 16; stride; stride >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, stride);
                    if (!lane) publish(s.column[who][own], sum);
                }
                __syncthreads(); // The next round overwrites the partials.
            }
            done(g);
        }
    }
}
