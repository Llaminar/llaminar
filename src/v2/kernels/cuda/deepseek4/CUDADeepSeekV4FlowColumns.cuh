/** @file CUDADeepSeekV4FlowColumns.cuh
 * @brief Decode projections whose weights wait in shared memory when their input arrives.
 *
 * Between two projections a few blocks run short dependent phases while all others wait and HBM is idle. The waiting blocks copy their
 * next weights into shared memory meanwhile: cp.async needs no data registers. A slot is refilled as soon as its column has been used, so
 * the stream never stops for one column. Each thread keeps its input values in registers over all of its columns; re-reading an FP32 row
 * per column would move twice the bytes of the weights.
 *
 * Weights that the checkpoint stores as FP8 are read as FP8. The factor of a block of 128 x 128 weights is a power of two. It is applied to
 * the input values, so x * 2^e * code is formed without a rounding and every product keeps the bits of the BF16 form. Chains and folds are
 * those of twinColumn() and projectColumns(), so results are bit-identical.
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
    /**
     * @brief Move the input values of one thread from one row of weight blocks to another: divide by the old factors and multiply by the new ones.
     * All factors are powers of two, so no value is rounded, however often it is moved.
     * @tparam Blocks Blocks along K: 32 for K = 4096, 8 for K = 1024. Step k of a thread lies in block k * Blocks / 16 + @p half.
     * @param now,next Exponents of the current and of the next row. Null: input values without a factor.
     * @param scale scale(k, factor) multiplies all values of step k.
     */
    template <unsigned Blocks, class Scale>
    __device__ __forceinline__ void moveInput(const std::uint8_t *now, const std::uint8_t *next, unsigned half, const Scale &scale)
    {
        static_assert(Blocks == 32u || Blocks == 8u);
#pragma unroll 1
        for (unsigned pass = 0; pass < 2u; ++pass)
        {
            const std::uint8_t *row = pass ? next : now;
            if (!row) continue;
            unsigned exponents[Blocks / 4];
#pragma unroll
            for (unsigned w = 0; w < Blocks / 4; ++w) exponents[w] = issueWord(row + 4u * w);
#pragma unroll
            for (unsigned k = 0; k < 16; ++k)
            {
                const unsigned word = exponents[k * Blocks / 64u], at = Blocks == 32u ? 16u * (k & 1u) + 8u * half : 8u * (k >> 1 & 3u);
                scale(k, __uint_as_float(((pass ? word : 0xfefefefeu - word) >> at & 255u) << 23)); // The exponents e and 254 - e belong to 2^x and 2^-x.
            }
        }
    }

    // ---------------------------------------------------------------------------------------------- teams
    // K = 4096, two teams of 128 threads per block. A team projects one column at a time: chains 2t and 2t + 1 of thread t, sixteen steps.

    /** @brief One matrix of a team's list. */
    struct Matrix
    {
        const std::uint8_t *weights = nullptr;   ///< 4096 FP8 codes or 4096 BF16 values per column.
        const std::uint8_t *exponents = nullptr; ///< Factors of the FP8 blocks. Null: BF16.
        float *output = nullptr;
        unsigned columns = 0;
    };
    struct TeamScratch
    {
        static constexpr unsigned kUnits = 8; ///< Units of 4 KB that wait per team, see TeamEntry.
        static constexpr unsigned kRound = 4; ///< Columns per team between two folds.
        unsigned char ring[2][kUnits][4096];
        float parts[2 * kRound][256];
        unsigned unit[2][TeamEntry::kMaxUnits], column[2][TeamEntry::kMaxColumns], end[2][TeamEntry::kGroups];
        float inverse; ///< Normalization of an input row that this block reduces itself.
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
            const std::uint8_t *from = m.weights + std::size_t(entry >> 8) * (m.exponents ? 4096u : 8192u) + (entry >> 4 & 1u) * 4096u + t * 16u;
#pragma unroll
            for (unsigned q = 0; q < 2; ++q) copy16(s.ring[team][unit % TeamScratch::kUnits] + q * 2048u + t * 16u, from + q * 2048u);
        }
        closeGroup(); // An empty group keeps the number of open groups constant at the end of the stream.
    }
    /**
     * @brief Fill the rings of this block while the grid still waits for the input row.
     * One unit at a time: a full memory queue would delay the short dependent phases that run meanwhile.
     */
    template <class Matrices> __device__ __forceinline__ void preloadTeams(const Matrices &all, TeamScratch &s)
    {
#pragma unroll 1
        for (unsigned n = 0; n < TeamScratch::kUnits; ++n)
        {
            issueUnit(all, s, n);
            if (n + 1u < TeamScratch::kUnits) awaitAllBut<0>();
        }
    }
    /** @brief Read this thread's values of a row of 4096: chains 2t and 2t + 1, sixteen steps. */
    __device__ __forceinline__ void readTeamInput(const float *row, float2 (&x)[16])
    {
        const auto *from = reinterpret_cast<const float2 *>(row) + (thread() & 127u);
#pragma unroll
        for (unsigned k = 0; k < 16; ++k) x[k] = from[k * 128u];
    }
    /**
     * @brief Gains of the input row, held by a team block that normalizes the row itself.
     * The row and all of its gains would need 64 registers per thread at once. Seven of the sixteen steps wait in the memory of the partials,
     * which is idle until the first fold. The first partial row stays free for the reduction of the norm.
     */
    struct HeldGain
    {
        static constexpr unsigned kShared = 2u * TeamScratch::kRound - 1u;
        float2 rest[16u - kShared];

        __device__ __forceinline__ static float2 *shared(TeamScratch &s, unsigned step) { return reinterpret_cast<float2 *>(s.parts[1u + step]) + (thread() & 127u); }
        __device__ __forceinline__ HeldGain(const float *gain, TeamScratch &s)
        {
            const auto *from = reinterpret_cast<const float2 *>(gain) + (thread() & 127u);
            float2 early[kShared];
#pragma unroll
            for (unsigned k = 0; k < 16; ++k) (k < kShared ? early[k % kShared] : rest[(k - kShared) % (16u - kShared)]) = from[k * 128u];
#pragma unroll
            for (unsigned k = 0; k < kShared; ++k) *shared(s, k) = early[k];
        }
        /** @brief Normalize the row in the registers of the caller. Joins the block at its end, because the teams overwrite the partials at once. */
        __device__ __forceinline__ void apply(float2 (&x)[16], float inverse, TeamScratch &s) const
        {
#pragma unroll
            for (unsigned k = 0; k < 16; ++k)
            {
                const float2 gain = k < kShared ? *shared(s, k) : rest[(k - kShared) % (16u - kShared)];
                x[k] = make_float2(x[k].x * inverse * gain.x, x[k].y * inverse * gain.y);
            }
            __syncthreads();
        }
    };
    struct NoGroup { __device__ __forceinline__ void operator()(unsigned) const {} };
    /**
     * @brief Project the columns of this block in order and report each group as soon as it is complete.
     * @param publish publish(matrix | number << 16, sum) stores one finished column.
     * @param x Input values of this thread: chains 2t and 2t + 1, sixteen steps. They return with the factors of the last block.
     * @param done done(g) runs behind the last fold of group g.
     */
    template <unsigned Groups, class Matrices, class Publish, class Done = NoGroup>
    __device__ __forceinline__ void projectTeams(const Matrices &all, const Publish &publish, float2 (&x)[16], TeamScratch &s,
                                                 const Done &done = {})
    {
        static_assert(Groups <= TeamEntry::kGroups);
        const unsigned t = thread() & 127u, team = thread() >> 7;
        const auto join = [&] { asm volatile("bar.sync %0,128;" :: "r"(team + 1u) : "memory"); };
        const std::uint8_t *factors = nullptr;
        const auto moveTo = [&](const std::uint8_t *next) {
            if (next == factors) return;
            moveInput<32>(factors, next, t >> 6, [&](unsigned k, float f) {
                x[k].x *= f;
                x[k].y *= f;
            });
            factors = next;
        };
        const auto factorsOf = [&](const Matrix &m, unsigned number) { return m.exponents ? m.exponents + (number >> 7) * 32u : nullptr; };
        unsigned issued = TeamScratch::kUnits;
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
                    const unsigned entry = s.column[team][n], unit = entry >> 4 & 31u;
                    const Matrix m = all(entry & 15u);
                    moveTo(factorsOf(m, entry >> 16));
                    float even = 0.f, odd = 0.f;
                    unsigned last = unit;
                    if (m.exponents)
                    {
                        awaitAllBut(issued - 1u - unit);
                        join();
                        const unsigned char *codes = s.ring[team][unit % TeamScratch::kUnits] + 2u * t;
#pragma unroll
                        for (unsigned k = 0; k < 16; ++k)
                        {
                            const float2 w = decodeCodes(*reinterpret_cast<const unsigned short *>(codes + 256u * k));
                            even = fmaf(x[k].x, w.x, even);
                            odd = fmaf(x[k].y, w.y, odd);
                        }
                    }
                    else
                    {
                        ++last;
#pragma unroll
                        for (unsigned h = 0; h < 2; ++h)
                        {
                            awaitAllBut(issued - 1u - unit - h);
                            join();
                            const unsigned *pairs = reinterpret_cast<const unsigned *>(s.ring[team][(unit + h) % TeamScratch::kUnits]) + t;
#pragma unroll
                            for (unsigned k = 0; k < 8; ++k)
                            {
                                const unsigned pair = pairs[k * 128u];
                                even = fmaf(x[8u * h + k].x, lower(pair), even);
                                odd = fmaf(x[8u * h + k].y, upper(pair), odd);
                            }
                        }
                    }
                    join(); // Everybody has read these units.
#pragma unroll 1
                    for (; issued <= last + kAhead; ++issued) issueUnit(all, s, issued);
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
                    if (!lane)
                    {
                        const unsigned entry = s.column[who][own];
                        publish((entry & 15u) | (entry & 0xffff0000u), sum);
                    }
                }
                __syncthreads(); // The next round overwrites the partials.
            }
            done(g);
        }
    }

    // ---------------------------------------------------------------------------------------------- low-rank output projection
    // 32 chains of 128 steps, one half-warp per column. Attention occupies the first blocks only; the others are carriers and hold all weights
    // of their columns before the merged heads exist.
    struct OutputHold
    {
        static constexpr unsigned kColumns = 16, kSteps = 8;
        /** Two columns share a warp, one per half. Their 32-byte pieces alternate, so that both halves read the same 64 bytes at once. */
        unsigned char codes[kColumns / 2u][8192];
        float row[kSteps][256]; ///< Half of the input values at a time. All of them wait in registers, sixteen per thread.
    };
    struct OutputShare
    {
        const std::uint8_t *codes = nullptr, *factors = nullptr;
        const float *input = nullptr;
        float *output = nullptr;
        unsigned count = 0;
    };
    /** @return Whether @p carriers blocks can own all columns of @p groups groups, at most kColumns each, and each within one row of weight blocks. */
    __device__ __forceinline__ bool carriesOutput(unsigned carriers, unsigned groups) { return groups && carriers == groups * 1024u / OutputHold::kColumns; }
    template <class Args> __device__ __forceinline__ OutputShare outputShare(const Args &a, const decode_flow::ExactMatrix &m, unsigned carrier)
    {
        const unsigned first = carrier * OutputHold::kColumns;
        return {m.codes + std::size_t(first) * 4096u, m.exponents + (first >> 7) * 32u, a.input + (first >> 10) * 4096u, a.output + first, OutputHold::kColumns};
    }
    __device__ __forceinline__ void preloadOutput(const OutputShare &share, OutputHold &hold)
    {
#pragma unroll 1
        for (unsigned pair = 0; pair < OutputHold::kColumns / 2u; ++pair)
        {
#pragma unroll
            for (unsigned h = 0; h < 2; ++h)
            {
                const unsigned byte = threadIdx.x * 16u;
                copy16(hold.codes[pair] + byte / 32u * 64u + h * 32u + byte % 32u, share.codes + std::size_t(2u * pair + h) * 4096u + byte);
            }
            closeGroup();
            awaitAllBut<0>(); // 8 KB per block at a time
        }
    }
    __device__ __forceinline__ void projectOutput(const OutputShare &share, OutputHold &hold)
    {
        const unsigned column = threadIdx.x >> 4, l = threadIdx.x & 15u;
        // The merged heads exist only now. One load per thread and 256 values; every column then reads shared memory.
        float x[16];
#pragma unroll
        for (unsigned k = 0; k < 16; ++k) x[k] = share.input[threadIdx.x + 256u * k];
        moveInput<32>(nullptr, share.factors, threadIdx.x >> 7, [&](unsigned k, float f) { x[k] *= f; });
        float low = 0.f, high = 0.f;
#pragma unroll
        for (unsigned part = 0; part < 16u / OutputHold::kSteps; ++part)
        {
#pragma unroll
            for (unsigned s = 0; s < OutputHold::kSteps; ++s) hold.row[s][threadIdx.x] = x[part * OutputHold::kSteps + s];
            __syncthreads();
            const unsigned char *codes = hold.codes[column >> 1] + part * OutputHold::kSteps * 512u + (column & 1u) * 32u + 2u * l;
#pragma unroll 1
            for (unsigned s = 0; s < OutputHold::kSteps; ++s)
            {
                const auto *input = reinterpret_cast<const float2 *>(hold.row[s]) + l;
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                {
                    const float2 w = decodeCodes(*reinterpret_cast<const unsigned short *>(codes + s * 512u + j * 64u)), v = input[16u * j];
                    low = fmaf(w.x, v.x, low);
                    high = fmaf(w.y, v.y, high);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int d = 8; d; d >>= 1)
        {
            low += __shfl_down_sync(0xffffffffu, low, d);
            high += __shfl_down_sync(0xffffffffu, high, d);
        }
        if (!l) share.output[column] = low + high;
    }
}
