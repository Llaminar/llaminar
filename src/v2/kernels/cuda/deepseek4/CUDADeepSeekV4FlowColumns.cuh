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
#include <cuda_bf16.h>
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
        static constexpr unsigned kUnitStride = 4096u + 16u; ///< +16 B skew avoids 8-way SMEM bank conflicts across B columns.
        unsigned char ring[2][kUnits][kUnitStride];
        float parts[2 * kRound][256];
        unsigned unit[2][TeamEntry::kMaxUnits], column[2][TeamEntry::kMaxColumns], end[2][TeamEntry::kGroups];
    };
    constexpr unsigned kAhead = 6; ///< Units that travel while a ring is streaming. The ring holds eight; a column that is being read keeps two of them.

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
    /** @brief Split a pair of FP32 values into 2 exact BF16 limb pairs (14-bit mantissa, ~2e-5 RMS error vs FP32). */
    __device__ __forceinline__ void split2BF16Pair(float v0, float v1, unsigned &h0, unsigned &h1)
    {
        const __nv_bfloat16 a0 = __float2bfloat16_rn(v0), b0 = __float2bfloat16_rn(v1);
        const float r1a = isfinite(v0) ? (v0 - __bfloat162float(a0)) : 0.f;
        const float r1b = isfinite(v1) ? (v1 - __bfloat162float(b0)) : 0.f;
        const __nv_bfloat16 a1 = __float2bfloat16_rn(r1a), b1 = __float2bfloat16_rn(r1b);
        h0 = unsigned(__bfloat16_as_ushort(a0)) | (unsigned(__bfloat16_as_ushort(b0)) << 16);
        h1 = unsigned(__bfloat16_as_ushort(a1)) | (unsigned(__bfloat16_as_ushort(b1)) << 16);
    }

    /**
     * @brief Batch-invariant 2-limb BF16 Tensor-Core projection for 1-row state matrices (0-ULP M=1 == M=2..40).
     */
    template <unsigned Groups, class Matrices, class Hidden, class Inverse, class Publish, class Done>
    __device__ __forceinline__ void projectTeamsTC(const Matrices &all, TeamScratch &s, unsigned rows, const Hidden &hidden,
                                                   const float *gain, const Inverse &inverse, const Publish &publish, const Done &done)
    {
        static_assert(Groups <= TeamEntry::kGroups && TeamScratch::kUnits == 2u * TeamScratch::kRound);
        const unsigned tid = thread(), warp = tid >> 5, lane = tid & 31u;
        const unsigned g = lane >> 2, t4 = lane & 3u;
        const unsigned hHalf = warp >> 2, wInHalf = warp & 3u, kWarpBase = warp * 512u;
        const float *const gPtr = gain + kWarpBase;
        float (&tcPart)[2][8][16][8] = *reinterpret_cast<float (*)[2][8][16][8]>(s.parts);
        static_assert(sizeof(tcPart) <= sizeof(s.parts));
        unsigned issued = TeamScratch::kUnits;
#pragma unroll 1
        for (unsigned grp = 0u; grp < Groups; ++grp)
        {
            const auto before = [&](unsigned who) { return grp ? s.end[who][grp - 1u] : 0u; };
            const unsigned most = max(s.end[0][grp] - before(0u), s.end[1][grp] - before(1u));
            if (!most)
            {
#pragma unroll 1
                for (unsigned row = 0u; row < rows; ++row) done(row, grp);
            }
#pragma unroll 1
            for (unsigned base = 0u; base < most; base += TeamScratch::kRound)
            {
                const unsigned team = tid >> 7, from = before(team) + base, to = min(from + TeamScratch::kRound, s.end[team][grp]);
                if (from < to) awaitAllBut(issued - 2u * to);
                __syncthreads();
                const unsigned colWho = g & 1u, colOwn = before(colWho) + base + (g >> 1);
                const bool validCol = colOwn < s.end[colWho][grp];
                const unsigned *const wColBase = reinterpret_cast<const unsigned *>(
                    s.ring[colWho][(2u * (validCol ? colOwn : 0u) + hHalf) % TeamScratch::kUnits] + wInHalf * 1024u);
#pragma unroll 1
                for (unsigned first = 0u; first < rows; first += 16u)
                {
                    const unsigned r0 = first + g, r1 = first + g + 8u;
                    const bool live0 = r0 < rows, live1 = r1 < rows;
                    const float inv0 = live0 ? inverse(r0) : 0.f;
                    const float inv1 = live1 ? inverse(r1) : 0.f;
                    const float *const hPtr0 = live0 ? (hidden(r0) + kWarpBase) : nullptr;
                    const float *const hPtr1 = live1 ? (hidden(r1) + kWarpBase) : nullptr;
                    float d[4] = {};
#pragma unroll 1
                    for (unsigned step = 0u; step < 32u; ++step)
                    {
                        const unsigned idxLo = step * 8u + t4, idxHi = idxLo + 4u;
                        const unsigned kLo = step * 16u + 2u * t4, kHi = kLo + 8u;
                        const unsigned b0 = validCol ? wColBase[idxLo] : 0u;
                        const unsigned b1 = validCol ? wColBase[idxHi] : 0u;
                        const float g00 = __ldg(gPtr + kLo), g01 = __ldg(gPtr + kLo + 1u);
                        const float g10 = __ldg(gPtr + kHi), g11 = __ldg(gPtr + kHi + 1u);
                        unsigned a0[2] = {}, a1[2] = {}, a2[2] = {}, a3[2] = {};
                        if (live0)
                        {
                            split2BF16Pair(__ldg(hPtr0 + kLo) * inv0 * g00, __ldg(hPtr0 + kLo + 1u) * inv0 * g01, a0[0], a0[1]);
                            split2BF16Pair(__ldg(hPtr0 + kHi) * inv0 * g10, __ldg(hPtr0 + kHi + 1u) * inv0 * g11, a2[0], a2[1]);
                        }
                        if (live1)
                        {
                            split2BF16Pair(__ldg(hPtr1 + kLo) * inv1 * g00, __ldg(hPtr1 + kLo + 1u) * inv1 * g01, a1[0], a1[1]);
                            split2BF16Pair(__ldg(hPtr1 + kHi) * inv1 * g10, __ldg(hPtr1 + kHi + 1u) * inv1 * g11, a3[0], a3[1]);
                        }
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%10,%11,%12,%13}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                            : "r"(a0[0]), "r"(a1[0]), "r"(a2[0]), "r"(a3[0]), "r"(b0), "r"(b1),
                              "r"(a0[1]), "r"(a1[1]), "r"(a2[1]), "r"(a3[1]));
                    }
                    const unsigned buf = (first >> 4) & 1u;
                    tcPart[buf][warp][g][2u * t4] = d[0];
                    tcPart[buf][warp][g][2u * t4 + 1u] = d[1];
                    tcPart[buf][warp][g + 8u][2u * t4] = d[2];
                    tcPart[buf][warp][g + 8u][2u * t4 + 1u] = d[3];
                    __syncthreads();
                    if (tid < 128u)
                    {
                        const unsigned rLocal = tid >> 3, c = tid & 7u, row = first + rLocal;
                        const unsigned who = c & 1u, own = before(who) + base + (c >> 1);
                        if (row < rows && own < s.end[who][grp])
                        {
                            const float sum =
                                ((tcPart[buf][0][rLocal][c] + tcPart[buf][4][rLocal][c]) +
                                 (tcPart[buf][2][rLocal][c] + tcPart[buf][6][rLocal][c])) +
                                ((tcPart[buf][1][rLocal][c] + tcPart[buf][5][rLocal][c]) +
                                 (tcPart[buf][3][rLocal][c] + tcPart[buf][7][rLocal][c]));
                            publish(row, s.column[who][own], sum);
                        }
                    }
                    if (base + TeamScratch::kRound >= most)
                    {
                        const unsigned endRow = min(first + 16u, rows);
#pragma unroll 1
                        for (unsigned row = first; row < endRow; ++row) done(row, grp);
                    }
                }
                __syncthreads();
                if (from < to)
#pragma unroll 1
                    for (; issued < 2u * to + TeamScratch::kUnits; ++issued) issueUnit(all, s, issued);
            }
        }
    }

    /**
     * @brief Pre-split 2-limb BF16 Tensor-Core projection with 1-step-ahead L2 prefetch (0-ULP identical to projectTeamsTC).
     * @details Reads uint2(h0, h1) (16 KB/row, 2x less L2 traffic, 2x fewer regs -> full 1-step-ahead prefetch hiding L2 latency).
     */
    template <unsigned Groups, class Matrices, class PackedA, class Publish, class Done>
    __device__ __forceinline__ void projectTeamsTCPreSplit(const Matrices &all, TeamScratch &s, unsigned rows,
                                                           const PackedA &packedA, const Publish &publish, const Done &done)
    {
        static_assert(Groups <= TeamEntry::kGroups && TeamScratch::kUnits == 2u * TeamScratch::kRound);
        float (&tcPart)[2][8][16][8] = *reinterpret_cast<float (*)[2][8][16][8]>(s.parts);
        static_assert(sizeof(tcPart) <= sizeof(s.parts));
        unsigned issued = TeamScratch::kUnits;
#pragma unroll 1
        for (unsigned grp = 0u; grp < Groups; ++grp)
        {
            const auto before = [&](unsigned who) { return grp ? s.end[who][grp - 1u] : 0u; };
            const unsigned most = max(s.end[0][grp] - before(0u), s.end[1][grp] - before(1u));
            if (!most)
            {
                __syncthreads();
                for (unsigned row = thread(); row < rows; row += 256u) done(row, grp);
            }
#pragma unroll 1
            for (unsigned base = 0u; base < most; base += TeamScratch::kRound)
            {
                const unsigned team = thread() >> 7, from = before(team) + base, to = min(from + TeamScratch::kRound, s.end[team][grp]);
                if (from < to) awaitAllBut(issued - 2u * to);
                __syncthreads();
#pragma unroll 1
                for (unsigned first = 0u; first < rows; first += 16u)
                {
                    {
                        const unsigned tid = thread(), warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t4 = lane & 3u;
                        const unsigned colWho = g & 1u, colOwn = before(colWho) + base + (g >> 1);
                        const bool validCol = colOwn < s.end[colWho][grp];
                        const unsigned *const wColBase = reinterpret_cast<const unsigned *>(
                            s.ring[colWho][(2u * (validCol ? colOwn : 0u) + (warp >> 2)) % TeamScratch::kUnits] + (warp & 3u) * 1024u);
                        const unsigned r0 = first + g, r1 = first + g + 8u;
                        const bool live0 = r0 < rows, live1 = r1 < rows;
                        const uint2 *const base0 = live0 ? (packedA(r0) + warp * 256u) : nullptr;
                        const uint2 *const base1 = live1 ? (packedA(r1) + warp * 256u) : nullptr;
                        float d[4] = {};
                        uint2 v0Lo = live0 ? __ldg(base0 + t4) : make_uint2(0u, 0u);
                        uint2 v0Hi = live0 ? __ldg(base0 + 4u + t4) : make_uint2(0u, 0u);
                        uint2 v1Lo = live1 ? __ldg(base1 + t4) : make_uint2(0u, 0u);
                        uint2 v1Hi = live1 ? __ldg(base1 + 4u + t4) : make_uint2(0u, 0u);
#pragma unroll 1
                        for (unsigned step = 0u; step < 32u; ++step)
                        {
                            const unsigned idxLo = step * 8u + t4, idxHi = idxLo + 4u;
                            const unsigned b0 = validCol ? wColBase[idxLo] : 0u;
                            const unsigned b1 = validCol ? wColBase[idxHi] : 0u;
                            uint2 n0Lo{}, n0Hi{}, n1Lo{}, n1Hi{};
                            if (step + 1u < 32u)
                            {
                                if (live0)
                                {
                                    n0Lo = __ldg(base0 + idxLo + 8u);
                                    n0Hi = __ldg(base0 + idxHi + 8u);
                                }
                                if (live1)
                                {
                                    n1Lo = __ldg(base1 + idxLo + 8u);
                                    n1Hi = __ldg(base1 + idxHi + 8u);
                                }
                            }
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%10,%11,%12,%13}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                                : "r"(v0Lo.x), "r"(v1Lo.x), "r"(v0Hi.x), "r"(v1Hi.x), "r"(b0), "r"(b1),
                                  "r"(v0Lo.y), "r"(v1Lo.y), "r"(v0Hi.y), "r"(v1Hi.y));
                            v0Lo = n0Lo; v0Hi = n0Hi; v1Lo = n1Lo; v1Hi = n1Hi;
                        }
                        const unsigned buf = (first >> 4) & 1u;
                        tcPart[buf][warp][g][2u * t4] = d[0];
                        tcPart[buf][warp][g][2u * t4 + 1u] = d[1];
                        tcPart[buf][warp][g + 8u][2u * t4] = d[2];
                        tcPart[buf][warp][g + 8u][2u * t4 + 1u] = d[3];
                    }
                    __syncthreads();
                    if (const unsigned tid = thread(); tid < 128u)
                    {
                        const unsigned buf = (first >> 4) & 1u;
                        const unsigned rLocal = tid >> 3, c = tid & 7u, row = first + rLocal;
                        const unsigned who = c & 1u, own = before(who) + base + (c >> 1);
                        if (row < rows && own < s.end[who][grp])
                        {
                            const float sum =
                                ((tcPart[buf][0][rLocal][c] + tcPart[buf][4][rLocal][c]) +
                                 (tcPart[buf][2][rLocal][c] + tcPart[buf][6][rLocal][c])) +
                                ((tcPart[buf][1][rLocal][c] + tcPart[buf][5][rLocal][c]) +
                                 (tcPart[buf][3][rLocal][c] + tcPart[buf][7][rLocal][c]));
                            publish(row, s.column[who][own], sum);
                        }
                    }
                    if (base + TeamScratch::kRound >= most)
                    {
                        __syncthreads();
                        const unsigned endRow = min(first + 16u, rows);
                        if (const unsigned row = first + thread(); row < endRow) done(row, grp);
                    }
                }
                __syncthreads();
                if (from < to)
#pragma unroll 1
                    for (; issued < 2u * to + TeamScratch::kUnits; ++issued) issueUnit(all, s, issued);
            }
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
